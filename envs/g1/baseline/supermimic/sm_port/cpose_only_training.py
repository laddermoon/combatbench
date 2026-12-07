"""Weakly supervised CPose-only trainer."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict

import torch

from src.tasks.supermimic.rl.imagination import critic_loss, frozen_parameters, gae_targets
from src.tasks.supermimic.rl.online_training import checked_step

from .cpose_critic import CPoseMotionCritic
from .cpose_only_imagination import imagine_cpose_only
from .cpose_training import CPoseOnlineTrainer


class CPoseOnlyOnlineTrainer(CPoseOnlineTrainer):
  """Continue a distilled CPose actor using no dense reference supervision.

  The simulator may still use dense reference full-state resets when available
  (explicitly approved for the boxing pilot), and env dense rewards may appear
  in diagnostics. Learning signals in this trainer are different: actor rewards
  and critic targets come only from CPose agreement plus physical safety.
  """

  def __init__(
    self,
    *args,
    prior_weight: float = 0.01,
    critic_warmup_iterations: int = 100,
    **kwargs,
  ):
    self.cpose_prior_weight = prior_weight
    self.cpose_critic_warmup_iterations = critic_warmup_iterations
    super().__init__(*args, **kwargs)
    # Replace the privileged dense critic constructed by the parent. The dense
    # critic in the warm-start checkpoint is intentionally not carried over:
    # its input schema cannot exist for CPose-only expansion data.
    self.critic = CPoseMotionCritic(
      self.metadata["default_q"],
      self.config.critic_dims,
      self.config.amp,
      input_normalization=self.config.critic_input_normalization,
      cpose_input_mean=self.actor.cpose_encoder.input_mean,
      cpose_input_std=self.actor.cpose_encoder.input_std,
    ).to(self.device)
    self.critic_optimizer = torch.optim.Adam(
      self.critic.parameters(), lr=self.config.learning_rate
    )
    self.prior_cpose_encoder = copy.deepcopy(self.actor.cpose_encoder).eval()
    for parameter in self.prior_cpose_encoder.parameters():
      parameter.requires_grad_(False)

  @torch.no_grad()
  def collect(self, steps: int) -> dict:
    """Collection loop identical to OnlineTrainer except normalization is dense-free."""
    self.phase = "collection"
    started = time.perf_counter()
    rewards = torch.zeros((), device=self.device)
    failures, endings = rewards.long(), rewards.long()
    terms, episode_steps, episode_returns = {}, rewards.clone(), rewards.clone()
    timeouts, motion_ends = rewards.long(), rewards.long()
    for _ in range(steps):
      inputs = self.env.policy_input()
      if self.config.actor_input_normalization:
        # CPose inputs use fixed dataset z-score; only proprio history uses
        # RunningNorm. No dense goal/reference features are computed here.
        self.actor.obs_norm.update(inputs["history"][:, -1])
      if self.config.critic_input_normalization:
        cpose_goal = self.actor.cpose_from_reference(inputs["future_reference"])
        critic_features = self.critic.features(
          self.env.read_state(), cpose_goal, self.env.context
        )
        self.critic.update_normalization(critic_features)
      action = self.actor(inputs["history"], inputs["future_reference"])
      noise = torch.randn(action.shape, device=self.device, generator=self.noise_rng)
      _, reward, terminated, truncated, extras = self.env.step(
        action + self.config.action_noise * noise
      )
      transition = dict(extras["transition"])
      if self.config.world_model_normalization:
        self.world.update_normalization(
          **{
            name: transition[name]
            for name in ("state", "action", "context", "next_state")
          }
        )
      transition["policy_version"] = torch.full_like(
        transition["episode_id"], self.actor_updates
      )
      self.replay.append(transition)
      rewards += reward.mean()
      failures += terminated.sum()
      endings += (terminated | truncated).sum()
      episodes = extras["episodes"]
      episode_steps += episodes["steps"].sum()
      episode_returns += episodes["return"].sum()
      motion_ends += (episodes["motion_end"] & ~episodes["terminated"]).sum()
      timeouts += (
        episodes["time_out"] & ~episodes["motion_end"] & ~episodes["terminated"]
      ).sum()
      for key, value in extras["metrics"].items():
        if value.dtype != torch.bool:
          terms[key] = terms.get(key, 0.0) + value.mean() / steps
      self.environment_steps += self.config.num_envs
    self.last_collection = {
      "real_reward_per_step": float(rewards / steps),
      "physical_failures": int(failures),
      "episodes_ended": int(endings),
      "collected_transitions": steps * self.config.num_envs,
      "collection_seconds": time.perf_counter() - started,
      "episode_steps_sum": float(episode_steps),
      "episode_returns_sum": float(episode_returns),
      "normal_timeouts": int(timeouts),
      "normal_motion_ends": int(motion_ends),
      **{"real_" + key: float(value) for key, value in terms.items()},
    }
    return self.last_collection

  def update_policy(self) -> dict:
    self.phase = "actor"
    cfg = self.config
    starts = self.replay.sample_starts(
      cfg.policy_batch_size,
      10,
      horizon=cfg.horizon,
      clip_lengths=self.env.library.lengths,
    )
    self.actor_optimizer.zero_grad(set_to_none=True)
    self.critic_optimizer.zero_grad(set_to_none=True)
    critic_warmup = self.iteration < self.cpose_critic_warmup_iterations
    with frozen_parameters(self.world, self.critic):
      if critic_warmup:
        # A fresh CPose critic is random at expansion start. First fit it on
        # rollouts of the frozen distilled actor; do not let random bootstrap
        # gradients push the actor away from the stage-1 motor prior.
        with torch.no_grad():
          trajectory = imagine_cpose_only(
            self.actor,
            self.world,
            self.critic,
            self.env.library,
            starts,
            horizon=cfg.horizon,
            gamma=cfg.gamma,
            generator=self.imagination_rng,
          )
      else:
        trajectory = imagine_cpose_only(
          self.actor,
          self.world,
          self.critic,
          self.env.library,
          starts,
          horizon=cfg.horizon,
          gamma=cfg.gamma,
          generator=self.imagination_rng,
        )
      reference = self.env.library.get_future(
        starts["motion_id"], starts["frame_id"], 10
      )
      cpose_goal = self.actor.cpose_from_reference(reference)
      prior_loss = (
        self.actor.encode_cpose(cpose_goal)
        - self.prior_cpose_encoder(cpose_goal)
      ).square().mean()
      objective = float(trajectory["objective"].detach())
      reward_objective = float(trajectory["reward_objective"].detach())
      bootstrap_objective = float(trajectory["bootstrap_objective"].detach())
      if critic_warmup:
        actor_norm = 0.0
      else:
        loss = -trajectory["objective"] + self.cpose_prior_weight * prior_loss
        actor_norm = checked_step(
          loss,
          self.actor,
          self.actor_optimizer,
          element_clip=0.1,
        )
        self.actor_updates += 1
    targets = gae_targets(
      trajectory["rewards"],
      trajectory["continuation"],
      trajectory["values"],
      cfg.gamma,
      cfg.gae_lambda,
    )
    mask = trajectory["mask"]
    inputs = trajectory["critic_features"]
    survival = float(trajectory["survival"].detach().mean())
    reward = float(trajectory["rewards"].detach()[mask].mean())
    raw_value_max = float(trajectory["critic_raw_value_max"])
    value_above_cap_fraction = float(trajectory["critic_value_above_cap_fraction"])
    critic_source = {
      key: trajectory[key].detach() for key in ("rewards", "continuation", "values")
    }
    metric_values = {
      key: float(value.detach()) for key, value in trajectory.items() if key.startswith("metric_")
    }
    del trajectory
    self.phase = "critic"
    losses, norms = [], []
    for epoch in range(cfg.critic_epochs):
      order = torch.randperm(
        len(targets), device=self.device, generator=self.critic_rng
      )
      for minibatch, indices in enumerate(order.tensor_split(cfg.critic_minibatches)):
        self.critic_optimizer.zero_grad(set_to_none=True)
        predictions = self.critic.forward_features(inputs[indices]).squeeze(-1)
        loss = critic_loss(
          predictions,
          targets[indices],
          mask[indices],
        )
        try:
          norms.append(checked_step(loss, self.critic, self.critic_optimizer))
        except FloatingPointError:
          tensors = {
            "inputs": inputs[indices],
            "targets": targets[indices],
            "mask": mask[indices],
            "predictions": predictions,
            "loss": loss,
            **{key: value[indices] for key, value in critic_source.items()},
          }
          self.failure_context = {
            "kind": "cpose_only_critic_failure",
            "iteration": self.iteration,
            "epoch": epoch,
            "minibatch": minibatch,
            "config": asdict(cfg),
            "critic": {
              key: value.detach().cpu().clone()
              for key, value in self.critic.state_dict().items()
            },
            "tensors": {
              key: value.detach().cpu().clone() for key, value in tensors.items()
            },
          }
          raise
        losses.append(float(loss.detach()))
        self.critic_updates += 1
    self.critic_optimizer.zero_grad(set_to_none=True)
    return {
      "actor_objective": objective,
      "actor_reward_objective": reward_objective,
      "actor_bootstrap_objective": bootstrap_objective,
      "actor_gradient_norm": actor_norm,
      "cpose_prior_loss": float(prior_loss.detach()),
      "critic_warmup": float(critic_warmup),
      "imagined_reward": reward,
      "survival_at_horizon": survival,
      "critic_loss": sum(losses) / len(losses),
      "critic_gradient_norm": max(norms),
      "critic_raw_value_max": raw_value_max,
      "critic_value_above_cap_fraction": value_above_cap_fraction,
      **metric_values,
    }
