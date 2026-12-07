"""CPose interface trainer: latent BC warmup plus dual-input BPTT."""

from __future__ import annotations

import os
from dataclasses import asdict

import torch

from src.tasks.supermimic.rl.execution import TrainingKernels
from src.tasks.supermimic.rl.imagination import frozen_parameters
from src.tasks.supermimic.rl.online_training import OnlineTrainer, checked_step

from .cpose import CPOSE_DIM, cpose_features, flatten_cpose_clip
from .cpose_imagination import imagine_cpose
from .cpose_policy import CPoseMotionActor


@torch.no_grad()
def compute_cpose_input_stats(library, batch_frames: int = 2048):
  """Fixed z-score statistics over every frame in the motion library."""
  device = library.lengths.device
  total = 0
  feature_sum = torch.zeros(CPOSE_DIM, device=device)
  feature_sq_sum = torch.zeros_like(feature_sum)
  for motion_id in range(len(library)):
    length = int(library.lengths[motion_id])
    for start in range(0, length, batch_frames):
      count = min(batch_frames, length - start)
      motion = torch.full((count,), motion_id, dtype=torch.long, device=device)
      frame = torch.arange(start, start + count, dtype=torch.long, device=device)
      reference = library.get_future(motion, frame, 10)
      features = flatten_cpose_clip(
        cpose_features(reference, body_names=library.body_names)
      )
      feature_sum += features.sum(0)
      feature_sq_sum += features.square().sum(0)
      total += count
  mean = feature_sum / total
  variance = feature_sq_sum / total - mean.square()
  std = variance.clamp_min(1e-12).sqrt().clamp_min(1e-6)
  return mean, std


class CPoseOnlineTrainer(OnlineTrainer):
  """OnlineTrainer with a CPose replacement interface on a warm dense decoder."""

  def __init__(
    self,
    env,
    metadata: dict,
    config,
    *,
    total_iterations: int = 1000,
    decoder_trainable: bool = False,
    warmup_updates: int = 500,
    warmup_batch_size: int = 1024,
    alignment_weight: float = 0.1,
  ):
    self.cpose_decoder_trainable = decoder_trainable
    self.cpose_warmup_updates = warmup_updates
    self.cpose_warmup_batch_size = warmup_batch_size
    self.cpose_alignment_weight = alignment_weight
    self.cpose_warmup_done = False
    self.cpose_warmup_metrics = {}
    super().__init__(env, metadata, config, total_iterations=total_iterations)

    # Replace the freshly constructed dense actor with a CPose actor carrying
    # the same dense encoder/decoder weights plus the new interface encoder.
    dense_state = self.actor.state_dict()
    mean, std = compute_cpose_input_stats(env.library)
    self.actor = CPoseMotionActor(
      metadata["default_q"],
      config.actor_dims,
      config.relative_orientation,
      config.amp,
      reference_dim=config.reference_dim,
      input_normalization=config.actor_input_normalization,
      motion_anchor_ori_b=config.motion_anchor_ori_b,
      cpose_input_mean=mean,
      cpose_input_std=std,
      cpose_body_names=env.library.body_names,
    ).to(self.device)
    self.actor.load_state_dict(dense_state, strict=False)
    for parameter in self.actor.encoder.parameters():
      parameter.requires_grad_(False)
    for parameter in self.actor.decoder.parameters():
      parameter.requires_grad_(decoder_trainable)

    self.kernels = TrainingKernels(
      self.actor,
      self.world,
      self.critic,
      enabled=config.compile and self.device.startswith("cuda"),
    )
    self.actor_optimizer = torch.optim.Adam(
      (p for p in self.actor.parameters() if p.requires_grad),
      lr=config.learning_rate,
      betas=(0.9, 0.95),
    )
    self.actor.use_dense_teacher = True
    self.cpose_rng = torch.Generator(device=self.device).manual_seed(config.seed + 30)

    init_from = os.environ.get("SM_INIT_FROM")
    if init_from:
      saved = torch.load(init_from, map_location="cpu", weights_only=True)
      self.actor.load_state_dict(saved["actor"], strict=False)
      self.world.load_state_dict(saved["world"])
      self.critic.load_state_dict(saved["critic"], strict=False)
      self.world_optimizer.load_state_dict(saved["world_optimizer"])
      try:
        self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
      except ValueError as error:
        print(f"[sm_port] skipped incompatible critic optimizer warm-start: {error}")
      print(
        f"[sm_port] CPose warm-started dense actor/world/critic from {init_from} "
        f"(iter {saved.get('iteration')}); actor optimizer reinitialized"
      )

  def _sample_reference_batch(self, batch_size: int):
    lengths = self.env.library.lengths
    probabilities = lengths.float() / lengths.sum()
    cdf = probabilities.cumsum(0)
    uniform = torch.rand(batch_size, device=self.device, generator=self.cpose_rng)
    motion = torch.searchsorted(cdf, uniform, right=True).clamp_max(len(lengths) - 1)
    frame_fraction = torch.rand(batch_size, device=self.device, generator=self.cpose_rng)
    frame = torch.floor(frame_fraction * lengths[motion].float()).long()
    frame = torch.minimum(frame, lengths[motion] - 1)
    return self.env.library.get_future(motion, frame, 10), motion, frame

  def warmup_cpose_encoder(self) -> dict:
    if self.cpose_warmup_updates < 1:
      return {"updates": 0, "initial_loss": None, "final_loss": None}
    initial_loss, final_loss, last_norm = None, None, 0.0
    for update in range(self.cpose_warmup_updates):
      reference, _, _ = self._sample_reference_batch(self.cpose_warmup_batch_size)
      cpose_goal = self.actor.cpose_from_reference(reference)
      with torch.no_grad():
        dense_goal = self.actor.reference_features(reference, self.actor.default_q)
        target = self.actor.encode_motion(dense_goal)
      prediction = self.actor.encode_cpose(cpose_goal)
      loss = (prediction - target).square().mean()
      last_norm = checked_step(
        loss,
        self.actor,
        self.actor_optimizer,
        element_clip=0.1,
      )
      if initial_loss is None:
        initial_loss = float(loss.detach())
      final_loss = float(loss.detach())
      if (update + 1) in (1, self.cpose_warmup_updates // 2, self.cpose_warmup_updates):
        print(
          f"[sm_port] CPose latent-BC warmup {update + 1}/{self.cpose_warmup_updates} "
          f"loss={final_loss:.6f}"
        )
    return {
      "updates": self.cpose_warmup_updates,
      "initial_loss": initial_loss,
      "final_loss": final_loss,
      "gradient_norm": last_norm,
    }

  def bootstrap(self):
    super().bootstrap()
    if not self.cpose_warmup_done:
      self.cpose_warmup_metrics = self.warmup_cpose_encoder()
      self.cpose_warmup_done = True
    self.actor.use_dense_teacher = False

  def load_state_dict(self, saved: dict):
    super().load_state_dict(saved)
    self.actor.use_dense_teacher = False
    self.cpose_warmup_done = True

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
    with frozen_parameters(self.world, self.critic):
      trajectory = imagine_cpose(
        self.actor,
        self.world,
        self.critic,
        self.env.library,
        starts,
        horizon=cfg.horizon,
        gamma=cfg.gamma,
        generator=self.imagination_rng,
        kernels=self.kernels,
      )
      reference = self.env.library.get_future(
        starts["motion_id"], starts["frame_id"], 10
      )
      cpose_goal = self.actor.cpose_from_reference(reference)
      with torch.no_grad():
        dense_goal = self.actor.reference_features(reference, self.actor.default_q)
        target = self.actor.encode_motion(dense_goal)
      alignment_loss = (self.actor.encode_cpose(cpose_goal) - target).square().mean()
      loss = -trajectory["objective"] + self.cpose_alignment_weight * alignment_loss
      objective = float(trajectory["objective"].detach())
      reward_objective = float(trajectory["reward_objective"].detach())
      bootstrap_objective = float(trajectory["bootstrap_objective"].detach())
      actor_norm = checked_step(
        loss,
        self.actor,
        self.actor_optimizer,
        element_clip=0.1,
      )
    self.actor_updates += 1
    targets = self.kernels.gae(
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
    del trajectory
    self.phase = "critic"
    losses, norms = [], []
    for epoch in range(cfg.critic_epochs):
      order = torch.randperm(
        len(targets), device=self.device, generator=self.critic_rng
      )
      for minibatch, indices in enumerate(order.tensor_split(cfg.critic_minibatches)):
        self.critic_optimizer.zero_grad(set_to_none=True)
        predictions = self.kernels.critic_value(inputs[indices]).squeeze(-1)
        loss = self.kernels.critic_loss(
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
            "kind": "supermimic_critic_failure",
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
      "cpose_alignment_loss": float(alignment_loss.detach()),
      "imagined_reward": reward,
      "survival_at_horizon": survival,
      "critic_loss": sum(losses) / len(losses),
      "critic_gradient_norm": max(norms),
      "critic_raw_value_max": raw_value_max,
      "critic_value_above_cap_fraction": value_above_cap_fraction,
    }
