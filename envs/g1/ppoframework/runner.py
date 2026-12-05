"""On-policy fixed-step rollout runner."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import inspect
import time
from typing import Any, Mapping

import torch
from torch import nn

from .envs import MultiAgentVecEnv, flatten_ba, row_indices, unflatten_ba
from .experiment import ExperimentController
from .population import PolicyPopulation, select_by_assignment
from .ppo import PPOConfig, ppo_update
from .rewards import RewardComposer
from .storage import StorageSchema, TensorRolloutStorage
from .types import ExperimentState


@dataclass(frozen=True)
class RunnerConfig:
  num_steps_per_update: int = 128
  num_updates: int = 10
  start_update: int = 0
  seed: int = 0
  experiment_params: Mapping[str, Any] = field(default_factory=dict)
  keep_last_storage: bool = False


class OnPolicyRunner:
  """Experiment-controlled, RSL-style fixed-step on-policy runner.

  The hot path is a fixed ``[T,B,A]`` tensor stream.  Episode semantics are carried
  by boundary masks and episode ids, not by Python ``Episode`` objects.

  ``PolicyPopulation`` preserves self-play/frozen-opponent semantics.  The MVP
  trains exactly one population member, while assignments may route other rows to
  frozen opponents.  Policy inference is performed vectorially for every population
  member and selected with integer indices; no per-row Python branching is needed.
  """

  def __init__(
    self,
    env: MultiAgentVecEnv,
    actor: nn.Module | None = None,
    critics: Mapping[str, nn.Module] | None = None,
    reward_composer: RewardComposer | None = None,
    runner_cfg: RunnerConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    policy_population: PolicyPopulation | None = None,
    experiment: ExperimentController | None = None,
  ) -> None:
    if reward_composer is None and experiment is not None and hasattr(experiment, "reward_composer"):
      reward_composer = experiment.reward_composer
    if critics is None or reward_composer is None or runner_cfg is None or ppo_cfg is None:
      raise ValueError("critics, reward_composer, runner_cfg and ppo_cfg are required")
    if actor is not None and policy_population is not None:
      raise ValueError("pass either actor or policy_population, not both")
    if policy_population is None:
      if actor is None:
        raise ValueError("actor is required when policy_population is not provided")
      policy_population = PolicyPopulation((actor,), (True,))

    self.env = env
    self.population = policy_population
    self.trainable_policy_id = policy_population.require_single_trainable()
    self.actor = policy_population.policies[self.trainable_policy_id]
    self.critics = dict(critics)
    self.reward_composer = reward_composer
    self.runner_cfg = runner_cfg
    self.ppo_cfg = ppo_cfg
    self.experiment = experiment or ExperimentController()
    self.device = torch.device(env.device)
    torch.manual_seed(runner_cfg.seed)
    self.rows = row_indices(env.num_envs, env.agent_spec.num_agents, self.device)
    self.history: list[dict[str, float]] = []
    critic_params = [p for critic in self.critics.values() for p in critic.parameters()]
    if ppo_cfg.optimizer_type == "sgd":
      self.actor_optimizer = torch.optim.SGD(
        self.actor.parameters(), lr=ppo_cfg.learning_rate, momentum=ppo_cfg.sgd_momentum
      )
      self.critic_optimizer = torch.optim.SGD(
        critic_params, lr=ppo_cfg.critic_learning_rate or ppo_cfg.learning_rate, momentum=ppo_cfg.sgd_momentum
      )
    elif ppo_cfg.optimizer_type == "adam":
      self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=ppo_cfg.learning_rate)
      self.critic_optimizer = torch.optim.Adam(
        critic_params, lr=ppo_cfg.critic_learning_rate or ppo_cfg.learning_rate
      )
    else:
      raise ValueError(f"unsupported optimizer_type: {ppo_cfg.optimizer_type}")
    self._current_obs: tuple[torch.Tensor, torch.Tensor] | None = None
    self._rollout_params: dict[str, Any] = {}
    self._rollout_ppo_overrides: dict[str, Any] = {}
    self.last_storage: TensorRolloutStorage | None = None

  def _sync_device(self) -> None:
    if self.device.type == "cuda":
      torch.cuda.synchronize(self.device)

  def _values_flat(self, critic_obs_flat: torch.Tensor) -> torch.Tensor:
    """Evaluate all critics for [N,Z] and return [C,N]."""
    vals = [self.critics[ch.name](critic_obs_flat) for ch in self.reward_composer.channels]
    return torch.stack(vals, dim=0)

  def _values(self, critic_obs_ba: torch.Tensor) -> torch.Tensor:
    """Evaluate all critics for [B,A,Z] and return [C,B,A]."""
    flat = flatten_ba(critic_obs_ba)
    c_tensor = self._values_flat(flat)
    return c_tensor.reshape(len(self.reward_composer.channels), self.env.num_envs, self.env.agent_spec.num_agents)

  def _policy_actions(
    self,
    flat_obs: torch.Tensor,
    flat_assignment: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the population vectorially and select actions/logp by assignment."""
    outputs = [policy.sample(flat_obs) for policy in self.population.policies]
    actions_stack = torch.stack([out.actions for out in outputs], dim=0)
    logp_stack = torch.stack([out.log_probs for out in outputs], dim=0)
    return (
      select_by_assignment(actions_stack, flat_assignment),
      select_by_assignment(logp_stack, flat_assignment),
    )

  def _ppo_cfg_for_params(self, params: Mapping[str, Any]) -> PPOConfig:
    """Apply per-update experiment overrides to PPO hyperparameters.

    This is the small but important exploration/curriculum bridge: the experiment
    controller runs once per update and may patch fields such as uncertainty_floor,
    uncertainty_floor_coef, entropy_coef or target_kl without entering the hot path.
    """
    valid = {f.name for f in fields(PPOConfig)}
    overrides = {k: v for k, v in params.items() if k in valid}
    return replace(self.ppo_cfg, **overrides) if overrides else self.ppo_cfg

  def _debug_check_finite(self, stage: str, update_index: int, step_index: int, **tensors: torch.Tensor) -> None:
    if not self.ppo_cfg.debug_nan:
      return
    for name, tensor in tensors.items():
      if not bool(torch.isfinite(tensor).all().detach().cpu()):
        bad = int((~torch.isfinite(tensor)).sum().detach().cpu())
        raise FloatingPointError(
          f"non-finite rollout tensor at update={update_index} step={step_index} "
          f"stage={stage} tensor={name}: bad={bad}/{tensor.numel()}"
        )

  def collect(self, update_index: int) -> TensorRolloutStorage:
    """Collect a fixed number of vectorized control steps."""
    if self._current_obs is None:
      self._current_obs = self.env.reset()
    spec = self.env.agent_spec
    schema = StorageSchema(
      num_steps=self.runner_cfg.num_steps_per_update,
      num_envs=self.env.num_envs,
      num_agents=spec.num_agents,
      num_channels=len(self.reward_composer.channels),
      actor_obs_dim=spec.actor_obs_dim,
      critic_obs_dim=spec.critic_obs_dim,
      action_dim=spec.action_dim,
    )
    storage = TensorRolloutStorage(schema, self.device)
    control = self.experiment.control_for_update(update_index)
    static_params = dict(self.runner_cfg.experiment_params)
    # Static runner params are retained for backward compatibility and act as
    # both reward params and potential PPO override keys.  Structured dynamic
    # control takes precedence without entering the per-step hot path.
    params = {**static_params, **dict(control.reward_params)}
    self._rollout_params = params
    self._rollout_ppo_overrides = {
      **static_params,
      **dict(control.ppo_overrides),
      **control.exploration.as_ppo_overrides(),
    }
    state = ExperimentState(update_index=update_index, params=params)
    assignment_ba = self.experiment.policy_assignments(
      update_index, self.env.num_envs, spec.num_agents, self.device
    ).to(device=self.device, dtype=torch.int64)
    if tuple(assignment_ba.shape) != (self.env.num_envs, spec.num_agents):
      raise ValueError(
        f"policy assignment must be [B,A]={(self.env.num_envs, spec.num_agents)}, "
        f"got {tuple(assignment_ba.shape)}"
      )
    flat_assignment = flatten_ba(assignment_ba)
    trainable_ba = assignment_ba == self.trainable_policy_id

    obs, critic_obs = self._current_obs
    with torch.no_grad():
      values = self._values(critic_obs)
    self._debug_check_finite("collect_initial", update_index, -1, obs=obs, critic_obs=critic_obs, values=values)
    for t in range(self.runner_cfg.num_steps_per_update):
      flat_obs = flatten_ba(obs)
      self._debug_check_finite("before_policy", update_index, t, obs=flat_obs)
      with torch.no_grad():
        flat_actions, flat_log_probs = self._policy_actions(flat_obs, flat_assignment)
      self._debug_check_finite("after_policy", update_index, t, actions=flat_actions, log_probs=flat_log_probs)
      actions = unflatten_ba(flat_actions, self.env.num_envs, spec.num_agents)
      log_probs = unflatten_ba(flat_log_probs, self.env.num_envs, spec.num_agents)

      step = self.env.step(actions)
      step.validate(spec)
      self._debug_check_finite(
        "after_env_step", update_index, t,
        next_obs=step.next_obs, final_obs=step.final_obs,
        next_critic_obs=step.next_critic_obs, final_critic_obs=step.final_critic_obs,
      )
      reward_batch = self.reward_composer.compose(step, actions, state)
      self._debug_check_finite("after_reward", update_index, t, rewards=reward_batch.rewards)

      # True terminals do not use the next state because bootstrap_mask is zero.
      # Truncations bootstrap from the pre-reset final state.  Continuing rows use
      # the ordinary next observation.  This is the crucial stream semantics that
      # lets fixed-step rollout cross episode boundaries without value leakage.
      boundary_flat = flatten_ba(step.boundary)
      # Evaluate final and next critic observations in one widened batch.  The
      # final branch is needed only at boundaries, while the next branch becomes
      # the carried pre-step value at t+1.  This preserves exact truncation
      # semantics without doubling the number of critic kernel launches per step.
      final_flat = flatten_ba(step.final_critic_obs)
      next_flat = flatten_ba(step.next_critic_obs)
      with torch.no_grad():
        both_values = self._values_flat(torch.cat((final_flat, next_flat), dim=0))
      n_rows = final_flat.shape[0]
      final_values = both_values[:, :n_rows]
      next_stream_values = both_values[:, n_rows:]
      next_values_flat = torch.where(boundary_flat.unsqueeze(0), final_values, next_stream_values)
      next_values = next_values_flat.reshape(
        len(self.reward_composer.channels), self.env.num_envs, spec.num_agents
      )
      self._debug_check_finite("after_values", update_index, t, values=values, next_values=next_values)

      storage.write(
        t=t,
        obs=obs,
        critic_obs=critic_obs,
        actions=actions,
        log_probs=log_probs,
        values=values,
        next_values=next_values,
        step=step,
        rewards=reward_batch,
        trainable_mask=trainable_ba,
        policy_ids=assignment_ba,
      )
      obs, critic_obs = step.next_obs, step.next_critic_obs
      values = next_stream_values.reshape(
        len(self.reward_composer.channels), self.env.num_envs, spec.num_agents
      )

    self._current_obs = (obs, critic_obs)
    storage.check_complete()
    return storage

  def state_dict(self) -> dict[str, Any]:
    """Checkpoint trainable state.  Experiment/controller state is intentionally
    outside this MVP checkpoint because it is user-defined Python state."""
    return {
      "population": [policy.state_dict() for policy in self.population.policies],
      "trainable_policy_id": self.trainable_policy_id,
      "critics": {name: critic.state_dict() for name, critic in self.critics.items()},
      "actor_optimizer": self.actor_optimizer.state_dict(),
      "critic_optimizer": self.critic_optimizer.state_dict(),
      "history": self.history,
    }

  def load_state_dict(self, state: Mapping[str, Any]) -> None:
    population_state = state["population"]
    if len(population_state) != len(self.population.policies):
      raise ValueError("checkpoint population size does not match runner population")
    for policy, policy_state in zip(self.population.policies, population_state):
      policy.load_state_dict(policy_state)
    for name, critic in self.critics.items():
      critic.load_state_dict(state["critics"][name])
    self.actor_optimizer.load_state_dict(state["actor_optimizer"])
    self.critic_optimizer.load_state_dict(state["critic_optimizer"])
    self.history = [dict(x) for x in state.get("history", [])]

  def save_checkpoint(self, path: str) -> None:
    torch.save(self.state_dict(), path)

  def load_checkpoint(self, path: str, map_location: str | torch.device | None = None) -> None:
    state = torch.load(path, map_location=map_location or self.device, weights_only=False)
    self.load_state_dict(state)

  def learn(self) -> list[dict[str, float]]:
    """Run the full training loop.

    Timing fields are intentionally part of stats because legacy experiment review
    relied heavily on seconds/update.  CUDA synchronization is only performed at
    update boundaries, never inside the per-step hot loop.
    """
    self._current_obs = self.env.reset()
    for update_index in range(self.runner_cfg.start_update, self.runner_cfg.num_updates):
      wall_start = time.perf_counter()
      self._sync_device()
      rollout_start = time.perf_counter()
      storage = self.collect(update_index)
      self._sync_device()
      rollout_end = time.perf_counter()

      params = dict(self._rollout_ppo_overrides)
      update_cfg = self._ppo_cfg_for_params(params)
      if update_cfg.debug_nan:
        update_cfg = replace(update_cfg, debug_update_index=update_index)
      # Persistent optimizers retain Adam state; per-update LR overrides only patch
      # their param-group learning rates rather than recreating the optimizer.
      for group in self.actor_optimizer.param_groups:
        group["lr"] = update_cfg.learning_rate
      for group in self.critic_optimizer.param_groups:
        group["lr"] = update_cfg.critic_learning_rate or update_cfg.learning_rate
      stats = ppo_update(
        storage=storage,
        actor=self.actor,
        critics=self.critics,
        reward_channels=self.reward_composer.channels,
        cfg=update_cfg,
        actor_optimizer=self.actor_optimizer,
        critic_optimizer=self.critic_optimizer,
      )
      self._sync_device()
      update_end = time.perf_counter()
      self.last_storage = storage if self.runner_cfg.keep_last_storage else None

      stats["update"] = float(update_index)
      rollout_s = max(rollout_end - rollout_start, 1e-12)
      update_s = max(update_end - rollout_end, 1e-12)
      learner_frames = float(storage.schema.num_steps * storage.schema.num_rows)
      env_steps = float(storage.schema.num_steps * storage.schema.num_envs)
      stats["time/rollout_s"] = rollout_s
      stats["time/ppo_s"] = update_s
      stats["time/rollout_frames_per_s"] = learner_frames / rollout_s
      stats["time/ppo_frames_per_s"] = learner_frames / update_s
      stats["time/rollout_env_steps_per_s"] = env_steps / rollout_s

      after_update = self.experiment.after_update
      if "runner" in inspect.signature(after_update).parameters:
        after_update(update_index, stats, runner=self)
      else:
        after_update(update_index, stats)
      wall_s = max(time.perf_counter() - wall_start, 1e-12)
      stats["time/update_wall_s"] = wall_s
      stats["time/e2e_frames_per_s"] = learner_frames / wall_s
      self.history.append(stats)
    return self.history
