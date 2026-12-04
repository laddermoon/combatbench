"""Small fixed-roster multi-agent environment used to validate the MVP.

Two agents share every physical env row but are controlled independently.  The
dynamics are intentionally trivial (point-mass target tracking) so training smoke
 tests exercise tensor contracts rather than physics fidelity.  The env implements
auto-reset with correct pre-reset final observations, including timeout bootstrap
semantics.
"""

from __future__ import annotations

import torch

from ppoframework.envs import MultiAgentVecEnv
from ppoframework.rewards import RewardComposer, standard_channel_masks
from ppoframework.types import (
  AgentSpec,
  ExperimentState,
  MultiAgentStep,
  MultiChannelRewardBatch,
  RewardChannelSpec,
)


class ToyPointMassEnv(MultiAgentVecEnv):
  """Two-agent vectorized point-mass target tracking environment.

  Observation per agent: ``[position, velocity, target, normalized_time]``.
  Action per agent: one acceleration in ``[-1,1]``.  Rows time out together after
  ``horizon`` steps; there is no true termination in this toy task.
  """

  def __init__(
    self,
    num_envs: int = 16,
    horizon: int = 32,
    device: str | torch.device = "cpu",
    seed: int = 0,
  ) -> None:
    self.num_envs = int(num_envs)
    self.horizon = int(horizon)
    self.device = torch.device(device)
    self.agent_spec = AgentSpec(
      agent_ids=("agent_a", "agent_b"),
      actor_obs_dim=4,
      critic_obs_dim=4,
      action_dim=1,
    )
    self.generator = torch.Generator(device=self.device)
    self.generator.manual_seed(seed)
    self.pos = torch.zeros(self.num_envs, 2, device=self.device)
    self.vel = torch.zeros_like(self.pos)
    self.target = torch.zeros_like(self.pos)
    self.episode_step = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
    self.episode_counter = torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device)
    self.reset()

  def _rand(self, shape: tuple[int, ...], low: float, high: float) -> torch.Tensor:
    return torch.rand(shape, generator=self.generator, device=self.device) * (high - low) + low

  def _reset_rows(self, rows: torch.Tensor) -> None:
    if rows.numel() == 0:
      return
    shape = (int(rows.numel()), 2)
    self.pos[rows] = self._rand(shape, -0.2, 0.2)
    self.vel[rows] = self._rand(shape, -0.05, 0.05)
    self.target[rows] = self._rand(shape, -1.0, 1.0)
    self.episode_step[rows] = 0
    self.episode_counter[rows] += 1

  def _obs(self) -> torch.Tensor:
    time_frac = (self.episode_step.to(torch.float32) / max(1, self.horizon)).unsqueeze(-1).expand_as(self.pos)
    return torch.stack((self.pos, self.vel, self.target, time_frac), dim=-1)

  def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(self.num_envs, device=self.device)
    self._reset_rows(rows)
    obs = self._obs()
    return obs, obs.clone()

  def step(self, actions: torch.Tensor) -> MultiAgentStep:
    expected = (self.num_envs, 2, self.agent_spec.action_dim)
    if tuple(actions.shape) != expected:
      raise ValueError(f"actions must have shape {expected}, got {tuple(actions.shape)}")
    actions = actions.clamp(-1.0, 1.0)
    dt = 0.1
    accel = actions.squeeze(-1)
    self.vel = (self.vel + dt * accel).clamp(-2.0, 2.0)
    self.pos = (self.pos + dt * self.vel).clamp(-2.0, 2.0)
    self.episode_step += 1

    truncated_env = self.episode_step >= self.horizon
    truncated = truncated_env.unsqueeze(-1).expand(self.num_envs, 2).clone()
    terminated = torch.zeros_like(truncated)
    valid = torch.ones_like(truncated)
    env_done = truncated_env.clone()

    final_obs = self._obs()
    final_critic_obs = final_obs.clone()
    tracking_error = (self.pos - self.target).abs()
    evidence = {
      "tracking_error": tracking_error,
      "action_sq": actions.square().squeeze(-1),
      "position": self.pos.clone(),
      "target": self.target.clone(),
    }
    transition_episode_id = self.episode_counter.unsqueeze(-1).expand(self.num_envs, 2).clone()

    reset_rows = truncated_env.nonzero(as_tuple=False).squeeze(-1)
    self._reset_rows(reset_rows)
    next_obs = self._obs()
    next_critic_obs = next_obs.clone()

    return MultiAgentStep(
      next_obs=next_obs,
      next_critic_obs=next_critic_obs,
      final_obs=final_obs,
      final_critic_obs=final_critic_obs,
      transition_valid=valid,
      terminated=terminated,
      truncated=truncated,
      env_done=env_done,
      episode_id=transition_episode_id,
      evidence=evidence,
    )


class ToyRewardComposer(RewardComposer):
  """Two-channel composer: tracking plus action smoothness."""

  def __init__(self, smooth_weight: float = 0.2, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
    self.channels = (
      RewardChannelSpec("r_track", gamma=gamma, gae_lambda=gae_lambda),
      RewardChannelSpec("r_smooth", gamma=gamma, gae_lambda=gae_lambda),
    )
    self.smooth_weight = float(smooth_weight)

  def compose(
    self,
    step: MultiAgentStep,
    actions: torch.Tensor,
    state: ExperimentState,
  ) -> MultiChannelRewardBatch:
    track = -step.evidence["tracking_error"]
    smooth = -0.01 * step.evidence["action_sq"]
    rewards = torch.stack((track, smooth), dim=0)
    active, bootstrap, base_weight = standard_channel_masks(step, len(self.channels))
    smooth_actor_weight = float(state.params.get("smooth_actor_weight", self.smooth_weight))
    weights = torch.stack(
      (base_weight[0], base_weight[1] * smooth_actor_weight),
      dim=0,
    )
    context = {"target": step.evidence["target"].unsqueeze(-1)}
    out = MultiChannelRewardBatch(
      rewards=rewards,
      active_mask=active,
      bootstrap_mask=bootstrap,
      actor_weight=weights,
      floor_weight=torch.ones_like(step.transition_valid, dtype=torch.float32),
      context=context,
    )
    out.validate(step.num_envs, step.num_agents)
    return out
