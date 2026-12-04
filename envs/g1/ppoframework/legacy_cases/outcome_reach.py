"""Legacy-inspired sparse-outcome + dense-guidance validation case.

This is not a literal port of ``v1_skill``.  It preserves the important training
semantics in a small vectorized task: an outcome channel with terminal sparse
reward, separate dense guidance/constraint channels, true termination vs timeout,
and curriculum-controlled actor weights.
"""

from __future__ import annotations

import torch

from ppoframework.envs import MultiAgentVecEnv, flatten_ba, unflatten_ba
from ppoframework.experiment import CurriculumController, Evaluator, UpdateControl
from ppoframework.rewards import RewardComposer, standard_channel_masks
from ppoframework.types import (
  AgentSpec,
  ExperimentState,
  MultiAgentStep,
  MultiChannelRewardBatch,
  RewardChannelSpec,
)


class SparseOutcomeReachEnv(MultiAgentVecEnv):
  """Two independent point-mass agents per row, with true terminal success."""

  def __init__(self, num_envs=32, horizon=48, device="cpu", seed=0, goal_radius=0.12):
    self.num_envs = int(num_envs)
    self.horizon = int(horizon)
    self.device = torch.device(device)
    self.goal_radius = float(goal_radius)
    self.agent_spec = AgentSpec(("agent_a", "agent_b"), 8, 8, 2)
    self.g = torch.Generator(device=self.device)
    self.g.manual_seed(int(seed))
    shape = (self.num_envs, 2, 2)
    self.pos = torch.zeros(shape, device=self.device)
    self.vel = torch.zeros(shape, device=self.device)
    self.goal = torch.zeros(shape, device=self.device)
    self.age = torch.zeros(self.num_envs, 2, dtype=torch.int64, device=self.device)
    self.episode_counter = torch.full((self.num_envs, 2), -1, dtype=torch.int64, device=self.device)
    self.reset()

  def _uniform(self, shape, low, high):
    return torch.rand(shape, generator=self.g, device=self.device) * (high - low) + low

  def _reset_mask(self, mask):
    # Boolean-mask assignment is vectorized; do not use `.item()` here because
    # reset logic is part of the rollout hot path on GPU.
    pos = self._uniform(self.pos.shape, -0.15, 0.15)
    vel = self._uniform(self.vel.shape, -0.05, 0.05)
    goal = self._uniform(self.goal.shape, -0.9, 0.9)
    self.pos[mask] = pos[mask]
    self.vel[mask] = vel[mask]
    self.goal[mask] = goal[mask]
    self.age[mask] = 0
    self.episode_counter[mask] += 1

  def _obs(self):
    delta = self.goal - self.pos
    speed = self.vel.norm(dim=-1, keepdim=True)
    time_frac = (self.age.to(torch.float32) / self.horizon).unsqueeze(-1)
    return torch.cat((self.pos, self.vel, delta, speed, time_frac), dim=-1)

  def reset(self):
    self._reset_mask(torch.ones(self.num_envs, 2, dtype=torch.bool, device=self.device))
    obs = self._obs()
    return obs, obs.clone()

  def step(self, actions):
    expected = (self.num_envs, 2, 2)
    if tuple(actions.shape) != expected:
      raise ValueError(f"actions must be {expected}, got {tuple(actions.shape)}")
    dt = 0.08
    act = actions.clamp(-1.0, 1.0)
    prev_dist = (self.goal - self.pos).norm(dim=-1)
    self.vel = (self.vel + dt * act * 2.0) * 0.985
    self.vel = self.vel.clamp(-2.0, 2.0)
    self.pos = (self.pos + dt * self.vel).clamp(-1.2, 1.2)
    self.age += 1

    dist = (self.goal - self.pos).norm(dim=-1)
    speed = self.vel.norm(dim=-1)
    success = (dist < self.goal_radius) & (speed < 0.45)
    timeout_agent = self.age >= self.horizon
    terminated = success.clone()
    truncated = timeout_agent & ~terminated
    valid = torch.ones_like(terminated)
    done_agent = terminated | truncated
    env_done = done_agent.all(dim=1)
    episode_id = self.episode_counter.clone()

    final_obs = self._obs()
    progress = prev_dist - dist
    evidence = {
      "distance": dist.clone(),
      "progress": progress.clone(),
      "speed": speed.clone(),
      "success": success.to(torch.float32),
      "time_frac": (self.age.to(torch.float32) / self.horizon).clone(),
      "action_sq": act.square().sum(dim=-1),
    }

    self._reset_mask(done_agent)
    next_obs = self._obs()
    return MultiAgentStep(
      next_obs=next_obs,
      next_critic_obs=next_obs.clone(),
      final_obs=final_obs,
      final_critic_obs=final_obs.clone(),
      transition_valid=valid,
      terminated=terminated,
      truncated=truncated,
      env_done=env_done,
      episode_id=episode_id,
      evidence=evidence,
    )


class OutcomeReachComposer(RewardComposer):
  """Sparse outcome + dense guidance + energy constraint channels."""

  def __init__(self):
    self.channels = (
      RewardChannelSpec("r_outcome", gamma=1.0, gae_lambda=1.0),
      RewardChannelSpec("r_guidance", gamma=0.99, gae_lambda=0.95),
      RewardChannelSpec("r_energy", gamma=0.99, gae_lambda=0.95),
    )

  def compose(self, step: MultiAgentStep, actions, state: ExperimentState):
    success = step.evidence["success"]
    # Terminal outcome is a quality score, not a binary indicator.  A pure
    # binary success reward becomes a constant target once the task is solved
    # (especially with gamma=1), so its critic EV is undefined/misleading and
    # the channel stops carrying useful temporal preference.
    outcome = success * (0.5 + 0.5 * (1.0 - step.evidence["time_frac"]))
    guidance = 2.0 * step.evidence["progress"] - 0.05 * step.evidence["distance"]
    energy = -0.01 * step.evidence["action_sq"]
    rewards = torch.stack((outcome, guidance, energy), dim=0)
    active, bootstrap, aw = standard_channel_masks(step, len(self.channels))
    weights = torch.stack((
      aw[0] * float(state.params.get("outcome_actor_weight", 0.2)),
      aw[1] * float(state.params.get("guidance_actor_weight", 1.0)),
      aw[2] * float(state.params.get("energy_actor_weight", 0.1)),
    ), dim=0)
    out = MultiChannelRewardBatch(
      rewards=rewards,
      active_mask=active,
      bootstrap_mask=bootstrap,
      actor_weight=weights,
      context={
        "distance": step.evidence["distance"].unsqueeze(-1),
        "success": success.unsqueeze(-1),
      },
    )
    out.validate(step.num_envs, step.num_agents)
    return out


class OutcomeReachCurriculum(CurriculumController):
  """Shift emphasis from guidance to outcome once deterministic success appears."""

  def __init__(self):
    self.outcome_aw = 0.2
    self.guidance_aw = 1.0

  def control_for_update(self, update_index):
    return UpdateControl(reward_params={
      "outcome_actor_weight": self.outcome_aw,
      "guidance_actor_weight": self.guidance_aw,
      "energy_actor_weight": 0.1,
    })

  def after_update(self, update_index, stats):
    rate = float(stats.get("eval/success_rate", 0.0))
    if rate > 0.35:
      self.outcome_aw = 1.0
    if rate > 0.65:
      self.guidance_aw = 0.35


class OutcomeReachEvaluator(Evaluator):
  """Deterministic held-out reset distribution evaluation."""

  def __init__(self, interval=2, num_envs=32, seed=123):
    super().__init__(interval)
    self.num_envs = int(num_envs)
    self.seed = int(seed)

  def evaluate(self, runner):
    env = SparseOutcomeReachEnv(self.num_envs, device=runner.device, seed=self.seed)
    obs, _ = env.reset()
    success_ever = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=runner.device)
    success_time = torch.full((env.num_envs, 2), float(env.horizon), device=runner.device)
    min_dist = torch.full((env.num_envs, 2), 10.0, device=runner.device)
    with torch.no_grad():
      for _ in range(env.horizon):
        mean = runner.actor.mean_net(flatten_ba(obs))
        actions = unflatten_ba(mean, env.num_envs, 2)
        step = env.step(actions)
        newly_success = (step.evidence["success"] > 0.5) & ~success_ever
        success_time = torch.where(newly_success, step.evidence["time_frac"] * env.horizon, success_time)
        success_ever |= step.evidence["success"] > 0.5
        min_dist = torch.minimum(min_dist, step.evidence["distance"])
        obs = step.next_obs
    return {
      "success_rate": success_ever.to(torch.float32).mean().item(),
      "success_time_mean": success_time.mean().item(),
      "min_distance": min_dist.mean().item(),
    }
