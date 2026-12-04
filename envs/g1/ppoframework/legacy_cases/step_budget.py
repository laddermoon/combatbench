"""Legacy-inspired direction + time-budget command-following case.

This is a compact tensor-native analogue of the useful part of the old
stepcmd/stepbudget line: closed-loop residual command observations, structured
command sequences, dense guidance channels, sparse per-command outcome scoring,
and a per-channel logical boundary at command completion.
"""

from __future__ import annotations

import math
import torch

from ppoframework.envs import MultiAgentVecEnv, flatten_ba, unflatten_ba
from ppoframework.experiment import CurriculumController, Evaluator, UpdateControl
from ppoframework.rewards import RewardComposer, standard_channel_masks
from ppoframework.types import AgentSpec, ExperimentState, MultiAgentStep, MultiChannelRewardBatch, RewardChannelSpec


def _wrap(x):
  return torch.atan2(torch.sin(x), torch.cos(x))


def _rot_world_to_body(v, yaw):
  c, s = torch.cos(yaw), torch.sin(yaw)
  return torch.stack((c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]), dim=-1)


class StepBudgetEnv(MultiAgentVecEnv):
  """Two independent agents follow streamed direction/time-budget commands."""

  dt = 0.08
  stride = 0.6

  def __init__(self, num_envs=32, horizon=96, device="cpu", seed=0):
    self.num_envs = int(num_envs)
    self.horizon = int(horizon)
    self.device = torch.device(device)
    self.agent_spec = AgentSpec(("agent_a", "agent_b"), 12, 12, 3)
    self.g = torch.Generator(device=self.device)
    self.g.manual_seed(int(seed))
    ba = (self.num_envs, 2)
    vec = (self.num_envs, 2, 2)
    self.pos = torch.zeros(vec, device=self.device)
    self.vel = torch.zeros(vec, device=self.device)
    self.yaw = torch.zeros(ba, device=self.device)
    self.yaw_rate = torch.zeros(ba, device=self.device)
    self.cur_dir = torch.zeros(vec, device=self.device)
    self.next_dir = torch.zeros(vec, device=self.device)
    self.cur_yaw_target = torch.zeros(ba, device=self.device)
    self.next_yaw_target = torch.zeros(ba, device=self.device)
    self.cur_budget_left = torch.zeros(ba, device=self.device)
    self.cur_budget_total = torch.ones(ba, device=self.device)
    self.next_budget_total = torch.ones(ba, device=self.device)
    self.cmd_start_pos = torch.zeros(vec, device=self.device)
    self.cmd_start_yaw = torch.zeros(ba, device=self.device)
    self.row_step = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
    self.episode_counter = torch.full(ba, -1, dtype=torch.int64, device=self.device)
    self.reset()

  def _rand(self, shape, low=0.0, high=1.0):
    return torch.rand(shape, generator=self.g, device=self.device) * (high - low) + low

  def _angles(self):
    return torch.atan2(self.cur_dir[..., 1], self.cur_dir[..., 0])

  def _sample_command(self, base_angle, shape):
    persistent = self._rand(shape) < 0.8
    angle = torch.where(
      persistent,
      base_angle + (self._rand(shape) - 0.5) * 0.7,
      self._rand(shape, -math.pi, math.pi),
    )
    direction = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
    yaw_target = angle + (self._rand(shape) - 0.5) * 0.4
    budget = torch.randint(5, 16, shape, generator=self.g, device=self.device).to(torch.float32)
    return direction, yaw_target, budget

  def _reset_mask(self, mask):
    shape = self.yaw.shape
    pos0 = self._rand((*shape, 2), -0.1, 0.1)
    vel0 = self._rand((*shape, 2), -0.02, 0.02)
    yaw0 = self._rand(shape, -math.pi, math.pi)
    self.pos[mask] = pos0[mask]
    self.vel[mask] = vel0[mask]
    self.yaw[mask] = yaw0[mask]
    self.yaw_rate[mask] = 0.0
    d, yt, b = self._sample_command(torch.zeros(shape, device=self.device), shape)
    for target, src in ((self.cur_dir, d), (self.next_dir, d)):
      expanded = mask.unsqueeze(-1).expand_as(target)
      target[expanded] = src[expanded]
    yt2, b2 = yt.clone(), b.clone()
    d2, yt_next, b_next = self._sample_command(torch.atan2(d[..., 1], d[..., 0]), shape)
    expanded = mask.unsqueeze(-1).expand_as(self.next_dir)
    self.next_dir[expanded] = d2[expanded]
    self.cur_yaw_target[mask] = yt2[mask]
    self.next_yaw_target[mask] = yt_next[mask]
    self.cur_budget_left[mask] = b2[mask]
    self.cur_budget_total[mask] = b2[mask]
    self.next_budget_total[mask] = b_next[mask]
    self.cmd_start_pos[mask] = self.pos[mask]
    self.cmd_start_yaw[mask] = self.yaw[mask]
    self.episode_counter[mask] += 1

  def reset(self):
    self._reset_mask(torch.ones(self.num_envs, 2, dtype=torch.bool, device=self.device))
    self.row_step[:] = 0
    obs = self._obs()
    return obs, obs.clone()

  def _obs(self):
    vel_b = _rot_world_to_body(self.vel, self.yaw)
    cur_b = _rot_world_to_body(self.cur_dir, self.yaw)
    next_b = _rot_world_to_body(self.next_dir, self.yaw)
    cur_yaw_err = _wrap(self.cur_yaw_target - self.yaw) / math.pi
    next_yaw_err = _wrap(self.next_yaw_target - self.yaw) / math.pi
    speed = self.vel.norm(dim=-1, keepdim=True)
    parts = (
      vel_b,
      self.yaw_rate.unsqueeze(-1),
      cur_b,
      cur_yaw_err.unsqueeze(-1),
      (self.cur_budget_left / 20.0).unsqueeze(-1),
      next_b,
      next_yaw_err.unsqueeze(-1),
      (self.next_budget_total / 20.0).unsqueeze(-1),
      speed,
    )
    return torch.cat(parts, dim=-1)

  def _promote_commands(self, event):
    # Do not branch on `.any()`: reading a CUDA scalar synchronizes the rollout
    # hot path.  `torch.where` is cheap even when no command completes.
    e3 = event.unsqueeze(-1)
    next_angle = torch.atan2(self.next_dir[..., 1], self.next_dir[..., 0])
    new_dir, new_yaw, new_budget = self._sample_command(next_angle, self.yaw.shape)
    self.cur_dir = torch.where(e3, self.next_dir, self.cur_dir)
    self.cur_yaw_target = torch.where(event, self.next_yaw_target, self.cur_yaw_target)
    self.cur_budget_total = torch.where(event, self.next_budget_total, self.cur_budget_total)
    self.cur_budget_left = torch.where(event, self.next_budget_total, self.cur_budget_left)
    self.next_dir = torch.where(e3, new_dir, self.next_dir)
    self.next_yaw_target = torch.where(event, new_yaw, self.next_yaw_target)
    self.next_budget_total = torch.where(event, new_budget, self.next_budget_total)
    self.cmd_start_pos = torch.where(e3, self.pos, self.cmd_start_pos)
    self.cmd_start_yaw = torch.where(event, self.yaw, self.cmd_start_yaw)

  def step(self, actions):
    expected = (self.num_envs, 2, 3)
    if tuple(actions.shape) != expected:
      raise ValueError(f"actions must be {expected}, got {tuple(actions.shape)}")
    act = actions.clamp(-1.0, 1.0)
    c, s = torch.cos(self.yaw), torch.sin(self.yaw)
    ax_body, ay_body, ayaw = act.unbind(dim=-1)
    accel_x = c * ax_body - s * ay_body
    accel_y = s * ax_body + c * ay_body
    accel = torch.stack((accel_x, accel_y), dim=-1) * 2.0
    self.vel = (self.vel + self.dt * accel) * 0.95
    self.vel = self.vel.clamp(-2.5, 2.5)
    self.pos = self.pos + self.dt * self.vel
    self.yaw_rate = (self.yaw_rate + self.dt * ayaw * 3.0).clamp(-4.0, 4.0)
    self.yaw = _wrap(self.yaw + self.dt * self.yaw_rate)
    self.row_step += 1
    self.cur_budget_left -= 1.0

    displacement = self.pos - self.cmd_start_pos
    progress_distance = (displacement * self.cur_dir).sum(dim=-1)
    progress_ratio = progress_distance / self.stride
    desired_speed = self.stride / (self.cur_budget_total * self.dt)
    vel_dir = (self.vel * self.cur_dir).sum(dim=-1)
    lat_dir = torch.stack((-self.cur_dir[..., 1], self.cur_dir[..., 0]), dim=-1)
    vel_lat = (self.vel * lat_dir).sum(dim=-1)
    yaw_err = _wrap(self.cur_yaw_target - self.yaw)
    event = self.cur_budget_left <= 0.0
    # Command outcome is a target-distance task, not a fastest-is-better task.
    # Overshooting the commanded stride is therefore as bad as undershooting it.
    distance_score = (1.0 - (progress_ratio - 1.0).abs()).clamp(0.0, 1.0)
    completion = (distance_score - 0.2 * yaw_err.abs() / math.pi).clamp(0.0, 1.0)

    timeout = self.row_step >= self.horizon
    truncated = timeout.unsqueeze(1).expand(self.num_envs, 2).clone()
    terminated = torch.zeros_like(truncated)
    valid = torch.ones_like(truncated)
    episode_id = self.episode_counter.clone()
    final_obs = self._obs()
    evidence = {
      "desired_speed": desired_speed.clone(),
      "progress_speed": vel_dir.clone(),
      "lateral_speed": vel_lat.clone(),
      "yaw_err_abs": yaw_err.abs().clone(),
      "budget_frac": (self.cur_budget_left / self.cur_budget_total).clone(),
      "event": event.to(torch.float32),
      "completion": completion.clone(),
      "progress_ratio": progress_ratio.clone(),
      "action_sq": act.square().sum(dim=-1),
    }
    self._promote_commands(event)

    rows = timeout.nonzero(as_tuple=False).squeeze(-1)
    if rows.numel():
      mask = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
      mask[rows] = True
      self._reset_mask(mask)
      self.row_step[rows] = 0
    next_obs = self._obs()
    return MultiAgentStep(
      next_obs=next_obs,
      next_critic_obs=next_obs.clone(),
      final_obs=final_obs,
      final_critic_obs=final_obs.clone(),
      transition_valid=valid,
      terminated=terminated,
      truncated=truncated,
      env_done=timeout.clone(),
      episode_id=episode_id,
      evidence=evidence,
    )


class StepBudgetComposer(RewardComposer):
  """Dense servo channels plus sparse per-command outcome channel."""

  def __init__(self):
    self.channels = (
      RewardChannelSpec("r_progress", gamma=0.99, gae_lambda=0.95),
      RewardChannelSpec("r_lateral", gamma=0.99, gae_lambda=0.95),
      RewardChannelSpec("r_yaw", gamma=0.99, gae_lambda=0.95),
      RewardChannelSpec("r_energy", gamma=0.99, gae_lambda=0.95),
      RewardChannelSpec("r_outcome", gamma=1.0, gae_lambda=1.0),
    )

  def compose(self, step: MultiAgentStep, actions, state: ExperimentState):
    ev = step.evidence
    progress = -0.5 * (ev["progress_speed"] - ev["desired_speed"]).abs()
    lateral = -0.5 * ev["lateral_speed"].abs()
    urgency = 1.0 - ev["budget_frac"].clamp(0.0, 1.0)
    yaw = -(0.2 + 0.8 * urgency) * ev["yaw_err_abs"] / math.pi
    energy = -0.01 * ev["action_sq"]
    event = ev["event"] > 0.5
    outcome = ev["completion"] * event.to(torch.float32)
    rewards = torch.stack((progress, lateral, yaw, energy, outcome), dim=0)
    active, bootstrap, aw = standard_channel_masks(step, len(self.channels))
    weights = torch.stack((
      aw[0] * float(state.params.get("progress_actor_weight", 1.0)),
      aw[1] * float(state.params.get("lateral_actor_weight", 0.5)),
      aw[2] * float(state.params.get("yaw_actor_weight", 0.5)),
      aw[3] * float(state.params.get("energy_actor_weight", 0.1)),
      aw[4] * float(state.params.get("outcome_actor_weight", 0.2)),
    ), dim=0)
    cont = torch.ones_like(rewards)
    cont[4] = (~event).to(torch.float32)
    boot = bootstrap.clone()
    boot[4] = torch.where(event, torch.zeros_like(boot[4]), boot[4])
    out = MultiChannelRewardBatch(
      rewards=rewards,
      active_mask=active,
      bootstrap_mask=boot,
      actor_weight=weights,
      continue_mask=cont,
      context={
        "completion": ev["completion"].unsqueeze(-1),
        "event": ev["event"].unsqueeze(-1),
        "progress_ratio": ev["progress_ratio"].unsqueeze(-1),
      },
    )
    out.validate(step.num_envs, step.num_agents)
    return out


class StepBudgetCurriculum(CurriculumController):
  """Move emphasis from dense servo guidance toward sparse command outcome."""

  def __init__(self):
    self.outcome_aw = 0.2
    self.progress_aw = 1.0

  def control_for_update(self, update_index):
    return UpdateControl(reward_params={
      "progress_actor_weight": self.progress_aw,
      "lateral_actor_weight": 0.5,
      "yaw_actor_weight": 0.5,
      "energy_actor_weight": 0.1,
      "outcome_actor_weight": self.outcome_aw,
    })

  def after_update(self, update_index, stats):
    completion = float(stats.get("eval/completion_mean", 0.0))
    if completion > 0.45:
      self.outcome_aw = 1.0
    if completion > 0.65:
      self.progress_aw = 0.5


class StepBudgetEvaluator(Evaluator):
  """Deterministic evaluation on a fixed command-stream distribution."""

  def __init__(self, interval=2, num_envs=32, seed=321):
    super().__init__(interval)
    self.num_envs = int(num_envs)
    self.seed = int(seed)

  def evaluate(self, runner):
    env = StepBudgetEnv(self.num_envs, device=runner.device, seed=self.seed)
    obs, _ = env.reset()
    comp_sum = torch.zeros((), device=runner.device)
    comp_n = torch.zeros((), device=runner.device)
    ratio_sum = torch.zeros((), device=runner.device)
    with torch.no_grad():
      for _ in range(env.horizon):
        mean = runner.actor.mean_net(flatten_ba(obs))
        step = env.step(unflatten_ba(mean, env.num_envs, 2))
        mask = step.evidence["event"] > 0.5
        comp_sum += (step.evidence["completion"] * mask).sum()
        comp_n += mask.sum()
        ratio_sum += (step.evidence["progress_ratio"] * mask).sum()
        obs = step.next_obs
    return {
      "completion_mean": (comp_sum / comp_n.clamp_min(1.0)).item(),
      "progress_ratio": (ratio_sum / comp_n.clamp_min(1.0)).item(),
      "events": comp_n.item(),
    }
