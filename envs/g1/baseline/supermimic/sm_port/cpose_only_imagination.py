"""Imagination with CPose actor, CPose critic, and CPose-only rewards."""

from __future__ import annotations

import torch
from torch import Tensor

from src.tasks.supermimic.mdp.state import add_sensor_noise
from src.tasks.supermimic.rl.imagination import imagination_step

from .cpose import cpose_features, flatten_cpose_clip
from .cpose_reward import (
  MAX_CPOSE_STEP_REWARD,
  actual_step_cpose,
  cpose_physical_termination,
  cpose_tracking_reward,
)

_ACTION_END = 96


def _cap_bootstrap_value(values: Tensor, max_value: float) -> Tensor:
  return torch.where(torch.isfinite(values), values.clamp_max(max_value), values)


def imagine_cpose_only(
  actor,
  world,
  critic,
  library,
  starts: dict[str, Tensor],
  horizon: int = 32,
  gamma: float = 0.99,
  generator: torch.Generator | None = None,
  sensor_noise: bool = True,
) -> dict:
  """BPTT imagination whose task supervision contains no dense reference.

  The motion library is used only to produce CPoseClips (and, separately in
  the simulator, user-approved full-state resets). Reward targets are the
  frame-1 entries of each shifted CPose window; actual CPose is measured from
  the imagined robot transition.
  """
  if horizon < 1:
    raise ValueError("Imagination horizon must be positive")
  state, history = starts["state"].detach(), starts["history"].detach()
  context, motion, frame = starts["context"], starts["motion_id"], starts["frame_id"]
  if (frame + horizon >= library.lengths[motion]).any():
    raise ValueError("An imagined start must have a full reference horizon")
  future = library.get_future(motion, frame, horizon + 10)
  windows = {
    key: value.unfold(1, 10, 1).movedim(-1, 2) for key, value in future.items()
  }
  with torch.no_grad():
    cpose_windows = cpose_features(windows, body_names=library.body_names)
    cpose_goals = flatten_cpose_clip(cpose_windows)
  num_joints = actor.default_q.numel()
  first_action = history[:, -1, _ACTION_END - num_joints : _ACTION_END]
  actions, states = [], [state]
  for t in range(horizon):
    next_state, action, observation = imagination_step(
      actor,
      world,
      state,
      history,
      cpose_goals[:, t],
      context,
      future["body_quat_w"][:, t + 1],
    )
    if sensor_noise:
      observation = add_sensor_noise(observation, generator, num_joints)
    history = torch.cat((history[:, 1:], observation[:, None]), 1)
    state = next_state
    actions.append(action)
    states.append(state)
  states = torch.stack(states, 1)
  executed = torch.stack(actions, 1)
  previous = torch.cat((first_action[:, None], executed[:, :-1]), 1)
  context_steps = context[:, None].expand(-1, horizon + 1, -1)

  state0 = states[:, :-1].flatten(0, 1)
  state1 = states[:, 1:].flatten(0, 1)
  bodies0 = world.kinematics(state0)
  bodies1 = world.kinematics(state1)
  actual = actual_step_cpose(
    state0,
    bodies0,
    state1,
    bodies1,
    body_names=library.body_names,
  )
  target = cpose_windows[:, :-1, 1, :].flatten(0, 1)
  rewards_flat, reward_metrics = cpose_tracking_reward(
    actual,
    target,
    state1,
    executed.flatten(0, 1),
    previous.flatten(0, 1),
    world.kinematics.joint_limits,
  )
  failure_flat, failure_metrics = cpose_physical_termination(state1)
  rewards = rewards_flat.reshape(len(state), horizon)
  continuation = 1 - failure_flat.reshape(len(state), horizon)
  alive = continuation.cumprod(1)
  survival = alive[:, -1]
  before = torch.cat((torch.ones_like(alive[:, :1]), alive[:, :-1]), 1)
  discount = gamma ** torch.arange(horizon, device=state.device, dtype=state.dtype)
  reward_objective = (discount * before * rewards).sum(1)
  max_value = MAX_CPOSE_STEP_REWARD / (1 - gamma)

  with torch.no_grad():
    features = critic.features(states.detach(), cpose_goals, context_steps)
    raw_values = critic.forward_features(features).squeeze(-1)
    values = _cap_bootstrap_value(raw_values, max_value)
    raw_value_max = raw_values.amax()
    value_above_cap_fraction = (raw_values > max_value).float().mean()
  terminal_features = critic.features(state, cpose_goals[:, -1], context)
  terminal_value = _cap_bootstrap_value(
    critic.forward_features(terminal_features).squeeze(-1), max_value
  )
  bootstrap_objective = gamma**horizon * survival * terminal_value
  objective = reward_objective + bootstrap_objective
  result = {
    "objective": objective.mean(),
    "reward_objective": reward_objective.mean(),
    "bootstrap_objective": bootstrap_objective.mean(),
    "rewards": rewards,
    "continuation": continuation,
    "values": values,
    "critic_raw_value_max": raw_value_max,
    "critic_value_above_cap_fraction": value_above_cap_fraction,
    "critic_features": features[:, :-1],
    "mask": torch.ones_like(rewards, dtype=torch.bool),
    "survival": survival,
    "states": states,
    "actions": actions,
    "history": history,
  }
  for key, value in reward_metrics.items():
    if value.ndim == 1:
      result[f"metric_{key}"] = value.reshape(len(state), horizon).mean()
  for key, value in failure_metrics.items():
    if value.ndim == 1:
      result[f"metric_{key}"] = value.reshape(len(state), horizon).float().mean()
  return result
