"""Dual-input imagination for CPose actors and dense privileged critics."""

from __future__ import annotations

import torch
from torch import Tensor

from src.tasks.supermimic.mdp.rewards import MAX_MOTION_STEP_REWARD
from src.tasks.supermimic.mdp.state import add_sensor_noise
from src.tasks.supermimic.rl.imagination import imagination_step, reward_terms


def _cap_bootstrap_value(values: Tensor, max_value: float) -> Tensor:
  return torch.where(torch.isfinite(values), values.clamp_max(max_value), values)


def imagine_cpose(
  actor,
  world,
  critic,
  library,
  starts: dict[str, Tensor],
  horizon: int = 32,
  gamma: float = 0.99,
  generator: torch.Generator | None = None,
  sensor_noise: bool = True,
  kernels=None,
) -> dict:
  """Match rl.imagination.imagine, but feed CPose to actor and dense to critic."""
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
  if actor.reference_dim != critic.reference_dim:
    raise ValueError("Actor and critic dense reference dimensions differ")
  goal_fn = kernels.goals if kernels is not None else actor.reference_features
  with torch.no_grad():
    dense_goals = goal_fn(windows, actor.default_q)
    cpose_goals = actor.cpose_from_reference(windows)
  # CombatBench proprio keeps actions at [67:96]; base_height and optional
  # reference extras trail them. Do not use the upstream positional slice.
  first_action = history[:, -1, 96 - actor.default_q.numel() : 96]
  actions, states = [], [state]
  for t in range(horizon):
    step_args = (
      state,
      history,
      cpose_goals[:, t],
      context,
      future["body_quat_w"][:, t + 1],
    )
    if kernels is None:
      next_state, action, observation = imagination_step(actor, world, *step_args)
    else:
      next_state, action, observation = kernels.imag_step(*step_args)
    if sensor_noise:
      observation = add_sensor_noise(observation, generator, actor.default_q.numel())
    history = torch.cat((history[:, 1:], observation[:, None]), 1)
    state = next_state
    actions.append(action)
    states.append(state)
  states = torch.stack(states, 1)
  executed = torch.stack(actions, 1)
  previous = torch.cat((first_action[:, None], executed[:, :-1]), 1)
  contexts = context[:, None].expand(-1, horizon + 1, -1)
  next_reference = {
    key: value[:, 1 : horizon + 1].flatten(0, 1) for key, value in future.items()
  }
  reward_args = (
    states[:, 1:].flatten(0, 1),
    executed.flatten(0, 1),
    contexts[:, 1:].flatten(0, 1),
    next_reference,
    previous.flatten(0, 1),
  )
  if kernels is None:
    rewards, failure = reward_terms(world, *reward_args)
  else:
    rewards, failure = kernels.reward(*reward_args)
  rewards = rewards.reshape(len(state), horizon)
  continuation = 1 - failure.reshape(len(state), horizon)
  alive = continuation.cumprod(1)
  survival = alive[:, -1]
  before = torch.cat((torch.ones_like(alive[:, :1]), alive[:, :-1]), 1)
  discount = gamma ** torch.arange(horizon, device=state.device, dtype=state.dtype)
  reward_objective = (discount * before * rewards).sum(1)
  max_value = MAX_MOTION_STEP_REWARD / (1 - gamma)
  feature_fn = kernels.critic_features if kernels is not None else critic.features
  value_fn = kernels.critic_targets if kernels is not None else critic.forward_features
  with torch.no_grad():
    features = feature_fn(states.detach(), windows, contexts, dense_goals)
    raw_values = value_fn(features).squeeze(-1)
    values = _cap_bootstrap_value(raw_values, max_value)
    raw_value_max = raw_values.amax()
    value_above_cap_fraction = (raw_values > max_value).float().mean()
  terminal_reference = {
    key: value[:, horizon : horizon + 10] for key, value in future.items()
  }
  terminal_features = feature_fn(state, terminal_reference, context, dense_goals[:, -1])
  bootstrap_fn = (
    kernels.critic_bootstrap if kernels is not None else critic.forward_features
  )
  terminal_value = _cap_bootstrap_value(
    bootstrap_fn(terminal_features).squeeze(-1), max_value
  )
  bootstrap_objective = gamma**horizon * survival * terminal_value
  objective = reward_objective + bootstrap_objective
  return {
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
