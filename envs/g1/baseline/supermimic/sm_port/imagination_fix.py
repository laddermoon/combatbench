"""Corrected ``imagine`` for the 97-dim CombatBench observation layout.

Upstream ``rl/imagination.py`` reconstructs the previous action for the
t=0 smoothness term via ``history[:, -1, -num_joints:]`` — upstream's
``observe`` deliberately keeps actions last ("Keep previous actions last in
every observation layout"). The frozen CombatBench spec puts them at
[67:96] with ``base_height`` and reference extras trailing, so the upstream
slice returns garbage ([act[7:29], height, anchor]) as the t=0 previous
action: every imagined window pays a ~-4 smoothness spike and, worse, the
actor is gradient-pushed to make its first action match those values.

The CombatBench spec order cannot change (indices are frozen), so the fix
is here, not in the layout: re-extract ``first_action`` from the spec's
action slice. Everything else is a verbatim copy of the upstream function
(the submodule is pinned, so drift risk is nil); helpers are imported from
the upstream module so noise/layout patches keep applying.
"""

from __future__ import annotations

import torch
from torch import Tensor

import src.tasks.supermimic.rl.imagination as upstream_imagination
from src.tasks.supermimic.mdp.rewards import MAX_MOTION_STEP_REWARD
from src.tasks.supermimic.rl.imagination import (
  _cap_bootstrap_value,
  imagination_step,
  reward_terms,
)

# In the CombatBench 97-dim spec, the action channel sits at [67:96];
# reference extras (e.g. the 6-dim motion-anchor term) trail it.
_ACTION_END = 96


def imagine(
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
  print("    [imagine-fix entered]", flush=True)
  if horizon < 1:
    raise ValueError("Imagination horizon must be positive")
  state, history = starts["state"].detach(), starts["history"].detach()
  context, motion, frame = (
    starts["context"],
    starts["motion_id"],
    starts["frame_id"],
  )
  # A simulator collection timeout is a truncation, not a physical failure.
  # Imagination follows the reference independently of the real episode clock.
  # Match the reference's inclusive clip-end bound: f + H <= last frame.
  if (frame + horizon >= library.lengths[motion]).any():
    raise ValueError("An imagined start must have a full reference horizon")
  # Future goal features pad at the last frame, including at the bootstrap state.
  future = library.get_future(motion, frame, horizon + 10)
  # These windows are views: (batch, H+1, 10, ...). Reference-only feature
  # construction is shared by actor and critic and is batched across time.
  windows = {
    key: value.unfold(1, 10, 1).movedim(-1, 2) for key, value in future.items()
  }
  if actor.reference_dim != critic.reference_dim:
    raise ValueError("Actor and critic reference dimensions differ")
  goal_fn = kernels.goals if kernels is not None else actor.reference_features
  with torch.no_grad():
    goals = goal_fn(windows, actor.default_q)
  num_joints = actor.default_q.numel()
  first_action = history[:, -1, _ACTION_END - num_joints : _ACTION_END]
  actions, states = [], [state]
  import os as _os

  _debug = _os.environ.get("SM_DEBUG_IMAGINE") == "1"
  for t in range(horizon):
    step_args = (
      state,
      history,
      goals[:, t],
      context,
      future["body_quat_w"][:, t + 1],
    )
    if kernels is None:
      next_state, action, observation = imagination_step(actor, world, *step_args)
    else:
      next_state, action, observation = kernels.imag_step(*step_args)
    if sensor_noise:
      observation = upstream_imagination.add_sensor_noise(
        observation, generator, num_joints
      )
    history = torch.cat((history[:, 1:], observation[:, None]), 1)
    state = next_state
    actions.append(action)
    states.append(state)
    if _debug and t % 4 == 0:
      print(
        f"    [imag t={t:2d}] |a|max={action.abs().max():.2f} "
        f"|v|max={next_state[..., -num_joints - 6 : -num_joints - 3].abs().max():.2f} "
        f"|qd|max={next_state[..., -num_joints:].abs().max():.2f} "
        f"|q|max={next_state[..., 3:7].abs().max():.2f} "
        f"|obs|max={observation.abs().max():.2f}",
        flush=True,
      )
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
  # Detached, batched target values must not train the actor or retain its graph.
  with torch.no_grad():
    features = feature_fn(states.detach(), windows, contexts, goals)
    raw_values = value_fn(features).squeeze(-1)
    values = _cap_bootstrap_value(raw_values, max_value)
    raw_value_max = raw_values.amax()
    value_above_cap_fraction = (raw_values > max_value).float().mean()
  terminal_reference = {
    key: value[:, horizon : horizon + 10] for key, value in future.items()
  }
  # Keep the terminal bootstrap differentiable through the final physical state.
  terminal_features = feature_fn(state, terminal_reference, context, goals[:, -1])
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


def apply_imagination_fix() -> None:
  """Rebind the ``imagine`` name inside ``online_training``.

  ``online_training`` resolves ``imagine`` from its own module namespace
  (``from .imagination import imagine``), so the fix must land there.
  """
  import src.tasks.supermimic.rl.online_training as sm_training

  sm_training.imagine = imagine
  if True:
    _orig_update = sm_training.OnlineTrainer.update_policy
    _orig_train_iter = sm_training.OnlineTrainer.train_iteration

    def _wrapped_update(self):
      print("    [update_policy probe]", flush=True)
      return _orig_update(self)

    def _wrapped_train_iter(self):
      print("    [train_iteration probe]", flush=True)
      return _orig_train_iter(self)

    sm_training.OnlineTrainer.update_policy = _wrapped_update
    sm_training.OnlineTrainer.train_iteration = _wrapped_train_iter
    print(
      f"[apply_imagination_fix] online_training.imagine -> "
      f"{sm_training.imagine.__module__}.{sm_training.imagine.__name__}",
      flush=True,
    )
