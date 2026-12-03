"""Frozen 97-dim G1 proprioception as a pure function of the physical state.

Replaces ``src.tasks.supermimic.mdp.state.observe`` in both the collection
environment and the world model's kinematics module, so real rollouts and
imagined rollouts produce the same observation.

Layout (``G1_OBSERVATION_V1.md`` indices [0:97]):

    base_lin_vel(3), base_ang_vel(3), projected_gravity(3),
    joint_pos_rel(29), joint_vel_rel(29), last_applied_action(29),
    base_height(1).

Notes:
- ``base_lin_vel`` is the pelvis-frame linear velocity, matching the
  ``imu_in_pelvis`` velocimeter used by the combatbench observation.
- ``joint_pos_rel`` includes the per-environment encoder-bias context term,
  mirroring the upstream ``observe`` semantics.
- ``reference_quat`` is accepted for signature compatibility with the
  upstream ``observe`` and ignored — the 97-dim spec has no
  reference-relative terms.
- ``anchor_orientation`` (the 6-dim motion_anchor_ori_b reference feature)
  is appended when supplied, matching the upstream flag behaviour; the
  combatbench tracking spec carries the same term separately, so
  observation_dim = 97 + 6 remains consistent.
"""

from __future__ import annotations

import torch

from src.tasks.supermimic.mdp.state import (
  quat_inverse_apply,
  state_layout,
)

PROPRIO_OBS_DIM = 97


def proprio_observation(
  state: torch.Tensor,
  previous_action: torch.Tensor,
  default_q: torch.Tensor,
  context: torch.Tensor,
  reference_quat: torch.Tensor | None = None,
  anchor_orientation: torch.Tensor | None = None,
) -> torch.Tensor:
  layout = state_layout(state)
  num_joints = layout.num_joints
  gravity = state.new_tensor([0.0, 0.0, -1.0])
  orientation = state[..., 3:7]
  joint_pos_rel = (
    state[..., layout.q] - default_q + context[..., 1 : 1 + num_joints]
  )
  extras = [] if anchor_orientation is None else [anchor_orientation]
  return torch.cat(
    (
      quat_inverse_apply(orientation, state[..., layout.v]),
      quat_inverse_apply(orientation, state[..., layout.w]),
      quat_inverse_apply(orientation, gravity),
      joint_pos_rel,
      state[..., layout.qd],
      previous_action,
      state[..., 2:3],
      *extras,
    ),
    dim=-1,
  )


def add_proprio_noise(
  observation: torch.Tensor,
  generator: torch.Generator | None = None,
  num_joints: int = 29,
) -> torch.Tensor:
  """97-dim-layout equivalent of upstream ``add_sensor_noise``.

  Upstream noise is positional over the 93-dim layout; amplitudes here are
  mapped to the same physical quantities in the 97-dim order, with lin_vel
  treated like the other velocity channels. Actions stay noise-free.
  """
  extra = observation.shape[-1] - PROPRIO_OBS_DIM
  amplitude = observation.new_tensor(
    [0.2] * 3  # base_lin_vel
    + [0.2] * 3  # base_ang_vel
    + [0.05] * 3  # projected_gravity
    + [0.01] * num_joints  # joint_pos_rel
    + [0.5] * num_joints  # joint_vel_rel
    + [0.0] * num_joints  # last_applied_action
    + [0.01]  # base_height
    + [0.0] * extra  # reference features are exact, not sensed
  )
  noise = torch.rand(
    observation.shape,
    device=observation.device,
    dtype=observation.dtype,
    generator=generator,
  )
  return observation + (2 * noise - 1) * amplitude


# Per-dimension normalization scale for the 97-dim layout, used to rebuild
# ``MotionActor.observation_scale`` (the upstream buffer assumes the 93-dim
# positional layout). Values mirror the upstream magnitudes per semantic.
PROPRIO_OBS_SCALE = (
  [5.0] * 3  # base_lin_vel
  + [3.14] * 3  # base_ang_vel
  + [1.0] * 3  # projected_gravity
  + [0.3] * 29  # joint_pos_rel
  + [5.0] * 29  # joint_vel_rel
  + [1.0] * 29  # last_applied_action
  + [1.0]  # base_height
)
