"""CPose-only tracking rewards and physical termination.

The functions here never read dense joint/body reference trajectories. They
compare target CPose frames with CPose quantities measured from the robot's
own forward kinematics. Positions/orientations are aligned step causally: a
target frame-1 CPose is compared with the actual transition from step start
to step end, using the actual pelvis yaw at step start as the anchor.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from src.tasks.supermimic.config.morphology import state_layout
from src.tasks.supermimic.config.task_cfg import STEP_DT

from .cpose import (
  BOXING_20251226_SCALES,
  CPOSE_FRAME_DIM,
  CPoseScales,
  FEATURE_SLICES,
  SUPERMIMIC_TRACKED_BODY_NAMES,
  matrix_to_pry,
  quat_apply,
  quat_conjugate,
  quat_inverse_apply,
  quat_mul,
  quat_normalize,
  quat_to_matrix,
  resolve_body_indices,
  unwrap_angle_time,
  yaw_quat,
)

MAX_CPOSE_STEP_REWARD = 4.0 * STEP_DT


def angle_difference_squared(actual: Tensor, target: Tensor) -> Tensor:
  """Circular squared angle error for tensors whose last dim is angle channels."""
  difference = actual - target
  difference = torch.atan2(torch.sin(difference), torch.cos(difference))
  return difference.square().sum(-1)


def actual_step_cpose(
  state: Tensor,
  bodies: dict[str, Tensor],
  next_state: Tensor,
  next_bodies: dict[str, Tensor],
  *,
  body_names: tuple[str, ...] | list[str] = SUPERMIMIC_TRACKED_BODY_NAMES,
  scales: CPoseScales = BOXING_20251226_SCALES,
) -> Tensor:
  """Measure the frame-1 CPose of an actual robot transition.

  ``state``/``bodies`` are at the start of the control step and
  ``next_state``/``next_bodies`` at its end. Output shape is ``(..., 21)``.
  """
  del state  # The state itself is only needed by callers for limits/height.
  del next_state
  ids = resolve_body_indices(body_names)

  def pos(data, index):
    return data["body_pos_w"][..., index, :]

  def quat(data, index):
    return quat_normalize(data["body_quat_w"][..., index, :])

  pelvis_pos0 = pos(bodies, ids["pelvis"])
  pelvis_pos1 = pos(next_bodies, ids["pelvis"])
  pelvis_quat0 = quat(bodies, ids["pelvis"])
  pelvis_quat1 = quat(next_bodies, ids["pelvis"])
  torso_quat1 = quat(next_bodies, ids["torso_link"])

  inverse_anchor_yaw = quat_conjugate(yaw_quat(pelvis_quat0))
  pelvis_pos_rel = quat_apply(inverse_anchor_yaw, pelvis_pos1 - pelvis_pos0)
  pelvis_quat_rel = quat_normalize(quat_mul(inverse_anchor_yaw, pelvis_quat1))
  pelvis_pry = matrix_to_pry(quat_to_matrix(pelvis_quat_rel))
  torso_quat_rel = quat_normalize(
    quat_mul(quat_conjugate(pelvis_quat1), torso_quat1)
  )
  torso_pry = matrix_to_pry(quat_to_matrix(torso_quat_rel))

  parts = [pelvis_pos_rel, pelvis_pry, torso_pry]
  for side in ("left", "right"):
    hand = pos(next_bodies, ids[f"{side}_wrist_yaw_link"])
    shoulder = pos(next_bodies, ids[f"{side}_shoulder_roll_link"])
    parts.append(quat_inverse_apply(torso_quat1, hand - shoulder) / scales.lmax_arm)
  for side in ("left", "right"):
    ankle = pos(next_bodies, ids[f"{side}_ankle_roll_link"])
    hip = pos(next_bodies, ids[f"{side}_hip_roll_link"])
    parts.append(quat_inverse_apply(pelvis_quat1, ankle - hip) / scales.lmax_leg)
  features = torch.cat(parts, dim=-1)
  if features.shape[-1] != CPOSE_FRAME_DIM:
    raise AssertionError("Internal actual CPose ordering error")
  return features


def actual_cpose_sequence(
  states: Tensor,
  bodies: dict[str, Tensor],
  *,
  body_names: tuple[str, ...] | list[str] = SUPERMIMIC_TRACKED_BODY_NAMES,
  scales: CPoseScales = BOXING_20251226_SCALES,
) -> Tensor:
  """Measure CPose frames from a sequence of actual robot states.

  ``states`` has shape ``(..., T, state_dim)`` and body tensors have shape
  ``(..., T, body, channel)``. The returned tensor is ``(..., T, 21)`` and uses
  exactly the same canonicalization as reference ``cpose_features``.
  """
  del states
  ids = resolve_body_indices(body_names)

  def pos(data, index):
    return data["body_pos_w"][..., index, :]

  def quat(data, index):
    return quat_normalize(data["body_quat_w"][..., index, :])

  pelvis_pos = pos(bodies, ids["pelvis"])
  pelvis_quat = quat(bodies, ids["pelvis"])
  torso_quat = quat(bodies, ids["torso_link"])
  inverse_anchor_yaw = quat_conjugate(yaw_quat(pelvis_quat[..., :1, :]))
  pelvis_pos_rel = quat_apply(inverse_anchor_yaw, pelvis_pos - pelvis_pos[..., :1, :])
  pelvis_quat_rel = quat_normalize(quat_mul(inverse_anchor_yaw, pelvis_quat))
  pelvis_pry = matrix_to_pry(quat_to_matrix(pelvis_quat_rel))
  torso_quat_rel = quat_normalize(
    quat_mul(quat_conjugate(pelvis_quat), torso_quat)
  )
  torso_pry = matrix_to_pry(quat_to_matrix(torso_quat_rel))
  pelvis_yaw = unwrap_angle_time(pelvis_pry[..., 2])
  torso_yaw = unwrap_angle_time(torso_pry[..., 2])
  pelvis_pry = torch.cat((pelvis_pry[..., :2], pelvis_yaw[..., None]), dim=-1)
  torso_pry = torch.cat((torso_pry[..., :2], torso_yaw[..., None]), dim=-1)
  parts = [pelvis_pos_rel, pelvis_pry, torso_pry]
  for side in ("left", "right"):
    hand = pos(bodies, ids[f"{side}_wrist_yaw_link"])
    shoulder = pos(bodies, ids[f"{side}_shoulder_roll_link"])
    parts.append(quat_inverse_apply(torso_quat, hand - shoulder) / scales.lmax_arm)
  for side in ("left", "right"):
    ankle = pos(bodies, ids[f"{side}_ankle_roll_link"])
    hip = pos(bodies, ids[f"{side}_hip_roll_link"])
    parts.append(quat_inverse_apply(pelvis_quat, ankle - hip) / scales.lmax_leg)
  features = torch.cat(parts, dim=-1)
  if features.shape[-1] != CPOSE_FRAME_DIM:
    raise AssertionError("Internal actual CPose ordering error")
  return features


def cpose_window_tracking_reward(
  actual_windows: Tensor,
  target_windows: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
  """Differentiable CPose agreement over complete 10-frame windows.

  Unlike the one-step reward, this constrains integrated root displacement and
  orientation over the same 200 ms clip that the actor observes. Inputs have
  shape ``(..., 10, 21)``. The positive reward budget is unchanged at four
  unit terms, already scaled by control dt before returning.
  """
  if actual_windows.shape[-2:] != (10, CPOSE_FRAME_DIM):
    raise ValueError("actual CPose windows must have shape (..., 10, 21)")
  if target_windows.shape[-2:] != (10, CPOSE_FRAME_DIM):
    raise ValueError("target CPose windows must have shape (..., 10, 21)")
  pos_slice = FEATURE_SLICES["pelvis_pos_rel"]
  pelvis_slice = FEATURE_SLICES["pelvis_pry"]
  torso_slice = FEATURE_SLICES["torso_pry"]
  limb_start = FEATURE_SLICES["left_hand"].start
  pos_error = (actual_windows[..., pos_slice] - target_windows[..., pos_slice]).square().sum(-1).mean(-1)
  pelvis_error = angle_difference_squared(
    actual_windows[..., pelvis_slice], target_windows[..., pelvis_slice]
  ).mean(-1)
  torso_error = angle_difference_squared(
    actual_windows[..., torso_slice], target_windows[..., torso_slice]
  ).mean(-1)
  limb_error = (
    (actual_windows[..., limb_start:] - target_windows[..., limb_start:])
    .square().reshape(*actual_windows.shape[:-2], 10, 4, 3).sum(-1).mean((-1, -2))
  )
  reward = (
    0.5 * torch.exp(-pos_error / 0.05**2)
    + 0.5 * torch.exp(-pelvis_error / 0.35**2)
    + 0.5 * torch.exp(-torso_error / 0.30**2)
    + 2.5 * torch.exp(-limb_error / 0.20**2)
  ) * STEP_DT
  metrics = {
    "cpose_window_root_path_error": pos_error.sqrt(),
    "cpose_window_pelvis_orientation_error": pelvis_error.sqrt(),
    "cpose_window_torso_orientation_error": torso_error.sqrt(),
    "cpose_window_limb_error": limb_error.sqrt(),
  }
  return reward, metrics


def cpose_tracking_reward(
  actual_cpose: Tensor,
  target_cpose: Tensor,
  state: Tensor,
  action: Tensor,
  previous_action: Tensor,
  joint_limits: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
  """Differentiable CPose-only reward for one control transition.

  All tensors are flattened over batch/time. The positive reward budget is
  four unit-ish terms per step; regularizers are small negative terms.
  """
  if actual_cpose.shape[-1] != CPOSE_FRAME_DIM or target_cpose.shape[-1] != CPOSE_FRAME_DIM:
    raise ValueError("actual/target CPose must have width 21")
  pos_slice = FEATURE_SLICES["pelvis_pos_rel"]
  pelvis_slice = FEATURE_SLICES["pelvis_pry"]
  torso_slice = FEATURE_SLICES["torso_pry"]
  limb_start = FEATURE_SLICES["left_hand"].start
  pos_error = (actual_cpose[..., pos_slice] - target_cpose[..., pos_slice]).square().sum(-1)
  pelvis_error = angle_difference_squared(
    actual_cpose[..., pelvis_slice], target_cpose[..., pelvis_slice]
  )
  torso_error = angle_difference_squared(
    actual_cpose[..., torso_slice], target_cpose[..., torso_slice]
  )
  limb_error = (
    (actual_cpose[..., limb_start:] - target_cpose[..., limb_start:])
    .square().reshape(*actual_cpose.shape[:-1], 4, 3).sum(-1).mean(-1)
  )
  q = state[..., state_layout(state).q]
  limit_cost = (
    (q - joint_limits[..., 1]).clamp_min(0) + (joint_limits[..., 0] - q).clamp_min(0)
  ).sum(-1)

  # One-step root displacement is small by construction. Interpret it as a
  # velocity-like quantity: 0.05 m per 20 ms control step is already 2.5 m/s.
  terms = {
    "cpose_root_path": 0.5 * torch.exp(-pos_error / 0.025**2),
    "cpose_pelvis_orientation": 0.5 * torch.exp(-pelvis_error / 0.35**2),
    "cpose_torso_orientation": 0.5 * torch.exp(-torso_error / 0.30**2),
    "cpose_limb_vectors": 2.5 * torch.exp(-limb_error / 0.20**2),
    "action_smoothness": -0.1 * (action - previous_action).square().sum(-1),
    "joint_limit": -2.0 * limit_cost,
  }
  terms = {name: value * STEP_DT for name, value in terms.items()}
  metrics = {
    "cpose_root_path_error": pos_error.sqrt(),
    "cpose_pelvis_orientation_error": pelvis_error.sqrt(),
    "cpose_torso_orientation_error": torso_error.sqrt(),
    "cpose_limb_error": limb_error.sqrt(),
  }
  return torch.stack(list(terms.values())).sum(0), terms | metrics


def cpose_physical_termination(
  state: Tensor,
  *,
  min_height: float = 0.35,
  tilt_degrees: float = 70.0,
  height_softness: float = 0.02,
  tilt_softness: float = 0.04,
) -> tuple[Tensor, dict[str, Tensor]]:
  """Reference-free smooth physical failure probability.

  This is not motion-reference supervision: it only uses the robot's absolute
  height and upright tilt, like a safety constraint.
  """
  gravity_z = quat_inverse_apply(state[..., 3:7], state.new_tensor([0.0, 0.0, -1.0]))[..., 2]
  tilt = 1 + gravity_z
  threshold = 1 - math.cos(math.radians(tilt_degrees))
  height_probability = torch.sigmoid((min_height - state[..., 2]) / height_softness)
  tilt_probability = torch.sigmoid((tilt - threshold) / tilt_softness)
  probability = 1 - (1 - height_probability) * (1 - tilt_probability)
  return probability, {
    "height_failure": state[..., 2] < min_height,
    "tilt_failure": tilt > threshold,
    "physical_tilt": tilt,
  }


def cpose_failure_terms(
  state: Tensor,
  reference: dict[str, Tensor] | None = None,
  *,
  min_height: float = 0.35,
  tilt_degrees: float = 70.0,
) -> dict[str, Tensor]:
  """Hard reference-free failure flags compatible with SuperMimicEnv.

  ``reference`` is accepted only for signature compatibility and deliberately
  unused.
  """
  del reference
  gravity_z = quat_inverse_apply(state[..., 3:7], state.new_tensor([0.0, 0.0, -1.0]))[..., 2]
  tilt = 1 + gravity_z
  threshold = 1 - math.cos(math.radians(tilt_degrees))
  height_error = (min_height - state[..., 2]).clamp_min(0)
  return {
    "height_error": height_error,
    "tilt_error": tilt,
    "height_failure": state[..., 2] < min_height,
    "tilt_failure": tilt > threshold,
  }
