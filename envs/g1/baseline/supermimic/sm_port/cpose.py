"""Batched CPose extraction from SuperMimic reference-motion windows.

The implementation follows ``point5/CPose.md`` semantically while using the
same first-frame root-yaw anchoring as SuperMimic's dense reference features.
It is intentionally independent of the point5 package: the rotation convention
is reimplemented here in torch so the function can run inside training batches.

Expected input shape for body fields is ``(..., T, num_bodies, 3|4)`` with
``T=10`` for normal policy inputs. Output is ``(..., T, 21)`` with fields::

    pelvis_pos_rel(3), pelvis_pry(3), torso_pry(3),
    left_hand(3), right_hand(3), left_ankle(3), right_ankle(3)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

CPOSE_WINDOW_LENGTH = 10
CPOSE_FRAME_DIM = 21
CPOSE_DIM = CPOSE_WINDOW_LENGTH * CPOSE_FRAME_DIM

# SuperMimic stores only these tracked bodies in its MotionLibrary. CPose never
# relies on numeric indices: indices are resolved by name against either this
# tuple (training-time references) or the full 30-body npz ordering (offline).
SUPERMIMIC_TRACKED_BODY_NAMES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

CPOSE_REQUIRED_BODIES = (
  "pelvis",
  "torso_link",
  "left_shoulder_roll_link",
  "right_shoulder_roll_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
  "left_hip_roll_link",
  "right_hip_roll_link",
  "left_ankle_roll_link",
  "right_ankle_roll_link",
)


@dataclass(frozen=True)
class CPoseScales:
  """Dataset-level limb normalization constants, in metres."""

  lmax_arm: float
  lmax_leg: float

  def save(self, path: Path) -> None:
    path.write_text(json.dumps(asdict(self), indent=2) + "\n")

  @classmethod
  def load(cls, path: Path) -> "CPoseScales":
    data = json.loads(Path(path).read_text())
    return cls(lmax_arm=float(data["lmax_arm"]), lmax_leg=float(data["lmax_leg"]))


# Measured once over all 86 boxing_20251226 clips (including mirrors) as the
# maximum |endpoint - rotation centre| distance. Kept as defaults so
# cpose_features(reference) remains a simple pure function in training. The
# exact constants do not add/remove information; they only need to be fixed.
BOXING_20251226_SCALES = CPoseScales(
  lmax_arm=0.36877861618995667,
  lmax_leg=0.6244750022888184,
)

FEATURE_SLICES = {
  "pelvis_pos_rel": slice(0, 3),
  "pelvis_pry": slice(3, 6),
  "torso_pry": slice(6, 9),
  "left_hand": slice(9, 12),
  "right_hand": slice(12, 15),
  "left_ankle": slice(15, 18),
  "right_ankle": slice(18, 21),
}


def quat_conjugate(q: Tensor) -> Tensor:
  return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
  aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
  return torch.cat(
    (
      aw * bw - (av * bv).sum(-1, keepdim=True),
      aw * bv + bw * av + torch.linalg.cross(av, bv),
    ),
    dim=-1,
  )


def quat_apply(q: Tensor, v: Tensor) -> Tensor:
  axis, v = torch.broadcast_tensors(q[..., 1:], v)
  cross = 2 * torch.linalg.cross(axis, v)
  return v + q[..., :1] * cross + torch.linalg.cross(axis, cross)


def quat_inverse_apply(q: Tensor, v: Tensor) -> Tensor:
  return quat_apply(quat_conjugate(q), v)


def quat_normalize(q: Tensor) -> Tensor:
  return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def yaw_quat(q: Tensor) -> Tensor:
  """Z-only projection of a wxyz quaternion, matching SuperMimic."""
  w, x, y, z = q.unbind(-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  zero = torch.zeros_like(yaw)
  return torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), dim=-1)


def quat_to_matrix(q: Tensor) -> Tensor:
  """Batched wxyz quaternion -> rotation matrix."""
  w, x, y, z = quat_normalize(q).unbind(-1)
  xx, yy, zz = x * x, y * y, z * z
  xy, xz, yz = x * y, x * z, y * z
  wx, wy, wz = w * x, w * y, w * z
  rows = (
    torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), dim=-1),
    torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), dim=-1),
    torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), dim=-1),
  )
  return torch.stack(rows, dim=-2)


def matrix_to_pry(rotation: Tensor) -> Tensor:
  """Rotation matrix -> [pitch, roll, yaw] for R = Rz(yaw) Ry(pitch) Rx(roll).

  Standard branch; at |pitch|=pi/2 roll is folded to zero and the remaining
  freedom is represented in yaw, matching the Humanoid21 adapter convention.
  """
  sp = torch.clamp(-rotation[..., 2, 0], -1.0, 1.0)
  singular = sp.abs() >= 1.0 - 1e-12
  pitch = torch.asin(sp)
  roll = torch.atan2(rotation[..., 2, 1], rotation[..., 2, 2])
  yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
  singular_yaw = torch.atan2(-rotation[..., 0, 1], rotation[..., 1, 1])
  roll = torch.where(singular, torch.zeros_like(roll), roll)
  yaw = torch.where(singular, singular_yaw, yaw)
  return torch.stack((pitch, roll, yaw), dim=-1)


def unwrap_angle_time(angle: Tensor) -> Tensor:
  """Unwrap an angle sequence whose last dimension is time."""
  if angle.shape[-1] < 2:
    return angle
  difference = angle[..., 1:] - angle[..., :-1]
  difference = (difference + math.pi).remainder(2 * math.pi) - math.pi
  unwrapped = angle[..., :1] + torch.cumsum(difference, dim=-1)
  return torch.cat((angle[..., :1], unwrapped), dim=-1)


def resolve_body_indices(body_names: tuple[str, ...] | list[str]) -> dict[str, int]:
  names = tuple(str(name) for name in body_names)
  if len(set(names)) != len(names):
    raise ValueError("Reference body names must be unique")
  missing = [name for name in CPOSE_REQUIRED_BODIES if name not in names]
  if missing:
    raise ValueError(f"Reference bodies lack CPose bodies: {missing}")
  return {name: names.index(name) for name in CPOSE_REQUIRED_BODIES}


def _pos(reference: dict[str, Tensor], index: int) -> Tensor:
  return reference["body_pos_w"][..., index, :]


def _quat(reference: dict[str, Tensor], index: int) -> Tensor:
  return reference["body_quat_w"][..., index, :]


def cpose_features(
  reference: dict[str, Tensor],
  *,
  body_names: tuple[str, ...] | list[str] = SUPERMIMIC_TRACKED_BODY_NAMES,
  scales: CPoseScales = BOXING_20251226_SCALES,
) -> Tensor:
  """Extract a CPoseClip feature tensor from a reference window.

  ``reference`` follows ``MotionLibrary.get_future()``: body fields have shape
  ``(..., T, body, channel)``. Body indices are resolved by ``body_names``;
  the default is SuperMimic's tracked-body ordering. The return shape is
  ``(..., T, 21)``.
  """
  for key in ("body_pos_w", "body_quat_w"):
    if key not in reference:
      raise ValueError(f"reference lacks {key}")
  pos_w = reference["body_pos_w"]
  quat_w = reference["body_quat_w"]
  if pos_w.ndim < 3 or quat_w.ndim < 3 or pos_w.shape[:-1] != quat_w.shape[:-1]:
    raise ValueError("Invalid/mismatched reference body position and quaternion shapes")
  if pos_w.shape[-1] != 3 or quat_w.shape[-1] != 4:
    raise ValueError("Reference body channels must be xyz positions and wxyz quats")
  if scales.lmax_arm <= 0 or scales.lmax_leg <= 0:
    raise ValueError("CPose limb scales must be positive")
  ids = resolve_body_indices(body_names)

  pelvis_pos = _pos(reference, ids["pelvis"])
  pelvis_quat = quat_normalize(_quat(reference, ids["pelvis"]))
  torso_quat = quat_normalize(_quat(reference, ids["torso_link"]))

  # Same canonical anchor as dense reference_features: first-frame pelvis yaw,
  # applied to the whole window. z remains a relative displacement rather than
  # an absolute height, matching the dense oracle input exactly.
  inverse_anchor_yaw = quat_conjugate(yaw_quat(pelvis_quat[..., :1, :]))
  pelvis_pos_rel = quat_apply(
    inverse_anchor_yaw, pelvis_pos - pelvis_pos[..., :1, :]
  )
  pelvis_quat_rel = quat_normalize(quat_mul(inverse_anchor_yaw, pelvis_quat))
  pelvis_pry = matrix_to_pry(quat_to_matrix(pelvis_quat_rel))

  torso_quat_rel = quat_normalize(
    quat_mul(quat_conjugate(pelvis_quat), torso_quat)
  )
  torso_pry = matrix_to_pry(quat_to_matrix(torso_quat_rel))

  # Euler yaw is only a storage convention here; unwrap it inside each window
  # so a turn does not create artificial +-pi discontinuities. torso yaw rarely
  # approaches the branch boundary, but applying the same rule is harmless.
  pelvis_yaw = unwrap_angle_time(pelvis_pry[..., 2])
  torso_yaw = unwrap_angle_time(torso_pry[..., 2])
  pelvis_pry = torch.cat((pelvis_pry[..., :2], pelvis_yaw[..., None]), dim=-1)
  torso_pry = torch.cat((torso_pry[..., :2], torso_yaw[..., None]), dim=-1)

  parts = [pelvis_pos_rel, pelvis_pry, torso_pry]
  for side in ("left", "right"):
    hand = _pos(reference, ids[f"{side}_wrist_yaw_link"])
    shoulder = _pos(reference, ids[f"{side}_shoulder_roll_link"])
    parts.append(
      quat_inverse_apply(torso_quat, hand - shoulder) / scales.lmax_arm
    )
  for side in ("left", "right"):
    ankle = _pos(reference, ids[f"{side}_ankle_roll_link"])
    hip = _pos(reference, ids[f"{side}_hip_roll_link"])
    parts.append(
      quat_inverse_apply(pelvis_quat, ankle - hip) / scales.lmax_leg
    )
  features = torch.cat(parts, dim=-1)
  if features.shape[-1] != CPOSE_FRAME_DIM:
    raise AssertionError("Internal CPose feature ordering error")
  return features


def flatten_cpose_clip(features: Tensor) -> Tensor:
  """Flatten ``(..., 10, 21)`` CPoseClip features to ``(..., 210)``."""
  if features.shape[-2:] != (CPOSE_WINDOW_LENGTH, CPOSE_FRAME_DIM):
    raise ValueError(
      f"Expected (..., {CPOSE_WINDOW_LENGTH}, {CPOSE_FRAME_DIM}), got {features.shape}"
    )
  return features.flatten(-2)
