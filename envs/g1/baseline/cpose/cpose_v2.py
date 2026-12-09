"""CPose v2 codec — the single source of truth for the CPose instruction format.

Implements ``CPOSE_SPEC.md`` (v2, frozen 2026-12-09). Per spec §5.3, ALL
consumers — training-time generation, planner-time generation, reward parsing,
network input decoding — must use this module; copying or re-deriving the
semantics elsewhere is forbidden.

Layout per frame (22 dims = Location 7 + Pose 15)::

    0:2   xy          ego-frame horizontal displacement   [relative/open-loop]
    2:3   z           absolute world height               [absolute/closed-loop]
    3:6   tilt        gravity direction in pelvis frame   [absolute/closed-loop]
    6:7   yaw         yaw relative to anchor              [relative/open-loop]
    7:10  torso_pry   torso-relative-to-pelvis Euler pry  (R = Rz·Ry·Rx)
    10:13 left_hand   wrist in shoulder-origin torso-axes frame / LMax_arm
    13:16 right_hand
    16:19 left_ankle  ankle in hip-origin pelvis-axes frame / LMax_leg
    19:22 right_ankle

Rotation convention invariant: R = Rz(yaw)·Ry(pitch)·Rx(roll), quaternions wxyz.
The horizontal-frame invariance of z/tilt depends on the yaw-outermost
convention; do not change it (spec §3.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

CPOSE_SPEC_VERSION = 2
CPOSE_FRAME_DIM = 22
CPOSE_N_FRAMES = 5  # parameterized horizon, spec §1; changing it affects nothing else
CPOSE_CLIP_DIM = CPOSE_N_FRAMES * CPOSE_FRAME_DIM

FEATURE_SLICES = {
  "xy": slice(0, 2),
  "z": slice(2, 3),
  "tilt": slice(3, 6),
  "yaw": slice(6, 7),
  "torso_pry": slice(7, 10),
  "left_hand": slice(10, 13),
  "right_hand": slice(13, 16),
  "left_ankle": slice(16, 19),
  "right_ankle": slice(19, 22),
}

# Channel-type partition for evaluation reporting (spec §6): closed-loop
# (directly observable from proprioception) vs open-loop vs configuration.
CLOSED_LOOP_FIELDS = ("z", "tilt")
OPEN_LOOP_FIELDS = ("xy", "yaw")
CONFIG_FIELDS = ("torso_pry", "left_hand", "right_hand", "left_ankle", "right_ankle")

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

# SuperMimic/UniSuperMimic MotionLib tracked-body ordering (name resolution
# only — the codec never relies on numeric indices).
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


@dataclass(frozen=True)
class CPoseScales:
  """Limb normalization constants in metres (fixed dataset-level constants)."""

  lmax_arm: float
  lmax_leg: float


# Same constants as v1 (measured over boxing_20251226); fixed, not information-bearing.
BOXING_20251226_SCALES = CPoseScales(
  lmax_arm=0.36877861618995667,
  lmax_leg=0.6244750022888184,
)

_GRAVITY = (0.0, 0.0, -1.0)  # world gravity direction, spec §3.3 sign convention


# ---------------------------------------------------------------------------
# Quaternion / rotation math (generic utilities, wxyz convention)
# ---------------------------------------------------------------------------

def quat_conjugate(q: Tensor) -> Tensor:
  return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
  a, b = torch.broadcast_tensors(a, b)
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


def quat_to_matrix(q: Tensor) -> Tensor:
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


def yaw_of_quat(q: Tensor) -> Tensor:
  """Yaw angle (Rz component) of a wxyz quaternion's forward direction."""
  w, x, y, z = quat_normalize(q).unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def matrix_to_pry(rotation: Tensor) -> Tensor:
  """Rotation matrix -> [pitch, roll, yaw] for R = Rz(yaw)·Ry(pitch)·Rx(roll)."""
  sp = torch.clamp(-rotation[..., 2, 0], -1.0, 1.0)
  singular = sp.abs() >= 1.0 - 1e-12
  pitch = torch.asin(sp)
  roll = torch.atan2(rotation[..., 2, 1], rotation[..., 2, 2])
  yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
  singular_yaw = torch.atan2(-rotation[..., 0, 1], rotation[..., 1, 1])
  roll = torch.where(singular, torch.zeros_like(roll), roll)
  yaw = torch.where(singular, singular_yaw, yaw)
  return torch.stack((pitch, roll, yaw), dim=-1)


def wrap_angle(angle: Tensor) -> Tensor:
  return (angle + math.pi).remainder(2 * math.pi) - math.pi


def unwrap_angle_time(angle: Tensor) -> Tensor:
  """Unwrap an angle sequence whose last dimension is time."""
  if angle.shape[-1] < 2:
    return angle
  difference = wrap_angle(angle[..., 1:] - angle[..., :-1])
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


# ---------------------------------------------------------------------------
# Encoding (spec §3, §4)
# ---------------------------------------------------------------------------

def cpose_encode_clip(
  reference: dict[str, Tensor],
  anchor_xy: Tensor,
  anchor_yaw: Tensor,
  *,
  body_names: tuple[str, ...] | list[str] = SUPERMIMIC_TRACKED_BODY_NAMES,
  scales: CPoseScales = BOXING_20251226_SCALES,
) -> Tensor:
  """Encode future reference frames into a CPoseClip, spec §3/§4.

  ``reference`` follows the MotionLib convention: ``body_pos_w`` of shape
  ``(..., N, body, 3)`` and ``body_quat_w`` of shape ``(..., N, body, 4)``
  (wxyz), containing ONLY the future frames +1..+N — the anchor frame itself
  is not part of the clip (spec §1).

  ``anchor_xy`` ``(..., 2)`` and ``anchor_yaw`` ``(...)`` define the ego frame:
  the yaw-only horizontal frame of the issuer at issue time (spec §2.1). At
  training time both come from the reference at the window's first frame; at
  deployment from the robot's current state estimate.

  Returns ``(..., N, 22)``.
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

  pelvis_pos = pos_w[..., ids["pelvis"], :]
  pelvis_quat = quat_normalize(quat_w[..., ids["pelvis"], :])
  torso_quat = quat_normalize(quat_w[..., ids["torso_link"], :])

  # --- Location, spec §3 -------------------------------------------------
  # xy: horizontal displacement rotated into the ego frame (§3.1). anchor_xy/
  # anchor_yaw broadcast over frames; Rz(-psi0) applied to the 2D displacement.
  disp = pelvis_pos[..., :2] - anchor_xy.unsqueeze(-2)
  cos_a = torch.cos(-anchor_yaw).unsqueeze(-1)
  sin_a = torch.sin(-anchor_yaw).unsqueeze(-1)
  xy = torch.stack(
    (cos_a * disp[..., 0] - sin_a * disp[..., 1],
     sin_a * disp[..., 0] + cos_a * disp[..., 1]),
    dim=-1,
  )

  # z: absolute world height (§3.2)
  z = pelvis_pos[..., 2:3]

  # tilt: world gravity direction in the pelvis frame of that frame (§3.3).
  # Same geometric object and sign convention as onboard projected gravity.
  gravity = torch.tensor(_GRAVITY, dtype=pelvis_quat.dtype, device=pelvis_quat.device)
  tilt = quat_inverse_apply(pelvis_quat, gravity.expand_as(pelvis_pos))

  # yaw: relative to anchor, time-unwrapped inside the clip (§3.4).
  # Time is already the last dim of yaw_rel (..., N), so unwrap needs no transpose.
  yaw_abs = yaw_of_quat(pelvis_quat)
  yaw_rel = wrap_angle(yaw_abs - anchor_yaw.unsqueeze(-1))
  yaw = unwrap_angle_time(yaw_rel)[..., None]

  # --- Pose, spec §4 (unchanged from v1) ----------------------------------
  torso_quat_rel = quat_normalize(quat_mul(quat_conjugate(pelvis_quat), torso_quat))
  torso_pry = matrix_to_pry(quat_to_matrix(torso_quat_rel))
  torso_yaw = unwrap_angle_time(torso_pry[..., 2])
  torso_pry = torch.cat((torso_pry[..., :2], torso_yaw[..., None]), dim=-1)

  parts = [xy, z, tilt, yaw, torso_pry]
  for side in ("left", "right"):
    hand = pos_w[..., ids[f"{side}_wrist_yaw_link"], :]
    shoulder = pos_w[..., ids[f"{side}_shoulder_roll_link"], :]
    parts.append(quat_inverse_apply(torso_quat, hand - shoulder) / scales.lmax_arm)
  for side in ("left", "right"):
    ankle = pos_w[..., ids[f"{side}_ankle_roll_link"], :]
    hip = pos_w[..., ids[f"{side}_hip_roll_link"], :]
    parts.append(quat_inverse_apply(pelvis_quat, ankle - hip) / scales.lmax_leg)

  features = torch.cat(parts, dim=-1)
  if features.shape[-1] != CPOSE_FRAME_DIM:
    raise AssertionError("Internal CPose feature ordering error")
  return features


def cpose_encode_window(
  reference_window: dict[str, Tensor],
  *,
  body_names: tuple[str, ...] | list[str] = SUPERMIMIC_TRACKED_BODY_NAMES,
  scales: CPoseScales = BOXING_20251226_SCALES,
) -> Tensor:
  """Encode a window that INCLUDES the anchor frame at index 0.

  Training-time generation entry point (spec §5.2): the anchor is the window
  first frame's reference pelvis (xy + yaw), frames +1..+N form the clip.
  Input body fields have shape ``(..., N+1, body, channel)``; returns
  ``(..., N, 22)``.
  """
  pos_w = reference_window["body_pos_w"]
  quat_w = reference_window["body_quat_w"]
  ids = resolve_body_indices(body_names)
  pelvis0_pos = pos_w[..., 0, ids["pelvis"], :]
  pelvis0_quat = quat_normalize(quat_w[..., 0, ids["pelvis"], :])
  anchor_xy = pelvis0_pos[..., :2]
  anchor_yaw = yaw_of_quat(pelvis0_quat)
  future = {
    "body_pos_w": pos_w[..., 1:, :, :],
    "body_quat_w": quat_w[..., 1:, :, :],
  }
  return cpose_encode_clip(
    future, anchor_xy, anchor_yaw, body_names=body_names, scales=scales
  )


# ---------------------------------------------------------------------------
# Decoding / field access (reward and input-parsing side, spec §5.3)
# ---------------------------------------------------------------------------

def decode_fields(clip: Tensor, *, n_frames: int = CPOSE_N_FRAMES) -> dict[str, Tensor]:
  """Split a CPoseClip into named field tensors.

  Accepts either structured ``(..., N, 22)`` or flat ``(..., N*22)`` input.
  Returns a dict keyed by field name; each value keeps the leading batch and
  frame dims, e.g. ``out["tilt"]`` has shape ``(..., N, 3)``.
  """
  if clip.shape[-1] == n_frames * CPOSE_FRAME_DIM:
    clip = clip.unflatten(-1, (n_frames, CPOSE_FRAME_DIM))
  if clip.shape[-1] != CPOSE_FRAME_DIM:
    raise ValueError(f"Expected frame dim {CPOSE_FRAME_DIM}, got {clip.shape}")
  return {name: clip[..., sl] for name, sl in FEATURE_SLICES.items()}


def flatten_cpose_clip(features: Tensor) -> Tensor:
  """Flatten ``(..., N, 22)`` to ``(..., N*22)``."""
  if features.shape[-1] != CPOSE_FRAME_DIM:
    raise ValueError(f"Expected (..., N, {CPOSE_FRAME_DIM}), got {features.shape}")
  return features.flatten(-2)


def yaw_channel_weight(tilt: Tensor) -> Tensor:
  """Per-frame reliability weight of the yaw channel, in [0, 1] (spec §3.4/§6).

  ``tilt`` is the encoded tilt vector ``(..., N, 3)``. tilt[0] = -R[2,0] is
  minus the world-z component of the pelvis forward axis, so the horizontal
  projection magnitude of pelvis-forward is sqrt(1 - tilt[0]^2). Yaw is
  semantically degenerate when that projection vanishes (vertical pelvis);
  reward computation should weight yaw error by this factor.
  """
  w2 = (1.0 - tilt[..., 0] ** 2).clamp_min(0.0)
  return torch.sqrt(w2)


def reconstruct_pelvis_rotation(
  tilt: Tensor, yaw: Tensor, anchor_yaw: Tensor
) -> Tensor:
  """Rebuild the full pelvis rotation matrix from channels (spec §3.5).

  Visualization/debugging only — reward and network inputs must compare
  channels independently and never need this. Euler inversion degenerates at
  pitch ±90° (inherent to Euler, not to the tilt encoding itself).

  ``tilt`` ``(..., 3)``, ``yaw`` ``(...)`` relative, ``anchor_yaw`` ``(...)``.
  Returns rotation matrices ``(..., 3, 3)``.
  """
  g_x, g_y, g_z = tilt.unbind(-1)
  pitch = torch.asin(g_x.clamp(-1.0, 1.0))
  roll = torch.atan2(-g_y, -g_z)
  yaw_abs = yaw + anchor_yaw
  cy, sy = torch.cos(yaw_abs), torch.sin(yaw_abs)
  cp, sp = torch.cos(pitch), torch.sin(pitch)
  cr, sr = torch.cos(roll), torch.sin(roll)
  zero = torch.zeros_like(cy)
  one = torch.ones_like(cy)
  rz = torch.stack(
    (torch.stack((cy, -sy, zero), -1), torch.stack((sy, cy, zero), -1),
     torch.stack((zero, zero, one), -1)), dim=-2,
  )
  ry = torch.stack(
    (torch.stack((cp, zero, sp), -1), torch.stack((zero, one, zero), -1),
     torch.stack((-sp, zero, cp), -1)), dim=-2,
  )
  rx = torch.stack(
    (torch.stack((one, zero, zero), -1), torch.stack((zero, cr, -sr), -1),
     torch.stack((zero, sr, cr), -1)), dim=-2,
  )
  return rz @ ry @ rx
