"""Property tests for the CPose v2 codec, verifying the spec's mathematical claims.

Run: PYTHONPATH=. python3 -m pytest envs/g1/baseline/cpose/test_cpose_v2.py -x -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from envs.g1.baseline.cpose.cpose_v2 import (  # noqa: E402
  CPOSE_FRAME_DIM,
  FEATURE_SLICES,
  cpose_encode_clip,
  cpose_encode_window,
  decode_fields,
  flatten_cpose_clip,
  quat_apply,
  quat_mul,
  quat_normalize,
  quat_to_matrix,
  reconstruct_pelvis_rotation,
  unwrap_angle_time,
  yaw_channel_weight,
  yaw_of_quat,
)

BODY30 = None  # resolved lazily from a real npz


def load_real_window(clip_idx: int = 2, start: int = 100, length: int = 6):
  """Load a (1, length, 30, ch) window of real boxing motion as torch tensors."""
  global BODY30
  root = Path(__file__).resolve().parents[1] / "data/robostriker/motions_mjcf/boxing_20251226"
  files = sorted(root.glob("*.npz"))
  d = _load_npz_validated(files[clip_idx % len(files)])
  BODY30 = tuple(str(n) for n in d["body_names"])
  pos = torch.tensor(d["body_pos_w"][start:start + length], dtype=torch.float32)[None]
  quat = torch.tensor(d["body_quat_w"][start:start + length], dtype=torch.float32)[None]
  return {"body_pos_w": pos, "body_quat_w": quat}, BODY30


def rz_quat(theta: float) -> torch.Tensor:
  return torch.tensor([math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2)])


def test_horizontal_frame_invariance():
  """Spec §0.2/§3.3 core claim: rotating the whole world by Rz(theta) leaves
  ALL 22 channels invariant (xy/yaw are anchor-relative, z/tilt horizontal-frame
  invariant, Pose anchor-independent)."""
  window, names = load_real_window()
  base = cpose_encode_window(window, body_names=names)

  theta = 1.1
  q_rot = rz_quat(theta)
  pos_rot = quat_apply(q_rot, window["body_pos_w"].reshape(-1, 3)).reshape(window["body_pos_w"].shape)
  quat_rot = quat_normalize(quat_mul(q_rot, window["body_quat_w"].reshape(-1, 4))).reshape(window["body_quat_w"].shape)
  rotated = cpose_encode_window({"body_pos_w": pos_rot, "body_quat_w": quat_rot}, body_names=names)

  torch.testing.assert_close(base, rotated, atol=1e-4, rtol=1e-4)


def test_world_translation_invariance():
  """Shifting the world origin leaves every channel invariant (xy is relative,
  z is relative-to-floor in spirit — BUT z is absolute world height, so a z
  shift MUST show up 1:1 in z while xy stays invariant)."""
  window, names = load_real_window()
  base = cpose_encode_window(window, body_names=names)

  shift_xy = torch.tensor([0.5, -0.3, 0.0])
  pos_shifted = window["body_pos_w"] + shift_xy
  out = cpose_encode_window({"body_pos_w": pos_shifted, "body_quat_w": window["body_quat_w"]}, body_names=names)
  torch.testing.assert_close(base, out, atol=1e-5, rtol=1e-5)

  shift_z = torch.tensor([0.0, 0.0, 0.7])
  pos_z = window["body_pos_w"] + shift_z
  out_z = cpose_encode_window({"body_pos_w": pos_z, "body_quat_w": window["body_quat_w"]}, body_names=names)
  dz = out_z[..., FEATURE_SLICES["z"]] - base[..., FEATURE_SLICES["z"]]
  torch.testing.assert_close(dz, torch.full_like(dz, 0.7), atol=1e-5, rtol=0)
  non_z = [n for n in FEATURE_SLICES if n != "z"]
  for name in non_z:
    torch.testing.assert_close(
      out_z[..., FEATURE_SLICES[name]], base[..., FEATURE_SLICES[name]], atol=1e-5, rtol=1e-5
    )


def test_tilt_continuous_through_inversion():
  """Spec §0.3: tilt is continuous everywhere, including through full inversion
  (the v1 Euler failure mode). Sweep pelvis pitch through 180deg and require
  small frame-to-frame deltas and unit norm."""
  n = 361
  pitches = torch.linspace(0, 2 * math.pi, n)  # full forward somersault
  quats = torch.stack(
    (torch.cos(pitches / 2), torch.zeros(n), torch.sin(pitches / 2), torch.zeros(n)), dim=-1
  )  # rotation about +y (pitch axis)
  gravity = torch.tensor([0.0, 0.0, -1.0]).expand(n, 3)
  from envs.g1.baseline.cpose.cpose_v2 import quat_inverse_apply
  tilt = quat_inverse_apply(quats, gravity)
  delta = (tilt[1:] - tilt[:-1]).norm(dim=-1).max()
  assert delta < 0.02, f"tilt jumps by {delta} through inversion"
  torch.testing.assert_close(tilt.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0)
  # upright rest value matches projected-gravity convention (0,0,-1)
  torch.testing.assert_close(tilt[0], torch.tensor([0.0, 0.0, -1.0]), atol=1e-6, rtol=0)
  # at exactly 90deg pitch: gravity reads (-1,0,0)-ish — finite, no NaN anywhere
  assert torch.isfinite(tilt).all()


def test_reconstruction_roundtrip():
  """Spec §3.5: tilt+yaw+anchor_yaw rebuild the original rotation (non-degenerate)."""
  rng = torch.Generator().manual_seed(0)
  n = 256
  # random rotations via random quats, filtered away from pitch +-90 degeneracy
  q = quat_normalize(torch.randn(n, 4, generator=rng))
  r = quat_to_matrix(q)
  pitch_ok = r[:, 2, 0].abs() < 0.9  # |sin pitch| < 0.9 keeps asin well-conditioned
  q = q[pitch_ok]
  r = r[pitch_ok]
  gravity = torch.tensor([0.0, 0.0, -1.0]).expand(len(q), 3)
  from envs.g1.baseline.cpose.cpose_v2 import quat_inverse_apply
  tilt = quat_inverse_apply(q, gravity)
  anchor_yaw = torch.zeros(len(q))
  yaw = yaw_of_quat(q) - anchor_yaw
  r_re = reconstruct_pelvis_rotation(tilt, yaw, anchor_yaw)
  torch.testing.assert_close(r_re, r, atol=1e-4, rtol=1e-4)


def test_unwrap_continuity():
  """Time-unwrap: continuous rotation crossing +-pi yields continuous output."""
  n = 200
  yaw_cont = torch.linspace(0, 3.5 * math.pi, n)  # sweeps past pi repeatedly
  wrapped = (yaw_cont + math.pi).remainder(2 * math.pi) - math.pi
  out = unwrap_angle_time(wrapped)
  delta = (out[1:] - out[:-1]).abs().max()
  assert delta < 0.1, f"unwrapped yaw jumps by {delta} (a broken unwrap jumps by ~2pi)"
  torch.testing.assert_close(out, yaw_cont, atol=1e-5, rtol=0)


def test_pose_matches_v1():
  """Pose channels (7:22) must be numerically identical to the v1 implementation
  on the same input — spec §4 says Pose is unchanged."""
  from envs.g1.baseline.supermimic.sm_port.cpose import cpose_features as v1_features
  window, names = load_real_window()
  v2 = cpose_encode_window(window, body_names=names)
  # v1 consumes the same window but treats frame 0 as part of the clip; compare
  # only the overlapping pose computation on frames 1..N by feeding v1 the full
  # window and slicing its pose channels of frames 1:.
  v1 = v1_features(window, body_names=names)
  v1_pose = v1[:, 1:, 6:21]  # torso_pry(6:9) + hands/ankles(9:21)
  v2_pose = torch.cat(
    [v2[..., FEATURE_SLICES[n]] for n in
     ("torso_pry", "left_hand", "right_hand", "left_ankle", "right_ankle")],
    dim=-1,
  )
  torch.testing.assert_close(v2_pose, v1_pose, atol=1e-4, rtol=1e-4)


def test_real_data_smoke():
  """Real boxing motion: shapes, finiteness, tilt unit norm, z in human range."""
  window, names = load_real_window(length=31)
  out = cpose_encode_window(window, body_names=names)
  assert out.shape == (1, 30, CPOSE_FRAME_DIM)
  assert torch.isfinite(out).all()
  tilt = out[..., FEATURE_SLICES["tilt"]]
  torch.testing.assert_close(tilt.norm(dim=-1), torch.ones_like(tilt.norm(dim=-1)), atol=1e-4, rtol=0)
  z = out[..., FEATURE_SLICES["z"]]
  assert (z > 0.1).all() and (z < 1.5).all()
  flat = flatten_cpose_clip(out[:, :5])
  assert flat.shape == (1, 5 * CPOSE_FRAME_DIM)
  fields = decode_fields(flat)
  assert fields["tilt"].shape == (1, 5, 3)
  torch.testing.assert_close(fields["xy"], out[:, :5, FEATURE_SLICES["xy"]])


def test_anchor_semantics():
  """Spec §5.1: at issue time the anchor is the robot's current state, so the
  first encoded frame is ~20ms of motion away — small xy/yaw magnitudes."""
  window, names = load_real_window()
  out = cpose_encode_window(window, body_names=names)
  xy0 = out[0, 0, FEATURE_SLICES["xy"]]
  yaw0 = out[0, 0, FEATURE_SLICES["yaw"]]
  assert xy0.norm() < 0.15, f"first-frame xy {xy0.norm()} too large for 20ms"
  assert yaw0.abs() < 0.3


def test_yaw_channel_weight():
  """Spec §6: weight vanishes when pelvis forward axis is vertical (pitch +-90)."""
  # upright: tilt = (0,0,-1) -> weight 1
  w_up = yaw_channel_weight(torch.tensor([[0.0, 0.0, -1.0]]))
  torch.testing.assert_close(w_up, torch.tensor([1.0]), atol=1e-6, rtol=0)
  # pitch +90 (vertical forward axis): tilt[0] = -R[2,0] = +1 -> weight 0
  w_vert = yaw_channel_weight(torch.tensor([[1.0, 0.0, 0.0]]))
  torch.testing.assert_close(w_vert, torch.tensor([0.0]), atol=1e-6, rtol=0)


def test_pose_waist_decoupling():
  """Spec §4.2 key invariance: when the waist twists and the arm chain moves
  WITH the torso (endpoints rotate along), hand vectors expressed in torso
  axes are invariant — the waist rotation cancels exactly. This is why axes
  are torso-aligned rather than world/ego aligned."""
  window, names = load_real_window()
  base = cpose_encode_window(window, body_names=names)
  idx = names.index("torso_link")
  theta = 0.5
  q_rot = rz_quat(theta)
  quat2 = window["body_quat_w"].clone()
  quat2[:, :, idx] = quat_normalize(quat_mul(q_rot, quat2[:, :, idx]))
  pos2 = window["body_pos_w"].clone()
  for part in ("left_shoulder_roll_link", "left_wrist_yaw_link",
               "right_shoulder_roll_link", "right_wrist_yaw_link"):
    bi = names.index(part)
    pos2[:, :, bi] = quat_apply(q_rot, pos2[:, :, bi])
  out = cpose_encode_window({"body_pos_w": pos2, "body_quat_w": quat2}, body_names=names)
  for field in ("left_hand", "right_hand"):
    torch.testing.assert_close(
      out[..., FEATURE_SLICES[field]], base[..., FEATURE_SLICES[field]],
      atol=1e-4, rtol=1e-4,
    )
