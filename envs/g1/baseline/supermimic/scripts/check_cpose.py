"""Sanity-check CPose extraction on the boxing motion library.

Covers the stage-0 acceptance checks from CPOSE_TASKSPEC.md: finite values,
limb-extension range, within-window continuity, mirror symmetry, and simple
visual inspection plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sm_port.cpose import (  # noqa: E402
  BOXING_20251226_SCALES,
  CPOSE_FRAME_DIM,
  CPOSE_WINDOW_LENGTH,
  CPoseScales,
  cpose_features,
)

MOTION_ARRAYS = (
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
)


def load_clip(path: Path) -> tuple[dict[str, torch.Tensor], list[str]]:
  with _load_npz_validated(path, allow_pickle=False) as source:
    arrays = {
      key: torch.from_numpy(source[key]).float() for key in MOTION_ARRAYS
    }
    names = [str(name) for name in source["body_names"].tolist()]
  return arrays, names


def future_indices(length: int, horizon: int = CPOSE_WINDOW_LENGTH) -> torch.Tensor:
  starts = torch.arange(length, dtype=torch.long)[:, None]
  offsets = torch.arange(horizon, dtype=torch.long)[None, :]
  return (starts + offsets).clamp_max(length - 1)


def extract_clip(
  arrays: dict[str, torch.Tensor],
  body_names: list[str],
  scales: CPoseScales,
  batch_size: int = 128,
) -> torch.Tensor:
  """Extract CPoseClip for every control-frame start in one clip."""
  length = int(arrays["joint_pos"].shape[0])
  indices = future_indices(length)
  outputs = []
  for chunk in indices.split(batch_size):
    reference = {
      key: arrays[key][chunk]
      for key in ("body_pos_w", "body_quat_w")
    }
    outputs.append(
      cpose_features(reference, body_names=body_names, scales=scales)
    )
  return torch.cat(outputs, dim=0)


def mirror_expected(features: torch.Tensor) -> torch.Tensor:
  """Expected CPose under sagittal mirroring plus left/right limb swap."""
  result = features.clone()
  sign_y = torch.tensor([1.0, -1.0, 1.0])
  # Pelvis position in the first-frame yaw frame: lateral component flips.
  result[..., 1] *= -1
  # pitch stays, roll/yaw flip for both pelvis and torso orientations.
  for base in (3, 6):
    result[..., base + 1] *= -1
    result[..., base + 2] *= -1
  # Mirrored left limb corresponds to original right limb. The local-frame
  # lateral component flips because the parent frame itself is mirrored.
  for base in (9, 15):
    left = features[..., base : base + 3].clone()
    right = features[..., base + 3 : base + 6].clone()
    result[..., base : base + 3] = right * sign_y
    result[..., base + 3 : base + 6] = left * sign_y
  return result


def fit_dataset_scales(motion_root: Path) -> CPoseScales:
  max_arm, max_leg = 0.0, 0.0
  pairs = {
    "arm": (
      ("left_wrist_yaw_link", "left_shoulder_roll_link"),
      ("right_wrist_yaw_link", "right_shoulder_roll_link"),
    ),
    "leg": (
      ("left_ankle_roll_link", "left_hip_roll_link"),
      ("right_ankle_roll_link", "right_hip_roll_link"),
    ),
  }
  files = sorted(motion_root.glob("kangning-*.npz"))
  if not files:
    raise ValueError(f"No kangning clips found under {motion_root}")
  for path in files:
    with _load_npz_validated(path, allow_pickle=False) as source:
      names = [str(name) for name in source["body_names"].tolist()]
      positions = source["body_pos_w"]
      for endpoint, centre in pairs["arm"]:
        distance = positions[:, names.index(endpoint)] - positions[:, names.index(centre)]
        max_arm = max(max_arm, float(np.linalg.norm(distance, axis=-1).max()))
      for endpoint, centre in pairs["leg"]:
        distance = positions[:, names.index(endpoint)] - positions[:, names.index(centre)]
        max_leg = max(max_leg, float(np.linalg.norm(distance, axis=-1).max()))
  return CPoseScales(lmax_arm=max_arm, lmax_leg=max_leg)


def continuity_summary(features: torch.Tensor) -> dict[str, float]:
  diff = features[:, 1:, :] - features[:, :-1, :]
  slices = {
    "pelvis_pos_rel": slice(0, 3),
    "pelvis_pry": slice(3, 6),
    "torso_pry": slice(6, 9),
    "hands": slice(9, 15),
    "ankles": slice(15, 21),
  }
  return {
    name: float(diff[:, :, part].abs().max())
    for name, part in slices.items()
  }


def write_plots(
  output_dir: Path,
  clip: str,
  arrays: dict[str, torch.Tensor],
  features: torch.Tensor,
) -> None:
  output_dir.mkdir(parents=True, exist_ok=True)
  time = np.arange(len(features)) / 50.0
  pelvis_xy = arrays["body_pos_w"][:, 0, :2].numpy()

  fig, axes = plt.subplots(2, 2, figsize=(12, 8))
  axes[0, 0].plot(pelvis_xy[:, 0], pelvis_xy[:, 1], linewidth=1.5)
  axes[0, 0].set_title(f"{clip}: pelvis xy (world)")
  axes[0, 0].set_xlabel("x [m]")
  axes[0, 0].set_ylabel("y [m]")
  axes[0, 0].axis("equal")

  first = features[:, 0, :]
  panels = (
    (axes[0, 1], slice(9, 12), slice(12, 15), "hand vectors (torso frame)"),
    (axes[1, 0], slice(15, 18), slice(18, 21), "ankle vectors (pelvis frame)"),
    (axes[1, 1], slice(3, 6), slice(6, 9), "pelvis/torso pry"),
  )
  for axis, left_slice, right_slice, title in panels[:2]:
    for label, part in (("left", left_slice), ("right", right_slice)):
      values = first[:, part].numpy()
      for dim, axis_name in enumerate("xyz"):
        axis.plot(time, values[:, dim], linewidth=1.0, alpha=0.8,
                  label=f"{label} {axis_name}")
    axis.set_title(f"{clip}: {title}")
    axis.set_xlabel("time [s]")
    axis.legend(ncol=3, fontsize=7)
    axis.grid(alpha=0.2)

  axis = axes[1, 1]
  for label, part in (("pelvis", slice(3, 6)), ("torso", slice(6, 9))):
    values = first[:, part].numpy()
    for dim, axis_name in enumerate(("pitch", "roll", "yaw")):
      axis.plot(time, values[:, dim], linewidth=1.0, alpha=0.8,
                label=f"{label} {axis_name}")
  axis.set_title(f"{clip}: pelvis/torso pry")
  axis.set_xlabel("time [s]")
  axis.legend(ncol=3, fontsize=7)
  axis.grid(alpha=0.2)

  fig.tight_layout()
  fig.savefig(output_dir / f"{clip}_cpose_overview.png", dpi=160)
  plt.close(fig)

  # Endpoint-cloud view: local vectors for a subsampled clip. This is not a
  # world-space motion replay; it is for spotting left/right or axis mistakes.
  stride = max(1, len(features) // 250)
  fig = plt.figure(figsize=(10, 8))
  ax = fig.add_subplot(111, projection="3d")
  for label, part, color in (
    ("left_hand", slice(9, 12), "tab:red"),
    ("right_hand", slice(12, 15), "tab:orange"),
    ("left_ankle", slice(15, 18), "tab:blue"),
    ("right_ankle", slice(18, 21), "tab:cyan"),
  ):
    points = first[::stride, part].numpy()
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=5, alpha=0.55,
               label=label, c=color)
  ax.set_title(f"{clip}: CPose endpoint vectors in parent frames")
  ax.set_xlabel("x forward")
  ax.set_ylabel("y left")
  ax.set_zlabel("z up")
  ax.legend()
  fig.tight_layout()
  fig.savefig(output_dir / f"{clip}_cpose_endpoint_cloud.png", dpi=160)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--motion-root",
    type=Path,
    default=ROOT / "data" / "motions" / "boxing_20251226",
  )
  parser.add_argument("--clip", default="kangning-001")
  parser.add_argument(
    "--output", type=Path, default=ROOT / "outputs" / "cpose_checks"
  )
  parser.add_argument("--write-stats", action="store_true")
  args = parser.parse_args()

  scales = fit_dataset_scales(args.motion_root)
  if args.write_stats:
    scales.save(args.motion_root / "cpose_scales.json")
  scale_error = max(
    abs(scales.lmax_arm - BOXING_20251226_SCALES.lmax_arm),
    abs(scales.lmax_leg - BOXING_20251226_SCALES.lmax_leg),
  )

  arrays, names = load_clip(args.motion_root / f"{args.clip}.npz")
  mirror_arrays, mirror_names = load_clip(args.motion_root / f"{args.clip}_mirror.npz")
  features = extract_clip(arrays, names, scales)
  mirror_features = extract_clip(mirror_arrays, mirror_names, scales)

  finite = bool(torch.isfinite(features).all())
  extensions = {}
  extension_ok = True
  for name, part in (
    ("left_hand", slice(9, 12)),
    ("right_hand", slice(12, 15)),
    ("left_ankle", slice(15, 18)),
    ("right_ankle", slice(18, 21)),
  ):
    norm = torch.linalg.vector_norm(features[..., part], dim=-1)
    extensions[name] = {
      "min": float(norm.min()),
      "max": float(norm.max()),
      "mean": float(norm.mean()),
    }
    extension_ok &= bool((norm.min() > 0) and (norm.max() <= 1.05))

  continuity = continuity_summary(features)
  continuity_ok = (
    continuity["pelvis_pos_rel"] < 0.25
    and continuity["pelvis_pry"] < 0.5
    and continuity["torso_pry"] < 0.5
    and continuity["hands"] < 0.5
    and continuity["ankles"] < 0.5
  )

  count = min(len(features), len(mirror_features))
  mirror_error = (mirror_expected(features[:count]) - mirror_features[:count]).abs()
  mirror_summary = {
    "max": float(mirror_error.max()),
    "mean": float(mirror_error.mean()),
    "p99": float(torch.quantile(mirror_error.flatten(), 0.99)),
  }
  mirror_ok = mirror_summary["max"] < 2e-5

  write_plots(args.output, args.clip, arrays, features)
  report = {
    "clip": args.clip,
    "frames": len(features),
    "feature_shape_per_start": [CPOSE_WINDOW_LENGTH, CPOSE_FRAME_DIM],
    "scales": {
      "lmax_arm": scales.lmax_arm,
      "lmax_leg": scales.lmax_leg,
      "matches_embedded_default_error": scale_error,
    },
    "finite": finite,
    "extensions": extensions,
    "extension_ok": extension_ok,
    "continuity_max_per_frame": continuity,
    "continuity_ok": continuity_ok,
    "mirror_error": mirror_summary,
    "mirror_ok": mirror_ok,
    "plots": [
      str(args.output / f"{args.clip}_cpose_overview.png"),
      str(args.output / f"{args.clip}_cpose_endpoint_cloud.png"),
    ],
    "ok": bool(
      finite and extension_ok and continuity_ok and mirror_ok and scale_error < 1e-9
    ),
  }
  args.output.mkdir(parents=True, exist_ok=True)
  (args.output / "cpose_check_summary.json").write_text(
    json.dumps(report, indent=2) + "\n"
  )
  print(json.dumps(report, indent=2))
  if not report["ok"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
