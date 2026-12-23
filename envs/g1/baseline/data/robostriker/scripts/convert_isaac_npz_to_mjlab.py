"""Convert RoboStriker Isaac/PhysX-order npz clips to MJLab/MJCF-order npz clips.

This is a deterministic data conversion tool. It does not resample, filter,
mirror, or otherwise alter motion content; it only reorders joint/body channels
and writes self-describing metadata into each output npz.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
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

# Make the repository-local mjlab_robostriker package importable when this file
# is executed directly rather than through PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from mjlab_robostriker.motion import MJCF_BODY_NAMES, MJCF_JOINT_NAMES, MJCF_TO_ISAAC_BODY, MJCF_TO_ISAAC_JOINT
from motion_npz_contract import PROVENANCE_EXTERNAL_VALIDATED_V1, SCHEMA_V2

ARRAY_FIELDS = (
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
)


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def convert_one(src: Path, dst: Path) -> dict:
  data = _load_npz_validated(src)
  missing = [k for k in ("fps", *ARRAY_FIELDS) if k not in data]
  if missing:
    raise ValueError(f"{src} missing required arrays: {missing}")
  out = {
    "fps": np.asarray(data["fps"], dtype=np.int64),
    "joint_pos": np.asarray(data["joint_pos"], dtype=np.float32)[:, MJCF_TO_ISAAC_JOINT],
    "joint_vel": np.asarray(data["joint_vel"], dtype=np.float32)[:, MJCF_TO_ISAAC_JOINT],
    "body_pos_w": np.asarray(data["body_pos_w"], dtype=np.float32)[:, MJCF_TO_ISAAC_BODY],
    "body_quat_w": np.asarray(data["body_quat_w"], dtype=np.float32)[:, MJCF_TO_ISAAC_BODY],
    "body_lin_vel_w": np.asarray(data["body_lin_vel_w"], dtype=np.float32)[:, MJCF_TO_ISAAC_BODY],
    "body_ang_vel_w": np.asarray(data["body_ang_vel_w"], dtype=np.float32)[:, MJCF_TO_ISAAC_BODY],
    "joint_names": np.asarray(MJCF_JOINT_NAMES),
    "body_names": np.asarray(MJCF_BODY_NAMES),
    "ordering_convention": np.asarray("mjcf"),
    "source_ordering_convention": np.asarray("isaac_physx_articulation"),
    "quaternion_convention": np.asarray("wxyz"),
    "linear_velocity_semantics": np.asarray("body_com_lin_vel_w"),
    "angular_velocity_semantics": np.asarray("body_com_ang_vel_w"),
    "schema_version": np.asarray(SCHEMA_V2),
    "velocity_provenance": np.asarray(PROVENANCE_EXTERNAL_VALIDATED_V1),
    "source_file": np.asarray(src.name),
  }
  dst.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(dst, **out)

  # Read back and validate exact roundtrip equality against the reordered source.
  check = _load_npz_validated(dst)
  for key in ARRAY_FIELDS:
    expected = np.asarray(data[key], dtype=np.float32)
    if key.startswith("joint"):
      expected = expected[:, MJCF_TO_ISAAC_JOINT]
    else:
      expected = expected[:, MJCF_TO_ISAAC_BODY]
    if not np.array_equal(check[key], expected):
      raise ValueError(f"roundtrip mismatch in {dst}:{key}")
  frames = int(check["joint_pos"].shape[0])
  fps = float(check["fps"].reshape(-1)[0])
  return {
    "clip": src.stem,
    "source_file": src.name,
    "output_file": dst.name,
    "frames": frames,
    "fps": fps,
    "duration_s": frames / fps,
    "source_sha256": sha256_file(src),
    "output_sha256": sha256_file(dst),
    "shapes": {k: list(check[k].shape) for k in ARRAY_FIELDS},
  }


def main() -> None:
  default_root = Path(__file__).resolve().parents[1]
  parser = argparse.ArgumentParser()
  parser.add_argument("--input-dir", type=Path, default=Path("/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226"))
  parser.add_argument("--output-dir", type=Path, default=default_root / "motions_mjcf" / "boxing_20251226")
  parser.add_argument("--manifest", type=Path, default=default_root / "motions_mjcf" / "boxing_20251226_manifest.json")
  args = parser.parse_args()

  files = sorted(args.input_dir.glob("*.npz"))
  if not files:
    raise FileNotFoundError(f"No npz files found in {args.input_dir}")
  clips = []
  for src in files:
    dst = args.output_dir / src.name
    clips.append(convert_one(src, dst))
    print(f"[{len(clips):03d}/{len(files)}] {src.name} frames={clips[-1]['frames']} duration={clips[-1]['duration_s']:.2f}s")

  manifest = {
    "schema_version": "mjlab_motion_npz_v1",
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "input_dir": str(args.input_dir),
    "output_dir": str(args.output_dir),
    "clip_count": len(clips),
    "total_frames": sum(c["frames"] for c in clips),
    "total_duration_s": sum(c["duration_s"] for c in clips),
    "fps_values": sorted({c["fps"] for c in clips}),
    "joint_order": list(MJCF_JOINT_NAMES),
    "body_order": list(MJCF_BODY_NAMES),
    "mjcf_to_isaac_joint_indices": list(MJCF_TO_ISAAC_JOINT),
    "mjcf_to_isaac_body_indices": list(MJCF_TO_ISAAC_BODY),
    "semantics": {
      "joints": "MJCF/XML order",
      "bodies": "MJCF/XML order",
      "quaternion": "wxyz",
      "linear_velocity": "body COM linear velocity in world frame",
      "angular_velocity": "body COM angular velocity in world frame",
      "transform": "channel reorder only; no mirroring, resampling, filtering, or coordinate-frame conversion",
    },
    "clips": clips,
  }
  args.manifest.parent.mkdir(parents=True, exist_ok=True)
  args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
  print(f"Wrote {len(clips)} clips. Manifest: {args.manifest}")


if __name__ == "__main__":
  main()
