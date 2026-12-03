"""Repack RoboStriker mocap npz files into the SuperMimic motion format.

RoboStriker ``mjlab_motion_npz_v1`` files carry every field SuperMimic needs
(joint_pos, joint_vel, body_{pos,quat,lin_vel,ang_vel}_w, joint_names,
body_names, fps) except the literal key ``quaternion_order`` (RoboStriker
stores ``quaternion_convention``). This script copies each clip, adds
``quaternion_order = "wxyz"``, and writes a SuperMimic manifest:

    {"schema_version": 1, "fps": 50, "quaternion_order": "wxyz",
     "clips": [{"file": "<rel>.npz", "frames": N}, ...]}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REQUIRED_FIELDS = (
  "fps",
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
  "joint_names",
  "body_names",
)


def repack(source_dir: Path, output_dir: Path) -> dict:
  output_dir.mkdir(parents=True, exist_ok=True)
  clips = []
  for path in sorted(source_dir.glob("*.npz")):
    with np.load(path, allow_pickle=False) as source:
      missing = set(REQUIRED_FIELDS) - set(source.files)
      if missing:
        raise ValueError(f"{path.name} lacks fields: {sorted(missing)}")
      if not np.isclose(source["fps"].item(), 50):
        raise ValueError(f"{path.name} fps != 50")
      convention = source["quaternion_convention"].item()
      if convention != "wxyz":
        raise ValueError(f"{path.name} quaternions are {convention}")
      arrays = {key: source[key] for key in source.files}
      arrays["quaternion_order"] = np.array("wxyz")
      np.savez(output_dir / path.name, **arrays)
      clips.append({"file": path.name, "frames": int(arrays["joint_pos"].shape[0])})
  manifest = {
    "schema_version": 1,
    "fps": 50,
    "quaternion_order": "wxyz",
    "clips": clips,
  }
  (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
  return manifest


def main() -> None:
  root = Path(__file__).resolve().parents[1]
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--source",
    type=Path,
    default=Path(
      "/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker"
      "/motions_mjcf/boxing_20251226"
    ),
  )
  parser.add_argument(
    "--output", type=Path, default=root / "data" / "motions" / "boxing_20251226"
  )
  args = parser.parse_args()
  manifest = repack(args.source, args.output)
  print(f"repacked {len(manifest['clips'])} clips -> {args.output}")


if __name__ == "__main__":
  main()
