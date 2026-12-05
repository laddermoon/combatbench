#!/usr/bin/env python3
"""Convert all RoboStriker npz clips to MimicKit-compatible motion pickles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

THIS = Path(__file__).resolve()
SMP_ROOT = THIS.parents[1]
sys.path.insert(0, str(SMP_ROOT))

from smp.motion_format import convert_npz_to_mimickit_pkl, iter_robostriker_npz  # noqa: E402

DATA_DIR = "/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=str(SMP_ROOT / "artifacts" / "motions_mimickit"))
    args = parser.parse_args()
    files = iter_robostriker_npz(args.data_dir)
    out_dir = Path(args.out_dir)
    records = []
    for path in files:
        rec = convert_npz_to_mimickit_pkl(path, out_dir / f"{path.stem}.pkl")
        records.append(rec)
        print(f"{path.name}: {rec['frames']} frames -> {rec['path']}")
    manifest = {
        "num_clips": len(records),
        "total_frames": sum(r["frames"] for r in records),
        "fps": sorted({r["fps"] for r in records}),
        "frame_dim": sorted({r["frame_dim"] for r in records}),
        "clips": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ["num_clips", "total_frames", "fps", "frame_dim"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
