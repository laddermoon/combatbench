#!/usr/bin/env python3
"""Validate XML-order/FK parity between RoboStriker npz and the G1 kinematic tree."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

THIS = Path(__file__).resolve()
SMP_ROOT = THIS.parents[1]
sys.path.insert(0, str(SMP_ROOT))

from smp.kinematics import G1ForwardKinematics, wxyz_to_xyzw  # noqa: E402
from smp.motion_format import iter_robostriker_npz, load_robostriker_npz, npz_to_mimickit_frames  # noqa: E402

G1_XML = "/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
DATA_DIR = "/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker"


def validate_clip(npz_path: Path, sample_stride: int = 10) -> dict:
    data = load_robostriker_npz(npz_path)
    frames = npz_to_mimickit_frames(data).float()
    fk = G1ForwardKinematics(G1_XML)
    idx = torch.arange(0, frames.shape[0], sample_stride)
    root_pos = frames[idx, 0:3]
    # Convert expmap back indirectly by using stored exact root quaternion for validation.
    root_quat = wxyz_to_xyzw(torch.as_tensor(data["body_quat_w"][idx.numpy(), 0, :], dtype=torch.float32))
    joint_pos = frames[idx, 6:35]
    pred_pos, pred_quat = fk.forward(root_pos, root_quat, joint_pos)

    ref_pos = torch.as_tensor(data["body_pos_w"][idx.numpy()], dtype=torch.float32)
    ref_quat = wxyz_to_xyzw(torch.as_tensor(data["body_quat_w"][idx.numpy()], dtype=torch.float32))

    pos_err = torch.linalg.vector_norm(pred_pos - ref_pos, dim=-1)
    dot = torch.abs((pred_quat * ref_quat).sum(dim=-1)).clamp(max=1.0)
    rot_err_deg = torch.rad2deg(2.0 * torch.acos(dot))
    return {
        "clip": npz_path.name,
        "num_frames": int(frames.shape[0]),
        "samples": int(idx.numel()),
        "pos_err_mean_m": float(pos_err.mean()),
        "pos_err_max_m": float(pos_err.max()),
        "pos_err_p95_m": float(torch.quantile(pos_err.flatten(), 0.95)),
        "rot_err_mean_deg": float(rot_err_mean := rot_err_deg.mean()),
        "rot_err_max_deg": float(rot_err_deg.max()),
        "body_names_match": [str(x) for x in data["body_names"].tolist()] == fk.body_names,
        "joint_names_match": [str(x) for x in data["joint_names"].tolist()] == fk.joint_names,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--clip", default=None)
    parser.add_argument("--num-clips", type=int, default=3)
    parser.add_argument("--sample-stride", type=int, default=10)
    parser.add_argument("--out", default=str(SMP_ROOT / "artifacts" / "kinematics_validation.json"))
    args = parser.parse_args()

    files = iter_robostriker_npz(args.data_dir)
    if args.clip:
        matches = [p for p in files if args.clip in p.name]
        if not matches:
            raise FileNotFoundError(f"no clip matching {args.clip}")
        files = matches
    else:
        files = files[: args.num_clips]

    results = [validate_clip(p, args.sample_stride) for p in files]
    worst_pos = max(r["pos_err_max_m"] for r in results)
    worst_rot = max(r["rot_err_max_deg"] for r in results)
    names_ok = all(r["body_names_match"] and r["joint_names_match"] for r in results)
    payload = {
        "g1_xml": G1_XML,
        "num_clips": len(results),
        "names_ok": names_ok,
        "worst_pos_err_max_m": worst_pos,
        "worst_rot_err_max_deg": worst_rot,
        "pass": bool(names_ok and worst_pos < 2e-4 and worst_rot < 0.2),
        "clips": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ["num_clips", "names_ok", "worst_pos_err_max_m", "worst_rot_err_max_deg", "pass"]}, indent=2))
    return 0 if payload["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
