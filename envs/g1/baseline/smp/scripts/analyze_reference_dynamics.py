#!/usr/bin/env python3
"""Compute reference-motion dynamics statistics for comparison with SMP rollouts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

THIS = Path(__file__).resolve()
SMP_ROOT = THIS.parents[1]
sys.path.insert(0, str(SMP_ROOT))

from smp.features import KEY_BODY_NAMES  # noqa: E402
from smp.motion_lib import RoboStrikerMotionLib  # noqa: E402

DATA = "/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker"
G1_XML = "/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
KEY_SHORT_NAMES = ("torso", "left_wrist", "right_wrist", "left_ankle", "right_ankle")


def summarize(values: torch.Tensor) -> dict[str, float]:
    x = values.detach().float().flatten().cpu()
    return {
        "mean": float(x.mean()),
        "p50": float(x.quantile(0.50)),
        "p90": float(x.quantile(0.90)),
        "p95": float(x.quantile(0.95)),
        "max": float(x.max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--g1-xml", default=G1_XML)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--windows-per-clip", type=int, default=4)
    ap.add_argument("--fk-chunk", type=int, default=8192)
    args = ap.parse_args()

    device = torch.device(args.device)
    lib = RoboStrikerMotionLib(args.data_dir, args.g1_xml, device=device)
    num_frames = int(lib.frame_root_pos.shape[0])

    key_chunks = []
    for start in range(0, num_frames, args.fk_chunk):
        end = min(start + args.fk_chunk, num_frames)
        body_pos, _ = lib.fk.forward(
            lib.frame_root_pos[start:end],
            lib.frame_root_rot[start:end],
            lib.frame_joint_pos[start:end],
        )
        key_chunks.append(body_pos.index_select(1, lib.key_body_ids).cpu())
    key_pos = torch.cat(key_chunks, dim=0)

    frame_level = {
        "root_lin_speed": summarize(lib.frame_root_vel.norm(dim=-1)),
        "root_ang_speed": summarize(lib.frame_root_ang_vel.norm(dim=-1)),
        "joint_vel_meanabs_per_frame": summarize(lib.frame_joint_vel.abs().mean(dim=-1)),
        "joint_vel_maxabs_per_frame": summarize(lib.frame_joint_vel.abs().max(dim=-1).values),
    }

    window_steps = int(round(args.window_seconds * 50.0))
    metric_values: dict[str, list[float]] = {
        "root_xy_path_length": [],
        "root_xy_net_displacement": [],
    }
    for short in KEY_SHORT_NAMES:
        metric_values[f"key/{short}_net_displacement"] = []
        metric_values[f"key/{short}_path_length"] = []
        metric_values[f"key/{short}_xyz_range_norm"] = []

    num_windows = 0
    used_clips = 0
    for clip_i, (clip_start, clip_len) in enumerate(
        zip(lib.motion_start_idx.cpu().tolist(), lib.motion_num_frames.cpu().tolist())
    ):
        max_local_start = int(clip_len) - window_steps
        if max_local_start < 0:
            continue
        used_clips += 1
        count = min(args.windows_per_clip, max_local_start + 1)
        local_starts = torch.linspace(0, max_local_start, steps=count).round().long().unique().tolist()
        for local_start in local_starts:
            begin = int(clip_start) + int(local_start)
            end = begin + window_steps
            roots = lib.frame_root_pos[begin:end].cpu()
            keys = key_pos[begin:end]
            root_xy_delta = (roots[1:, :2] - roots[:-1, :2]).norm(dim=-1)
            key_delta = (keys[1:] - keys[:-1]).norm(dim=-1)
            key_path = key_delta.sum(dim=0)
            key_net = (keys[-1] - keys[0]).norm(dim=-1)
            key_range = (keys.max(dim=0).values - keys.min(dim=0).values).norm(dim=-1)
            metric_values["root_xy_path_length"].append(float(root_xy_delta.sum()))
            metric_values["root_xy_net_displacement"].append(float((roots[-1, :2] - roots[0, :2]).norm()))
            for i, short in enumerate(KEY_SHORT_NAMES):
                metric_values[f"key/{short}_net_displacement"].append(float(key_net[i]))
                metric_values[f"key/{short}_path_length"].append(float(key_path[i]))
                metric_values[f"key/{short}_xyz_range_norm"].append(float(key_range[i]))
            num_windows += 1

    result = {
        "data_dir": args.data_dir,
        "num_clips": lib.num_motions,
        "used_clips": used_clips,
        "num_frames": num_frames,
        "window_seconds": args.window_seconds,
        "window_steps": window_steps,
        "windows_per_clip": args.windows_per_clip,
        "num_windows": num_windows,
        "key_body_names": list(KEY_BODY_NAMES),
        "frame_level": frame_level,
        "window_level": {name: summarize(torch.tensor(values)) for name, values in metric_values.items()},
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
