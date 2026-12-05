#!/usr/bin/env python3
"""Quantitative and lightweight visual evaluation for a trained SMP prior."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

THIS = Path(__file__).resolve()
SMP_ROOT = THIS.parents[1]
sys.path.insert(0, str(SMP_ROOT))

from smp.features import compute_disc_features  # noqa: E402
from smp.gsi import GSIInitialStateSampler  # noqa: E402
from smp.motion_lib import RoboStrikerMotionLib  # noqa: E402
from smp.prior import load_tinymdm_prior  # noqa: E402

DATA = "/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker"
G1_XML = "/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"


def window_stats(w, name):
    root_h = w.root_pos[..., 2]
    root_speed = torch.linalg.vector_norm(w.root_vel, dim=-1)
    root_ang_speed = torch.linalg.vector_norm(w.root_ang_vel, dim=-1)
    joint_abs = w.joint_pos.abs()
    joint_vel_abs = w.joint_vel.abs()
    return {
        "name": name,
        "root_height_mean": float(root_h.mean()),
        "root_height_min": float(root_h.min()),
        "root_height_max": float(root_h.max()),
        "root_speed_mean": float(root_speed.mean()),
        "root_speed_p95": float(torch.quantile(root_speed.flatten().float(), 0.95)),
        "root_speed_max": float(root_speed.max()),
        "root_ang_speed_mean": float(root_ang_speed.mean()),
        "root_ang_speed_p95": float(torch.quantile(root_ang_speed.flatten().float(), 0.95)),
        "joint_abs_max": float(joint_abs.max()),
        "joint_vel_abs_max": float(joint_vel_abs.max()),
        "finite": bool(torch.isfinite(w.root_pos).all() and torch.isfinite(w.joint_pos).all() and torch.isfinite(w.body_pos).all()),
    }


def compare_joint_ranges(gen, ref):
    ref_min = torch.quantile(ref.joint_pos.reshape(-1, 29).float(), 0.001, dim=0)
    ref_max = torch.quantile(ref.joint_pos.reshape(-1, 29).float(), 0.999, dim=0)
    margin = 0.1 * (ref_max - ref_min).clamp_min(0.05)
    low = ref_min - margin
    high = ref_max + margin
    outside = ((gen.joint_pos < low) | (gen.joint_pos > high)).float().mean(dim=(0, 1))
    return {
        "mean_outside_ref_range_frac": float(outside.mean()),
        "max_outside_ref_range_frac": float(outside.max()),
        "worst_joint": int(outside.argmax().item()),
    }


def feature_distribution_error(gen_w, ref_w, mlib):
    def feat(w):
        key = w.body_pos.index_select(-2, mlib.key_body_ids)
        return compute_disc_features(w.root_pos, w.root_rot, w.root_vel, w.root_ang_vel, w.joint_rot, key)
    fg = feat(gen_w).reshape(-1, 204)
    fr = feat(ref_w).reshape(-1, 204)
    mean_diff = (fg.mean(0) - fr.mean(0)).abs()
    std_diff = (fg.std(0) - fr.std(0)).abs()
    return {
        "feature_mean_absdiff_mean": float(mean_diff.mean()),
        "feature_mean_absdiff_p95": float(torch.quantile(mean_diff, 0.95)),
        "feature_std_absdiff_mean": float(std_diff.mean()),
        "feature_std_absdiff_p95": float(torch.quantile(std_diff, 0.95)),
    }


def render_window(w, fk, out_path: Path, fps=20):
    """Render one 10-frame kinematic window as a simple skeleton mp4."""
    parents = fk.parents
    pos = w.body_pos[0].detach().cpu().numpy()  # [H,B,3]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=7)
    all_xyz = pos.reshape(-1, 3)
    center = all_xyz.mean(axis=0)
    span = max(float(all_xyz.max(axis=0).max() - all_xyz.min(axis=0).min()), 0.8)
    for t in range(pos.shape[0]):
        fig = plt.figure(figsize=(6, 5), dpi=120)
        ax = fig.add_subplot(111, projection="3d")
        for child, parent in enumerate(parents):
            if parent < 0:
                continue
            seg = np.stack([pos[t, parent], pos[t, child]], axis=0)
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color="black", linewidth=1.5)
        ax.scatter(pos[t, :, 0], pos[t, :, 1], pos[t, :, 2], s=8, c="tab:red")
        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(0.0, max(1.4, center[2] + span))
        ax.view_init(elev=18, azim=135)
        ax.set_axis_off()
        fig.tight_layout(pad=0)
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.append_data(frame)
        plt.close(fig)
    writer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior-model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-samples", type=int, default=256)
    ap.add_argument("--inference-steps", type=int, default=10)
    ap.add_argument("--sampler", choices=("ddim", "ddpm"), default="ddim")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)
    mlib = RoboStrikerMotionLib(DATA, G1_XML, device=dev)
    prior = load_tinymdm_prior(args.prior_model, dev)
    sampler = GSIInitialStateSampler(
        prior, mlib, dev,
        buffer_size=args.num_samples,
        batch_size=min(256, args.num_samples),
        num_inference_steps=args.inference_steps,
        sampler=args.sampler,
    )
    gen = sampler.buffer
    ref = mlib.sample_motion_window(args.num_samples, 10, 0.02)
    result = {
        "prior_model": args.prior_model,
        "num_samples": args.num_samples,
        "inference_steps": args.inference_steps,
        "sampler": args.sampler,
        "generated": window_stats(gen, "generated"),
        "reference": window_stats(ref, "reference"),
        "joint_range": compare_joint_ranges(gen, ref),
        "feature_distribution": feature_distribution_error(gen, ref, mlib),
    }
    out = Path(args.out) if args.out else Path(args.prior_model).with_suffix(".eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    if args.render:
        video = out.parent / "generated_sample_skeleton.mp4"
        render_window(gen, mlib.fk, video)
        result["video"] = str(video)
        out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
