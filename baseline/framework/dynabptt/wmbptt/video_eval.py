"""Deterministic policy rollout with video recording.

Loads a wmbptt checkpoint's actor, rolls it in the real env from the
natural standing reset (identical to collect.py's deploy path), and
records an MP4 via VideoRecorderPlugin.

Run:
    PYTHONPATH=. python3 -m baseline.framework.dynabptt.wmbptt.video_eval \
        --ckpt baseline/framework/dynabptt/wmbptt/runs/run5_termfeat/ckpt_u00900.pt \
        --seed 10925 --out /tmp/stand.mp4
"""
from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

AGENT = "robot_a"
ZERO21 = np.zeros(21, dtype=np.float32)
HISTORY = 10
BP_YAML = ("baseline/humanoid21/blueprints/"
           "basic_balance_v2_phi_dual_env.yaml")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[4]
    from envs.framework.parameterized_blueprint import (
        ParameterizedEnvBlueprint)
    from envs.framework.common_plugins import VideoRecorderPlugin
    from .models import Actor

    bp = ParameterizedEnvBlueprint.load(repo / BP_YAML).materialize(
        max_steps=100000)
    video = VideoRecorderPlugin(fps=args.fps, output_path=args.out)
    env = bp.build(debug_plugins=[video])

    actor = Actor().to(args.device).eval()
    sd = torch.load(args.ckpt, map_location=args.device)
    actor.load_state_dict(sd["actor"])
    print(f"loaded actor from {args.ckpt} (update {sd.get('update')})")

    for pl in env.plugins:
        pl.set_episode_seed(args.seed)
    env.reset(seed=args.seed, base_seed=args.seed,
              options={"video_output_path": args.out})
    obs = np.asarray(env.get_observation()[0], dtype=np.float32)[:57]
    hist = deque([obs] * HISTORY, maxlen=HISTORY)

    steps = 0
    for _ in range(args.max_steps):
        with torch.no_grad():
            h = torch.as_tensor(np.stack(hist), device=args.device)[None]
            a = actor(h)[0].cpu().numpy()
        env.step(np.clip(a, -1.0, 1.0).astype(np.float32), ZERO21)
        obs = np.asarray(env.get_observation()[0], dtype=np.float32)[:57]
        hist.append(obs)
        steps += 1
        if not env.is_agent_active(AGENT) or env.is_episode_over():
            break

    # Abandoning an in-flight episode via reset() runs on_post_episode,
    # which is what flushes the recorder's frames to disk.
    env.reset(seed=args.seed + 1)
    print(f"survived {steps} steps -> {args.out}")


if __name__ == "__main__":
    main()
