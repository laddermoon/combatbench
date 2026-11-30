"""Basin-width diagnostic: eval survival under perturbed standing starts.

After the natural standing reset, kick the root with a random horizontal
velocity of magnitude `v` (set_core_state root_vel_local — an impulse-push
equivalent), then roll the deterministic policy. Survival-vs-v curve
estimates how wide the standing basin is: knife-edge luck vs a real
attractor.

Run:
    PYTHONPATH=. python3 -m baseline.framework.dynabptt.wmbptt.diag_basin \
        --ckpt .../ckpt_u00900.pt
"""
from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disabled")

import numpy as np
import torch

AGENT = "robot_a"
ZERO21 = np.zeros(21, dtype=np.float32)
HISTORY = 10
BP_YAML = ("baseline/humanoid21/blueprints/"
           "basic_balance_v2_phi_dual_env.yaml")


def run_once(env, actor, seed, v_kick, max_steps):
    rng = np.random.default_rng(seed)
    for pl in env.plugins:
        pl.set_episode_seed(seed)
    env.reset(seed=seed, base_seed=seed)
    if v_kick > 0:
        cs = env.simulator.get_core_state()
        theta = rng.uniform(0, 2 * np.pi)
        kick = np.array([v_kick * np.cos(theta),
                         v_kick * np.sin(theta), 0.0])
        cs[AGENT]["root_vel_local"] = (
            np.asarray(cs[AGENT]["root_vel_local"]) + kick)
        env.simulator.set_core_state(cs)
    obs = np.asarray(env.get_observation()[0], dtype=np.float32)[:57]
    hist = deque([obs] * HISTORY, maxlen=HISTORY)
    for t in range(max_steps):
        with torch.no_grad():
            a = actor(torch.as_tensor(np.stack(hist))[None])[0].numpy()
        env.step(np.clip(a, -1.0, 1.0).astype(np.float32), ZERO21)
        obs = np.asarray(env.get_observation()[0], dtype=np.float32)[:57]
        hist.append(obs)
        if not env.is_agent_active(AGENT) or env.is_episode_over():
            break
    return t + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--kicks", type=float, nargs="+",
                    default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2])
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[4]
    from envs.framework.parameterized_blueprint import (
        ParameterizedEnvBlueprint)
    from .models import Actor

    bp = ParameterizedEnvBlueprint.load(repo / BP_YAML).materialize(
        max_steps=100000)
    env = bp.build()
    actor = Actor().eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    actor.load_state_dict(sd["actor"])
    print(f"actor: {args.ckpt} (update {sd.get('update')})\n")

    print(f"{'v_kick':>7} | {'mean':>5} | {'min':>4} | {'max':>4} | lens")
    for v in args.kicks:
        lens = [run_once(env, actor, seed=1000 + i, v_kick=v,
                         max_steps=args.max_steps)
                for i in range(args.trials)]
        print(f"{v:7.2f} | {np.mean(lens):5.0f} | {min(lens):4d} | "
              f"{max(lens):4d} | {lens}")


if __name__ == "__main__":
    main()
