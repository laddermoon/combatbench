"""Smoke test: one env reset + a few chain steps with diagnostics."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.env import make_g1_combat_env  # noqa: E402
from holomig.chain import HoloBoxingChainPair  # noqa: E402


def main():
    env = make_g1_combat_env(num_envs=1, device="cuda:0", seed=0)
    obs, _info = env.reset()
    pair = HoloBoxingChainPair(device_id=0)
    keys = list(obs.keys()) if isinstance(obs, dict) else None
    print("obs keys:", keys)
    ob = obs["actor_a"]
    print("obs shape:", ob.shape)
    o = ob[0].detach().cpu().numpy().astype(np.float32)
    for step in range(5):
        action = pair.fighters[0].step(o)
        print(f"step {step}: action finite={np.isfinite(action).all()} "
              f"absmax={np.abs(action).max():.3f} mean={np.abs(action).mean():.3f}")
        print("  first6:", np.round(action[:6], 3))


if __name__ == "__main__":
    main()
