"""Random-data collection for the WM benchmark.

Four episode modes, all starting from the natural standing reset:

  uniform : a ~ U(-1,1) resampled every step   -> fast falls, wild actions
  rwalk   : a <- clip(a + N(0, 0.4))           -> temporally correlated flail
  stand   : a ~ N(0, 0.1) i.i.d.               -> near-balance manifold
  idle    : a ~ N(0, 0.03)                     -> equilibrium / long episodes

Termination = non-foot ground contact (blueprint's
DualImbalanceTerminationPlugin), episode ends on robot_a termination or
step cap. Per step we record (cs_t, a_t, terminated_t) where terminated
flags the transition INTO cs_{t+1}.

Run:  python -m baseline.framework.dynabptt.wmbench.collect \
          --episodes 1000 --out wm_data.npz --workers 24
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

AGENT = "robot_a"
ZERO21 = np.zeros(21, dtype=np.float32)

_ENV = None


def _worker_init(bp_yaml: str) -> None:
    global _ENV
    import os
    os.environ.setdefault("MUJOCO_GL", "disabled")
    import torch
    torch.set_num_threads(1)
    from envs.framework.parameterized_blueprint import (
        ParameterizedEnvBlueprint)
    bp = ParameterizedEnvBlueprint.load(Path(bp_yaml)).materialize(
        max_steps=100000)
    _ENV = bp.build()


def _sample_action(mode: str, prev: np.ndarray, rng) -> np.ndarray:
    if mode == "uniform":
        return rng.uniform(-1.0, 1.0, 21).astype(np.float32)
    if mode == "rwalk":
        return np.clip(prev + rng.standard_normal(21) * 0.4,
                       -1.0, 1.0).astype(np.float32)
    if mode == "stand":
        return np.clip(rng.standard_normal(21) * 0.1,
                       -1.0, 1.0).astype(np.float32)
    if mode == "idle":
        return np.clip(rng.standard_normal(21) * 0.03,
                       -1.0, 1.0).astype(np.float32)
    raise ValueError(mode)


def _run_chunk(payload: Dict[str, Any]) -> List[Dict[str, np.ndarray]]:
    global _ENV
    from baseline.framework.dynabptt.corestate import flatten_core_state

    rng = np.random.default_rng(payload["seed"])
    out = []
    for mode, ep_len in payload["episodes"]:
        eseed = int(rng.integers(2**31))
        for pl in _ENV.plugins:
            pl.set_episode_seed(eseed)
        _ENV.reset(seed=eseed, base_seed=eseed)
        cs = [flatten_core_state(_ENV.simulator.get_core_state(), AGENT)]
        acts, terms = [], []
        a = np.zeros(21, dtype=np.float32)
        for _ in range(ep_len):
            a = _sample_action(mode, a, rng)
            _ENV.step(a, ZERO21)
            cs.append(flatten_core_state(
                _ENV.simulator.get_core_state(), AGENT))
            acts.append(a.copy())
            term = not _ENV.is_agent_active(AGENT)
            terms.append(term)
            if term or _ENV.is_episode_over():
                break
        out.append({
            "mode": mode,
            "cs": np.stack(cs).astype(np.float32),        # (T+1, 55)
            "act": np.stack(acts).astype(np.float32),     # (T, 21)
            "term": np.asarray(terms, dtype=bool),        # (T,)
        })
    return out


def collect(bp_yaml: str, episodes: int, workers: int, seed: int,
            max_steps: int, mix=(0.45, 0.25, 0.15, 0.15)) -> List[Dict]:
    """Returns list of episode dicts. mix = (uniform, rwalk, stand, idle)."""
    n_u, n_r, n_s = (int(episodes * m) for m in mix[:3])
    modes = (["uniform"] * n_u + ["rwalk"] * n_r + ["stand"] * n_s
             + ["idle"] * (episodes - n_u - n_r - n_s))
    rng = np.random.default_rng(seed)
    rng.shuffle(modes)
    chunks = [modes[i::workers] for i in range(workers)]
    payloads = [{"seed": int(rng.integers(2**31)),
                 "episodes": [(m, max_steps) for m in c]}
                for c in chunks if c]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_worker_init,
                  initargs=(bp_yaml,)) as pool:
        results = pool.map(_run_chunk, payloads)
    return [e for r in results for e in r]


def save_npz(episodes: List[Dict], path: str) -> None:
    # variable-length episodes -> store as object array via np.savez
    cs = np.empty(len(episodes), dtype=object)
    act = np.empty(len(episodes), dtype=object)
    term = np.empty(len(episodes), dtype=object)
    modes = np.array([e["mode"] for e in episodes])
    for i, e in enumerate(episodes):
        cs[i], act[i], term[i] = e["cs"], e["act"], e["term"]
    np.savez_compressed(path, cs=cs, act=act, term=term, mode=modes,
                        allow_pickle=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--out", default="wm_data.npz")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument(
        "--blueprint",
        default="baseline/humanoid21/blueprints/"
                "basic_balance_v2_phi_dual_env.yaml")
    args = ap.parse_args()

    bp = str(Path(__file__).resolve().parents[4] / args.blueprint
             if not Path(args.blueprint).is_absolute()
             else args.blueprint)
    eps = collect(bp, args.episodes, args.workers, args.seed,
                  args.max_steps)
    save_npz(eps, args.out)
    lens = np.array([len(e["act"]) for e in eps])
    from collections import Counter
    print(f"saved {len(eps)} episodes -> {args.out}")
    print("modes:", Counter(e["mode"] for e in eps))
    print(f"steps: total={lens.sum()} mean={lens.mean():.1f} "
          f"p10={np.percentile(lens, 10):.0f} p50={np.percentile(lens, 50):.0f} "
          f"p90={np.percentile(lens, 90):.0f}")
    for m in ("uniform", "rwalk", "stand", "idle"):
        sel = [len(e["act"]) for e in eps if e["mode"] == m]
        if sel:
            print(f"  {m:8s}: n={len(sel):4d} mean_len={np.mean(sel):6.1f}")


if __name__ == "__main__":
    main()
