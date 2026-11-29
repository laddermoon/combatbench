"""Policy-driven episode collection — natural standing reset.

Each episode starts from the env's natural reset (standing pose), rolls
the current actor + i.i.d. action noise until termination or cap.
Records (cs, feet=obs[52:54], executed action, term) per step so the
replay can rebuild obs histories exactly via compose_obs.

mode 'policy'  : a = clip(actor(history) + N(0, sigma))
mode 'uniform' : a ~ U(-1,1)   (warmup coverage)
"""
from __future__ import annotations

import multiprocessing as mp
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

AGENT = "robot_a"
ZERO21 = np.zeros(21, dtype=np.float32)
FEET_SLICE = slice(52, 54)
HISTORY = 10

_ENV = None
_ACTOR = None


def _worker_init(bp_yaml: str) -> None:
    global _ENV, _ACTOR
    import os
    os.environ.setdefault("MUJOCO_GL", "disabled")
    import torch
    torch.set_num_threads(1)
    from envs.framework.parameterized_blueprint import (
        ParameterizedEnvBlueprint)
    from .models import Actor
    bp = ParameterizedEnvBlueprint.load(Path(bp_yaml)).materialize(
        max_steps=100000)
    _ENV = bp.build()
    _ACTOR = Actor().eval()


def _run_chunk(payload: Dict[str, Any]) -> List[Dict[str, np.ndarray]]:
    global _ENV, _ACTOR
    import torch
    from baseline.framework.dynabptt.corestate import flatten_core_state

    if payload.get("actor_sd") is not None:
        _ACTOR.load_state_dict(
            {k: torch.as_tensor(v) for k, v in payload["actor_sd"].items()})
    rng = np.random.default_rng(payload["seed"])
    sigma = float(payload["sigma"])
    out = []
    for mode, ep_len in payload["episodes"]:
        eseed = int(rng.integers(2**31))
        for pl in _ENV.plugins:
            pl.set_episode_seed(eseed)
        _ENV.reset(seed=eseed, base_seed=eseed)
        obs = np.asarray(_ENV.get_observation()[0], dtype=np.float32)[:57]
        hist = deque([obs] * HISTORY, maxlen=HISTORY)
        cs = [flatten_core_state(_ENV.simulator.get_core_state(), AGENT)]
        feet = [obs[FEET_SLICE].copy()]
        acts, terms = [], []
        for _ in range(ep_len):
            if mode == "uniform":
                a = rng.uniform(-1.0, 1.0, 21).astype(np.float32)
            else:
                with torch.no_grad():
                    h = torch.as_tensor(np.stack(hist))[None]
                    a = _ACTOR(h)[0].numpy()
                a = np.clip(a + rng.standard_normal(21) * sigma,
                            -1.0, 1.0).astype(np.float32)
            _ENV.step(a, ZERO21)
            obs = np.asarray(_ENV.get_observation()[0],
                             dtype=np.float32)[:57]
            hist.append(obs)
            cs.append(flatten_core_state(
                _ENV.simulator.get_core_state(), AGENT))
            feet.append(obs[FEET_SLICE].copy())
            acts.append(a.copy())
            term = not _ENV.is_agent_active(AGENT)
            terms.append(term)
            if term or _ENV.is_episode_over():
                break
        out.append({
            "cs": np.stack(cs).astype(np.float32),        # (T+1,55)
            "feet": np.stack(feet).astype(np.float32),    # (T+1,2)
            "act": np.stack(acts).astype(np.float32),     # (T,21)
            "term": np.asarray(terms, dtype=bool),        # (T,)
        })
    return out


def make_pool(bp_yaml: str, workers: int):
    """Persistent spawn pool — env build cost paid once per worker."""
    ctx = mp.get_context("spawn")
    return ctx.Pool(workers, initializer=_worker_init, initargs=(bp_yaml,))


def collect(pool, episodes: int, workers: int, seed: int,
            max_steps: int, actor_sd: Optional[dict] = None,
            sigma: float = 0.1, uniform_frac: float = 0.0
            ) -> List[Dict[str, np.ndarray]]:
    n_u = int(episodes * uniform_frac)
    modes = ["uniform"] * n_u + ["policy"] * (episodes - n_u)
    rng = np.random.default_rng(seed)
    rng.shuffle(modes)
    chunks = [modes[i::workers] for i in range(workers)]
    payloads = [{"seed": int(rng.integers(2**31)),
                 "actor_sd": actor_sd,
                 "sigma": sigma,
                 "episodes": [(m, max_steps) for m in c]}
                for c in chunks if c]
    results = pool.map(_run_chunk, payloads)
    return [e for r in results for e in r]
