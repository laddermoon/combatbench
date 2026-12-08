"""CombatBench G1 submission policy: migrated HoloBoxing chain (Plan A).

Contract interface per SUBMISSION_CONTRACT.md v1. Rows are independent
stateful chains; all memory (10-frame upper history, lower KV cache,
yaw/position integration) is maintained per row internally.
"""

import os
import sys
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent


class HoloBoxingMigratedPolicy:
    def __init__(self, upper_model=None, lower_model=None, robot_xml=None, device=None):
        upper_model = upper_model or str(_DIR / "assets" / "upper.onnx")
        lower_model = lower_model or str(_DIR / "assets" / "lower.onnx")
        robot_xml = robot_xml or str(_DIR / "assets" / "g1.xml")
        device = device or os.environ.get("HOLOBOXING_DEVICE", "cuda")
        # vendored modules live inside the submission tree
        if str(_DIR) not in sys.path:
            sys.path.insert(0, str(_DIR))
        from chain_core import SharedBackbone, RowChain

        self._shared = SharedBackbone(upper_model, lower_model, robot_xml, device=device)
        self._row_cls = RowChain
        self._rows = []

    def reset_seed(self, seed: int) -> None:
        # fully deterministic policy; nothing to seed
        return None

    def _ensure_rows(self, n):
        while len(self._rows) < n:
            self._rows.append(self._row_cls(self._shared))
        # rows beyond n are kept but unused; batch size is fixed within a session

    def infer_batch(self, obs, reset):
        obs = np.asarray(obs, dtype=np.float32)
        reset = np.asarray(reset, dtype=bool)
        if obs.ndim != 2 or obs.shape[1] != 152:
            raise ValueError(f"obs must be (B,152), got {obs.shape}")
        b = obs.shape[0]
        if reset.shape != (b,):
            raise ValueError(f"reset must be (B,), got {reset.shape}")
        self._ensure_rows(b)
        out = np.empty((b, 29), dtype=np.float32)
        for i in range(b):
            row = self._rows[i]
            if reset[i]:
                row.reset()
            out[i] = row.step(obs[i])
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite action output")
        return out
