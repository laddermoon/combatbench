"""SelfObsSimulator — pure observation slice, physics untouched.

Drops the opponent channels from the per-agent observation so the
environment emits the self-observation only (humanoid21 layout:
``[self 57][opponent 39]``).  The transformed MDP is consumed
end-to-end: rollout episodes, trajectories, policy exports, eval and
video all see the sliced obs with zero downstream adaptation.

Use it by pointing an env blueprint's ``simulator.cls`` here::

    simulator:
      cls: "envs.humanoid21.self_obs:SelfObsSimulator"
      config:
        obs_start: 0
        obs_end: 57
        # ... forwarded Humanoid21Simulator kwargs unchanged

Unlike ``SelfOnlyStandupSimulator`` (dynabptt line) this wrapper does
NOT touch contact bits — it is a pure observation transform so a
single-agent task trained on a dual-agent env stays the *same* task.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .simulator import Humanoid21Simulator


class SelfObsSimulator(Humanoid21Simulator):
    """Humanoid21Simulator whose observations are ``obs[obs_start:obs_end]``."""

    def __init__(self, *args: Any, obs_start: int = 0,
                 obs_end: int = 57, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self._obs_start = int(obs_start)
        self._obs_end = int(obs_end)
        if not (0 <= self._obs_start < self._obs_end):
            raise ValueError(
                f"SelfObsSimulator: bad slice "
                f"[{self._obs_start}:{self._obs_end}]"
            )

    def get_observation(self) -> Dict[str, np.ndarray]:
        obs = super().get_observation()
        out: Dict[str, np.ndarray] = {}
        for rid, o in obs.items():
            o = np.asarray(o, dtype=np.float32)
            if o.shape[-1] <= self._obs_end:
                raise RuntimeError(
                    f"SelfObsSimulator: raw observation for {rid} has "
                    f"shape {o.shape} — expected > {self._obs_end} dims "
                    f"(observation layout changed?)"
                )
            out[rid] = o[self._obs_start:self._obs_end].copy()
        return out
