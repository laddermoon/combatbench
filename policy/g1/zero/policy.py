"""Zero-action G1 combat submission reference implementation."""

from __future__ import annotations

import numpy as np


class ZeroCombatPolicy:
  def __init__(self, **_config):
    pass

  def reset_seed(self, seed: int) -> None:
    del seed

  def infer_batch(self, obs, reset):
    del reset
    return np.zeros((obs.shape[0], 29), dtype=np.float32)
