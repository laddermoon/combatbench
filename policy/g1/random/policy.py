"""Hash-random G1 combat submission reference implementation.

The policy is stochastic-looking but contract-deterministic: actions are a
seeded modular-arithmetic hash of the row's current observation and post-reset
step index. This keeps every logical row independent under batch-size changes
and synchronized row permutations. It intentionally does not use one shared
batch-level RNG, because RNG consumption order would otherwise depend on batch
composition. Modular integer arithmetic also avoids batch-size-dependent
floating-point reduction ordering.
"""

from __future__ import annotations

import numpy as np

_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


def _mix64(x: np.ndarray) -> np.ndarray:
  x = (x + _GOLDEN) & _MASK64
  x = ((x ^ (x >> np.uint64(30))) * _MIX1) & _MASK64
  x = ((x ^ (x >> np.uint64(27))) * _MIX2) & _MASK64
  return x ^ (x >> np.uint64(31))


class RandomCombatPolicy:
  def __init__(self, scale: float = 0.5, **_config):
    self.scale = np.float32(scale)
    self._projection = np.zeros((152, 29), dtype=np.uint64)
    self._bias = np.zeros(29, dtype=np.uint64)
    self._steps = np.zeros(0, dtype=np.int64)
    self.reset_seed(0)

  def reset_seed(self, seed: int) -> None:
    rng = np.random.default_rng(int(seed))
    self._projection = rng.integers(
      0, np.iinfo(np.uint64).max, size=(152, 29), dtype=np.uint64
    )
    self._bias = rng.integers(0, np.iinfo(np.uint64).max, size=29, dtype=np.uint64)
    self._steps = np.zeros(0, dtype=np.int64)

  def infer_batch(self, obs, reset):
    batch = obs.shape[0]
    if self._steps.shape[0] != batch:
      self._steps = np.zeros(batch, dtype=np.int64)
    reset = np.asarray(reset, dtype=np.bool_)
    self._steps[reset] = 0

    obs32 = np.asarray(obs, dtype=np.float32)
    bits = obs32.view(np.uint32).astype(np.uint64)
    mixed = bits @ self._projection
    mixed = (mixed + self._steps.astype(np.uint64)[:, None] * _GOLDEN + self._bias[None, :]) & _MASK64
    hashed = _mix64(mixed)
    unit = ((hashed >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))).astype(np.float32)
    action = (unit * np.float32(2.0) - np.float32(1.0)) * self.scale

    self._steps += 1
    return action.astype(np.float32, copy=False)
