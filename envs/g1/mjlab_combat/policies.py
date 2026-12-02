"""Small built-in policies for smoke, validation, and demo rollouts."""

from __future__ import annotations

import numpy as np

ACTION_DIM = 29


class ZeroPolicy:
  def act(self, observation, *, want_extra: bool = False):
    del observation, want_extra
    return np.zeros(ACTION_DIM, dtype=np.float32), None


class RandomPolicy:
  def __init__(self, low: float = -1.0, high: float = 1.0, seed: int | None = None):
    self.low = low
    self.high = high
    self._initial_seed = seed
    self._rng = np.random.default_rng(seed)

  def reset(self, seed: int | None = None) -> None:
    self._rng = np.random.default_rng(self._initial_seed if seed is None else seed)

  def act(self, observation, *, want_extra: bool = False):
    del observation, want_extra
    return self._rng.uniform(self.low, self.high, size=ACTION_DIM).astype(np.float32), None


class ScriptedPunchPolicy:
  """Deterministic close-range right-hand strike primitive.

  The primitive is intentionally simple: wind up, snap to a forward right-hand
  target pose, hold briefly, then retract. It uses only raw actions within [-1, 1].
  """

  def __init__(self, period_steps: int = 90, repeat: bool = True):
    self.period_steps = period_steps
    self.repeat = repeat
    self._step = 0

  def reset(self, seed: int | None = None) -> None:
    del seed
    self._step = 0

  def act(self, observation, *, want_extra: bool = False):
    del observation, want_extra
    phase = self._step % self.period_steps if self.repeat else self._step
    self._step += 1

    action = np.zeros(ACTION_DIM, dtype=np.float32)
    if phase < 10:
      action[22] = 0.8
      action[25] = 0.8
      action[12] = -0.6
    elif phase < 40:
      action[22] = -1.0
      action[25] = -1.0
      action[12] = 1.0
    elif phase < 55:
      action[22] = 0.3
      action[25] = 0.3
      action[12] = -0.2
    return action, None
