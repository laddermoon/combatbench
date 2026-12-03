"""Stateful scripted right-hand strike primitive for G1 runner validation."""

from __future__ import annotations

import numpy as np


class ScriptedPunchCombatPolicy:
  def __init__(self, period_steps: int = 90, **_config):
    self.period_steps = int(period_steps)
    self._steps = np.zeros(0, dtype=np.int64)

  def reset_seed(self, seed: int) -> None:
    del seed

  def infer_batch(self, obs, reset):
    batch = obs.shape[0]
    if self._steps.shape[0] != batch:
      self._steps = np.zeros(batch, dtype=np.int64)
    reset = np.asarray(reset, dtype=np.bool_)
    self._steps[reset] = 0

    phase = self._steps % self.period_steps
    action = np.zeros((batch, 29), dtype=np.float32)

    windup = phase < 10
    strike = (phase >= 10) & (phase < 40)
    retract = (phase >= 40) & (phase < 55)

    action[windup, 22] = 0.8
    action[windup, 25] = 0.8
    action[windup, 12] = -0.6
    action[strike, 22] = -1.0
    action[strike, 25] = -1.0
    action[strike, 12] = 1.0
    action[retract, 22] = 0.3
    action[retract, 25] = 0.3
    action[retract, 12] = -0.2

    self._steps += 1
    return action
