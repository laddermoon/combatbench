"""Core combat reward terms."""

from __future__ import annotations

import torch


def zero_sum_damage_reward_a(env) -> torch.Tensor:
  """A-centric zero-sum HP reward for one control step.

  Positive means robot_a dealt more damage than it received. The same scalar can be
  negated by an adapter for robot_b. Damage is already time-integrated across physics
  substeps, so this term must not be scaled by control dt.
  """
  damage = env.scene["combat_damage"]
  return damage.damage_taken_b_step - damage.damage_taken_a_step
