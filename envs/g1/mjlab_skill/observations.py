"""Observation wiring for the single-robot skill environment."""

from __future__ import annotations

import torch

from mjlab_common.proprioception import proprio_observation


def actor_observation(env) -> torch.Tensor:
  """Frozen skill actor observation: combat proprioception prefix [0:97]."""
  return proprio_observation(env, "robot", "joint_pos")
