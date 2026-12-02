"""Reward terms for the base skill environment and future skill tasks."""

from __future__ import annotations

import torch


def zero_reward(env) -> torch.Tensor:
  """Interface placeholder; the base environment intentionally provides no shaping."""
  return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
