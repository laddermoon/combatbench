"""Experiment control-plane hooks.

The experiment layer intentionally remains high-level and Pythonic.  It runs once
per update, not once per frame: it chooses curriculum parameters and policy
assignments, while the hot path consumes the resulting fixed tensors.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch


class ExperimentController:
  """Base controller with no-op curriculum/self-play behavior."""

  def params_for_update(self, update_index: int) -> Mapping[str, Any]:
    del update_index
    return {}

  def policy_assignments(
    self,
    update_index: int,
    num_envs: int,
    num_agents: int,
    device: torch.device | str,
  ) -> torch.Tensor:
    """Return [B,A] integer policy ids for this rollout chunk."""
    del update_index
    return torch.zeros(num_envs, num_agents, dtype=torch.int64, device=device)

  def after_update(self, update_index: int, stats: Mapping[str, float]) -> None:
    del update_index, stats
