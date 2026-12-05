"""Policy population and fixed-roster assignment for self-play experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class PolicyPopulation:
  """A small static population of homogeneous-policy executors.

  MVP constraint: exactly one policy is trainable.  Other policies may be frozen
  opponents/reference versions.  Their transitions can still be recorded for
  debugging or critic learning, but they are masked out of the actor loss.
  """

  policies: tuple[nn.Module, ...]
  trainable: tuple[bool, ...]

  def __init__(self, policies: Sequence[nn.Module], trainable: Sequence[bool] | None = None) -> None:
    policies_tuple = tuple(policies)
    if not policies_tuple:
      raise ValueError("policy population must not be empty")
    trainable_tuple = tuple(True for _ in policies_tuple) if trainable is None else tuple(trainable)
    if len(trainable_tuple) != len(policies_tuple):
      raise ValueError("trainable length must match policies length")
    for policy, is_trainable in zip(policies_tuple, trainable_tuple):
      for parameter in policy.parameters():
        # A trainable policy may still contain deliberately frozen parameters
        # (for example a fixed Gaussian action std).  Only force-freeze frozen
        # population members; never re-enable parameter-level gradients that the
        # policy implementation explicitly disabled.
        if not is_trainable:
          parameter.requires_grad_(False)
    object.__setattr__(self, "policies", policies_tuple)
    object.__setattr__(self, "trainable", trainable_tuple)

  @property
  def trainable_ids(self) -> tuple[int, ...]:
    return tuple(i for i, flag in enumerate(self.trainable) if flag)

  def require_single_trainable(self) -> int:
    ids = self.trainable_ids
    if len(ids) != 1:
      raise ValueError(
        "MVP runner supports exactly one trainable policy; "
        f"got trainable ids {ids}. Use frozen opponents or extend to multi-learner storage."
      )
    return ids[0]


def select_by_assignment(
  values: torch.Tensor,
  assignment: torch.Tensor,
) -> torch.Tensor:
  """Select values[k,...] using integer assignment [N] without host synchronization."""
  if values.ndim < 2:
    raise ValueError("values must be [K,N,...]")
  if assignment.ndim != 1 or assignment.shape[0] != values.shape[1]:
    raise ValueError(f"assignment must be [N]={values.shape[1]}, got {tuple(assignment.shape)}")
  idx = assignment.view(1, values.shape[1], *([1] * (values.ndim - 2))).expand(
    1, values.shape[1], *values.shape[2:]
  )
  return torch.gather(values, 0, idx).squeeze(0)


class PopulationController:
  """Update-level self-play/population semantics.

  The controller decides which population policy controls each [B,A] slot for the
  next rollout chunk.  It may later snapshot policies or update opponent mixtures
  in ``after_update`` without entering the per-step hot path.
  """

  def policy_assignments(
    self,
    update_index: int,
    num_envs: int,
    num_agents: int,
    device: torch.device | str,
  ) -> torch.Tensor:
    del update_index
    return torch.zeros(num_envs, num_agents, dtype=torch.int64, device=device)

  def after_update(self, update_index: int, stats: dict[str, float]) -> None:
    del update_index, stats
