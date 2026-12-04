"""Reward-composer interfaces and common tensor reward utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import torch

from .types import ExperimentState, MultiAgentStep, MultiChannelRewardBatch, RewardChannelSpec


class RewardComposer(ABC):
  """Tensor-native replacement for legacy per-episode ``build_trajectories``."""

  channels: tuple[RewardChannelSpec, ...]

  @abstractmethod
  def compose(
    self,
    step: MultiAgentStep,
    actions: torch.Tensor,
    state: ExperimentState,
  ) -> MultiChannelRewardBatch:
    """Compile transition evidence into fixed-shape channel tensors."""


def standard_channel_masks(
  step: MultiAgentStep,
  num_channels: int,
  terminal_channels: Sequence[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Construct default active/bootstrap/actor-weight channel tensors.

  * active: transition_valid broadcast to every channel
  * bootstrap: zero after true termination, one after continuation/truncation
  * actor_weight: one for every active channel
  """
  b, a = step.transition_valid.shape
  active = step.transition_valid.unsqueeze(0).expand(num_channels, b, a).clone()
  bootstrap = (~step.terminated).to(torch.float32).unsqueeze(0).expand(num_channels, b, a).clone()
  if terminal_channels is not None:
    if len(terminal_channels) != num_channels:
      raise ValueError("terminal_channels length must equal num_channels")
    # terminal_channels=False means that channel treats env termination as truncation.
    nonterminal = torch.tensor(
      [not x for x in terminal_channels],
      device=bootstrap.device,
      dtype=torch.float32,
    ).view(num_channels, 1, 1)
    truncation_value = torch.ones_like(bootstrap)
    bootstrap = torch.where(
      step.terminated.unsqueeze(0).expand_as(bootstrap),
      nonterminal * truncation_value,
      bootstrap,
    )
  actor_weight = active.to(torch.float32)
  return active, bootstrap, actor_weight
