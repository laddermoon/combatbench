"""Vectorized fixed-roster multi-agent environment protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .types import AgentSpec, MultiAgentStep


class MultiAgentVecEnv(ABC):
  """GPU-friendly fixed-step multi-agent environment interface.

  Unlike the legacy Episode API, this interface streams fixed-shape transitions.
  Implementations may auto-reset internally, but they must return both post-reset
  ``next_obs`` and pre-reset ``final_obs`` in ``MultiAgentStep``.
  """

  agent_spec: AgentSpec
  num_envs: int
  device: torch.device | str

  @abstractmethod
  def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Reset all rows and return ``(actor_obs, critic_obs)`` shaped [B,A,*]."""

  @abstractmethod
  def step(self, actions: torch.Tensor) -> MultiAgentStep:
    """Apply actions shaped [B,A,action_dim] and return one transition batch."""


def flatten_ba(x: torch.Tensor) -> torch.Tensor:
  """Flatten [B,A,...] into [B*A,...] with env-major row ordering."""
  if x.ndim < 2:
    raise ValueError(f"expected [B,A,...], got shape {tuple(x.shape)}")
  b, a = x.shape[:2]
  return x.reshape(b * a, *x.shape[2:])


def unflatten_ba(x: torch.Tensor, num_envs: int, num_agents: int) -> torch.Tensor:
  """Inverse of flatten_ba for env-major rows."""
  if x.ndim < 1 or x.shape[0] != num_envs * num_agents:
    raise ValueError(
      f"expected first dim {num_envs * num_agents}, got shape {tuple(x.shape)}"
    )
  return x.reshape(num_envs, num_agents, *x.shape[1:])


def row_indices(num_envs: int, num_agents: int, device: torch.device | str) -> dict[str, torch.Tensor]:
  """Static learner-row metadata for flattened [B,A] rows."""
  env = torch.arange(num_envs, device=device).repeat_interleave(num_agents)
  agent = torch.arange(num_agents, device=device).repeat(num_envs)
  return {"env_of_row": env, "agent_of_row": agent}
