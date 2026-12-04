"""Core tensor contracts for the GPU-native multi-agent PPO framework.

The framework deliberately keeps multi-agent semantics as tensor metadata instead of
Python object graphs.  The first version supports a fixed, homogeneous agent roster:
all agents have the same actor observation dimension, critic observation dimension,
and action dimension.  Heterogeneous agents can be added later by splitting storage
and learners by policy/role, but the fixed-roster schema already covers symmetric
combat/self-play.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class AgentSpec:
  """Fixed roster metadata for one multi-agent vectorized environment."""

  agent_ids: tuple[str, ...]
  actor_obs_dim: int
  critic_obs_dim: int
  action_dim: int

  @property
  def num_agents(self) -> int:
    return len(self.agent_ids)

  def __post_init__(self) -> None:
    if len(set(self.agent_ids)) != len(self.agent_ids):
      raise ValueError(f"duplicate agent ids: {self.agent_ids}")
    if not self.agent_ids:
      raise ValueError("agent roster must not be empty")
    for name, value in (
      ("actor_obs_dim", self.actor_obs_dim),
      ("critic_obs_dim", self.critic_obs_dim),
      ("action_dim", self.action_dim),
    ):
      if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class RewardChannelSpec:
  """One independently bootstrapped reward/critic channel."""

  name: str
  gamma: float = 0.99
  gae_lambda: float = 0.95


@dataclass
class MultiAgentStep:
  """One vectorized transition emitted by a fixed-roster multi-agent env.

  Shapes:
    B = number of physical vector env rows
    A = number of agents per row
    O = actor observation dim
    Z = critic observation dim

  ``next_obs`` is the observation used for the next action.  If the underlying row
  auto-reset, it is post-reset.  ``final_obs`` is always the post-transition
  observation before any reset.  Timeouts can therefore bootstrap from
  ``final_obs`` while the stream continues from ``next_obs``.
  """

  next_obs: torch.Tensor          # [B, A, O]
  next_critic_obs: torch.Tensor   # [B, A, Z]
  final_obs: torch.Tensor         # [B, A, O]
  final_critic_obs: torch.Tensor  # [B, A, Z]

  transition_valid: torch.Tensor  # bool [B, A]
  terminated: torch.Tensor        # bool [B, A], true terminal: no bootstrap
  truncated: torch.Tensor         # bool [B, A], artificial cutoff: bootstrap
  env_done: torch.Tensor          # bool [B]
  episode_id: torch.Tensor        # int64 [B, A], id of transition's episode

  evidence: dict[str, torch.Tensor] = field(default_factory=dict)
  info: dict[str, Any] = field(default_factory=dict)

  @property
  def num_envs(self) -> int:
    return int(self.next_obs.shape[0])

  @property
  def num_agents(self) -> int:
    return int(self.next_obs.shape[1])

  @property
  def boundary(self) -> torch.Tensor:
    """Whether the transition stream crosses an episode boundary after this step."""
    return self.terminated | self.truncated

  def validate(self, spec: AgentSpec) -> None:
    b_a = (self.num_envs, self.num_agents)
    expected = {
      "next_obs": (*b_a, spec.actor_obs_dim),
      "next_critic_obs": (*b_a, spec.critic_obs_dim),
      "final_obs": (*b_a, spec.actor_obs_dim),
      "final_critic_obs": (*b_a, spec.critic_obs_dim),
      "transition_valid": b_a,
      "terminated": b_a,
      "truncated": b_a,
      "env_done": (self.num_envs,),
      "episode_id": b_a,
    }
    actual = {
      "next_obs": tuple(self.next_obs.shape),
      "next_critic_obs": tuple(self.next_critic_obs.shape),
      "final_obs": tuple(self.final_obs.shape),
      "final_critic_obs": tuple(self.final_critic_obs.shape),
      "transition_valid": tuple(self.transition_valid.shape),
      "terminated": tuple(self.terminated.shape),
      "truncated": tuple(self.truncated.shape),
      "env_done": tuple(self.env_done.shape),
      "episode_id": tuple(self.episode_id.shape),
    }
    if actual != expected:
      raise ValueError(f"invalid MultiAgentStep shapes: expected={expected}, actual={actual}")


@dataclass
class MultiChannelRewardBatch:
  """Reward-composer output for one vectorized transition.

  ``bootstrap_mask`` controls whether the critic value at the post-transition state
  contributes to the TD residual.  It is normally zero for true termination and one
  for continuation/truncation, but remains per-channel so experiments can express
  channel-specific terminal semantics.

  ``actor_weight`` is a relative credit weight.  Before combination it is L1
  normalized across channels independently for every transition row.
  """

  rewards: torch.Tensor        # [C, B, A]
  active_mask: torch.Tensor    # bool [C, B, A]
  bootstrap_mask: torch.Tensor # float/bool [C, B, A]
  actor_weight: torch.Tensor   # [C, B, A]
  # Optional per-channel recurrence boundary.  False at transition t means no
  # future advantage leaks backward into t for that channel, even when the
  # physical episode continues.  This is the fixed-step analogue of legacy
  # trajectory cutting/trim_clip semantics.
  continue_mask: torch.Tensor | None = None   # optional bool/float [C, B, A]
  floor_weight: torch.Tensor | None = None    # optional [B, A], uncertainty-floor weight
  sample_weight: torch.Tensor | None = None   # optional [B, A], actor-loss importance
  context: dict[str, torch.Tensor] = field(default_factory=dict)

  def validate(self, num_envs: int, num_agents: int) -> None:
    shape = tuple(self.rewards.shape)
    if len(shape) != 3 or shape[1:] != (num_envs, num_agents):
      raise ValueError(f"rewards must be [C,B,A], got {shape}, B={num_envs}, A={num_agents}")
    for name, tensor in (
      ("active_mask", self.active_mask),
      ("bootstrap_mask", self.bootstrap_mask),
      ("actor_weight", self.actor_weight),
      ("continue_mask", self.continue_mask),
    ):
      if tensor is not None and tuple(tensor.shape) != shape:
        raise ValueError(f"{name} shape {tuple(tensor.shape)} != rewards shape {shape}")
    for name, tensor in (("floor_weight", self.floor_weight), ("sample_weight", self.sample_weight)):
      if tensor is not None and tuple(tensor.shape) != (num_envs, num_agents):
        raise ValueError(f"{name} shape {tuple(tensor.shape)} != {(num_envs, num_agents)}")


@dataclass
class ExperimentState:
  """Small control-plane state passed to reward composers each update."""

  update_index: int
  params: Mapping[str, Any] = field(default_factory=dict)
