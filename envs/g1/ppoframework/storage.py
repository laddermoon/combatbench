"""Fixed-shape GPU rollout storage aligned with RSL-style vectorized learners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from .envs import flatten_ba
from .types import MultiAgentStep, MultiChannelRewardBatch


@dataclass(frozen=True)
class StorageSchema:
  num_steps: int
  num_envs: int
  num_agents: int
  num_channels: int
  actor_obs_dim: int
  critic_obs_dim: int
  action_dim: int

  @property
  def num_rows(self) -> int:
    return self.num_envs * self.num_agents


class TensorRolloutStorage:
  """Preallocated [T,N] transition storage with per-channel [C,T,N] tensors."""

  def __init__(self, schema: StorageSchema, device: torch.device | str) -> None:
    self.schema = schema
    self.device = torch.device(device)
    t, n, c = schema.num_steps, schema.num_rows, schema.num_channels
    f32 = dict(dtype=torch.float32, device=self.device)
    boolean = dict(dtype=torch.bool, device=self.device)

    self.obs = torch.zeros(t, n, schema.actor_obs_dim, **f32)
    self.critic_obs = torch.zeros(t, n, schema.critic_obs_dim, **f32)
    self.actions = torch.zeros(t, n, schema.action_dim, **f32)
    self.log_probs = torch.zeros(t, n, **f32)

    self.values = torch.zeros(c, t, n, **f32)
    self.next_values = torch.zeros(c, t, n, **f32)
    self.rewards = torch.zeros(c, t, n, **f32)
    self.active_mask = torch.zeros(c, t, n, **boolean)
    self.bootstrap_mask = torch.zeros(c, t, n, **f32)
    self.actor_weight = torch.zeros(c, t, n, **f32)
    self.channel_continue_mask = torch.zeros(c, t, n, **f32)

    self.transition_valid = torch.zeros(t, n, **boolean)
    self.trainable_mask = torch.zeros(t, n, **boolean)
    self.terminated = torch.zeros(t, n, **boolean)
    self.truncated = torch.zeros(t, n, **boolean)
    self.continue_mask = torch.zeros(t, n, **boolean)
    self.policy_id = torch.zeros(t, n, dtype=torch.int64, device=self.device)
    self.floor_weight = torch.ones(t, n, **f32)
    self.sample_weight = torch.ones(t, n, **f32)
    self.episode_id = torch.zeros(t, n, dtype=torch.int64, device=self.device)
    self.sampling_context: dict[str, torch.Tensor] = {}
    self.num_writes = 0

  def write(
    self,
    t: int,
    obs: torch.Tensor,
    critic_obs: torch.Tensor,
    actions: torch.Tensor,
    log_probs: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    step: MultiAgentStep,
    rewards: MultiChannelRewardBatch,
    trainable_mask: torch.Tensor,
    policy_ids: torch.Tensor,
  ) -> None:
    """Write one vectorized transition.

    ``values`` and ``next_values`` are [C,B,A].  All other unflattened inputs use
    [B,A,...].  No CPU synchronization or Python per-row materialization occurs here.
    """
    if not (0 <= t < self.schema.num_steps):
      raise IndexError(f"t={t} outside [0,{self.schema.num_steps})")
    if tuple(values.shape) != tuple(next_values.shape):
      raise ValueError("values and next_values must have identical [C,B,A] shapes")
    rewards.validate(step.num_envs, step.num_agents)

    self.obs[t].copy_(flatten_ba(obs))
    self.critic_obs[t].copy_(flatten_ba(critic_obs))
    self.actions[t].copy_(flatten_ba(actions))
    self.log_probs[t].copy_(flatten_ba(log_probs))

    c, b, a = values.shape
    self.values[:, t].copy_(values.reshape(c, b * a))
    self.next_values[:, t].copy_(next_values.reshape(c, b * a))
    self.rewards[:, t].copy_(rewards.rewards.reshape(c, b * a))
    self.active_mask[:, t].copy_(rewards.active_mask.reshape(c, b * a))
    self.bootstrap_mask[:, t].copy_(rewards.bootstrap_mask.reshape(c, b * a).to(torch.float32))
    self.actor_weight[:, t].copy_(rewards.actor_weight.reshape(c, b * a))

    self.transition_valid[t].copy_(flatten_ba(step.transition_valid))
    self.trainable_mask[t].copy_(flatten_ba(trainable_mask))
    self.terminated[t].copy_(flatten_ba(step.terminated))
    self.truncated[t].copy_(flatten_ba(step.truncated))
    self.policy_id[t].copy_(flatten_ba(policy_ids))
    # Even when only one agent is marked terminal, a row-level env reset cuts the
    # stream for every agent in that physical row.  A composer may additionally cut
    # recurrence independently for each channel (for example when a command or skill
    # logically completes while the physical episode continues).  Physical episode
    # boundaries always win over composer continuation.
    stream_continues = (~step.boundary) & (~step.env_done.unsqueeze(1))
    self.continue_mask[t].copy_(flatten_ba(stream_continues))
    if rewards.continue_mask is None:
      composer_continues = torch.ones_like(rewards.rewards, dtype=torch.float32)
    else:
      composer_continues = rewards.continue_mask.to(torch.float32)
    physical = stream_continues.to(torch.float32).unsqueeze(0).expand_as(composer_continues)
    self.channel_continue_mask[:, t].copy_((composer_continues * physical).reshape(c, b * a))
    self.episode_id[t].copy_(flatten_ba(step.episode_id))
    if rewards.floor_weight is not None:
      self.floor_weight[t].copy_(flatten_ba(rewards.floor_weight))
    if rewards.sample_weight is not None:
      self.sample_weight[t].copy_(flatten_ba(rewards.sample_weight))
    for key, value in rewards.context.items():
      flat = flatten_ba(value)
      if key not in self.sampling_context:
        self.sampling_context[key] = torch.zeros(
          self.schema.num_steps, self.schema.num_rows, *flat.shape[1:],
          dtype=flat.dtype,
          device=flat.device,
        )
      self.sampling_context[key][t].copy_(flat)
    self.num_writes = max(self.num_writes, t + 1)

  def check_complete(self) -> None:
    if self.num_writes != self.schema.num_steps:
      raise RuntimeError(f"incomplete storage: wrote {self.num_writes}/{self.schema.num_steps} steps")

  def flat(self, x: torch.Tensor) -> torch.Tensor:
    """Flatten [T,N,...] or [C,T,N,...] batch dimensions for minibatching."""
    self.check_complete()
    if x.shape[:2] == (self.schema.num_steps, self.schema.num_rows):
      return x.reshape(self.schema.num_steps * self.schema.num_rows, *x.shape[2:])
    if x.shape[1:3] == (self.schema.num_steps, self.schema.num_rows):
      return x.reshape(x.shape[0], self.schema.num_steps * self.schema.num_rows, *x.shape[3:])
    raise ValueError(f"tensor shape {tuple(x.shape)} does not match storage schema")

  def channel_names(self, channels: Iterable[str]) -> tuple[str, ...]:
    return tuple(channels)
