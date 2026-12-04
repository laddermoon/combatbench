"""Low-frequency semantic export plane.

This module intentionally performs Python iteration and D2H copies.  It is for
debugging, viewers, evaluation and future dumpkit integration — never for the PPO
hot path.  Training consumes fixed tensors; semantic episodes are reconstructed
only when explicitly requested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from .storage import TensorRolloutStorage


@dataclass
class EpisodeSegment:
  """A contiguous fixed-roster episode segment for one env-row/agent pair."""

  env_id: int
  agent_id: int
  episode_id: int
  start_step: int
  end_step: int  # exclusive in chunk coordinates
  obs: torch.Tensor
  critic_obs: torch.Tensor
  actions: torch.Tensor
  log_probs: torch.Tensor
  rewards: dict[str, torch.Tensor]
  active_mask: dict[str, torch.Tensor]
  actor_weight: dict[str, torch.Tensor]
  transition_valid: torch.Tensor
  terminated: torch.Tensor
  truncated: torch.Tensor
  trainable_mask: torch.Tensor
  policy_id: torch.Tensor
  # Effective recurrence boundary actually consumed by GAE.  This already
  # combines physical episode continuation with per-channel logical completion.
  continue_mask: dict[str, torch.Tensor] = field(default_factory=dict)
  stream_continue: torch.Tensor | None = None
  sampling_context: dict[str, torch.Tensor] = field(default_factory=dict)


def export_episode_segments(
  storage: TensorRolloutStorage,
  channel_names: Sequence[str],
) -> list[EpisodeSegment]:
  """Reconstruct semantic per-agent episode segments from one tensor chunk.

  Segments are chunk-local: an episode that continues beyond the chunk appears as
  a segment ending at the chunk boundary, and an episode started before the chunk
  appears as a segment starting at zero.  This is sufficient for debugging and is
  the correct low-frequency counterpart of stream-based training.
  """
  storage.check_complete()
  schema = storage.schema
  if len(channel_names) != schema.num_channels:
    raise ValueError("channel_names length must match storage channels")
  episode_cpu = storage.episode_id.cpu()
  segments: list[EpisodeSegment] = []

  for env_id in range(schema.num_envs):
    for agent_id in range(schema.num_agents):
      row = env_id * schema.num_agents + agent_id
      ids = episode_cpu[:, row]
      split_points = [0]
      for t in range(1, schema.num_steps):
        if int(ids[t]) != int(ids[t - 1]):
          split_points.append(t)
      split_points.append(schema.num_steps)

      for start, end in zip(split_points[:-1], split_points[1:]):
        if start == end:
          continue
        ep_id = int(ids[start])
        rewards = {
          name: storage.rewards[ch, start:end, row].cpu().clone()
          for ch, name in enumerate(channel_names)
        }
        active = {
          name: storage.active_mask[ch, start:end, row].cpu().clone()
          for ch, name in enumerate(channel_names)
        }
        weights = {
          name: storage.actor_weight[ch, start:end, row].cpu().clone()
          for ch, name in enumerate(channel_names)
        }
        continues = {
          name: storage.channel_continue_mask[ch, start:end, row].cpu().clone()
          for ch, name in enumerate(channel_names)
        }
        ctx = {
          name: value[start:end, row].cpu().clone()
          for name, value in storage.sampling_context.items()
        }
        segments.append(EpisodeSegment(
          env_id=env_id,
          agent_id=agent_id,
          episode_id=ep_id,
          start_step=start,
          end_step=end,
          obs=storage.obs[start:end, row].cpu().clone(),
          critic_obs=storage.critic_obs[start:end, row].cpu().clone(),
          actions=storage.actions[start:end, row].cpu().clone(),
          log_probs=storage.log_probs[start:end, row].cpu().clone(),
          rewards=rewards,
          active_mask=active,
          actor_weight=weights,
          transition_valid=storage.transition_valid[start:end, row].cpu().clone(),
          terminated=storage.terminated[start:end, row].cpu().clone(),
          truncated=storage.truncated[start:end, row].cpu().clone(),
          trainable_mask=storage.trainable_mask[start:end, row].cpu().clone(),
          policy_id=storage.policy_id[start:end, row].cpu().clone(),
          continue_mask=continues,
          stream_continue=storage.continue_mask[start:end, row].cpu().clone(),
          sampling_context=ctx,
        ))
  return segments
