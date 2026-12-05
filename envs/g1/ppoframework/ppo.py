"""PPO update for fixed-shape multi-agent multi-critic rollout storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import nn

from .gae import (
  combine_advantages,
  compute_multichannel_gae,
  explained_variance,
  masked_mean_std,
  normalize_advantages,
)
from .models import GaussianActor
from .storage import TensorRolloutStorage
from .types import RewardChannelSpec


@dataclass(frozen=True)
class PPOConfig:
  learning_rate: float = 3e-4
  critic_learning_rate: float | None = None
  num_epochs: int = 5
  num_minibatches: int = 4
  clip_eps: float = 0.2
  value_clip_eps: float | None = 0.2
  entropy_coef: float = 0.0
  max_grad_norm: float = 1.0
  target_kl: float | None = 0.02
  dual_clip_c: float | None = None
  advantage_normalization: str = "zscore"
  normalize_combined_advantage: bool = False
  adv_winsorize_sigma: float = 0.0
  use_confidence_weighting: bool = True
  winsorize_quantile: float | None = None
  uncertainty_floor: float = 0.0
  uncertainty_floor_coef: float = 0.0
  optimizer_type: str = "adam"
  sgd_momentum: float = 0.9
  critic_num_epochs: int | None = None
  critic_num_minibatches: int | None = None
  adv_clip: float | None = None
  action_bound_weight: float = 0.0


@torch.no_grad()
def compute_training_targets(
  storage: TensorRolloutStorage,
  reward_channels: Sequence[RewardChannelSpec],
  cfg: PPOConfig,
) -> dict[str, torch.Tensor]:
  """Compute GAE, per-channel normalization, confidence and combined advantages."""
  storage.check_complete()
  c = len(reward_channels)
  device = storage.device
  gammas = torch.tensor([ch.gamma for ch in reward_channels], dtype=torch.float32, device=device)
  lambdas = torch.tensor([ch.gae_lambda for ch in reward_channels], dtype=torch.float32, device=device)
  if c != storage.schema.num_channels:
    raise ValueError(f"expected {storage.schema.num_channels} reward channels, got {c}")

  advantages, returns = compute_multichannel_gae(
    values=storage.values,
    next_values=storage.next_values,
    rewards=storage.rewards,
    bootstrap_mask=storage.bootstrap_mask,
    continue_mask=storage.channel_continue_mask,
    gammas=gammas,
    gae_lambdas=lambdas,
  )
  # Legacy semantics: normalization statistics use only frames that can
  # actually contribute to the actor gradient (active and nonzero actor weight).
  normalization_mask = storage.active_mask & (storage.actor_weight.abs() > 0.0)
  normalized = normalize_advantages(
    advantages,
    normalization_mask,
    method=cfg.advantage_normalization,  # type: ignore[arg-type]
  )

  ev = torch.stack([
    explained_variance(returns[ch], storage.values[ch], storage.active_mask[ch])
    for ch in range(c)
  ])
  # Legacy semantics: poorly fit critics get lower influence.  Negative EV is
  # clipped because it is worse than a constant predictor rather than a negative
  # weight on the reward intent.
  confidence = ev.clamp(0.0, 1.0).sqrt().view(c, 1, 1).expand_as(advantages) if cfg.use_confidence_weighting else torch.ones_like(advantages)
  combined = combine_advantages(
    normalized,
    actor_weight=storage.actor_weight,
    active_mask=storage.active_mask,
    confidence=confidence,
    winsorize_quantile=cfg.winsorize_quantile,
  )
  if cfg.adv_winsorize_sigma > 0.0:
    combined = combined.clamp(-cfg.adv_winsorize_sigma, cfg.adv_winsorize_sigma)
  train_mask = storage.active_mask.any(dim=0) & storage.transition_valid & storage.trainable_mask
  if cfg.normalize_combined_advantage:
    mean, std = masked_mean_std(combined, train_mask)
    combined = torch.where(train_mask, (combined - mean) / (std + 1e-8), torch.zeros_like(combined))
  if cfg.adv_clip is not None:
    combined = combined.clamp(-cfg.adv_clip, cfg.adv_clip)

  return {
    "advantages": advantages,
    "normalized_advantages": normalized,
    "returns": returns,
    "combined_advantages": combined,
    "train_mask": train_mask,
    "explained_variance": ev,
    "confidence": confidence,
  }


def masked_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  m = mask.to(loss.dtype)
  return (loss * m).sum() / m.sum().clamp_min(1.0)


def weighted_masked_mean(loss: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
  w = mask.to(loss.dtype) * weight.to(loss.dtype)
  return (loss * w).sum() / w.sum().clamp_min(1e-8)


def approx_kl_k3(old_logp: torch.Tensor, new_logp: torch.Tensor) -> torch.Tensor:
  """Non-negative KL approximation exp(logratio)-1-logratio."""
  logratio = new_logp - old_logp
  return torch.exp(logratio) - 1.0 - logratio


def ppo_update(
  storage: TensorRolloutStorage,
  actor: GaussianActor,
  critics: Mapping[str, nn.Module],
  reward_channels: Sequence[RewardChannelSpec],
  cfg: PPOConfig,
  actor_optimizer: torch.optim.Optimizer | None = None,
  critic_optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
  """Run one PPO update and return host-side scalar diagnostics.

  Batch math is tensorized.  Target-KL early stopping still uses a low-frequency
  host branch inside the update; diagnostic tensors are accumulated on-device and
  converted to host scalars only when final stats are returned.
  """
  storage.check_complete()
  channel_names = tuple(ch.name for ch in reward_channels)
  if tuple(critics.keys()) != channel_names:
    raise ValueError(f"critics keys {tuple(critics.keys())} must equal channel names {channel_names}")

  targets = compute_training_targets(storage, reward_channels, cfg)
  actor_lr = cfg.learning_rate
  critic_lr = cfg.critic_learning_rate or cfg.learning_rate
  critic_params = [p for critic in critics.values() for p in critic.parameters()]
  actor_opt = actor_optimizer or torch.optim.Adam(actor.parameters(), lr=actor_lr)
  critic_opt = critic_optimizer or torch.optim.Adam(critic_params, lr=critic_lr)

  flat_obs = storage.flat(storage.obs)
  flat_critic_obs = storage.flat(storage.critic_obs)
  flat_actions = storage.flat(storage.actions)
  flat_old_logp = storage.flat(storage.log_probs)
  flat_adv = storage.flat(targets["combined_advantages"])
  flat_train_mask = storage.flat(targets["train_mask"])
  flat_floor = storage.flat(storage.floor_weight)
  flat_sample_weight = storage.flat(storage.sample_weight)
  # Legacy sample-weight normalization: average effective weight over trainable
  # frames is one, so changing sparsity does not silently rescale actor LR.
  train_weight = flat_sample_weight * flat_train_mask.to(flat_sample_weight.dtype)
  mean_train_weight = train_weight.sum() / flat_train_mask.to(flat_sample_weight.dtype).sum().clamp_min(1.0)
  flat_sample_weight = flat_sample_weight / mean_train_weight.clamp_min(1e-8)

  flat_returns = storage.flat(targets["returns"])
  flat_old_values = storage.flat(storage.values)
  flat_active = storage.flat(storage.active_mask)

  num_samples = flat_obs.shape[0]
  stats_acc: dict[str, tuple[torch.Tensor, int]] = {}
  num_actor_epochs_done = 0
  stop_early = False

  for _epoch in range(cfg.num_epochs):
    permutation = torch.randperm(num_samples, device=flat_obs.device)
    for mb in torch.tensor_split(permutation, cfg.num_minibatches):
      actor_out = actor.evaluate(flat_obs[mb], flat_actions[mb])
      ratio = torch.exp(actor_out.log_probs - flat_old_logp[mb])
      adv = flat_adv[mb]
      surr1 = ratio * adv
      surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
      objective = torch.minimum(surr1, surr2)
      if cfg.dual_clip_c is not None:
        objective = torch.where(adv < 0.0, torch.maximum(objective, cfg.dual_clip_c * adv), objective)
      policy_loss = -objective
      entropy_bonus = -cfg.entropy_coef * actor_out.entropy
      surrogate_terms = policy_loss + entropy_bonus
      actor_loss = weighted_masked_mean(surrogate_terms, flat_train_mask[mb], flat_sample_weight[mb])
      if cfg.action_bound_weight != 0.0:
        violation_min = torch.clamp_max(actor_out.mean + 1.0, 0.0)
        violation_max = torch.clamp_min(actor_out.mean - 1.0, 0.0)
        bound_violation = violation_min.square().sum(dim=-1) + violation_max.square().sum(dim=-1)
        bound_loss = weighted_masked_mean(bound_violation, flat_train_mask[mb], flat_sample_weight[mb])
        actor_loss = actor_loss + cfg.action_bound_weight * bound_loss
      if cfg.uncertainty_floor_coef != 0.0 and cfg.uncertainty_floor > 0.0:
        floor_penalty = torch.relu(cfg.uncertainty_floor - actor_out.uncertainty).square() * flat_floor[mb]
        actor_loss = actor_loss + cfg.uncertainty_floor_coef * masked_mean(floor_penalty, flat_train_mask[mb])

      actor_opt.zero_grad(set_to_none=True)
      actor_loss.backward()
      actor_grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm) if cfg.max_grad_norm > 0 else torch.nn.utils.parameters_to_vector([p.grad for p in actor.parameters() if p.grad is not None]).norm()
      actor_opt.step()

      kl = masked_mean(approx_kl_k3(flat_old_logp[mb], actor_out.log_probs), flat_train_mask[mb])
      clipfrac = ((ratio - 1.0).abs() > cfg.clip_eps).to(torch.float32)
      clipfrac = masked_mean(clipfrac, flat_train_mask[mb])
      entropy = masked_mean(actor_out.entropy, flat_train_mask[mb])
      _accumulate(stats_acc, {
        "actor_loss": actor_loss,
        "approx_kl": kl,
        "clipfrac": clipfrac,
        "entropy": entropy,
        "actor_grad_norm": actor_grad_norm,
      })

      # Recompute only diagnostics after the step; detach is intentional.
      if cfg.target_kl is not None and bool((kl.detach() > cfg.target_kl).item()):
        stop_early = True
        break
    num_actor_epochs_done += 1
    if stop_early:
      break

  # Critics are intentionally optimized independently of the actor confidence
  # combination.  Every channel learns its own masked return regression.
  critic_epochs = cfg.critic_num_epochs or cfg.num_epochs
  for _epoch in range(critic_epochs):
    permutation = torch.randperm(num_samples, device=flat_obs.device)
    for mb in torch.tensor_split(permutation, cfg.critic_num_minibatches or cfg.num_minibatches):
      critic_loss_total = torch.zeros((), device=flat_obs.device)
      for ch_idx, name in enumerate(channel_names):
        pred = critics[name](flat_critic_obs[mb])
        target = flat_returns[ch_idx][mb]
        old = flat_old_values[ch_idx][mb]
        unclipped = (pred - target).square()
        if cfg.value_clip_eps is not None:
          clipped_pred = old + (pred - old).clamp(-cfg.value_clip_eps, cfg.value_clip_eps)
          value_loss = torch.maximum(unclipped, (clipped_pred - target).square())
        else:
          value_loss = unclipped
        critic_loss_total = critic_loss_total + masked_mean(value_loss, flat_active[ch_idx][mb])
      critic_loss_total = critic_loss_total / max(1, len(channel_names))

      critic_opt.zero_grad(set_to_none=True)
      critic_loss_total.backward()
      critic_grad_norm = nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm) if cfg.max_grad_norm > 0 else torch.nn.utils.parameters_to_vector([p.grad for p in critic_params if p.grad is not None]).norm()
      critic_opt.step()
      _accumulate(stats_acc, {
        "critic_loss": critic_loss_total,
        "critic_grad_norm": critic_grad_norm,
      })

  ev = targets["explained_variance"].detach().cpu()
  final: dict[str, float] = {
    key: float((value / count).detach().cpu())
    for key, (value, count) in stats_acc.items()
  }
  for idx, name in enumerate(channel_names):
    final[f"ev/{name}"] = float(ev[idx])
  final["actor_epochs"] = float(num_actor_epochs_done)
  final["target_kl_hit"] = float(stop_early)
  final["mean_reward"] = float(storage.rewards.sum(dim=0).mean().detach().cpu())
  return final


def _accumulate(acc: dict[str, tuple[torch.Tensor, int]], values: Mapping[str, torch.Tensor]) -> None:
  for key, value in values.items():
    detached = value.detach().to(torch.float32)
    old_value, old_count = acc.get(key, (torch.zeros_like(detached), 0))
    acc[key] = (old_value + detached, old_count + 1)
