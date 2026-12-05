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
  debug_nan: bool = False
  debug_dir: str | None = None
  debug_update_index: int = 0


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


def _finite_debug_stats(x: torch.Tensor) -> dict[str, float | int | bool]:
  finite = torch.isfinite(x)
  absx = x.detach().abs()
  finite_count = int(finite.sum().detach().cpu())
  return {
    "finite": bool(finite.all().detach().cpu()),
    "finite_count": finite_count,
    "numel": int(x.numel()),
    "nan_count": int(torch.isnan(x).sum().detach().cpu()),
    "inf_count": int(torch.isinf(x).sum().detach().cpu()),
    "maxabs": float(absx.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).max().detach().cpu()) if x.numel() else 0.0,
  }


class PPONanDebugger:
  """Opt-in numerical audit for reproducing rare PPO NaN failures.

  This path is intentionally outside normal training because finite checks and
  host-side scalar logging introduce synchronization overhead.  It records one
  JSON line per actor/critic minibatch and dumps the full update tensors when the
  first non-finite value is detected.
  """

  def __init__(self, cfg: PPOConfig, storage: TensorRolloutStorage):
    self.cfg = cfg
    self.storage = storage
    self.records: list[dict[str, object]] = []
    self.failed = False
    self._debug_file = None
    if cfg.debug_dir:
      import os
      os.makedirs(cfg.debug_dir, exist_ok=True)
      path = os.path.join(cfg.debug_dir, f"ppo_debug_u{cfg.debug_update_index:06d}.jsonl")
      self._debug_file = open(path, "w")

  def record(self, kind: str, epoch: int, minibatch: int, values: Mapping[str, object]) -> None:
    row: dict[str, object] = {
      "update": self.cfg.debug_update_index,
      "kind": kind,
      "epoch": epoch,
      "minibatch": minibatch,
      **values,
    }
    self.records.append(row)
    if self._debug_file is not None:
      import json
      self._debug_file.write(json.dumps(row, sort_keys=True) + "\n")
      self._debug_file.flush()

  def fail(self, stage: str, details: Mapping[str, object]) -> None:
    self.failed = True
    payload = {
      "stage": stage,
      "update": self.cfg.debug_update_index,
      **details,
    }
    dump_path = None
    if self.cfg.debug_dir:
      import json
      import os
      dump_path = os.path.join(
        self.cfg.debug_dir,
        f"nan_dump_u{self.cfg.debug_update_index:06d}_{stage}.pt",
      )
      torch.save(
        {
          "payload": payload,
          "storage": {
            "obs": self.storage.obs.detach().cpu(),
            "critic_obs": self.storage.critic_obs.detach().cpu(),
            "actions": self.storage.actions.detach().cpu(),
            "log_probs": self.storage.log_probs.detach().cpu(),
            "values": self.storage.values.detach().cpu(),
            "next_values": self.storage.next_values.detach().cpu(),
            "rewards": self.storage.rewards.detach().cpu(),
            "active_mask": self.storage.active_mask.detach().cpu(),
            "bootstrap_mask": self.storage.bootstrap_mask.detach().cpu(),
            "transition_valid": self.storage.transition_valid.detach().cpu(),
            "terminated": self.storage.terminated.detach().cpu(),
            "truncated": self.storage.truncated.detach().cpu(),
          },
        },
        dump_path,
      )
      json_path = os.path.join(
        self.cfg.debug_dir,
        f"nan_dump_u{self.cfg.debug_update_index:06d}_{stage}.json",
      )
      with open(json_path, "w") as f:
        json.dump({**payload, "tensor_dump": dump_path}, f, indent=2)
    if self._debug_file is not None and not self._debug_file.closed:
      self._debug_file.close()
    raise FloatingPointError(f"non-finite PPO value at {stage}: {dict(details)}; dump={dump_path}")

  def check_tensor(self, stage: str, name: str, x: torch.Tensor) -> None:
    if not bool(torch.isfinite(x).all().detach().cpu()):
      self.fail(stage, {"tensor": name, **_finite_debug_stats(x)})

  def write_jsonl(self) -> None:
    if self._debug_file is not None and not self._debug_file.closed:
      self._debug_file.close()


def _module_finite_stats(module: nn.Module) -> dict[str, object]:
  bad: list[str] = []
  maxabs = 0.0
  norm_sq = 0.0
  for name, param in module.named_parameters():
    if not bool(torch.isfinite(param).all().detach().cpu()):
      bad.append(name)
    if param.numel():
      maxabs = max(maxabs, float(param.detach().abs().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).max().cpu()))
      norm_sq += float(param.detach().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).square().sum().cpu())
  return {"bad_params": bad, "param_maxabs": maxabs, "param_norm": norm_sq ** 0.5, "finite": not bad}


def _grad_finite_stats(module: nn.Module) -> dict[str, object]:
  bad: list[str] = []
  maxabs = 0.0
  norm_sq = 0.0
  for name, param in module.named_parameters():
    if param.grad is None:
      continue
    grad = param.grad.detach()
    if not bool(torch.isfinite(grad).all().cpu()):
      bad.append(name)
    clean = grad.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if grad.numel():
      maxabs = max(maxabs, float(clean.abs().max().cpu()))
      norm_sq += float(clean.square().sum().cpu())
  return {"bad_grads": bad, "grad_maxabs": maxabs, "grad_norm_clean": norm_sq ** 0.5, "finite": not bad}


def _actor_logstd_stats(actor: nn.Module) -> dict[str, float]:
  base = getattr(actor, "actor", actor)
  log_std = getattr(base, "log_std", None)
  if not torch.is_tensor(log_std):
    return {}
  value = log_std.detach()
  return {
    "logstd_min": float(value.min().cpu()),
    "logstd_max": float(value.max().cpu()),
    "logstd_mean": float(value.mean().cpu()),
    "action_std_min": float(value.exp().min().cpu()),
    "action_std_max": float(value.exp().max().cpu()),
  }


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

  debugger = PPONanDebugger(cfg, storage) if cfg.debug_nan else None
  if debugger is not None:
    for name, tensor in (
      ("obs", flat_obs),
      ("critic_obs", flat_critic_obs),
      ("actions", flat_actions),
      ("old_logp", flat_old_logp),
      ("adv", flat_adv),
      ("returns", flat_returns),
      ("old_values", flat_old_values),
    ):
      debugger.check_tensor("update_inputs", name, tensor)
    if not _module_finite_stats(actor)["finite"]:
      debugger.fail("update_inputs", {"tensor": "actor_parameters", **_module_finite_stats(actor)})

  num_samples = flat_obs.shape[0]
  stats_acc: dict[str, tuple[torch.Tensor, int]] = {}
  num_actor_epochs_done = 0
  stop_early = False

  for _epoch in range(cfg.num_epochs):
    permutation = torch.randperm(num_samples, device=flat_obs.device)
    for mb_index, mb in enumerate(torch.tensor_split(permutation, cfg.num_minibatches)):
      if debugger is not None:
        debugger.check_tensor("actor_before_eval", "obs_mb", flat_obs[mb])
        debugger.check_tensor("actor_before_eval", "actions_mb", flat_actions[mb])
      actor_out = actor.evaluate(flat_obs[mb], flat_actions[mb])
      logratio = actor_out.log_probs - flat_old_logp[mb]
      ratio = torch.exp(logratio)
      if debugger is not None:
        debugger.check_tensor("actor_after_eval", "mean", actor_out.mean)
        debugger.check_tensor("actor_after_eval", "new_logp", actor_out.log_probs)
        debugger.check_tensor("actor_ratio", "ratio", ratio)
      adv = flat_adv[mb]
      surr1 = ratio * adv
      surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
      objective = torch.minimum(surr1, surr2)
      if cfg.dual_clip_c is not None:
        objective = torch.where(adv < 0.0, torch.maximum(objective, cfg.dual_clip_c * adv), objective)
      policy_loss = -objective
      entropy_bonus = -cfg.entropy_coef * actor_out.entropy
      surrogate_terms = policy_loss + entropy_bonus
      surrogate_loss = weighted_masked_mean(surrogate_terms, flat_train_mask[mb], flat_sample_weight[mb])
      actor_loss = surrogate_loss
      bound_loss = torch.zeros((), device=flat_obs.device)
      if cfg.action_bound_weight != 0.0:
        violation_min = torch.clamp_max(actor_out.mean + 1.0, 0.0)
        violation_max = torch.clamp_min(actor_out.mean - 1.0, 0.0)
        bound_violation = violation_min.square().sum(dim=-1) + violation_max.square().sum(dim=-1)
        bound_loss = weighted_masked_mean(bound_violation, flat_train_mask[mb], flat_sample_weight[mb])
        actor_loss = actor_loss + cfg.action_bound_weight * bound_loss
      if cfg.uncertainty_floor_coef != 0.0 and cfg.uncertainty_floor > 0.0:
        floor_penalty = torch.relu(cfg.uncertainty_floor - actor_out.uncertainty).square() * flat_floor[mb]
        actor_loss = actor_loss + cfg.uncertainty_floor_coef * masked_mean(floor_penalty, flat_train_mask[mb])

      if debugger is not None:
        debugger.check_tensor("actor_before_backward", "actor_loss", actor_loss)
      actor_opt.zero_grad(set_to_none=True)
      actor_loss.backward()
      if debugger is not None:
        ginfo = _grad_finite_stats(actor)
        if not ginfo["finite"]:
          debugger.fail("actor_after_backward", ginfo)
      actor_grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm) if cfg.max_grad_norm > 0 else torch.nn.utils.parameters_to_vector([p.grad for p in actor.parameters() if p.grad is not None]).norm()
      actor_opt.step()
      if debugger is not None:
        pinfo = _module_finite_stats(actor)
        if not pinfo["finite"]:
          debugger.fail("actor_after_step", pinfo)
        debugger.record("actor", _epoch, mb_index, {
          "actor_loss": float(actor_loss.detach().cpu()),
          "grad_norm": float(actor_grad_norm.detach().cpu()),
          "mean_maxabs": float(actor_out.mean.detach().abs().max().cpu()),
          "logratio_min": float(logratio.detach().min().cpu()),
          "logratio_max": float(logratio.detach().max().cpu()),
          "ratio_max": float(ratio.detach().nan_to_num(neginf=0.0, posinf=0.0, nan=0.0).max().cpu()),
          "ratio_inf_count": int(torch.isinf(ratio).sum().detach().cpu()),
          "adv_maxabs": float(adv.detach().abs().max().cpu()),
          "surrogate_loss": float(surrogate_loss.detach().cpu()),
          "bound_loss": float(bound_loss.detach().cpu()),
          "logratio_pos_frac": float((logratio.detach() > 0.0).to(torch.float32).mean().cpu()),
          "logratio_abs_mean": float(logratio.detach().abs().mean().cpu()),
          **_actor_logstd_stats(actor),
          **_module_finite_stats(actor),
        })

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
    for mb_index, mb in enumerate(torch.tensor_split(permutation, cfg.critic_num_minibatches or cfg.num_minibatches)):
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

      if debugger is not None:
        debugger.check_tensor("critic_before_backward", "critic_loss", critic_loss_total)
      critic_opt.zero_grad(set_to_none=True)
      critic_loss_total.backward()
      if debugger is not None:
        bad_critic_grads = []
        critic_grad_maxabs = 0.0
        for critic_name, critic in critics.items():
          ginfo = _grad_finite_stats(critic)
          critic_grad_maxabs = max(critic_grad_maxabs, float(ginfo["grad_maxabs"]))
          bad_critic_grads.extend(f"{critic_name}.{x}" for x in ginfo["bad_grads"])
        if bad_critic_grads:
          debugger.fail("critic_after_backward", {"bad_grads": bad_critic_grads})
      critic_grad_norm = nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm) if cfg.max_grad_norm > 0 else torch.nn.utils.parameters_to_vector([p.grad for p in critic_params if p.grad is not None]).norm()
      critic_opt.step()
      if debugger is not None:
        bad_critic_params = []
        critic_param_norm = 0.0
        for critic_name, critic in critics.items():
          pinfo = _module_finite_stats(critic)
          critic_param_norm += float(pinfo["param_norm"]) ** 2
          bad_critic_params.extend(f"{critic_name}.{x}" for x in pinfo["bad_params"])
        if bad_critic_params:
          debugger.fail("critic_after_step", {"bad_params": bad_critic_params})
        debugger.record("critic", _epoch, mb_index, {
          "critic_loss": float(critic_loss_total.detach().cpu()),
          "grad_norm": float(critic_grad_norm.detach().cpu()),
          "target_maxabs": float(flat_returns[:, mb].detach().abs().max().cpu()),
          "param_norm": critic_param_norm ** 0.5,
        })
      _accumulate(stats_acc, {
        "critic_loss": critic_loss_total,
        "critic_grad_norm": critic_grad_norm,
      })

  if debugger is not None:
    debugger.write_jsonl()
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
