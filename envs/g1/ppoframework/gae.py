"""Vectorized multi-channel GAE and advantage composition."""

from __future__ import annotations

import math
from typing import Literal

import torch


def compute_multichannel_gae(
  values: torch.Tensor,
  next_values: torch.Tensor,
  rewards: torch.Tensor,
  bootstrap_mask: torch.Tensor,
  continue_mask: torch.Tensor,
  gammas: torch.Tensor,
  gae_lambdas: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Compute independent GAE for every reward channel.

  Args:
    values/next_values/rewards/bootstrap_mask/continue_mask: [C,T,N]
    continue_mask is false when the logical stream for that channel crosses an
    episode/task boundary after the transition.  It can be stricter than the
    physical environment boundary because individual reward channels may define
    their own terminal/recurrence semantics.
    gammas/gae_lambdas: [C]

  Returns:
    advantages, returns, both [C,T,N].  The backward loop is over chunk time only;
    all env-agent rows and channels are vectorized tensor operations.
  """
  if values.shape != next_values.shape or values.shape != rewards.shape:
    raise ValueError("values, next_values and rewards must all be [C,T,N]")
  c, t_steps, n = values.shape
  if tuple(continue_mask.shape) != (c, t_steps, n):
    raise ValueError(f"continue_mask must be [C,T,N]={(c, t_steps, n)}, got {tuple(continue_mask.shape)}")
  if tuple(gammas.shape) != (c,) or tuple(gae_lambdas.shape) != (c,):
    raise ValueError("gammas and gae_lambdas must be [C]")

  gamma_cn = gammas.view(c, 1)
  lam_cn = gae_lambdas.view(c, 1)
  cont = continue_mask.to(values.dtype)
  boot = bootstrap_mask.to(values.dtype)

  advantages = torch.zeros_like(values)
  next_adv = torch.zeros(c, n, dtype=values.dtype, device=values.device)
  # next_values[t] is the value at the actual post-transition state.  For a true
  # terminal boundary bootstrap_mask is zero; for truncation it remains one.  The
  # recurrence itself is cut by continue_mask, so no value leaks across episodes.
  for t in reversed(range(t_steps)):
    delta = rewards[:, t] + gamma_cn * next_values[:, t] * boot[:, t] - values[:, t]
    next_adv = delta + gamma_cn * lam_cn * cont[:, t] * next_adv
    advantages[:, t] = next_adv
  returns = advantages + values
  return advantages, returns


def masked_mean_std(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Mean/std over all elements selected by mask, without host synchronization."""
  m = mask.to(x.dtype)
  count = m.sum().clamp_min(1.0)
  mean = (x * m).sum() / count
  var = ((x - mean).square() * m).sum() / count
  return mean, var.clamp_min(1e-12).sqrt()


def normalize_advantages(
  advantages: torch.Tensor,
  active_mask: torch.Tensor,
  method: Literal["zscore", "std", "none"] = "zscore",
  eps: float = 1e-8,
) -> torch.Tensor:
  """Normalize each channel independently using only active samples."""
  c = advantages.shape[0]
  out = torch.zeros_like(advantages)
  for channel in range(c):
    mask = active_mask[channel]
    x = advantages[channel]
    mean, std = masked_mean_std(x, mask)
    if method == "zscore":
      y = (x - mean) / (std + eps)
    elif method == "std":
      y = x / (std + eps)
    elif method == "none":
      y = x
    else:
      raise ValueError(f"unsupported advantage normalization method: {method}")
    out[channel] = torch.where(mask, y, torch.zeros_like(y))
  return out


def winsorize(x: torch.Tensor, quantile: float | None) -> torch.Tensor:
  """Clamp tensor values by a symmetric quantile if requested."""
  if quantile is None or quantile >= 1.0:
    return x
  if not (0.5 < quantile < 1.0):
    raise ValueError(f"quantile must be in (0.5,1), got {quantile}")
  limit = torch.quantile(x.detach().abs().flatten().float(), quantile)
  return x.clamp(-limit, limit)


def combine_advantages(
  normalized_advantages: torch.Tensor,
  actor_weight: torch.Tensor,
  active_mask: torch.Tensor,
  confidence: torch.Tensor | None = None,
  winsorize_quantile: float | None = None,
) -> torch.Tensor:
  """Combine normalized channel advantages into one actor advantage [T,N].

  Actor weights are L1-normalized across active channels independently for each
  transition.  ``confidence`` is [C,T,N] and normally derived from critic EV.
  """
  if normalized_advantages.shape != actor_weight.shape or normalized_advantages.shape != active_mask.shape:
    raise ValueError("advantages, actor_weight and active_mask must all be [C,T,N]")
  adv = winsorize(normalized_advantages, winsorize_quantile)
  active_f = active_mask.to(adv.dtype)
  weights = actor_weight.to(adv.dtype) * active_f
  denom = weights.abs().sum(dim=0, keepdim=True)
  normalized_weights = weights / denom.clamp_min(1e-8)
  if confidence is None:
    confidence = torch.ones_like(adv)
  combined = (adv * normalized_weights * confidence.to(adv.dtype)).sum(dim=0)
  any_active = active_mask.any(dim=0)
  return torch.where(any_active, combined, torch.zeros_like(combined))


def explained_variance(target: torch.Tensor, prediction: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  """Masked explained variance, fully tensorized."""
  m = mask.to(target.dtype)
  count = m.sum().clamp_min(1.0)
  y_mean = (target * m).sum() / count
  err = target - prediction
  var_y = ((target - y_mean).square() * m).sum() / count
  var_err = (err.square() * m).sum() / count
  ev = 1.0 - var_err / var_y.clamp_min(1e-12)
  # Degenerate constant targets have undefined EV; use zero rather than NaN.
  return torch.where(var_y > 1e-12, ev, torch.zeros_like(ev))
