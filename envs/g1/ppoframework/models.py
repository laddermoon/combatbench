"""Minimal actor/critic modules used by the MVP runner and tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


def make_mlp(
  input_dim: int,
  hidden_dims: Sequence[int],
  output_dim: int,
  activation: type[nn.Module] = nn.ELU,
  zero_bias: bool = False,
) -> nn.Sequential:
  layers: list[nn.Module] = []
  last = input_dim
  for hidden in hidden_dims:
    linear = nn.Linear(last, hidden)
    if zero_bias:
      nn.init.zeros_(linear.bias)
    layers.extend((linear, activation()))
    last = hidden
  output = nn.Linear(last, output_dim)
  if zero_bias:
    nn.init.zeros_(output.bias)
  layers.append(output)
  return nn.Sequential(*layers)


@dataclass
class GaussianActorOutput:
  actions: torch.Tensor
  log_probs: torch.Tensor
  entropy: torch.Tensor
  mean: torch.Tensor
  uncertainty: torch.Tensor


class GaussianActor(nn.Module):
  """Diagonal Gaussian actor with a state-independent learnable log std."""

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (128, 128),
    init_log_std: float = -0.5,
    activation: type[nn.Module] = nn.ELU,
    zero_bias: bool = False,
  ) -> None:
    super().__init__()
    self.obs_dim = obs_dim
    self.action_dim = action_dim
    self.mean_net = make_mlp(obs_dim, hidden_dims, action_dim, activation=activation, zero_bias=zero_bias)
    self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

  def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
    mean = self.mean_net(obs)
    std = self.log_std.exp().expand_as(mean)
    return torch.distributions.Normal(mean, std)

  @staticmethod
  def _sum(x: torch.Tensor) -> torch.Tensor:
    return x.sum(dim=-1)

  def sample(self, obs: torch.Tensor) -> GaussianActorOutput:
    dist = self.distribution(obs)
    actions = dist.rsample()
    log_probs = self._sum(dist.log_prob(actions))
    entropy = self._sum(dist.entropy())
    # A lightweight policy-provided uncertainty proxy in [0,1].  It is currently
    # state-independent but participates in the same uncertainty-floor machinery as
    # richer legacy policies did.
    uncertainty = torch.sigmoid(self.log_std).mean().expand_as(log_probs)
    return GaussianActorOutput(actions, log_probs, entropy, dist.mean, uncertainty)

  def evaluate(self, obs: torch.Tensor, actions: torch.Tensor) -> GaussianActorOutput:
    dist = self.distribution(obs)
    log_probs = self._sum(dist.log_prob(actions))
    entropy = self._sum(dist.entropy())
    uncertainty = torch.sigmoid(self.log_std).mean().expand_as(log_probs)
    return GaussianActorOutput(actions, log_probs, entropy, dist.mean, uncertainty)


class CriticMLP(nn.Module):
  """Simple scalar-value critic."""

  def __init__(
    self,
    obs_dim: int,
    hidden_dims: Sequence[int] = (128, 128),
    activation: type[nn.Module] = nn.ELU,
    zero_bias: bool = False,
  ) -> None:
    super().__init__()
    self.net = make_mlp(obs_dim, hidden_dims, 1, activation=activation, zero_bias=zero_bias)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.net(obs).squeeze(-1)
