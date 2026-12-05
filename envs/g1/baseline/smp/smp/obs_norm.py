"""MimicKit-style streaming observation normalization."""

from __future__ import annotations

import torch
from torch import nn


class ObsNormalizer(nn.Module):
    def __init__(self, dim: int, device, clip: float = 10.0, min_std: float = 1e-4):
        super().__init__()
        self.register_buffer("count", torch.zeros(1, dtype=torch.long, device=device))
        self.register_buffer("mean", torch.zeros(dim, device=device))
        self.register_buffer("mean_sq", torch.ones(dim, device=device))
        self.register_buffer("std", torch.ones(dim, device=device))
        self.clip = float(clip)
        self.min_var = float(min_std) ** 2

    @torch.no_grad()
    def update_batch(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).detach()
        new_count = flat.shape[0]
        new_mean = flat.mean(dim=0)
        new_mean_sq = flat.square().mean(dim=0)
        total = self.count.to(torch.float32) + new_count
        w_old = self.count.to(torch.float32) / total.clamp_min(1.0)
        w_new = float(new_count) / total.clamp_min(1.0)
        self.mean.mul_(w_old).add_(new_mean * w_new)
        self.mean_sq.mul_(w_old).add_(new_mean_sq * w_new)
        self.count.add_(new_count)
        var = torch.clamp_min(self.mean_sq - self.mean.square(), self.min_var)
        self.std.copy_(var.sqrt())

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-self.clip, self.clip)


class NormedGaussianActor(nn.Module):
    def __init__(self, actor: nn.Module, normalizer: ObsNormalizer):
        super().__init__()
        self.actor = actor
        self.normalizer = normalizer

    def sample(self, obs):
        return self.actor.sample(self.normalizer.normalize(obs))

    def evaluate(self, obs, actions):
        return self.actor.evaluate(self.normalizer.normalize(obs), actions)


class NormedCritic(nn.Module):
    def __init__(self, critic: nn.Module, normalizer: ObsNormalizer):
        super().__init__()
        self.critic = critic
        self.normalizer = normalizer

    def forward(self, obs):
        return self.critic(self.normalizer.normalize(obs))
