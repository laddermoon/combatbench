"""Streaming feature normalizer matching MimicKit Normalizer semantics."""

from __future__ import annotations

import torch


class Normalizer(torch.nn.Module):
    def __init__(self, shape: int | tuple[int, ...], device, dtype=torch.float32, min_std=1e-4, clip=float("inf"), std_clip=None):
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.dtype = dtype
        self.min_var = min_std * min_std
        self.clip = clip
        self.std_clip = std_clip
        self.register_buffer("count", torch.zeros(1, device=device, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(shape, device=device, dtype=dtype))
        self.register_buffer("mean_sq", torch.ones(shape, device=device, dtype=dtype))
        self.register_buffer("std", torch.ones(shape, device=device, dtype=dtype))
        self.register_buffer("new_sum", torch.zeros(shape, device=device, dtype=dtype))
        self.register_buffer("new_sum_sq", torch.zeros(shape, device=device, dtype=dtype))
        self.register_buffer("new_count", torch.zeros(1, device=device, dtype=torch.long))

    @torch.no_grad()
    def record(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, *self.mean.shape).to(self.mean.device, self.dtype)
        self.new_count += x.shape[0]
        self.new_sum += x.sum(dim=0)
        self.new_sum_sq += torch.square(x).sum(dim=0)

    @torch.no_grad()
    def update(self) -> None:
        n = int(self.new_count.item())
        if n == 0:
            return
        batch_mean = self.new_sum / n
        batch_mean_sq = self.new_sum_sq / n
        total = int(self.count.item()) + n
        w_old = float(self.count.item()) / float(total)
        w_new = float(n) / float(total)
        self.mean.mul_(w_old).add_(batch_mean * w_new)
        self.mean_sq.mul_(w_old).add_(batch_mean_sq * w_new)
        self.count.fill_(total)
        var = torch.clamp_min(self.mean_sq - torch.square(self.mean), self.min_var)
        self.std.copy_(torch.sqrt(var))
        if self.std_clip is not None:
            self.std.clamp_(min=self.std_clip)
        self.new_count.zero_()
        self.new_sum.zero_()
        self.new_sum_sq.zero_()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-self.clip, self.clip).to(self.dtype)

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.std + self.mean).to(self.dtype)
