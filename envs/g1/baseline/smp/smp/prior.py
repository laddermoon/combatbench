"""Frozen TinyMDM prior loading and SDS reward utilities."""

from __future__ import annotations

from pathlib import Path

import torch

from .tinymdm.tinymdm_model import TinyMDMModel


def load_tinymdm_prior(model_path: str | Path, device: str | torch.device) -> TinyMDMModel:
    payload = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model" in payload and "config" in payload:
        cfg = dict(payload["config"])
        state = payload["model"]
    else:
        # Compatibility with MimicKit-style raw state_dict checkpoints is not
        # possible without an external config, so fail loudly.
        raise ValueError(f"{model_path} is not a CombatBench SMP prior checkpoint")
    model = TinyMDMModel(cfg, device)
    incompatible = model.load_state_dict(state, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.startswith("ema_dmodel")]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise ValueError(f"prior checkpoint incompatible: missing={missing}, unexpected={unexpected}")
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class DiffNormalizer(torch.nn.Module):
    """Streaming mean-absolute normalizer used for per-diffusion-step SDS losses."""

    def __init__(self, shape: int | tuple[int, ...], device, dtype=torch.float32, min_diff=1e-4, clip=float("inf")):
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.dtype = dtype
        self.min_diff = min_diff
        self.clip = clip
        self.register_buffer("count", torch.zeros(1, device=device, dtype=torch.long))
        self.register_buffer("mean_abs", torch.ones(shape, device=device, dtype=dtype))
        self.register_buffer("new_sum_abs", torch.zeros(shape, device=device, dtype=dtype))
        self.register_buffer("new_count", torch.zeros(1, device=device, dtype=torch.long))

    @torch.no_grad()
    def record(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, *self.mean_abs.shape).to(self.mean_abs.device, self.dtype)
        self.new_count += x.shape[0]
        self.new_sum_abs += x.abs().sum(dim=0)

    @torch.no_grad()
    def update(self) -> None:
        n = int(self.new_count.item())
        if n == 0:
            return
        batch_mean = self.new_sum_abs / n
        total = int(self.count.item()) + n
        w_old = float(self.count.item()) / float(total)
        w_new = float(n) / float(total)
        self.mean_abs.mul_(w_old).add_(batch_mean * w_new)
        self.count.fill_(total)
        self.new_count.zero_()
        self.new_sum_abs.zero_()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x / self.mean_abs.clamp_min(self.min_diff)).clamp(-self.clip, self.clip).to(self.dtype)
