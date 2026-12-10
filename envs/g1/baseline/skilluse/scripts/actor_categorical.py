"""rsl-rl 的 Categorical 分布模块(离散 1024 路 macro 动作)。

设计:actor/critic 都用 stock rsl_rl.models.MLPModel,唯一自定义的是本分布。
output_dim 参数对 categorical 无意义(标量离散动作),类别数由 n_choices 指定;
env.num_actions=1(离散标量)使 RolloutStorage 动作存储为 (steps, nenv, 1)。
采样/确定性输出均为 (N,1) float 索引,由 VecEnv 适配器转 long。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.distribution import Distribution


class CategoricalDistribution(Distribution):
    """类别分布:MLP 输出 n_choices 个 logits,采样离散动作索引。"""

    def __init__(self, output_dim: int, n_choices: int = 1024, **_ignored) -> None:
        super().__init__(output_dim)
        self.n_choices = n_choices
        self._logits: torch.Tensor | None = None

    # ---- 核心接口 ----
    def update(self, mlp_output: torch.Tensor) -> None:
        self._logits = mlp_output

    def _dist(self) -> torch.distributions.Categorical:
        assert self._logits is not None
        return torch.distributions.Categorical(logits=self._logits)

    def sample(self) -> torch.Tensor:
        return self._dist().sample().unsqueeze(-1).float()

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output.argmax(dim=-1, keepdim=True).float()

    def as_deterministic_output_module(self) -> nn.Module:
        return _ArgmaxModule()

    @property
    def input_dim(self) -> int:
        return self.n_choices

    @property
    def mean(self) -> torch.Tensor:
        return self._logits.argmax(dim=-1, keepdim=True).float()

    @property
    def std(self) -> torch.Tensor:
        return torch.zeros_like(self.mean)

    @property
    def entropy(self) -> torch.Tensor:
        return self._dist().entropy()

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return (self._logits,)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        idx = outputs.squeeze(-1).long()
        return self._dist().log_prob(idx)

    def kl_divergence(self, old_params, new_params) -> torch.Tensor:
        old = torch.distributions.Categorical(logits=old_params[0])
        new = torch.distributions.Categorical(logits=new_params[0])
        return torch.distributions.kl_divergence(old, new)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        last = mlp[-1]
        nn.init.orthogonal_(last.weight, gain=0.01)
        nn.init.zeros_(last.bias)


class _ArgmaxModule(nn.Module):
    def forward(self, x):
        return x.argmax(dim=-1, keepdim=True).float()
