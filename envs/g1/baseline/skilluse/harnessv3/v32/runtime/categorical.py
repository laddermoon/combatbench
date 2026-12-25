"""plain categorical 分布模块(pip rsl_rl Distribution ABC 的实现)。

v32 动作空间 = 合法集本身(压缩索引),非法动作结构性不可表示——因此
只需要最普通的 categorical,没有任何掩码机制。legacy DynMaskedCategorical
的整个动态掩码机器(批量偏置注入/一次性消费/三处一致)在 v32 概念里
不存在;本文件只保留其分布契约的数学部分(sample/logprob/entropy/KL/
确定性输出),按 pip rsl_rl 的 modules/distribution.py ABC 实现。

契约要点(与 ABC 对齐):
  output_dim = num_actions = 1(动作是标量离散索引)
  input_dim  = n_choices(MLP 输出 logits 数)
  sample/log_prob 的动作形状 (B,1) float,内部转 long
"""
from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.distribution import Distribution


class CategoricalDistribution(Distribution):
    """类别分布:MLP 输出 n_choices 个 logits,采样离散锚点索引。"""

    def __init__(self, output_dim: int, n_choices: int = 1024, **_ignored) -> None:
        super().__init__(output_dim)
        self.n_choices = n_choices
        self._logits: torch.Tensor | None = None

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
