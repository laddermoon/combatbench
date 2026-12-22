"""V2 动态掩码 categorical 分布。

与 V1 的本质区别:V1 的掩码是构造期静态 legal_indices;V2 掩码随状态逐步变化
(锁定期唯一合法动作 = cont(cur)),无法烘焙进模块,必须由调用方在每次 forward 前
注入 batch-wise 加性偏置:

  bias[b, a] = 0      动作 a 对样本 b 合法
  bias[b, a] = -1e9   非法(softmax 后概率恰为 0:exp(-1e9) float 下溢为 0)

三处消费路径同一机制(规格 §2"三处同一份掩码"):
  1. 学习者训练: rslrl_v2 PPO.act 注入当步掩码;update 时用 storage 存储的当步掩码重放
  2. 冻结对手推理: VersionPool.infer / vecenv 在 forward 前 set_batch_bias
  3. meta 执行: skills 推理前 set_batch_bias

偏置一次性消费:update/deterministic_output 使用后即清空,漏设立即 fail loud
——宁可 crash 也不容忍陈旧掩码复用(吸取 V1 掩码泄漏教训)。
checkpoint 兼容说明:分布无可学习参数,掩码不进 state_dict;角色身份仍以
legal_indices 元数据形式保存在版本文件中(仅作身份标识,不再参与推理)。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from rslrl_v2.modules.distribution import Distribution

NEG_INF = -1e9


class CategoricalDistribution(Distribution):
    """类别分布:MLP 输出 n_choices 个 logits,采样离散动作索引。

    与 V1 actor_categorical.py 相同,仅 import 改为 vendored rslrl_v2。
    meta 席位选择等**无掩码**场景使用(目前仅作基类/对照,实际路径均用 Dyn 版)。
    """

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


class DynMaskedCategorical(CategoricalDistribution):
    """batch-wise 动态掩码版 categorical。

    每次 forward 前必须由外部 set_batch_bias(bias);分布内部在 update /
    deterministic_output 时把 bias 加到 MLP logits 上并立即清空(一次性消费)。
    bias 行数必须与当次 forward 的 batch 一致。
    """

    def __init__(self, output_dim: int, n_choices: int = 1024, **kw) -> None:
        super().__init__(output_dim, n_choices=n_choices, **kw)
        self._batch_bias: torch.Tensor | None = None

    def set_batch_bias(self, bias: torch.Tensor) -> None:
        if bias.dim() != 2 or bias.shape[-1] != self.n_choices:
            raise ValueError(f'batch bias 形状应为 [B,{self.n_choices}],got {tuple(bias.shape)}')
        self._batch_bias = bias

    def _consume_bias(self, mlp_output: torch.Tensor) -> torch.Tensor:
        if self._batch_bias is None:
            raise RuntimeError(
                'DynMaskedCategorical: forward 前未调用 set_batch_bias——'
                '动态掩码是 V2 正确性红线,拒绝无掩码/陈旧掩码推理')
        if self._batch_bias.shape[0] != mlp_output.shape[0]:
            raise RuntimeError(
                f'bias batch({self._batch_bias.shape[0]})与 forward batch({mlp_output.shape[0]})不一致')
        out = mlp_output + self._batch_bias
        self._batch_bias = None
        return out

    def update(self, mlp_output: torch.Tensor) -> None:
        super().update(self._consume_bias(mlp_output))

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return super().deterministic_output(self._consume_bias(mlp_output))


class _ArgmaxModule(nn.Module):
    def forward(self, x):
        return x.argmax(dim=-1, keepdim=True).float()
