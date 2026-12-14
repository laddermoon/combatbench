"""MaskedCategoricalDistribution: 合法动作掩码版 categorical。

专员训练核心机制:非法动作 logits 加 -1e9 常数偏置,softmax 后概率≈0。
掩码通过 distribution_cfg 的 legal_indices 参数注入(训练进程构造时传入)。
注意:状态dict 不含掩码(buffer 但 persistent=False)——掩码是角色定义的一部分,
评估/部署时必须由外部按角色重建,不能指望从 checkpoint 恢复。
"""
from __future__ import annotations

import torch

from actor_categorical import CategoricalDistribution


class MaskedCategoricalDistribution(CategoricalDistribution):
    def __init__(self, output_dim: int, n_choices: int = 1024, legal_indices=None, **kw) -> None:
        super().__init__(output_dim, n_choices=n_choices, **kw)
        if legal_indices is None:
            raise ValueError('MaskedCategoricalDistribution 需要 legal_indices')
        bias = torch.full((n_choices,), -1e9, dtype=torch.float32)
        bias[torch.as_tensor(list(legal_indices), dtype=torch.long)] = 0.0
        self.register_buffer('mask_bias', bias, persistent=False)

    def update(self, mlp_output: torch.Tensor) -> None:
        super().update(mlp_output + self.mask_bias)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return (mlp_output + self.mask_bias).argmax(dim=-1, keepdim=True).float()
