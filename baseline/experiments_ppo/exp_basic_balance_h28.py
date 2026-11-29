"""Humanoid28 basic balance — exp_basic_balance 的 humanoid28 复现版。

与 humanoid21 版的差异：观测/动作维度（110/28 vs 96/21）、蓝图目录、
以及脚部/踝部命名和站立常数已按 humanoid28 机身重新标定
（见 baseline/humanoid28/plugins|rewards/）。

任务：从站姿开始保持平衡。r_fall = 0.01×φ 稠密存活奖励 +
r_cross 交替迈步奖励（φ² 门控）。非脚部位触地即单 agent 终止。
eval 指标：survival_rate（未因 imbalance 终止的 agent 比例）。

用途：humanoid28 环境可用性的最小成功验证实验。
"""
from __future__ import annotations

from .exp_basic_balance import BasicBalance


class BasicBalanceH28(BasicBalance):
    name = "basic_balance_h28"
    blueprint_subdir = "humanoid28"

    env_blueprint = "basic_balance_h28_env.yaml"

    # --- Network ---
    obs_dim: int = 110
    action_dim: int = 28


EXPERIMENT_CLASS = BasicBalanceH28
