"""V2 线 Stage 1 [target_beta=1.0 + implicit 阻尼变体]

在 beta1 基础上叠加 pd_damping_mode="implicit"（阻尼隐式积分修复）。
目标：验证修复后动力学的可训性，并产出新动力学下的站立资产供搏击
curriculum 使用。原 docstring 的 beta1 动机同样适用。 — 79 维从零起身+标准踱步。

与 `v2_s1_standup_step` 的唯一自变量: 仿真器构造参数 `target_beta=1.0`
(PD 目标范围扩展, 关节到机械限位时仍能输出满力矩; 动作接口仍为
[-1,1], 内部按 alpha=1+beta*gear/(KP*scale) 逐关节扩展目标范围)。
奖励/网络/观测/插件全部继承不变, 构成干净对照。

动机: legacy 映射下 action=±1 对应的目标位置就是机械限位本身,
关节一旦顶到限位 PD 误差为零, ctrl 输出 0.0000 完全失去发力能力;
起身过程中膝/踝/髋频繁顶限位, 可能是 simchar/legacy 系实验
站不起来的因素之一。
"""
from __future__ import annotations

from pathlib import Path

from envs.framework.parameterized_blueprint import ParameterizedEnvBlueprint

from .exp_v2_s1_standup_step_beta1 import V2S1StandupStepBeta1

_V1 = Path(__file__).resolve().parent.parent / "humanoid21" / "v1"


class V2S1StandupStepBeta1Implicit(V2S1StandupStepBeta1):
    name = "v2_s1_standup_step_beta1_implicit"

    def _env_pb(self):
        return ParameterizedEnvBlueprint.load(
            _V1 / "v2_standup_step_env_beta1_implicit.yaml")


EXPERIMENT_CLASS = V2S1StandupStepBeta1Implicit
