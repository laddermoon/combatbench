"""V2 线 Stage 1 [96 维 canonical 观测变体] — target_beta=1.0 + implicit 阻尼。

与 `v2_s1_standup_step_beta1_implicit` 唯一自变量: 观测从 79 维
(57 本体 + 22 全零指令段) 升级为 canonical 96 维 (含对手状态段,
simulator 换 bare Humanoid21Simulator)。目的: 让站立资产直接满足
搏击输入契约 — 上层 router / 搏击 curriculum 消费的就是 raw 96 维,
参照 bootstrip.md 的 guard_96d 端口模式 (hier_s1_guard_96d)。

奖励/插件/网络结构 (hidden 256, K=3) 全部继承不变。
"""
from __future__ import annotations

from pathlib import Path

import torch

from envs.framework.parameterized_blueprint import ParameterizedEnvBlueprint
from envs.framework.policy import PolicyBlueprint

from .exp_v2_s1_standup_step_beta1_implicit import V2S1StandupStepBeta1Implicit

_V1 = Path(__file__).resolve().parent.parent / "humanoid21" / "v1"
_H21 = Path(__file__).resolve().parent.parent / "humanoid21"


class V2S1StandupStepBeta1Implicit96D(V2S1StandupStepBeta1Implicit):
    name = "v2_s1_standup_step_beta1_implicit_96d"
    obs_dim = 96

    def _env_pb(self):
        return ParameterizedEnvBlueprint.load(
            _V1 / "v2_standup_step_env_beta1_implicit_96d.yaml")

    def build_actor(self, device: torch.device):
        return PolicyBlueprint.load(
            _H21 / "blueprints" / "init_policy_mbs_96d.yaml").build().to(device)


EXPERIMENT_CLASS = V2S1StandupStepBeta1Implicit96D
