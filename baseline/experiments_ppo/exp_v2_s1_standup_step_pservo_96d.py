"""V2 线 Stage 1 [pservo 纯比例伺服 96 维] — 简化力矩控制范式验证。

与 `v2_s1_standup_step_beta1_implicit_96d` 的唯一自变量: control_mode
implicit-PD → pservo (纯比例伺服, KP=gear/(0.1·scale) 无量纲归一化,
无 KD 项, 阻尼仅 XML 被动残留隐式积分; 观测速度为控制步差分平均)。
设计理念见 envs/humanoid21/bootstrip.md —— "以删代修": 显式阻尼抖动
与双重计数两个 bug 因 KD 删除而不复存在; 增益归一化解决"增益无原理"。
"""
from __future__ import annotations

from pathlib import Path

from envs.framework.parameterized_blueprint import ParameterizedEnvBlueprint

from .exp_v2_s1_standup_step_beta1_implicit_96d import V2S1StandupStepBeta1Implicit96D

_V1 = Path(__file__).resolve().parent.parent / "humanoid21" / "v1"


class V2S1StandupStepPservo96D(V2S1StandupStepBeta1Implicit96D):
    name = "v2_s1_standup_step_pservo_96d"

    def _env_pb(self):
        return ParameterizedEnvBlueprint.load(
            _V1 / "v2_standup_step_env_pservo_96d.yaml")


EXPERIMENT_CLASS = V2S1StandupStepPservo96D
