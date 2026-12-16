"""GenCoord SuperMimic 的 MotionTrackerAdapter 封装(标准样板/零回归对照)。

目录组织(所有 tracker 封装的标准形式):
  trackers/supermimic/
    adapter.py         本文件——接口适配层(ref_spec/act/注册)
    gencoord_impl.py   推理引擎——纯torch网络定义+特征工程+权重加载
    (PROFILE.md / TASKSPEC.md / 验证脚本等文档与工具)

动作语义特例:GenCoord 复现训练与 harness 使用同一 mjlab G1 动作约定
(scale/default/entity 顺序完全一致),网络输出**已经是** canonical normalized action,
无需 to_canonical 转换——这是被零回归验证(diff=0.0)确认的特例,不是通用模式。
后续 tracker 默认必须走 q_des → 换序 → to_canonical 转换链,见指南。
"""
from __future__ import annotations

import torch

from gencoord_impl import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, GenCoordTracker, actor_goal_from_reference
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker

# 该 tracker 的默认 checkpoint 由封装自己声明——harness 不需要知道
DEFAULT_CKPT = '/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt'


@register_tracker
class GenCoordAdapter(MotionTrackerAdapter):
    name = 'gencoord'
    ref_spec = ReferenceSpec(offsets=tuple(i * GOAL_FRAME_STRIDE for i in range(NUM_GOAL_FRAMES)))
    proprio_history_len = 1  # 单帧 proprio,无历史缓冲
    trainable = True         # 已被 21 专员+元训练实证

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        self.impl = GenCoordTracker(checkpoint or DEFAULT_CKPT, device)

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        ref = self.anchored_frames(window)  # (n,10,·) 锚系帧
        rep = self.impl.rep_state(entity)
        goal = actor_goal_from_reference(entity.data.root_link_quat_w, ref)
        # 输出已是 canonical normalized action(见模块 docstring),直接返回
        return self.impl.actor.forward_motion(rep, goal)
