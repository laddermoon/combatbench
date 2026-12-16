"""GenCoord SuperMimic 的 MotionTrackerAdapter 封装(参考实现/零回归对照)。

内部复用已验证的 gencoord_tracker.py 全部推理数学,只做接口形状适配。
动作语义特例:GenCoord 复现训练与 harness 使用同一 mjlab G1 动作约定
(scale/default/entity 顺序完全一致),网络输出**已经是** canonical normalized action,
无需 to_canonical 转换——这是被零回归验证(diff=0.0)确认的特例,不是通用模式。
后续 tracker 默认必须走 q_des → 换序 → to_canonical 转换链,见指南。
"""
from __future__ import annotations

import torch

from gencoord_tracker import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, GenCoordTracker, actor_goal_from_reference
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker


@register_tracker
class GenCoordAdapter(MotionTrackerAdapter):
    name = 'gencoord'
    ref_spec = ReferenceSpec(offsets=tuple(i * GOAL_FRAME_STRIDE for i in range(NUM_GOAL_FRAMES)))
    proprio_history_len = 1  # 单帧 proprio,无历史缓冲
    trainable = True         # 已被 21 专员+元训练实证

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        self.impl = GenCoordTracker(checkpoint, device)

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        ref = self.anchored_frames(window)  # (n,10,·) 锚系帧
        rep = self.impl.rep_state(entity)
        goal = actor_goal_from_reference(entity.data.root_link_quat_w, ref)
        # 输出已是 canonical normalized action(见模块 docstring),直接返回
        return self.impl.actor.forward_motion(rep, goal)
