"""GenCoord SuperMimic 的 MotionTrackerAdapter 封装(参考实现/零回归对照)。

内部复用已验证的 gencoord_tracker.py 全部推理数学,只做接口形状适配:
  RawRefWindow → 锚定变换 → actor_goal_from_reference 期望的 ref dict。
这是所有后续 tracker 适配器的模板:结构照抄,替换特征工程与网络。
"""
from __future__ import annotations

import torch

from gencoord_tracker import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, GenCoordTracker, actor_goal_from_reference
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker


@register_tracker
class GenCoordAdapter(MotionTrackerAdapter):
    name = 'gencoord'
    ref_spec = ReferenceSpec(offsets=tuple(i * GOAL_FRAME_STRIDE for i in range(NUM_GOAL_FRAMES)))
    proprio_history_len = 1  # GenCoord 单帧 proprio(rep_state 无历史)

    def __init__(self, checkpoint, device, num_envs):
        super().__init__(checkpoint, device, num_envs)
        self.impl = GenCoordTracker(checkpoint, device)

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        ref = self.anchored_frames(window)  # (n,10,·) 锚系帧
        rep = self.impl.rep_state(entity)
        goal = actor_goal_from_reference(entity.data.root_link_quat_w, ref)
        return self.impl.actor.forward_motion(rep, goal)
