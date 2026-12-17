"""SuperMimic 完整复现版标准适配器(ranking 正式参赛版)。

与 trackers/gencoord(toy)的区别在定位而非数值: 本版是复现报告 lineage 的正式封装,
直接对照上游源码验证契约(见 supermimic_impl.py docstring),参与最终 tracker 排名。
toy 是研发期遗迹,不参与排名。
"""
from __future__ import annotations

import torch

from supermimic_impl import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, SuperMimicTracker, actor_goal_from_reference
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker

DEFAULT_CKPT = '/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt'


@register_tracker
class SuperMimicFullAdapter(MotionTrackerAdapter):
    name = 'supermimic'
    ref_spec = ReferenceSpec(offsets=tuple(i * GOAL_FRAME_STRIDE for i in range(NUM_GOAL_FRAMES)))
    proprio_history_len = 1
    trainable = True

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        self.impl = SuperMimicTracker(checkpoint or DEFAULT_CKPT, device)

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        ref = self.anchored_frames(window)
        rep = self.impl.rep_state(entity)
        goal = actor_goal_from_reference(entity.data.root_link_quat_w, ref)
        return self.impl.actor.forward_motion(rep, goal)
