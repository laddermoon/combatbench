"""v32 剪辑库:锚点调度范式的数据层。

Anchor Scheduling 核心事实(见 tracker.py docstring):SuperMimic 的
参考目标全是关节空间量+相对姿态,世界系锚定变换恒等无影响——因此
播放状态 = 纯 (clip, frame) 指针,无任何重锚定机制。

本模块只做三件事:装 npz 帧数据、建锚点表、按 stance 给合法锚点集。
动作空间 = 单元剪辑表全部锚点的压缩索引(合法集本身,无掩码)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ANCHOR_STRIDE = 5  # 锚点帧距(50fps 下 0.1s = 一个 macro)


class ClipLibrary:
    """有序剪辑表 + 平铺锚点表。

    锚点全局索引(单元内局部)按剪辑表顺序平铺:
    anchor = clip_anchor_offset[clip] + frame//5,frame ∈ {0,5,...,(n_anchor-1)*5}。
    """

    def __init__(self, libdir: str | Path, clip_names: list[str], device: str):
        libdir = Path(libdir)
        meta = {m['name']: m for m in json.loads((libdir / 'clips_meta.json').read_text())}
        missing = [c for c in clip_names if c not in meta]
        if missing:
            raise ValueError(f'剪辑表成员不在库中: {missing}')
        self.device = device
        self.clip_names = list(clip_names)
        self.n_clips = len(clip_names)

        jp_list, jv_list, pq_list, lengths = [], [], [], []
        for name in clip_names:
            z = np.load(libdir / 'padded_clips' / f'{name}.npz')
            jp_list.append(torch.as_tensor(np.array(z['joint_pos']), dtype=torch.float32))
            jv_list.append(torch.as_tensor(np.array(z['joint_vel']), dtype=torch.float32))
            # body 索引 0 = pelvis(root link)
            pq_list.append(torch.as_tensor(np.array(z['body_quat_w'][:, 0, :]), dtype=torch.float32))
            lengths.append(int(z['joint_pos'].shape[0]))
            n_anchor_meta = int(meta[name]['n_anchor'])
            if (n_anchor_meta - 1) * ANCHOR_STRIDE >= lengths[-1]:
                raise ValueError(f'{name}: 末锚点帧越界(n_anchor={n_anchor_meta}, T={lengths[-1]})')

        self.lengths = torch.as_tensor(lengths, dtype=torch.long, device=device)  # padded 帧长
        max_t = max(lengths)
        # 右零填充对齐成整齐张量(越界帧不会被 gather——window 按本 clip 长度钳位)
        self.joint_pos = torch.zeros(self.n_clips, max_t, 29, device=device)
        self.joint_vel = torch.zeros(self.n_clips, max_t, 29, device=device)
        self.pelvis_quat = torch.zeros(self.n_clips, max_t, 4, device=device)
        self.pelvis_quat[:, :, 0] = 1.0
        for i, (jp, jv, pq) in enumerate(zip(jp_list, jv_list, pq_list)):
            t = jp.shape[0]
            self.joint_pos[i, :t] = jp.to(device)
            self.joint_vel[i, :t] = jv.to(device)
            self.pelvis_quat[i, :t] = pq.to(device)

        # ---- 锚点表 ----
        self.clip_n_anchor = torch.as_tensor(
            [int(meta[n]['n_anchor']) for n in clip_names], dtype=torch.long, device=device)
        offsets = [0]
        for n in self.clip_n_anchor.tolist()[:-1]:
            offsets.append(offsets[-1] + n)
        self.clip_anchor_offset = torch.as_tensor(offsets, dtype=torch.long, device=device)
        self.n_anchors = int(self.clip_n_anchor.sum().item())

        # 平铺:anchor → (clip, frame);(clip, frame//5) → anchor;anchor → continuation
        a_clip, a_frame, a_cont = [], [], []
        for ci in range(self.n_clips):
            na = int(self.clip_n_anchor[ci])
            base = int(self.clip_anchor_offset[ci])
            for ai in range(na):
                a_clip.append(ci)
                a_frame.append(ai * ANCHOR_STRIDE)
                a_cont.append(base + ai + 1 if ai + 1 < na else -1)
        self.anchor_clip = torch.as_tensor(a_clip, dtype=torch.long, device=device)
        self.anchor_frame = torch.as_tensor(a_frame, dtype=torch.long, device=device)
        self.anchor_cont = torch.as_tensor(a_cont, dtype=torch.long, device=device)

    def anchor_index(self, clip_ids: torch.Tensor, frame_ids: torch.Tensor) -> torch.Tensor:
        """(clip, frame) → 平铺锚点索引。frame 必须在锚点网格上(5 的倍数)。"""
        return self.clip_anchor_offset[clip_ids] + frame_ids // ANCHOR_STRIDE

    def ref_window(self, clip_ids: torch.Tensor, frame_ids: torch.Tensor):
        """SuperMimic 参考窗 gather:[t, t+5, ..., t+45] 10 帧,越界钳到本 clip 末帧。

        返回 (joint_pos (B,10,29), joint_vel (B,10,29), pelvis_quat (B,10,4))。
        """
        from .tracker import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
        offs = torch.arange(NUM_GOAL_FRAMES, device=self.device) * GOAL_FRAME_STRIDE  # (10,)
        frames = frame_ids[:, None] + offs[None, :]  # (B,10)
        maxlen = self.lengths[clip_ids][:, None] - 1
        frames = frames.minimum(maxlen).clamp(min=0)
        jp = self.joint_pos[clip_ids[:, None], frames]   # (B,10,29)
        jv = self.joint_vel[clip_ids[:, None], frames]
        pq = self.pelvis_quat[clip_ids[:, None], frames]  # (B,10,4)
        return jp, jv, pq


def stance_clip_names(libdir: str | Path, stance: str) -> list[str]:
    """靶子剪辑表:本架 movement+defense 全部 clip,保持库 canonical 顺序。"""
    if stance not in ('rs', 'ls'):
        raise ValueError(f' stance 非法: {stance!r}(期望 rs/ls)')
    meta = json.loads((Path(libdir) / 'clips_meta.json').read_text())
    names = [m['name'] for m in meta if m['stance'] == stance]
    if not names:
        raise ValueError(f'库中无 {stance} clip')
    return names
