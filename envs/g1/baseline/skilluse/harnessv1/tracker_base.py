"""Tracker 统一接入接口(设计稿 v0.1 实施版,见 skilluse/TRACKER_INTERFACE_DESIGN.md)。

Harness 与 tracker 之间的契约定三件套:
  ReferenceSpec   —— 适配器声明需要哪些参考帧(相对当前帧的整数偏移,50fps 库帧单位)
  RawRefWindow    —— harness gather 的原始原料:库原始世界系帧 + 锚定参数(未做锚定变换)
  MotionTrackerAdapter —— 每个 tracker 一个子类;reset/act 两个生命周期方法

接入新 tracker 只需:新建 adapter 文件实现本接口 + 注册进 TRACKERS。
详细封装指南见 skilluse/trackers/TRACKER_ADAPTER_GUIDE.md。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

# ---- 锚定变换工具(与 graph_harness 的 _transform 同一套数学,适配器共享) ----

def rot_z(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((xy[..., 0] * c - xy[..., 1] * s,
                        xy[..., 0] * s + xy[..., 1] * c), dim=-1)


def quat_mul_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dim=-1)


def yaw_quat_torch(yaw: torch.Tensor) -> torch.Tensor:
    half = yaw * 0.5
    z = torch.sin(half)
    w = torch.cos(half)
    zeros = torch.zeros_like(z)
    return torch.stack((w, zeros, zeros, z), dim=-1)


@dataclass
class ReferenceSpec:
    """适配器声明的参考窗需求。

    offsets: 相对当前帧的整数偏移(50fps 库帧单位),可负(过去)可正(未来)。
             例: GenCoord = (0,5,...,45);HEFT 含过去帧;ProtoMotions = (1,2,4,8)。
    clamp_tail: 越界帧钳到 clip 末帧(沿用 padding 语义)。负越界钳到帧 0。
    """
    offsets: tuple[int, ...]
    clamp_tail: bool = True


@dataclass
class RawRefWindow:
    """harness gather 后交给适配器的原料。

    frames:    dict,与库 _frames() 输出同构,键含:
                 body_pos_w   (n, W, NB, 3)  世界系关键 body 位置(body 0 = 骨盆)
                 body_quat_w  (n, W, NB, 4)  wxyz
                 body_lin_vel_w / body_ang_vel_w  (n, W, NB, 3)
                 joint_pos / joint_vel      (n, W, 29)  库关节顺序
               全部为库原始世界系坐标,未做任何锚定变换。
    anchor_yaw: (n,)   该 env 当前的锚定偏航(跳转时由 harness 设定)
    anchor_xy:  (n, 2) 该 env 当前的锚定 xy 偏移
    """
    frames: dict[str, torch.Tensor]
    anchor_yaw: torch.Tensor
    anchor_xy: torch.Tensor

    @property
    def width(self) -> int:
        return self.frames['joint_pos'].shape[1]


def apply_anchor_transform(window: RawRefWindow) -> dict[str, torch.Tensor]:
    """把原始世界系帧变换到锚系(与 graph_harness._transform 同数学)。

    适配器通常第一行就调用它——绝大多数 tracker 的参考特征都应在锚系表达。
    少数需要世界系原料的(罕见)可跳过,自行处理 window.frames。
    """
    ref = window.frames
    yaw, off = window.anchor_yaw, window.anchor_xy
    out = dict(ref)
    pos = ref['body_pos_w']
    shp = pos.shape
    flat = pos.reshape(shp[0], -1, 3)
    xy = rot_z(flat[..., :2], yaw[:, None]) + off[:, None, :]
    out['body_pos_w'] = torch.cat((xy, flat[..., 2:]), dim=-1).reshape(shp)
    quat = ref['body_quat_w']
    yq = yaw_quat_torch(yaw).view(-1, *([1] * (quat.dim() - 2)), 4).expand_as(quat)
    out['body_quat_w'] = quat_mul_torch(yq, quat)
    for key in ('body_lin_vel_w', 'body_ang_vel_w'):
        if key in ref:
            vel = ref[key]
            vshp = vel.shape
            vf = vel.reshape(vshp[0], -1, 3)
            vxy = rot_z(vf[..., :2], yaw[:, None])
            out[key] = torch.cat((vxy, vf[..., 2:]), dim=-1).reshape(vshp)
    return out


class MotionTrackerAdapter:
    """Tracker 适配器基类。实例在 harness 启动时构造一次,两机器人共用(批量推理)。

    子类必须:
      - 设置类属性 ref_spec / proprio_history_len
      - 实现 reset() 与 act()
    """

    ref_spec: ReferenceSpec = ReferenceSpec(offsets=(0, 5, 10, 15, 20, 25, 30, 35, 40, 45))
    proprio_history_len: int = 1    # 需要的本体观测历史步数(1=单帧)
    num_output_joints: int = 29     # 对外恒 29(GMT 等 23-DoF 由适配器内部补齐)
    name: str = 'base'

    def __init__(self, checkpoint: str | None, device: str, num_envs: int):
        self.device = device
        self.num_envs = num_envs

    # ---- 生命周期 ----
    def reset(self, env_ids: torch.Tensor, rb: int | None = None):
        """harness 在 episode reset/随机状态初始化后调用。清空这些 env 的历史缓冲。
        rb=None 表示两台机器人都复位;有状态适配器必须正确处理。"""

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        """主推推断语。返回 (n, 29) PD 位置目标,harness 关节顺序+量纲。
        要求:纯 GPU 批量推理,禁止 .item()/cpu 往返。"""
        raise NotImplementedError

    # ---- 工具 ----
    def anchored_frames(self, window: RawRefWindow) -> dict[str, torch.Tensor]:
        """一行调用版锚定变换(apply_anchor_transform 的方法封装)。"""
        return apply_anchor_transform(window)


# ---- 注册表:harness 按名装载 ----
TRACKERS: dict[str, type[MotionTrackerAdapter]] = {}


def register_tracker(cls: type[MotionTrackerAdapter]) -> type[MotionTrackerAdapter]:
    TRACKERS[cls.name] = cls
    return cls


def make_tracker(name: str, checkpoint: str | None, device: str, num_envs: int) -> MotionTrackerAdapter:
    if name not in TRACKERS:
        raise KeyError(f'unknown tracker {name!r}; registered: {sorted(TRACKERS)}')
    return TRACKERS[name](checkpoint, device, num_envs)
