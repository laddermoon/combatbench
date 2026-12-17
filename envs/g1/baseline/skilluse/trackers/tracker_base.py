"""Tracker 统一接入接口 v0.2——按 TRACKER_ADAPTER_GUIDE_REVIEW.md 修订。

相对 v0.1 的修订(全部来自审阅意见实证):
  P0-1  act() 契约修正:返回 harness canonical normalized action,不是弧度制 PD 目标。
        env.step 内部执行 pd_target = default_joint_pos + action_scale * a。
  P0-2  构造函数传入 HarnessActionSpec(joint_names/default/scale),适配器不再硬编码。
  P0-3  历史初始化:基类提供 lazy-bootstrap 环形缓冲,reset 只标记失效,
        首次 act 用当前观测重复填满——禁止零填充当真实历史。

两种关节顺序(极易混淆,务必分清):
  ENTITY 顺序: env.step/输出动作的关节顺序——act() 返回值必须用这个顺序。
  LIBRARY 顺序: RawRefWindow 里 joint_pos/joint_vel 的顺序(库 npz 顺序)。
  两者不一定相同!HarnessActionSpec 两种都给,置换由适配器按名字计算。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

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
class HarnessActionSpec:
    """harness 动作空间元数据,GraphHarness 构造时从 env 实证提取并注入适配器。

    joint_names_entity: (29,) entity/env.step 关节顺序 —— act() 输出必须是这个顺序
    joint_names_library: (29,) 库 npz/RawRefWindow 关节顺序 —— 参考窗数据是这个顺序
    default_joint_pos:  (29,) entity 顺序,弧度
    action_scale:       (29,) 或标量,entity 顺序
    """
    joint_names_entity: tuple[str, ...]
    joint_names_library: tuple[str, ...]
    default_joint_pos: torch.Tensor
    action_scale: torch.Tensor


@dataclass
class ReferenceSpec:
    """适配器声明的参考窗需求。

    offsets: 相对当前帧的整数偏移(50fps 库帧单位),可负(过去)可正(未来)。
    """
    offsets: tuple[int, ...]


@dataclass
class RawRefWindow:
    """harness gather 的原料。frames 键值与库 _frames() 同构,LIBRARY 关节顺序:

      body_pos_w (n,W,NB,3) / body_quat_w (n,W,NB,4) wxyz / body_lin_vel_w / body_ang_vel_w
      joint_pos / joint_vel (n,W,29)
    全部库原始世界系,未做锚定变换。anchor_yaw (n,) / anchor_xy (n,2) 为锚定参数。
    """
    frames: dict[str, torch.Tensor]
    anchor_yaw: torch.Tensor
    anchor_xy: torch.Tensor
    body_names: tuple[str, ...] = ()   # frames['body_*'] 第3维(NB)的 body 名顺序

    @property
    def width(self) -> int:
        return self.frames['joint_pos'].shape[1]


def apply_anchor_transform(window: RawRefWindow) -> dict[str, torch.Tensor]:
    """世界系原料 → 锚系(与 graph_harness._transform 同数学)。绝大多数 tracker 第一步。"""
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
    """Tracker 适配器基类 v0.2。

    子类必须:设置 name/ref_spec/proprio_history_len,实现 act();必要时重写 reset()。
    """

    ref_spec: ReferenceSpec = ReferenceSpec(offsets=(0, 5, 10, 15, 20, 25, 30, 35, 40, 45))
    proprio_history_len: int = 1
    num_output_joints: int = 29     # 对外恒 29(23-DoF 由适配器内部补齐,见指南 §关节补齐)
    name: str = 'base'
    trainable: bool = False         # 性能验收后由登记表标记;大模型可 eval-only

    def __init__(self, checkpoint: str | None, device: str, num_envs: int,
                 action_spec: HarnessActionSpec):
        self.device = device
        self.num_envs = num_envs
        self.action_spec = action_spec
        # ---- lazy-bootstrap 历史缓冲(proprio_history_len>1 的子类用)----
        # 用法:子类在 __init__ 调 self._init_history(hist_dim);act 里 self.hist_push(rb, obs);
        # reset 由基类默认实现处理。缓冲形状 (2, num_envs, hist_len, hist_dim),rb 索引机器人。
        self._hist = None
        self._hist_valid = None   # (2, num_envs) bool:False=需 lazy bootstrap

    # ---- 历史缓冲通用机制(可选使用)----
    def _init_history(self, hist_dim: int):
        H = self.proprio_history_len
        self._hist = torch.zeros(2, self.num_envs, H, hist_dim, device=self.device)
        self._hist_valid = torch.zeros(2, self.num_envs, dtype=torch.bool, device=self.device)

    def hist_push(self, rb: int, obs_frame: torch.Tensor) -> torch.Tensor:
        """写入当前观测并返回 (n, hist_len, hist_dim) 历史窗(时间升序)。

        lazy bootstrap:reset 后首次 push 时,把当前观测复制填满整个历史,
        而不是留下零填充(OOD 输入)。此后正常滚动。
        """
        assert self._hist is not None, 'call _init_history first'
        h = self._hist[rb]
        valid = self._hist_valid[rb]
        # 无效 env:全部历史位置填当前观测
        h[~valid] = obs_frame[~valid][:, None, :].expand(-1, h.shape[1], -1)
        self._hist_valid[rb] = True
        # 有效 env:滚动并写入
        if valid.any():
            hv = torch.roll(h[valid], -1, dims=1)
            hv[:, -1] = obs_frame[valid]
            h[valid] = hv
        return h

    # ---- 生命周期 ----
    def reset(self, env_ids: torch.Tensor, rb: int | None = None):
        """harness 在 episode reset/随机状态初始化后调用。

        默认实现:标记历史失效(下次 act 时 lazy bootstrap)。绝不填零当真实历史。
        子类若有额外状态(hidden state 等)应重写并调用 super().reset()。
        """
        if self._hist_valid is None:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device)
        if rb is None:
            self._hist_valid[:, env_ids] = False
        else:
            self._hist_valid[rb, env_ids] = False

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        """主推推断语。

        返回 (n, 29) **harness canonical normalized action** a,ENTITY 关节顺序。
        harness 将执行: pd_target = default_joint_pos + action_scale * a

        转换链(参考实现职责):
          tracker-native 输出 → tracker 自身弧度制 q_des(tracker 关节顺序)
          → 按名字置换到 entity 顺序 → a = (q_des - default_joint_pos) / action_scale
          用 self.to_canonical(q_des_entity_order) 完成最后一步。
        例外:tracker 若与 harness 同训练约定(如 GenCoord),输出已是 canonical,直接使用。
        要求:纯 GPU 批量推理,禁止 .item()/.cpu() 往返/逐 env python 循环。
        """
        raise NotImplementedError

    # ---- 转换工具 ----
    def to_canonical(self, q_des: torch.Tensor) -> torch.Tensor:
        """弧度制绝对关节目标(ENTITY 顺序) → canonical normalized action。"""
        spec = self.action_spec
        return (q_des - spec.default_joint_pos) / spec.action_scale

    def joint_perm(self, src_names: tuple[str, ...] | list[str],
                   dst_names: tuple[str, ...] | list[str]) -> torch.Tensor:
        """按名字计算置换索引 perm:dst[i] = src[perm[i]]。构造时算一次缓存。"""
        idx = [list(src_names).index(j) for j in dst_names]
        return torch.tensor(idx, dtype=torch.long, device=self.device)

    def anchored_frames(self, window: RawRefWindow) -> dict[str, torch.Tensor]:
        return apply_anchor_transform(window)


# ---- 注册表 ----
TRACKERS: dict[str, type[MotionTrackerAdapter]] = {}


def register_tracker(cls: type[MotionTrackerAdapter]) -> type[MotionTrackerAdapter]:
    TRACKERS[cls.name] = cls
    return cls


def scan_tracker_adapters(trackers_dir: str | None = None) -> list[str]:
    """扫描 trackers/*/adapter.py 并 importlib 装载,触发各适配器自注册。

    封装代码全部住在 trackers/<name>/ 各自目录;harness 主目录不放任何 tracker 封装。
    适配器文件内 `import tracker_base` 能解析的前提是 harnessv1/ 已在 sys.path
    (harness 各入口脚本均满足)。重复调用幂等(已注册名跳过重复 import 开销)。
    """
    import importlib.util
    from pathlib import Path
    root = Path(trackers_dir) if trackers_dir else Path(__file__).parent
    loaded = []
    if not root.exists():
        return loaded
    # trackers/ 根目录常驻 sys.path:适配器的 `import tracker_base` /
    # `import mc_tensor_adapter` 与互引 helper 均以此解析,不再依赖 harnessv1
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    for adp in sorted(root.glob('*/adapter.py')):
        modname = f'tracker_adapter_{adp.parent.name}'
        if modname in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(modname, adp)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        # adapter 同目录普通 import 支持:装载期间临时加入 sys.path。
        # 注意:多 tracker 同名 helper 会冲突,helper 文件应带 tracker 前缀(指南已写明)。
        sys.path.insert(0, str(adp.parent))
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.path.remove(str(adp.parent))
        loaded.append(adp.parent.name)
    return loaded


def make_tracker(name: str, checkpoint: str | None, device: str, num_envs: int,
                 action_spec: HarnessActionSpec) -> MotionTrackerAdapter:
    if name not in TRACKERS:
        scan_tracker_adapters()
    if name not in TRACKERS:
        raise KeyError(f'unknown tracker {name!r}; registered: {sorted(TRACKERS)}')
    return TRACKERS[name](checkpoint, device, num_envs, action_spec)


def validate_body_requirements(adapter: MotionTrackerAdapter, body_names: tuple[str, ...]):
    """装载后校验:适配器声明的 required_body_names 必须都在原料集合内。"""
    req = getattr(adapter, 'required_body_names', ())
    if not req:
        return
    missing = set(req) - set(body_names)
    if missing:
        raise ValueError(
            f'{adapter.name}: required bodies missing from library: {sorted(missing)}; '
            f'available: {list(body_names)}。这是接口扩展问题——不要静默降级。')
