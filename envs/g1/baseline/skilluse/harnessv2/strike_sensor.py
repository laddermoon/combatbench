"""打击接触 sensor(strike_sensor.py)——SPEC_V2_1 §3 的物理事实记录层。

seat 无关、机器人对称:只记录「击打组 geom 碰到对方 geom」的原始事实,
不关心谁是攻击者/哪个 clip/什么窗口(全部由 strike_scoring 层判定)。

输出:每控制步布尔矩阵 step_hits [nworld, 2, 4, 2]
  dim1 方向:  0 = robot_a 击打 robot_b;1 = robot_b 击打 robot_a
  dim2 击打组:0=L_HAND 1=R_HAND 2=L_FOOT(+shin) 3=R_FOOT(+shin)
  dim3 目标:  0=四肢(对方除 head/torso/pelvis 外一切 *_collision geom) 1=核心
control step 内 4 个 substep 取 OR;任何接触力 > 0 即算命中(D4 暂不滤,用户裁决)。

auto-reset 语义:与 damage sensor 相同的丢失风险——终止控制步的接触会在 reset 时清零,
故 reset() 先把当步缓冲快照进 prereset 副本;harness 对终止行读快照、其余行读实时值。
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

from mjlab.sensor import Sensor, SensorCfg

# 击打组 bit(攻击方)——dim2 顺序固定
GRP_BITS = {
    'L_HAND': 0, 'R_HAND': 1, 'L_FOOT': 2, 'R_FOOT': 3,
}
_GROUP_GEOM_NAMES = {
    'L_HAND': {'left_hand_collision'},
    'R_HAND': {'right_hand_collision'},
    'L_FOOT': {f'left_foot{i}_collision' for i in range(1, 8)} | {'left_shin_collision'},
    'R_FOOT': {f'right_foot{i}_collision' for i in range(1, 8)} | {'right_shin_collision'},
}
# SPEC_V2_3 §2:单 geom 对单 substep 力模长钳位(求解器深穿透尖峰伪影上界,实测真实打击 p90≤1800N)
FORCE_CAP_N = 2000.0
CORE_GEOMS = {'head_collision', 'torso_collision', 'pelvis_collision'}


def _as_raw(obj):
    return getattr(obj, 'struct', obj)


@dataclass(kw_only=True)
class StrikeContactSensorCfg(SensorCfg):
    name: str = 'strike_contact'
    decimation: int = 4  # = env decimation;update() 每 substep 调用,内部按 4 步折叠

    def build(self) -> 'StrikeContactSensor':
        return StrikeContactSensor(self)


class StrikeContactSensor(Sensor[dict[str, torch.Tensor]]):
    def __init__(self, cfg: StrikeContactSensorCfg) -> None:
        super().__init__()
        self.cfg = cfg

    def edit_spec(self, scene_spec: mujoco.MjSpec, entities) -> None:
        del scene_spec, entities

    def initialize(self, mj_model, model, data, device: str) -> None:
        self._model = _as_raw(model)
        self._data = _as_raw(data)
        self._device = device

        # ---- geom 角色表:striker 组 bit(每机器人 4 组)+ 目标类(核心/四肢) ----
        # bit 布局(dim2 组 bit 按 robot 分组):
        #   bit0-3   = robot_a 的 L_HAND/R_HAND/L_FOOT/R_FOOT(作为攻击方)
        #   bit4-7   = robot_b 同上
        #   bit8     = robot_a 核心目标;bit9 = robot_a 四肢目标
        #   bit10    = robot_b 核心目标;bit11 = robot_b 四肢目标
        ngeom = mj_model.ngeom
        roles = [0] * ngeom
        counts = {'a_grp': [0] * 4, 'b_grp': [0] * 4, 'a_core': 0, 'a_limb': 0, 'b_core': 0, 'b_limb': 0}
        for geom_id in range(ngeom):
            full_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ''
            if '/' in full_name:
                entity_name, geom_name = full_name.split('/', 1)
            else:
                entity_name, geom_name = '', full_name
            if entity_name not in {'robot_a', 'robot_b'} or not geom_name.endswith('_collision'):
                continue
            is_a = entity_name == 'robot_a'
            base = 0 if is_a else 4
            role = 0
            for gi, gname in enumerate(('L_HAND', 'R_HAND', 'L_FOOT', 'R_FOOT')):
                if geom_name in _GROUP_GEOM_NAMES[gname]:
                    role |= 1 << (base + gi)
                    counts['a_grp' if is_a else 'b_grp'][gi] += 1
            core_bit = 8 if is_a else 10
            limb_bit = 9 if is_a else 11
            if geom_name in CORE_GEOMS:
                role |= 1 << core_bit
                counts['a_core' if is_a else 'b_core'] += 1
            else:
                role |= 1 << limb_bit
                counts['a_limb' if is_a else 'b_limb'] += 1
            roles[geom_id] = role
        expect_grp = [1, 1, 8, 8]  # 单手 1 geom;脚+小腿 8 geom
        for side in ('a_grp', 'b_grp'):
            if counts[side] != expect_grp:
                raise RuntimeError(f'strike geom 映射不符: {side}={counts[side]},期望 {expect_grp}')
        for k in ('a_core', 'b_core'):
            if counts[k] != 3:
                raise RuntimeError(f'strike 核心目标数不符: {k}={counts[k]},期望 3')
        if counts['a_limb'] != 30 or counts['b_limb'] != 30:
            raise RuntimeError(f'strike 四肢目标数不符: a={counts["a_limb"]} b={counts["b_limb"]},期望 30(33-3)')
        self._roles = torch.tensor(roles, dtype=torch.int32, device=device)
        # geom 全名表(含 robot_a/robot_b 前缀)——离线分析/采集解析用
        self.geom_names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(ngeom)]

        self._ncon_alloc = int(self._data.contact.geom.shape[0])
        device_wp = wp.get_device(device)
        self._device_wp = device_wp
        with wp.ScopedDevice(device_wp):
            self._contact_ids_torch = torch.arange(self._ncon_alloc, dtype=torch.int32, device=device)
            self._contact_ids_wp = wp.from_torch(self._contact_ids_torch)
            self._contact_forces_wp = wp.zeros(self._ncon_alloc, dtype=wp.spatial_vector, device=device_wp)

        nworld = int(self._data.nworld)
        self.step_hits = torch.zeros(nworld, 2, 4, 2, dtype=torch.bool, device=device)
        self.step_hits_prereset = torch.zeros(nworld, 2, 4, 2, dtype=torch.bool, device=device)
        # V2.3:控制步内冲量累积 [nworld,2,4,2](N·s)= Σ_substep dt·Σ_contact min(|F|,FORCE_CAP_N)
        self.step_impulse = torch.zeros(nworld, 2, 4, 2, dtype=torch.float32, device=device)
        self.step_impulse_prereset = torch.zeros(nworld, 2, 4, 2, dtype=torch.float32, device=device)
        self._substep_in_control = 0
        # 离线测量插桩(默认 None,不影响训练/评测行为):
        # 若设置,update() 每 substep 回调 (valid, geom, worldid, forces)——
        # 用于 collect_strike_forces.py 采集真实接触力-时间曲线(V2.3 质量系数设计的数据基础)。
        self.force_record_hook = None

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        # 先快照再清零——终止控制步的接触事实供 harness 结算(auto-reset 后实时缓冲已丢)
        self.step_hits_prereset[env_ids] = self.step_hits[env_ids]
        self.step_hits[env_ids] = False
        self.step_impulse_prereset[env_ids] = self.step_impulse[env_ids]
        self.step_impulse[env_ids] = 0.0
        self._substep_in_control = 0

    def update(self, dt: float) -> None:
        super().update(dt)
        if self._substep_in_control == 0:
            self.step_hits.zero_()
            self.step_impulse.zero_()

        with wp.ScopedDevice(self._device_wp):
            mjwarp.contact_force(self._model, self._data, self._contact_ids_wp, False, self._contact_forces_wp)
        forces = wp.to_torch(self._contact_forces_wp)[:, :3]
        force_mag = torch.linalg.norm(forces, dim=1)
        impulse = force_mag.clamp(max=FORCE_CAP_N) * float(dt)  # 本 substep 每接触对冲量 N·s

        geom = wp.to_torch(self._data.contact.geom).long()
        worldid = wp.to_torch(self._data.contact.worldid).long()
        nacon = wp.to_torch(self._data.nacon).reshape(-1)[0]
        # SPEC_V2_1 §3:任何接触即算命中,不设力阈值——求解力在轻触/贴靠时可归零,
        # 力过滤会把真实擦碰误杀(隔离测试实锤:0.35m 贴靠接触力为零被全灭)。
        valid = self._contact_ids_torch < nacon
        if self.force_record_hook is not None:
            self.force_record_hook(valid, geom, worldid, forces)
        if not bool(valid.any()):
            self._substep_in_control = (self._substep_in_control + 1) % self.cfg.decimation
            return
        safe0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
        safe1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))
        role0 = self._roles[safe0]
        role1 = self._roles[safe1]

        # 方向 d=0: robot_a 攻击 robot_b。a 方 striker bit0-3,b 方目标 bit10/11。
        # 方向 d=1: robot_b 攻击 robot_a。b 方 striker bit4-7,a 方目标 bit8/9。
        for d in (0, 1):
            s_base = 0 if d == 0 else 4   # 攻击方 striker bit 起点
            core_bit = 10 if d == 0 else 8
            limb_bit = 11 if d == 0 else 9
            for g in range(4):
                sbit = 1 << (s_base + g)
                for tgt_pos, cls in ((core_bit, 1), (limb_bit, 0)):
                    tbit = 1 << tgt_pos   # tgt_pos 是位号——必须移位成掩码(曾是全零 bug 的根源)
                    m01 = valid & ((role0 & sbit) != 0) & ((role1 & tbit) != 0)
                    m10 = valid & ((role1 & sbit) != 0) & ((role0 & tbit) != 0)
                    m = m01 | m10
                    if bool(m.any()):
                        self.step_hits[worldid[m], d, g, cls] = True
                        self.step_impulse[:, d, g, cls].index_add_(0, worldid[m], impulse[m])
        self._substep_in_control = (self._substep_in_control + 1) % self.cfg.decimation

    def _compute_data(self) -> dict[str, torch.Tensor]:
        return {'step_hits': self.step_hits.clone()}
