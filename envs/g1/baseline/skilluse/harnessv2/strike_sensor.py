"""打击接触 sensor(strike_sensor.py)——SPEC_V2_1 §3 的物理事实记录层。

seat 无关、机器人对称:只记录「击打组 geom 碰到对方 geom」的原始事实,
不关心谁是攻击者/哪个 clip/什么窗口(全部由 strike_scoring 层判定)。

输出:每控制步两个布尔矩阵(形状同为 [nworld, 2, 6, 2]):
  step_hits        碰到(任何接触,不设力阈值)——用于判定"没有挥空"
  step_force_hits  接触力 > HIT_FORCE_N 的命中——用于计分
  下述维度含义对两者相同:
  dim1 方向:  0 = robot_a 击打 robot_b;1 = robot_b 击打 robot_a
  dim2 击打组:0=L_HAND 1=R_HAND 2=L_FOOT 3=R_FOOT 4=L_SHIN 5=R_SHIN(V2.2.1 脚/小腿拆分)
  dim3 目标:  0=四肢(对方除 核心 与 小腿/脚 外的 *_collision geom) 1=核心
  对方小腿/脚(IGNORED_TARGET_GEOMS)不属于任何目标类,打到不产生命中记录
control step 内 4 个 substep 取 OR;step_hits 不滤力(0.35m 贴靠时求解力可归零,力过滤会把擦碰误杀,
故「碰到」保持任意接触);计分另看 step_force_hits。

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

from strike_parts import CORE_TARGET_GEOMS as CORE_GEOMS  # noqa: E402
from strike_parts import GROUP_GEOMS as _GROUP_GEOM_NAMES  # noqa: E402
from strike_parts import GROUP_NAMES as _GROUP_NAMES  # noqa: E402
from strike_parts import HIT_FORCE_N  # noqa: E402
from strike_parts import IGNORED_TARGET_GEOMS  # noqa: E402

NGRP = len(_GROUP_NAMES)  # 6
# 击打组 bit(攻击方)——dim2 顺序固定 = GROUP_NAMES
GRP_BITS = {g: i for i, g in enumerate(_GROUP_NAMES)}


def _as_raw(obj):
    return getattr(obj, 'struct', obj)


@dataclass(kw_only=True)
class StrikeContactSensorCfg(SensorCfg):
    name: str = 'strike_contact'
    decimation: int = 4  # = env decimation;update() 每 substep 调用,内部按 4 步折叠
    force_thresh: float = HIT_FORCE_N  # 计分命中的接触力阈值(N)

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
        #   bit0-5   = robot_a 的 GROUP_NAMES 六组(作为攻击方)
        #   bit6-11  = robot_b 同上
        #   bit12    = robot_a 核心目标;bit13 = robot_a 四肢目标
        #   bit14    = robot_b 核心目标;bit15 = robot_b 四肢目标
        #   小腿/脚 geom 既是击打组成员,也属"忽略目标":不带目标 bit
        ngeom = mj_model.ngeom
        roles = [0] * ngeom
        counts = {'a_grp': [0] * NGRP, 'b_grp': [0] * NGRP, 'a_core': 0, 'a_limb': 0, 'b_core': 0, 'b_limb': 0, 'a_ign': 0, 'b_ign': 0}
        for geom_id in range(ngeom):
            full_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ''
            if '/' in full_name:
                entity_name, geom_name = full_name.split('/', 1)
            else:
                entity_name, geom_name = '', full_name
            if entity_name not in {'robot_a', 'robot_b'} or not geom_name.endswith('_collision'):
                continue
            is_a = entity_name == 'robot_a'
            base = 0 if is_a else NGRP
            role = 0
            for gi, gname in enumerate(_GROUP_NAMES):
                if geom_name in _GROUP_GEOM_NAMES[gname]:
                    role |= 1 << (base + gi)
                    counts['a_grp' if is_a else 'b_grp'][gi] += 1
            core_bit = 2 * NGRP if is_a else 2 * NGRP + 2
            limb_bit = core_bit + 1
            if geom_name in CORE_GEOMS:
                role |= 1 << core_bit
                counts['a_core' if is_a else 'b_core'] += 1
            elif geom_name in IGNORED_TARGET_GEOMS:
                counts['a_ign' if is_a else 'b_ign'] += 1
            else:
                role |= 1 << limb_bit
                counts['a_limb' if is_a else 'b_limb'] += 1
            roles[geom_id] = role
        expect_grp = [1, 1, 7, 7, 1, 1]  # 单手 1 geom;脚 7 geom;小腿 1 geom
        for side in ('a_grp', 'b_grp'):
            if counts[side] != expect_grp:
                raise RuntimeError(f'strike geom 映射不符: {side}={counts[side]},期望 {expect_grp}')
        for k in ('a_core', 'b_core'):
            if counts[k] != 3:
                raise RuntimeError(f'strike 核心目标数不符: {k}={counts[k]},期望 3')
        for k in ('a_ign', 'b_ign'):
            if counts[k] != 16:
                raise RuntimeError(f'strike 忽略目标数不符: {k}={counts[k]},期望 16(脚 14 + 小腿 2)')
        if counts['a_limb'] != 14 or counts['b_limb'] != 14:
            raise RuntimeError(f'strike 四肢目标数不符: a={counts["a_limb"]} b={counts["b_limb"]},期望 14(33-3-16)')
        self._roles = torch.tensor(roles, dtype=torch.int32, device=device)

        self._ncon_alloc = int(self._data.contact.geom.shape[0])
        device_wp = wp.get_device(device)
        self._device_wp = device_wp
        with wp.ScopedDevice(device_wp):
            self._contact_ids_torch = torch.arange(self._ncon_alloc, dtype=torch.int32, device=device)
            self._contact_ids_wp = wp.from_torch(self._contact_ids_torch)
            self._contact_forces_wp = wp.zeros(self._ncon_alloc, dtype=wp.spatial_vector, device=device_wp)

        nworld = int(self._data.nworld)
        self.step_hits = torch.zeros(nworld, 2, NGRP, 2, dtype=torch.bool, device=device)
        self.step_hits_prereset = torch.zeros(nworld, 2, NGRP, 2, dtype=torch.bool, device=device)
        self.step_force_hits = torch.zeros(nworld, 2, NGRP, 2, dtype=torch.bool, device=device)
        self.step_force_hits_prereset = torch.zeros(nworld, 2, NGRP, 2, dtype=torch.bool, device=device)
        self._substep_in_control = 0

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        # 先快照再清零——终止控制步的接触事实供 harness 结算(auto-reset 后实时缓冲已丢)
        self.step_hits_prereset[env_ids] = self.step_hits[env_ids]
        self.step_hits[env_ids] = False
        self.step_force_hits_prereset[env_ids] = self.step_force_hits[env_ids]
        self.step_force_hits[env_ids] = False
        self._substep_in_control = 0

    def update(self, dt: float) -> None:
        super().update(dt)
        del dt
        if self._substep_in_control == 0:
            self.step_hits.zero_()
            self.step_force_hits.zero_()

        with wp.ScopedDevice(self._device_wp):
            mjwarp.contact_force(self._model, self._data, self._contact_ids_wp, False, self._contact_forces_wp)
        forces = wp.to_torch(self._contact_forces_wp)[:, :3]
        force_mag = torch.linalg.norm(forces, dim=1)

        geom = wp.to_torch(self._data.contact.geom).long()
        worldid = wp.to_torch(self._data.contact.worldid).long()
        nacon = wp.to_torch(self._data.nacon).reshape(-1)[0]
        # SPEC_V2_1 §3:任何接触即算命中,不设力阈值——求解力在轻触/贴靠时可归零,
        # 力过滤会把真实擦碰误杀(隔离测试实锤:0.35m 贴靠接触力为零被全灭)。
        valid = self._contact_ids_torch < nacon
        if not bool(valid.any()):
            self._substep_in_control = (self._substep_in_control + 1) % self.cfg.decimation
            return
        safe0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
        safe1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))
        role0 = self._roles[safe0]
        role1 = self._roles[safe1]

        # 方向 d=0: robot_a 攻击 robot_b。a 方 striker bit0-5,b 方目标 bit14/15。
        # 方向 d=1: robot_b 攻击 robot_a。b 方 striker bit6-11,a 方目标 bit12/13。
        for d in (0, 1):
            s_base = 0 if d == 0 else NGRP   # 攻击方 striker bit 起点
            core_bit = 2 * NGRP + 2 if d == 0 else 2 * NGRP
            limb_bit = core_bit + 1
            for g in range(NGRP):
                sbit = 1 << (s_base + g)
                for tgt_pos, cls in ((core_bit, 1), (limb_bit, 0)):
                    tbit = 1 << tgt_pos   # tgt_pos 是位号——必须移位成掩码(曾是全零 bug 的根源)
                    m01 = valid & ((role0 & sbit) != 0) & ((role1 & tbit) != 0)
                    m10 = valid & ((role1 & sbit) != 0) & ((role0 & tbit) != 0)
                    m = m01 | m10
                    if bool(m.any()):
                        self.step_hits[worldid[m], d, g, cls] = True
                        mf = m & (force_mag > self.cfg.force_thresh)
                        if bool(mf.any()):
                            self.step_force_hits[worldid[mf], d, g, cls] = True
        self._substep_in_control = (self._substep_in_control + 1) % self.cfg.decimation

    def _compute_data(self) -> dict[str, torch.Tensor]:
        return {'step_hits': self.step_hits.clone(), 'step_force_hits': self.step_force_hits.clone()}
