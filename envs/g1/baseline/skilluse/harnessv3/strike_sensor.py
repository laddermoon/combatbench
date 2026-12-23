"""打击接触 sensor(strike_sensor.py)——SPEC_V2_1 §3 的物理事实记录层。

seat 无关、机器人对称:只记录「击打组 geom 碰到对方 geom」的原始事实,
不关心谁是攻击者/哪个 clip/什么窗口(全部由 strike_scoring 层判定)。

输出:每控制步两个布尔矩阵(形状同为 [nworld, 2, 6, 4],V2.2.2 C7):
  step_hits        碰到(任何接触,不设力阈值)——用于判定"没有挥空"
  step_force_hits  接触力 > HIT_FORCE_N 的命中——用于计分
  下述维度含义对两者相同:
  dim1 方向:  0 = robot_a 击打 robot_b;1 = robot_b 击打 robot_a
  dim2 击打组:0=L_HAND 1=R_HAND 2=L_FOOT 3=R_FOOT 4=L_SHIN 5=R_SHIN
  dim3 目标层:0=小腿 1=中段 2=躯干 3=头(顺序 = strike_parts.TIER_NAMES)
  脚(IGNORED_TARGET_GEOMS)不属于任何目标层,打到不产生命中记录。
  V2.2.2 实现:bitmask 只剩 12 打击组位 + 2 目标有效位(16 位上限约束),
  目标层由 geom id 查 _tiers 表解析,不再占用 bit。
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

from strike_parts import HEAD_TARGET_GEOMS as HEAD_GEOMS  # noqa: E402
from strike_parts import GROUP_GEOMS as _GROUP_GEOM_NAMES  # noqa: E402
from strike_parts import GROUP_NAMES as _GROUP_NAMES  # noqa: E402
from strike_parts import HIT_FORCE_N  # noqa: E402
from strike_parts import IGNORED_TARGET_GEOMS  # noqa: E402
from strike_parts import SHIN_TARGET_GEOMS as SHIN_GEOMS  # noqa: E402
from strike_parts import TORSO_TARGET_GEOMS as TORSO_GEOMS  # noqa: E402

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

        # ---- geom 角色表(V2.2.2):striker bit + 目标有效 bit + tier 查表 ----
        # bit 布局(16 位上限):
        #   bit0-5   = robot_a 六打击组;bit6-11 = robot_b 六打击组
        #   bit12    = robot_a 有效目标(任何层);bit13 = robot_b 有效目标(任何层)
        #   脚 geom 既是打击组成员也是忽略目标:不带目标 bit。
        # 目标层(shin/mid/torso/head)不进 bit——由 _tiers[geom] 查表(1-4;0=非有效目标)。
        ngeom = mj_model.ngeom
        roles = [0] * ngeom
        tiers = [0] * ngeom
        counts = {'a_grp': [0] * NGRP, 'b_grp': [0] * NGRP,
                  'a_shin': 0, 'a_mid': 0, 'a_torso': 0, 'a_head': 0, 'a_ign': 0,
                  'b_shin': 0, 'b_mid': 0, 'b_torso': 0, 'b_head': 0, 'b_ign': 0}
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
            # ---- 目标层分类 ----
            pfx = 'a' if is_a else 'b'
            tier = 0
            if geom_name in IGNORED_TARGET_GEOMS:
                counts[f'{pfx}_ign'] += 1
            elif geom_name in SHIN_GEOMS:
                tier = 1; counts[f'{pfx}_shin'] += 1
            elif geom_name in TORSO_GEOMS:
                tier = 3; counts[f'{pfx}_torso'] += 1
            elif geom_name in HEAD_GEOMS:
                tier = 4; counts[f'{pfx}_head'] += 1
            else:
                tier = 2; counts[f'{pfx}_mid'] += 1   # 其余 *_collision = 中段
            if tier > 0:
                role |= 1 << (2 * NGRP if is_a else 2 * NGRP + 1)   # bit12/13 目标有效位
                tiers[geom_id] = tier
            roles[geom_id] = role
        expect_grp = [1, 1, 7, 7, 1, 1]  # 单手 1 geom;脚 7 geom;小腿 1 geom
        for side in ('a_grp', 'b_grp'):
            if counts[side] != expect_grp:
                raise RuntimeError(f'strike geom 映射不符: {side}={counts[side]},期望 {expect_grp}')
        for pfx in ('a', 'b'):
            if counts[f'{pfx}_ign'] != 14:
                raise RuntimeError(f'strike 忽略目标数不符: {pfx}_ign={counts[f"{pfx}_ign"]},期望 14(脚)')
            if counts[f'{pfx}_shin'] != 4:
                raise RuntimeError(f'strike 小腿层数不符: {pfx}_shin={counts[f"{pfx}_shin"]},期望 4(shin×2+linkage×2)')
            if counts[f'{pfx}_torso'] != 1 or counts[f'{pfx}_head'] != 1:
                raise RuntimeError(f'strike 躯干/头数不符: {pfx} torso={counts[f"{pfx}_torso"]} head={counts[f"{pfx}_head"]},期望各 1')
            if counts[f'{pfx}_mid'] != 13:
                raise RuntimeError(f'strike 中段数不符: {pfx}_mid={counts[f"{pfx}_mid"]},期望 13(33-14-4-1-1)')
        self._roles = torch.tensor(roles, dtype=torch.int32, device=device)
        self._tiers = torch.tensor(tiers, dtype=torch.long, device=device)

        self._ncon_alloc = int(self._data.contact.geom.shape[0])
        device_wp = wp.get_device(device)
        self._device_wp = device_wp
        with wp.ScopedDevice(device_wp):
            self._contact_ids_torch = torch.arange(self._ncon_alloc, dtype=torch.int32, device=device)
            self._contact_ids_wp = wp.from_torch(self._contact_ids_torch)
            self._contact_forces_wp = wp.zeros(self._ncon_alloc, dtype=wp.spatial_vector, device=device_wp)

        nworld = int(self._data.nworld)
        # 零同步 scatter 布局:尾部追加一行哑行,未匹配接触的写入重定向至此永不读取;
        # step_hits 是前 nworld 行的视图,scattering 原位生效,无需拷贝。
        self._hits_buf = torch.zeros(nworld + 1, 2, NGRP, 4, dtype=torch.bool, device=device)
        self._fhits_buf = torch.zeros(nworld + 1, 2, NGRP, 4, dtype=torch.bool, device=device)
        self.step_hits = self._hits_buf[:nworld]
        self.step_hits_prereset = torch.zeros(nworld, 2, NGRP, 4, dtype=torch.bool, device=device)
        self.step_force_hits = self._fhits_buf[:nworld]
        self.step_force_hits_prereset = torch.zeros(nworld, 2, NGRP, 4, dtype=torch.bool, device=device)
        # 通道 c = d*NGRP+g 的 striker/target 位表(dim1 方向 × dim2 击打组的展平顺序,
        # 与 step_hits 内存布局 [nworld,2,NGRP,4] 一致:lin = row*2*NGRP*4 + c*4 + cls)。
        sbits, tbits = [], []
        for d in (0, 1):
            for g in range(NGRP):
                sbits.append(1 << ((0 if d == 0 else NGRP) + g))
                tbits.append(1 << (2 * NGRP + (1 if d == 0 else 0)))
        self._sbits = torch.tensor(sbits, dtype=torch.int32, device=device).unsqueeze(1)
        self._tbits = torch.tensor(tbits, dtype=torch.int32, device=device).unsqueeze(1)
        self._chan_base = (torch.arange(2 * NGRP, device=device, dtype=torch.long) * 4).unsqueeze(1)
        self._nworld = nworld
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
        # step_hits 不滤力(碰到即记);step_force_hits 另按 HIT_FORCE_N 过滤(V2.2.1 起)。
        # 零同步实现:全通道(2 方向 × 6 组 = 12)向量化一次折叠,无任何 .any()/布尔索引
        # host sync——未匹配接触重定向到哑行,写值恒为 True 故并发同址无竞态。
        valid = self._contact_ids_torch < nacon
        self._fold_zero_sync(geom, worldid, valid, force_mag)
        self._substep_in_control = (self._substep_in_control + 1) % self.cfg.decimation

    def _fold_zero_sync(self, geom, worldid, valid, force_mag) -> None:
        """12 通道向量化接触折叠——零 host sync,语义与原逐通道循环逐比特一致。

        geom/worldid/force_mag 可以含无效槽(nacon 之外)的任意垃圾值:所有查表前先
        clamp/重定向,垃圾只进哑行。matched 写入恒为 True,index_put 非累积亦安全。
        """
        ngeom = self._roles.shape[0]
        rows = torch.where(valid, worldid, torch.zeros_like(worldid))          # [K] 无效→0(写 0 值无妨,反正重定向)
        g0 = geom[:, 0].clamp(0, ngeom - 1)
        g1 = geom[:, 1].clamp(0, ngeom - 1)
        role0 = self._roles[g0].unsqueeze(0)                                   # [1,K] int32
        role1 = self._roles[g1].unsqueeze(0)
        s0 = (role0 & self._sbits) != 0                                        # [12,K] geom0 作 striker
        s1 = (role1 & self._sbits) != 0
        t0 = (role0 & self._tbits) != 0                                        # geom0 作有效目标
        t1 = (role1 & self._tbits) != 0
        v = valid.unsqueeze(0)
        m01 = v & s0 & t1                                                      # geom0 打 geom1
        m10 = v & s1 & t0                                                      # geom1 打 geom0
        m = m01 | m10                                                          # [12,K]
        tgt = torch.where(m01, g1.unsqueeze(0), g0.unsqueeze(0))               # 被打的一方 geom
        cls = self._tiers[tgt] - 1                                             # [12,K] ∈ {-1..3};tbit 保证 matched 时 ∈ 0..3
        lin = rows.unsqueeze(0) * (2 * NGRP * 4) + self._chan_base + cls       # [12,K] 展平索引
        dummy = torch.full((), self._nworld * 2 * NGRP * 4, dtype=torch.long, device=lin.device)
        lin_safe = torch.where(m, lin, dummy)
        flat = lin_safe.reshape(-1)
        ones = torch.ones(flat.numel(), dtype=torch.bool, device=lin.device)
        self._hits_buf.view(-1).index_put_((flat,), ones)
        mf = m & (force_mag.unsqueeze(0) > self.cfg.force_thresh)
        lin_f = torch.where(mf, lin, dummy).reshape(-1)
        self._fhits_buf.view(-1).index_put_((lin_f,), ones)

    def _compute_data(self) -> dict[str, torch.Tensor]:
        return {'step_hits': self.step_hits.clone(), 'step_force_hits': self.step_force_hits.clone()}
