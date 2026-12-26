"""v32 打击接触提取(每控制步,世界侧直接访问 warp 接触数组)。

提取模式借鉴上游 mjlab_combat CombatDamageSensor(合法上游基础设施)的
mjwarp.contact_force 路径,但语义独立:damage sensor 产出 HP 记账,
本模块产出打击计分所需的 (打击组 × 目标层) 接触布尔矩阵。

输出粒度:每个控制步一次采样(与上游 damage sensor 的 decimation=4
同 granularity——上游生产系统认可的打击时间分辨率)。
实现纪律:全向量化 scatter,零 host 同步(训练热路径)。
"""
from __future__ import annotations

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

from .strike import (GROUP_GEOMS, SHIN_TARGET_GEOMS, TORSO_TARGET_GEOMS,
                     HEAD_TARGET_GEOMS, IGNORED_TARGET_GEOMS, HIT_FORCE_N)


def _as_raw(obj):
    return getattr(obj, 'struct', obj)


class StrikeContacts:
    """hit[e, attacker, group, tier] = 本控制步内存在 attacker 组 g geom
    与对手层 t geom 之间接触力 > HIT_FORCE_N 的接触。(nworld, 2, 6, 4) bool。"""

    def __init__(self, env, device: str):
        mj_model = env.sim.mj_model
        self._model = _as_raw(env.sim.model)
        self._data = _as_raw(env.sim.data)
        self._device = device

        # geom 分类:robot ∈ {0=a,1=b,-1=other};strike group ∈ 0..5/-1;tier ∈ 0..3/-1
        # 单 geom 至多属于一个组/层,故用整型索引而非位掩码(scatter 友好)。
        ngeom = mj_model.ngeom
        robot = torch.full((ngeom,), -1, dtype=torch.long)
        sgroup = torch.full((ngeom,), -1, dtype=torch.long)
        tier = torch.full((ngeom,), -1, dtype=torch.long)
        group_list = list(GROUP_GEOMS.items())
        for gid in range(ngeom):
            full = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
            if '/' not in full:
                continue
            ent, gname = full.split('/', 1)
            if ent not in ('robot_a', 'robot_b'):
                continue
            robot[gid] = 0 if ent == 'robot_a' else 1
            for gi, (g, geoms) in enumerate(group_list):
                if gname in geoms:
                    sgroup[gid] = gi
            if gname in SHIN_TARGET_GEOMS:
                tier[gid] = 0
            elif gname in TORSO_TARGET_GEOMS:
                tier[gid] = 2
            elif gname in HEAD_TARGET_GEOMS:
                tier[gid] = 3
            elif gname in IGNORED_TARGET_GEOMS:
                tier[gid] = -1  # 忽略层
            else:
                tier[gid] = 1  # mid:其余全部碰撞 geom
        self._robot = robot.to(device)
        self._sgroup = sgroup.to(device)
        self._tier = tier.to(device)

        self._ncon_alloc = int(self._data.contact.geom.shape[0])
        dev_wp = wp.get_device(device)
        self._dev_wp = dev_wp
        with wp.ScopedDevice(dev_wp):
            self._cids_t = torch.arange(self._ncon_alloc, dtype=torch.int32, device=device)
            self._cids_wp = wp.from_torch(self._cids_t)
            self._cforces_wp = wp.zeros(self._ncon_alloc, dtype=wp.spatial_vector, device=dev_wp)
        self._nworld = int(self._data.nworld)

    def extract(self) -> torch.Tensor:
        """(nworld, 2, 6, 4) bool,全向量化零同步。"""
        with wp.ScopedDevice(self._dev_wp):
            mjwarp.contact_force(self._model, self._data, self._cids_wp, False,
                                 self._cforces_wp)
        forces = wp.to_torch(self._cforces_wp)[:, :3]
        force_mag = torch.linalg.norm(forces, dim=1)
        geom = wp.to_torch(self._data.contact.geom).long()
        worldid = wp.to_torch(self._data.contact.worldid).long()
        nacon = wp.to_torch(self._data.nacon).reshape(-1)[0]

        valid = (self._cids_t.long() < nacon) & (force_mag > HIT_FORCE_N) & (worldid >= 0)
        g0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
        g1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))
        rb0, rb1 = self._robot[g0], self._robot[g1]
        sg0, sg1 = self._sgroup[g0], self._sgroup[g1]
        tr0, tr1 = self._tier[g0], self._tier[g1]

        # 无同步 scatter:无效的接触指向丢弃行 nworld,index_put 纯 device 侧
        out = torch.zeros(self._nworld + 1, 2, 6, 4, dtype=torch.bool, device=self._device)
        trash = torch.full_like(worldid, self._nworld)
        # 两个接触方向 × 两个攻击方,共四种有效组合:
        # attacker a 打 b:(geom0∈a组 且 geom1∈b层) 或 (geom1∈a组 且 geom0∈b层)
        cases = [
            ((rb0 == 0) & (sg0 >= 0) & (rb1 == 1) & (tr1 >= 0), sg0, tr1, 0),
            ((rb1 == 0) & (sg1 >= 0) & (rb0 == 1) & (tr0 >= 0), sg1, tr0, 0),
            ((rb0 == 1) & (sg0 >= 0) & (rb1 == 0) & (tr1 >= 0), sg0, tr1, 1),
            ((rb1 == 1) & (sg1 >= 0) & (rb0 == 0) & (tr0 >= 0), sg1, tr0, 1),
        ]
        for cond, sg, tr, atk in cases:
            hit = valid & cond
            wid = torch.where(hit, worldid, trash)
            gi = torch.where(hit, sg, torch.zeros_like(sg))
            ti = torch.where(hit, tr, torch.zeros_like(tr))
            out[wid, torch.full_like(wid, atk), gi, ti] = True
        return out[:self._nworld]

    def extract_forces(self) -> torch.Tensor:
        """(nworld, 2, 6, 4) float:每 cell 本控制步最大接触力幅(无接触为 0)。
        诊断用途——计分只看超阈布尔,仪器诚实性审查需要力幅分布。"""
        with wp.ScopedDevice(self._dev_wp):
            mjwarp.contact_force(self._model, self._data, self._cids_wp, False,
                                 self._cforces_wp)
        forces = wp.to_torch(self._cforces_wp)[:, :3]
        force_mag = torch.linalg.norm(forces, dim=1)
        geom = wp.to_torch(self._data.contact.geom).long()
        worldid = wp.to_torch(self._data.contact.worldid).long()
        nacon = wp.to_torch(self._data.nacon).reshape(-1)[0]
        valid = (self._cids_t.long() < nacon) & (worldid >= 0)
        g0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
        g1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))
        rb0, rb1 = self._robot[g0], self._robot[g1]
        sg0, sg1 = self._sgroup[g0], self._sgroup[g1]
        tr0, tr1 = self._tier[g0], self._tier[g1]
        out = torch.zeros(self._nworld + 1, 2, 6, 4, device=self._device)
        trash = torch.full_like(worldid, self._nworld)
        cases = [
            ((rb0 == 0) & (sg0 >= 0) & (rb1 == 1) & (tr1 >= 0), sg0, tr1, 0),
            ((rb1 == 0) & (sg1 >= 0) & (rb0 == 1) & (tr0 >= 0), sg1, tr0, 0),
            ((rb0 == 1) & (sg0 >= 0) & (rb1 == 0) & (tr1 >= 0), sg0, tr1, 1),
            ((rb1 == 1) & (sg1 >= 0) & (rb0 == 0) & (tr0 >= 0), sg1, tr0, 1),
        ]
        for cond, sg, tr, atk in cases:
            hit = valid & cond
            wid = torch.where(hit, worldid, trash)
            gi = torch.where(hit, sg, torch.zeros_like(sg))
            ti = torch.where(hit, tr, torch.zeros_like(tr))
            fm = torch.where(hit, force_mag, torch.zeros_like(force_mag))
            idx = (wid, torch.full_like(wid, atk), gi, ti)
            out[idx] = torch.maximum(out[idx], fm)
        return out[:self._nworld]
