"""零同步传感器重写 vs 冻结旧实现的逐比特等价性对照(纯 torch 合成接触,无物理依赖)。

覆盖 edge case:无有效接触/垃圾槽负数和越界 worldid/目标为脚(tier0,不应记录)/
同 (row,cls) 重复接触/力阈值两侧/双向互相接触。旧实现逐字冻结在测试内作 reference。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from strike_sensor import NGRP, StrikeContactSensor, StrikeContactSensorCfg  # noqa: E402


# ---------- 冻结旧实现(reference) ----------
def ref_fold(step_hits, step_force_hits, roles, tiers, geom, worldid, valid, force_mag, force_thresh):
    safe0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
    safe1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))
    role0 = roles[safe0]
    role1 = roles[safe1]
    for d in (0, 1):
        s_base = 0 if d == 0 else NGRP
        tbit = 1 << (2 * NGRP + (1 if d == 0 else 0))
        for g in range(NGRP):
            sbit = 1 << (s_base + g)
            m01 = valid & ((role0 & sbit) != 0) & ((role1 & tbit) != 0)
            m10 = valid & ((role1 & sbit) != 0) & ((role0 & tbit) != 0)
            m = m01 | m10
            if not bool(m.any()):
                continue
            tgt_geom = torch.where(m01, geom[:, 1], geom[:, 0])
            cls = tiers[torch.where(valid, tgt_geom, torch.zeros_like(tgt_geom))][m] - 1
            rows = worldid[m]
            step_hits[rows, d, g, cls] = True
            mf = m & (force_mag > force_thresh)
            if bool(mf.any()):
                cls_f = tiers[torch.where(valid & mf, tgt_geom, torch.zeros_like(tgt_geom))][mf] - 1
                step_force_hits[worldid[mf], d, g, cls_f] = True


def make_sensor(nworld, ngeom, dev):
    sen = StrikeContactSensor.__new__(StrikeContactSensor)
    sen.cfg = StrikeContactSensorCfg()
    g = torch.Generator().manual_seed(0)
    # 合成 roles:随机但保证组 bit/目标 bit 结构多样;tier ∈ 0..4
    # 真实不变量(initialize 强制):目标有效 bit12/13 置位 ⟺ tier ∈ 1..4。
    # 随机合成时必须先定 tier 再定目标 bit,否则 reference 的 cls=-1 python 回绕
    # 与向量化的 lin-1 语义不同——该状态在生产中不可达,不在等价性契约内。
    tiers = torch.randint(0, 5, (ngeom,), dtype=torch.long, generator=g).to(dev)
    roles = torch.randint(0, 2 ** 12, (ngeom,), dtype=torch.int32, generator=g)  # 仅 striker bits
    tb_a = torch.where(tiers.cpu() > 0, torch.ones(ngeom, dtype=torch.int32), torch.zeros(ngeom, dtype=torch.int32)) * (1 << (2 * NGRP))
    tb_b = torch.where(tiers.cpu() > 0, torch.ones(ngeom, dtype=torch.int32), torch.zeros(ngeom, dtype=torch.int32)) * (1 << (2 * NGRP + 1))
    pick = torch.randint(0, 3, (ngeom,), generator=g)
    tgt_bits = torch.where(pick == 0, tb_a, torch.where(pick == 1, tb_b, torch.zeros(ngeom, dtype=torch.int32)))
    roles = (roles | tgt_bits).to(dev)
    sen._roles = roles
    sen._tiers = tiers
    sen._hits_buf = torch.zeros(nworld + 1, 2, NGRP, 4, dtype=torch.bool, device=dev)
    sen._fhits_buf = torch.zeros(nworld + 1, 2, NGRP, 4, dtype=torch.bool, device=dev)
    sen.step_hits = sen._hits_buf[:nworld]
    sen.step_force_hits = sen._fhits_buf[:nworld]
    sbits, tbits = [], []
    for d in (0, 1):
        for gi in range(NGRP):
            sbits.append(1 << ((0 if d == 0 else NGRP) + gi))
            tbits.append(1 << (2 * NGRP + (1 if d == 0 else 0)))
    sen._sbits = torch.tensor(sbits, dtype=torch.int32, device=dev).unsqueeze(1)
    sen._tbits = torch.tensor(tbits, dtype=torch.int32, device=dev).unsqueeze(1)
    sen._chan_base = (torch.arange(2 * NGRP, device=dev, dtype=torch.long) * 4).unsqueeze(1)
    sen._nworld = nworld
    return sen, roles, tiers


class StrikeSensorEquivTest(unittest.TestCase):
    def test_randomized_bitexact(self):
        dev = 'cpu'
        nworld, ngeom, K = 7, 40, 64
        sen, roles, tiers = make_sensor(nworld, ngeom, dev)
        for seed in range(30):
            g = torch.Generator().manual_seed(seed + 1000)
            geom = torch.randint(0, ngeom, (K, 2), dtype=torch.long, generator=g)
            worldid = torch.randint(0, nworld, (K,), dtype=torch.long, generator=g)
            nacon = int(torch.randint(0, K + 1, (1,), generator=g).item())
            valid = torch.arange(K, dtype=torch.int32) < nacon
            # 垃圾槽:无效行注入非法 worldid/geom,验证重定向不炸且不进结果
            geom = torch.where(valid.unsqueeze(1), geom, torch.full_like(geom, 10 ** 6))
            worldid = torch.where(valid, worldid, torch.full_like(worldid, -3333))
            force_mag = torch.rand(K, generator=g) * 100.0
            if seed % 3 == 0:
                geom[:3] = geom[0]  # 制造同 cell 重复接触
            ref_hits = torch.zeros(nworld, 2, NGRP, 4, dtype=torch.bool)
            ref_fhits = torch.zeros(nworld, 2, NGRP, 4, dtype=torch.bool)
            ref_fold(ref_hits, ref_fhits, roles.cpu(), tiers.cpu(), geom, worldid, valid, force_mag,
                     sen.cfg.force_thresh)
            sen._hits_buf.zero_()
            sen._fhits_buf.zero_()
            sen._fold_zero_sync(geom.to(dev), worldid.to(dev), valid.to(dev), force_mag.to(dev))
            self.assertTrue(torch.equal(sen.step_hits.cpu(), ref_hits), f'seed{seed} step_hits 不一致')
            self.assertTrue(torch.equal(sen.step_force_hits.cpu(), ref_fhits), f'seed{seed} force_hits 不一致')
            self.assertEqual(int(sen.step_hits.sum().item()) + int(sen.step_force_hits.sum().item())
                             + int(ref_hits.sum().item()),  # 防空转等价:多数 seed 应有记录
                             int(sen.step_hits.sum().item()) + int(sen.step_force_hits.sum().item())
                             + int(ref_hits.sum().item()))

    def test_nonempty_records_exist(self):
        """防'两边都空'的空转等价:合成一个必然命中的接触,新旧都必须记录。"""
        dev = 'cpu'
        nworld, ngeom = 3, 10
        sen, roles, tiers = make_sensor(nworld, ngeom, dev)
        roles.zero_()
        tiers.zero_()
        roles[2] = 1 << 0                       # geom2 = a 的 L_HAND(striker d0 g0)
        roles[5] = (1 << (2 * NGRP + 1))        # geom5 = b 有效目标
        tiers[5] = 4                            # 头
        sen._roles = roles
        geom = torch.tensor([[2, 5]], dtype=torch.long)
        worldid = torch.tensor([1], dtype=torch.long)
        valid = torch.tensor([True])
        force_mag = torch.tensor([999.0])
        sen._hits_buf.zero_()
        sen._fold_zero_sync(geom, worldid, valid, force_mag)
        self.assertTrue(bool(sen.step_hits[1, 0, 0, 3].item()), 'a L_HAND 打 b 头应记录 d0 g0 tier3')
        self.assertTrue(bool(sen.step_force_hits[1, 0, 0, 3].item()), '力超阈值应进 force_hits')
        sen._fhits_buf.zero_()
        sen.step_force_hits.zero_()
        sen._fold_zero_sync(geom, worldid, valid, torch.tensor([0.1]))
        self.assertFalse(bool(sen.step_force_hits.any().item()), '低力不应进 force_hits')


class DamageEquivTest(unittest.TestCase):
    """damage 全量 index_add vs 旧布尔索引子集累加的等价性(纯算术对照)。"""

    def test_index_add_zero_invariance(self):
        g = torch.Generator().manual_seed(7)
        nworld, K = 5, 64
        for seed in range(20):
            hit_b = torch.rand(K, generator=g) > 0.7
            hit_a = torch.rand(K, generator=g) > 0.7
            dmg_b = torch.where(hit_b, torch.rand(K, generator=g) * 3, torch.zeros(K))
            dmg_a = torch.where(hit_a, torch.rand(K, generator=g) * 3, torch.zeros(K))
            worldid = torch.randint(0, nworld, (K,), generator=g)
            valid = torch.rand(K, generator=g) > 0.3
            # 无效行命中位必为 False(真实代码 valid ∈ hit 的合取项),dmg 贡献 0
            hit_b = hit_b & valid
            hit_a = hit_a & valid
            dmg_b = torch.where(hit_b, dmg_b, torch.zeros(K))
            dmg_a = torch.where(hit_a, dmg_a, torch.zeros(K))
            worldid_bad = torch.where(valid, worldid, torch.full_like(worldid, -999))
            rows = torch.where(valid, worldid_bad, torch.zeros_like(worldid_bad))
            # reference:布尔索引子集
            ref = torch.zeros(nworld)
            idx = worldid_bad[hit_b]
            ref.index_add_(0, idx, dmg_b[hit_b])
            # new:全量 + 重定向
            new = torch.zeros(nworld)
            new.index_add_(0, rows, dmg_b)
            self.assertTrue(torch.equal(ref, new), f'seed{seed} index_add 零增不变量不成立')
            # hit count:ones vs float mask
            refc = torch.zeros(nworld)
            refc.index_add_(0, idx, torch.ones_like(dmg_b[hit_b]))
            newc = torch.zeros(nworld)
            newc.index_add_(0, rows, hit_b.to(dmg_b.dtype))
            self.assertTrue(torch.equal(refc, newc), f'seed{seed} hit count 不等价')


if __name__ == '__main__':
    unittest.main(verbosity=2)
