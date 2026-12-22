"""T1 纯逻辑单测:原子段表装载/锚点分类/锁定判定/掩码数学(无需 GPU/MuJoCo)。

运行: python3 -m pytest test_atom_table.py -x -q   或   python3 test_atom_table.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from atom_table import load_atom_table  # noqa: E402

LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite')


def load_lib():
    cm = json.loads((LIB / 'clips_meta.json').read_text())
    ai = json.loads((LIB / 'anchor_info.json').read_text())
    return cm, ai


class TestAtomTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cm, ai = load_lib()
        cls.cm, cls.ai = cm, ai
        cls.tab = load_atom_table(cm, ai['anchors'], 'cpu')
        cls.a_motion = torch.as_tensor([a['clip'] for a in ai['anchors']], dtype=torch.long)
        cls.a_frame = torch.as_tensor([a['t'] for a in ai['anchors']], dtype=torch.long)
        cls.a_cont = torch.as_tensor(ai['continuation'], dtype=torch.long)

    def test_clip_counts(self):
        self.assertEqual(int(self.tab.c_has_atom.sum().item()), 21)  # 13攻+6防+2起身
        self.assertEqual(self.tab.n_clips, 29)

    def test_roundhouse_roles(self):
        """roundhouse clip0 atom [10,75]: entry t=0,5,10;interior 15..75;post 80..95。"""
        aids = [i for i in range(self.tab.n_anchors) if int(self.a_motion[i]) == 0]
        roles = [(int(self.a_frame[i]),
                  'entry' if self.tab.a_is_entry[i] else
                  'interior' if self.tab.a_is_interior[i] else
                  'post' if self.tab.a_is_post[i] else 'free') for i in aids]
        expect = ([(0, 'entry'), (5, 'entry'), (10, 'entry')]
                  + [(5 * k, 'interior') for k in range(3, 16)]
                  + [(5 * k, 'post') for k in range(16, 20)])
        self.assertEqual(roles, expect)

    def test_movement_clips_free(self):
        """无原子段 clip 的锚点三类全 False(free)。"""
        n_free_clips = 0
        for cid in range(self.tab.n_clips):
            if bool(self.tab.c_has_atom[cid]):
                continue
            n_free_clips += 1
            aids = [i for i in range(self.tab.n_anchors) if int(self.a_motion[i]) == cid]
            for i in aids:
                self.assertFalse(bool(self.tab.a_is_entry[i] or self.tab.a_is_interior[i] or self.tab.a_is_post[i]))
        self.assertEqual(n_free_clips, 8)

    def test_lock_truth_table(self):
        """locked ⇔ has_atom ∧ f < e;in_atom ⇔ has_atom ∧ s ≤ f ≤ e(闭区间)。"""
        for cid in range(self.tab.n_clips):
            if not bool(self.tab.c_has_atom[cid]):
                continue
            s, e = int(self.tab.c_atom_s[cid]), int(self.tab.c_atom_e[cid])
            m = torch.full((6,), cid, dtype=torch.long)
            f = torch.as_tensor([s, e - 1, e, e + 1, max(0, s - 1), 0], dtype=torch.long)
            locked = self.tab.locked(m, f)
            in_atom = self.tab.in_atom_frames(m, f)
            # f=s: locked(entry 必锁)且 in_atom
            self.assertTrue(bool(locked[0]) and bool(in_atom[0]))
            # f=e-1: locked 且 in_atom
            self.assertTrue(bool(locked[1]) and bool(in_atom[1]))
            # f=e: 不 locked 但 in_atom(闭区间端点)
            self.assertFalse(bool(locked[2]))
            self.assertTrue(bool(in_atom[2]))
            # f=e+1: 既不 locked 也不 in_atom
            self.assertFalse(bool(locked[3]) or bool(in_atom[3]))

    def test_supine_clamp(self):
        """getup_supine: atom [0,95](钳位),adjustment=-4 记录在案。"""
        cid = [i for i, m in enumerate(self.cm) if m['name'] == 'getup_supine_cmu_140_08'][0]
        self.assertEqual(int(self.tab.c_atom_s[cid]), 0)
        self.assertEqual(int(self.tab.c_atom_e[cid]), 95)
        self.assertEqual(self.tab.adjustments.get('getup_supine_cmu_140_08'), -4)

    def test_locked_cont_exists(self):
        """数学不变量:任意 locked 位置(锚点帧)cont != -1。

        遍历全部锚点:若 (clip, f) 锁定,则 cont(该锚点) >= 0。
        """
        n_locked = 0
        for aidx in range(self.tab.n_anchors):
            cid = int(self.a_motion[aidx])
            f = int(self.a_frame[aidx])
            m = torch.as_tensor([cid])
            if bool(self.tab.locked(m, torch.as_tensor([f]))[0]):
                n_locked += 1
                self.assertGreaterEqual(int(self.a_cont[aidx]), 0,
                                        f'locked 位置 cont=-1: clip{cid} f{f}')
        self.assertGreater(n_locked, 0)

    def test_free_cont_never_interior(self):
        """数学不变量:自由态锚点(未锁)的 cont 永不落 interior。

        即 cont 为 interior ⇒ 当前位置必为 locked。这是 free 掩码不需要
        cont 例外修正的完备性证明(规格 §2 注释)的机器验证。
        """
        for aidx in range(self.tab.n_anchors):
            cid = int(self.a_motion[aidx])
            f = int(self.a_frame[aidx])
            is_locked = bool(self.tab.locked(torch.as_tensor([cid]), torch.as_tensor([f]))[0])
            cont = int(self.a_cont[aidx])
            if cont < 0:
                continue
            if not is_locked and bool(self.tab.a_is_interior[cont]):
                self.fail(f'自由态锚点 clip{cid} f{f} 的 cont={cont} 是 interior——掩码公式不完备!')

    def test_jump_forbidden_nonempty(self):
        """interior 全局表非空且与 entry/post 互斥。"""
        inter = self.tab.a_is_interior
        self.assertGreater(int(inter.sum()), 0)
        self.assertFalse(bool((inter & self.tab.a_is_entry).any()))
        self.assertFalse(bool((inter & self.tab.a_is_post).any()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
