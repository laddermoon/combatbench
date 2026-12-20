"""T-scoring:打击计分状态机 truth table(SPEC_V2_3 冲量质量制;骨架沿用 V2.1 §4)——纯 torch,无物理依赖。

构造合成逐控制步数据精确验证:
  窗口半开 [s,e)、冲量质量增量、miss 结算、截断不罚、链式执行、方向/席位选择。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from strike_scoring import StrikeScorer


class FakeAtomTab:
    """两 clip:clip5 窗口 [10,20],clip7 窗口 [0,10](其余无原子段)。"""

    def __init__(self, dev):
        self.c_atom_s = torch.zeros(9, dtype=torch.long, device=dev)
        self.c_atom_e = torch.zeros(9, dtype=torch.long, device=dev)
        self.c_atom_s[5] = 10
        self.c_atom_e[5] = 20
        self.c_atom_s[7] = 0
        self.c_atom_e[7] = 10


def make_extras(L, n, dev):
    return {
        'motion_a_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'motion_b_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'frame_a_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'frame_b_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'impulse_steps': torch.zeros(L, n, 2, 4, 2, dtype=torch.float32, device=dev),
        'active_steps': torch.ones(L, n, dtype=torch.bool, device=dev),
    }


def seq(sc, motion, frames, imp=None, dev='cpu', rb=0, active=None):
    """跑一个 5 控制步 macro;imp = {(l,d,g,cls): N·s}。"""
    ex = make_extras(5, 1, dev)
    ex['motion_a_steps' if rb == 0 else 'motion_b_steps'][:] = motion
    ex['frame_a_steps' if rb == 0 else 'frame_b_steps'][:] = torch.as_tensor(frames)[..., None]
    for k, v in (imp or {}).items():
        ex['impulse_steps'][k[0], 0, k[1], k[2], k[3]] = v
    if active is not None:
        ex['active_steps'][:] = active
    return sc.process_macro(ex)


def approx(a, b, tol=1e-5):
    return abs(a - b) < tol


def run():
    dev = 'cpu'
    passed = []
    clips = [5, 7]
    groups = torch.zeros(2, 4, dtype=torch.bool)
    groups[0, 3] = True   # seat0: R_FOOT(腿法 W_LIMB=1)
    groups[1, 0] = True   # seat1: L_HAND(拳法 W_LIMB=0)

    def fresh(seat=0, rb=0):
        sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
        sc.set_attacker(torch.arange(1), rb, [seat])
        return sc

    # ---- 用例1:腿法四肢冲量 5.5 N·s → Q=1*(5.5-0.5)/10=0.5;执行结束不罚 ----
    sc = fresh()
    out = seq(sc, 5, range(5, 10))
    assert out['exec_starts'].item() == 1.0 and out['hit_points'].item() == 0.0
    out = seq(sc, 5, range(10, 15), {(2, 0, 3, 0): 5.5,
                                     (2, 0, 0, 1): 50.0})   # 非本席组(L_HAND)核心——不计
    assert approx(out['hit_points'].item(), 0.5), out['hit_points'].item()
    assert out['limb_hits'].item() == 1.0 and out['core_hits'].item() == 0.0
    out = seq(sc, 5, range(15, 20))
    assert out['miss_pen'].item() == 0.0 and out['exec_ends'].item() == 0.0
    out = seq(sc, 5, range(20, 25))
    assert out['exec_ends'].item() == 1.0 and out['miss_pen'].item() == 0.0
    passed.append('case1 leg limb impulse quality, no miss')

    # ---- 用例2:全程无冲量 → miss 罚;frame==e 半开窗口外冲量不计 ----
    sc = fresh()
    for base in (5, 10, 15):
        seq(sc, 5, range(base, base + 5))
    out = seq(sc, 5, range(20, 25), {(0, 0, 3, 1): 99.0})
    assert out['hit_points'].item() == 0.0, 'frame==e 窗口外冲量不应计分'
    assert out['miss_pen'].item() == -1.0 and out['misses'].item() == 1.0
    passed.append('case2 whiff penalty, half-open window')

    # ---- 用例3:核心 10.5(q=1→3)+ 四肢 10.5(q=1→1)= 腿法共 4,逐步增量 ----
    sc = fresh()
    out = seq(sc, 5, range(10, 15), {(0, 0, 3, 0): 10.5, (2, 0, 3, 1): 10.5})
    assert approx(out['hit_points'].item(), 4.0), out['hit_points'].item()
    passed.append('case3 core+limb additive for leg')

    # ---- 用例4:质量无上限:核心 100.5 → q=10 → 30 ----
    sc = fresh()
    out = seq(sc, 5, range(10, 15), {(1, 0, 3, 1): 100.5})
    assert approx(out['hit_points'].item(), 30.0), out['hit_points'].item()
    passed.append('case4 uncapped quality')

    # ---- 用例5:地板:0.3 N·s 擦碰 → 0 分且算 miss;多步累积过线才发分 ----
    sc = fresh()
    seq(sc, 5, range(5, 10))
    seq(sc, 5, range(10, 15), {(0, 0, 3, 1): 0.3})
    seq(sc, 5, range(15, 20))
    out = seq(sc, 5, range(20, 25))
    assert out['hit_points'].item() == 0.0 and out['misses'].item() == 1.0, '低于地板=miss'
    sc = fresh()
    seq(sc, 5, range(10, 15), {(0, 0, 3, 1): 0.3, (3, 0, 3, 1): 0.7})   # 累计 1.0 → q=0.05 → 0.15
    out = seq(sc, 5, range(15, 20))
    out2 = seq(sc, 5, range(20, 25))
    assert out2['misses'].item() == 0.0
    passed.append('case5 floor + cumulative crossing')

    # ---- 用例6:拳法(seat1 L_HAND)打肢体不得分、不算 miss、记被格挡 ----
    sc = fresh(seat=1)
    out = seq(sc, 7, range(0, 5), {(1, 0, 0, 0): 6.0})
    assert out['hit_points'].item() == 0.0, '拳法打肢体 0 分'
    out = seq(sc, 7, range(10, 15))   # frame>=e=10 → 执行结束
    assert out['misses'].item() == 0.0 and out['miss_pen'].item() == 0.0, '拳打肢体不算 miss'
    assert out['blocked'].item() == 1.0
    sc = fresh(seat=1)   # 拳打核心 10.5 → 3
    out = seq(sc, 7, range(0, 5), {(1, 0, 0, 1): 10.5})
    assert approx(out['hit_points'].item(), 3.0)
    passed.append('case6 punch limb 0 points / blocked / not miss')

    # ---- 用例7:回合截断不罚 ----
    sc = fresh()
    seq(sc, 5, range(5, 10))
    out = seq(sc, 5, range(20, 25), active=False)
    assert out['miss_pen'].item() == 0.0 and out['exec_ends'].item() == 0.0
    sc.end_episode(torch.arange(1))
    assert not bool(sc.exec_active.any()) and float(sc.j_core.sum()) == 0.0
    passed.append('case7 truncation no penalty')

    # ---- 用例8:robot_b 攻击者方向 dim=1 与席位组选择 ----
    sc = fresh(seat=1, rb=1)
    out = seq(sc, 7, range(0, 5), {(1, 1, 0, 1): 10.5}, rb=1)
    assert approx(out['hit_points'].item(), 3.0)
    sc2 = fresh(seat=1, rb=1)
    out = seq(sc2, 7, range(0, 5), {(1, 0, 0, 1): 10.5}, rb=1)   # 方向0 不计
    assert out['hit_points'].item() == 0.0
    passed.append('case8 robot_b direction + group selectivity')

    # ---- 用例9:inference_mode 混合上下文回归 ----
    sc = StrikeScorer(2, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(2), 1, [1, 1])
    ex = make_extras(4, 2, dev)
    ex['motion_b_steps'][:] = 7
    ex['frame_b_steps'][0] = 2
    ex['frame_b_steps'][1] = 3
    ex['frame_b_steps'][2] = 12
    ex['impulse_steps'][1, :, 1, 0, 1] = 10.5
    with torch.inference_mode():
        out = sc.process_macro(ex)
    assert approx(out['hit_points'][0].item(), 3.0)
    sc.end_episode(torch.arange(2))
    sc.set_attacker(torch.arange(2), 1, [0, 1])
    with torch.inference_mode():
        out = sc.process_macro(ex)
    _ = float(sc.p_j.sum())
    passed.append('case9 inference_mode mixed-context no crash')

    print(f'T-scoring PASS {len(passed)}/9:')
    for p in passed:
        print('  ok:', p)


if __name__ == '__main__':
    run()
