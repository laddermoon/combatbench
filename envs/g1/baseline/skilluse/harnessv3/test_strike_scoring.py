"""T-scoring:打击计分状态机 truth table(SPEC_V2_1 §4 + V31 交割时序)——纯 torch,无物理依赖。

构造合成逐控制步数据精确验证:
  窗口半开 [s,e)、命中升级 telescoping 至峰值、V31 原子段末步一次性交割、
  中断丢弃、截断不罚、链式执行、方向/席位选择。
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
    _st = torch.zeros(L, n, 2, 6, 4, dtype=torch.bool, device=dev)
    return {
        'strike_force_steps': _st,   # 与 strike_steps 同一张量:旧用例碰到==力过阈值命中
        'motion_a_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'motion_b_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'frame_a_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'frame_b_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'strike_steps': _st,
        'active_steps': torch.ones(L, n, dtype=torch.bool, device=dev),
    }


def run():
    dev = 'cpu'
    passed = []
    # 席位:attack_clip_ids = [5,7](seat0→clip5 window[10,20],seat1→clip7 window[0,10])
    clips = [5, 7]
    groups = torch.zeros(2, 6, dtype=torch.bool)
    groups[0, 3] = True   # seat0: R_FOOT
    groups[1, 0] = True   # seat1: L_HAND

    # ---- 用例1:四肢命中一次 +1,然后 miss 不再罚(执行已计分) ----
    sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(1), 0, [0])
    ex = make_extras(5, 1, dev)
    # macro1: motion=5 frame 5..9(起手,窗口外)
    ex['motion_a_steps'][:] = 5
    ex['frame_a_steps'][:] = torch.arange(5, 10)[..., None]
    out = sc.process_macro(ex)
    assert out['exec_starts'].item() == 1.0, 'frame5<s=10 锁定即执行开始'
    assert out['hit_points'].item() == 0.0 and out['miss_pen'].item() == 0.0
    # macro2: frame 10..14(窗口内),frame 12 四肢命中(seat0 R_FOOT=组3,方向0,目标四肢=cls0)
    ex2 = make_extras(5, 1, dev)
    ex2['motion_a_steps'][:] = 5
    ex2['frame_a_steps'][:] = torch.arange(10, 15)[..., None]
    ex2['strike_steps'][2, 0, 0, 3, 1] = True   # 四肢
    ex2['strike_steps'][2, 0, 0, 0, 2] = True   # 非本席组(L_HAND)核心——不应计
    out = sc.process_macro(ex2)
    assert out['hit_points'].item() == 0.0, 'V31:命中发生的 macro 不交割(原子段末步才入账)'
    assert out['limb_hits'].item() == 1.0 and out['core_hits'].item() == 0.0
    # macro3: frame 15..19 无接触;frame 19 仍是窗口内(半开 [10,20))
    ex3 = make_extras(5, 1, dev)
    ex3['motion_a_steps'][:] = 5
    ex3['frame_a_steps'][:] = torch.arange(15, 20)[..., None]
    out = sc.process_macro(ex3)
    assert out['miss_pen'].item() == 0.0 and out['exec_ends'].item() == 0.0, 'frame19 窗口内,执行未结束'
    # macro4: frame 20..24——frame20=e 锁定释放,执行结束;已得分不罚
    ex4 = make_extras(5, 1, dev)
    ex4['motion_a_steps'][:] = 5
    ex4['frame_a_steps'][:] = torch.arange(20, 25)[..., None]
    out = sc.process_macro(ex4)
    assert out['exec_ends'].item() == 1.0, 'frame20=e 执行应结束'
    assert out['hit_points'].item() == 1.0, f'V31:原子段末步一次性交割 +1, got {out["hit_points"].item()}'
    assert out['miss_pen'].item() == 0.0, '已命中执行结束不罚 −1'
    # 交割后下一 macro 不再重复入账
    ex5 = make_extras(5, 1, dev)
    ex5['motion_a_steps'][:] = 5
    ex5['frame_a_steps'][:] = torch.arange(25, 30)[..., None]
    out = sc.process_macro(ex5)
    assert out['hit_points'].item() == 0.0, '交割后不得重复入账'
    passed.append('case1 atom-end delivery: hit macro 0, end macro +1, no double-count')

    # ---- 用例2:全程无接触 → −1;窗口半开边界 frame==e 不算窗口 ----
    sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(1), 0, [0])
    for base in (5, 10, 15):
        exx = make_extras(5, 1, dev)
        exx['motion_a_steps'][:] = 5
        exx['frame_a_steps'][:] = torch.arange(base, base + 5)[..., None]
        if base == 15:
            # frame 19(窗口最后一帧)放接触——验证窗口内最后机会有效
            pass
        out = sc.process_macro(exx)
    exx = make_extras(5, 1, dev)
    exx['motion_a_steps'][:] = 5
    exx['frame_a_steps'][:] = torch.arange(20, 25)[..., None]
    exx['strike_steps'][0, 0, 0, 3, 2] = True   # frame20==e 的核心接触——窗口外,不应计
    out = sc.process_macro(exx)
    assert out['hit_points'].item() == 0.0, 'frame==e 半开窗口外命中不应计分'
    assert out['miss_pen'].item() == -1.0, f'全程无接触应罚 −1, got {out["miss_pen"].item()}'
    assert out['misses'].item() == 1.0
    passed.append('case2 whiff -1, half-open window boundary')

    # ---- 用例3:四肢先 +1 后核心,增量升级 1→3 共 +3 ----
    sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(1), 0, [0])
    ex = make_extras(5, 1, dev)
    ex['motion_a_steps'][:] = 5
    ex['frame_a_steps'][:] = torch.arange(10, 15)[..., None]
    ex['strike_steps'][0, 0, 0, 3, 1] = True   # 四肢先
    ex['strike_steps'][2, 0, 0, 3, 2] = True   # 核心后
    out = sc.process_macro(ex)
    assert out['hit_points'].item() == 0.0, 'V31:执行未结束不交割'
    ex2 = make_extras(6, 1, dev)   # frame 15..20——frame20=e 锁定释放,执行自然结束
    ex2['motion_a_steps'][:] = 5
    ex2['frame_a_steps'][:] = torch.arange(15, 21)[..., None]
    out = sc.process_macro(ex2)
    assert out['hit_points'].item() == 3.0, f'四肢+核心峰值 3 在末步交割, got {out["hit_points"].item()}'
    passed.append('case3 upgrade limb->core peak 3 released at atom end')

    # ---- 用例4:回合截断不罚 −1(active=0) ----
    sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(1), 0, [0])
    ex = make_extras(5, 1, dev)
    ex['motion_a_steps'][:] = 5
    ex['frame_a_steps'][:] = torch.arange(5, 10)[..., None]
    out = sc.process_macro(ex)  # 执行开始
    ex2 = make_extras(5, 1, dev)
    ex2['motion_a_steps'][:] = 5
    ex2['frame_a_steps'][:] = torch.arange(20, 25)[..., None]
    ex2['active_steps'][:] = False   # 回合已终止(post-termination 行)
    out = sc.process_macro(ex2)
    assert out['miss_pen'].item() == 0.0 and out['exec_ends'].item() == 0.0, '非活跃行不结算'
    sc.end_episode(torch.arange(1))
    assert not bool(sc.exec_active.any()), 'end_episode 清理执行状态'
    passed.append('case4 truncation no penalty')

    # ---- 用例5:robot_b 攻击者(防守席位训练)方向 dim=1 + seat1 L_HAND ----
    sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(1), 1, [1])   # rb=1, seat1(clip7,L_HAND=组0)
    ex = make_extras(5, 1, dev)
    ex['motion_b_steps'][:] = 7
    ex['frame_b_steps'][:] = torch.arange(0, 5)[..., None]   # clip7 窗口 [0,10)
    ex['strike_steps'][1, 0, 1, 0, 2] = True   # 方向1(b 打 a),L_HAND,核心
    out = sc.process_macro(ex)
    assert out['hit_points'].item() == 0.0, 'V31:执行未结束不交割'
    ex2 = make_extras(6, 1, dev)   # frame 5..10——frame10=e(clip7 窗口 [0,10))执行结束
    ex2['motion_b_steps'][:] = 7
    ex2['frame_b_steps'][:] = torch.arange(5, 11)[..., None]
    out = sc.process_macro(ex2)
    assert out['hit_points'].item() == 3.0, f'robot_b L_HAND 核心命中末步交割 +3, got {out["hit_points"].item()}'
    # 方向0(a 打 b)的同类接触不应计
    sc2 = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc2.set_attacker(torch.arange(1), 1, [1])
    ex['strike_steps'][:] = False
    ex['strike_steps'][1, 0, 0, 0, 2] = True   # 方向0——攻击者是 b,不计
    out = sc2.process_macro(ex)
    assert out['hit_points'].item() == 0.0, '反方向接触不应计分'
    passed.append('case5 robot_b direction + seat group selectivity')

    # ---- 用例6:inference_mode 混合上下文回归(P10 编排 smoke 实锤崩溃) ----
    # rollout 在 inference_mode 内 process_macro(rebind 使状态变 inference tensor),
    # 代际热切换在推理模式外 set_attacker/end_episode——不得 RuntimeError。
    sc = StrikeScorer(2, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(2), 1, [1, 1])
    ex = make_extras(4, 2, dev)
    ex['motion_b_steps'][:] = 7
    ex['frame_b_steps'][0] = 2
    ex['frame_b_steps'][1] = 3
    ex['frame_b_steps'][2] = 12
    ex['strike_steps'][1, :, 1, 0, 2] = True
    with torch.inference_mode():
        out = sc.process_macro(ex)     # rebind 在 inference_mode 内 → 状态成 inference tensor
    assert out['hit_points'][0].item() == 3.0
    # 推理模式外做代际热切换/回合清理(P10 崩溃点)——rebind 风格下应静默通过
    sc.end_episode(torch.arange(2))
    sc.set_attacker(torch.arange(2), 1, [0, 1])
    with torch.inference_mode():
        out = sc.process_macro(ex)     # 再次混合:inference 内 process + 之后外部读取
    _ = float(sc.p_j.sum())            # 外部读 inference tensor 合法(只有 inplace 非法)
    passed.append('case6 inference_mode mixed-context no crash')

    # ---- 用例7(V2.2.1):脚/小腿权重、拳打四肢=0、忽略目标无命中 ----
    def one_exec(grp_idx, cls, seat_groups):
        g = torch.zeros(2, 6, dtype=torch.bool)
        for i in seat_groups:
            g[0, i] = True
        sc7 = StrikeScorer(1, FakeAtomTab(dev), clips, g, dev)
        sc7.set_attacker(torch.arange(1), 0, [0])
        e = make_extras(11, 1, dev)
        e['motion_a_steps'][:] = 5
        e['frame_a_steps'][:] = torch.arange(10, 21).view(11, 1)
        if grp_idx is not None:
            e['strike_steps'][2, 0, 0, grp_idx, cls] = True
        return sc7.process_macro(e)
    FOOT, SHIN = 3, 5
    o = one_exec(FOOT, 2, [FOOT, SHIN]); assert o['hit_points'].item() == 3.0, o
    o = one_exec(SHIN, 2, [FOOT, SHIN]); assert o['hit_points'].item() == 1.5, o
    o = one_exec(FOOT, 1, [FOOT, SHIN]); assert o['hit_points'].item() == 1.0, o
    o = one_exec(SHIN, 1, [FOOT, SHIN]); assert o['hit_points'].item() == 0.5, o
    o = one_exec(SHIN, 2, [FOOT]); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 1.0, '未标注小腿不计分且记挥空'
    o = one_exec(0, 1, [0]); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 0.0, '拳打四肢=0分,但碰到了不算挥空'
    o = one_exec(0, 2, [0]); assert o['hit_points'].item() == 3.0, o
    # 先小腿核心(1.5)后脚核心:增量补到 3.0
    g = torch.zeros(2, 6, dtype=torch.bool); g[0, FOOT] = True; g[0, SHIN] = True
    sc7 = StrikeScorer(1, FakeAtomTab(dev), clips, g, dev); sc7.set_attacker(torch.arange(1), 0, [0])
    e = make_extras(11, 1, dev); e['motion_a_steps'][:] = 5
    e['frame_a_steps'][:] = torch.arange(10, 21).view(11, 1)
    e['strike_steps'][1, 0, 0, SHIN, 2] = True; e['strike_steps'][4, 0, 0, FOOT, 2] = True
    o = sc7.process_macro(e); assert abs(o['hit_points'].item() - 3.0) < 1e-6 and o['misses'].item() == 0.0, o
    passed.append('case7 foot/shin weights, punch-on-limb=0, unlisted part ignored')

    # ---- 用例8(V2.2.1):力阈值——碰到但没到阈值 = 不得分、不算挥空 ----
    def run8(touch=None, force=None, seat_groups=(3,)):
        g = torch.zeros(2, 6, dtype=torch.bool)
        for i in seat_groups:
            g[0, i] = True
        sc8 = StrikeScorer(1, FakeAtomTab(dev), clips, g, dev)
        sc8.set_attacker(torch.arange(1), 0, [0])
        e = make_extras(11, 1, dev)
        e['strike_force_steps'] = torch.zeros_like(e['strike_steps'])   # 拆开成两张独立张量
        e['motion_a_steps'][:] = 5
        e['frame_a_steps'][:] = torch.arange(10, 21).view(11, 1)
        if touch:
            e['strike_steps'][2, 0, 0, touch[0], touch[1]] = True
        if force:
            e['strike_force_steps'][2, 0, 0, force[0], force[1]] = True
            e['strike_steps'][2, 0, 0, force[0], force[1]] = True   # 力过阈值必然也是碰到
        return sc8.process_macro(e)
    o = run8(touch=(3, 2)); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 0.0 and o['miss_pen'].item() == 0.0, '碰到没到阈值:不得分不算挥空'
    o = run8(); assert o['misses'].item() == 1.0, '完全没碰到:挥空'
    o = run8(force=(3, 2)); assert o['hit_points'].item() == 3.0 and o['misses'].item() == 0.0
    o = run8(force=(0, 1), seat_groups=(0,)); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 0.0, '拳力过阈值打四肢:碰到,0 分,不算挥空'
    o = run8(touch=(0, 1), seat_groups=(0,)); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 0.0
    passed.append('case8 force threshold: sub-threshold touch is neither hit nor miss')

    # ---- 用例9(V2.2.2 C7 补全):小腿目标层(cls0)与头层(cls3)精确分值 + tier_hits 分桶 ----
    def one_exec9(grp_idx, cls, seat_groups):
        g = torch.zeros(2, 6, dtype=torch.bool)
        for i in seat_groups:
            g[0, i] = True
        sc9 = StrikeScorer(1, FakeAtomTab(dev), clips, g, dev)
        sc9.set_attacker(torch.arange(1), 0, [0])
        e = make_extras(11, 1, dev)
        e['motion_a_steps'][:] = 5
        e['frame_a_steps'][:] = torch.arange(10, 21).view(11, 1)
        e['strike_steps'][2, 0, 0, grp_idx, cls] = True
        return sc9.process_macro(e)
    FOOT, SHIN, HAND = 3, 5, 0
    # 小腿目标层(cls0):踢值 0.5 × 部位权重;拳 0 分记碰到免挥空
    o = one_exec9(FOOT, 0, [FOOT]); assert o['hit_points'].item() == 0.5, f'脚踢小腿=0.5×1.0: {o["hit_points"].item()}'
    o = one_exec9(SHIN, 0, [SHIN]); assert o['hit_points'].item() == 0.25, f'小腿踢小腿=0.5×0.5: {o["hit_points"].item()}'
    o = one_exec9(HAND, 0, [HAND]); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 0.0, '拳打小腿=0分记碰到免挥空'
    # 头层(cls3):踢/拳同价 5 × 部位权重
    o = one_exec9(FOOT, 3, [FOOT]); assert o['hit_points'].item() == 5.0, f'脚踢头=5: {o["hit_points"].item()}'
    o = one_exec9(HAND, 3, [HAND]); assert o['hit_points'].item() == 5.0, f'拳打头=5: {o["hit_points"].item()}'
    o = one_exec9(SHIN, 3, [SHIN]); assert o['hit_points'].item() == 2.5, f'小腿踢头=5×0.5: {o["hit_points"].item()}'
    # 拳中段(cls1)= 0 分记碰到(与小腿同哲学)
    o = one_exec9(HAND, 1, [HAND]); assert o['hit_points'].item() == 0.0 and o['misses'].item() == 0.0, '拳打中段=0分免挥空'
    # tier_hits 分桶(F8):头命中归 head 桶(索引3),其余桶为 0
    o = one_exec9(FOOT, 3, [FOOT])
    th = o['tier_hits'][0]
    assert th[3].item() == 1.0 and th[0].item() == 0.0 and th[2].item() == 0.0, f'头命中应只进 head 桶: {th}'
    o = one_exec9(FOOT, 0, [FOOT])
    th = o['tier_hits'][0]
    assert th[0].item() == 1.0 and th[3].item() == 0.0, f'小腿命中应只进 shin 桶: {th}'
    passed.append('case9 shin/head tier exact values + tier_hits bucketing')

    # ---- 用例10(V31):执行中断(锚点跳离攻击 clip=倒地重置场景)丢弃挂账,不交割 ----
    sc = StrikeScorer(1, FakeAtomTab(dev), clips, groups, dev)
    sc.set_attacker(torch.arange(1), 0, [0])
    ex = make_extras(5, 1, dev)
    ex['motion_a_steps'][:] = 5
    ex['frame_a_steps'][:] = torch.arange(10, 15)[..., None]
    ex['strike_steps'][2, 0, 0, 3, 2] = True   # 窗口内核心命中——pending=3
    out = sc.process_macro(ex)
    assert out['hit_points'].item() == 0.0, '执行中不交割'
    # 下一 macro:锚点跳离(倒地重置回 idle:motion 不再是攻击 clip)——end 触发但非自然完成
    ex2 = make_extras(5, 1, dev)
    ex2['motion_a_steps'][:] = 0   # idle motion,非攻击 clip
    ex2['frame_a_steps'][:] = torch.arange(0, 5)[..., None]
    out = sc.process_macro(ex2)
    assert out['hit_points'].item() == 0.0, 'V31:中断执行的挂账必须丢弃,不得交割'
    assert out['exec_ends'].item() == 1.0, '中断仍计为执行结束(状态机复位)'
    # 之后新执行从零开始:若残留 pending 会污染——验证干净起步
    ex3 = make_extras(11, 1, dev)
    ex3['motion_a_steps'][:] = 5
    ex3['frame_a_steps'][:] = torch.arange(10, 21)[..., None]
    ex3['strike_steps'][2, 0, 0, 3, 1] = True   # 新执行只命中四肢(1 分)
    out = sc.process_macro(ex3)
    assert out['hit_points'].item() == 1.0, f'新执行独立评定=1,残留污染会得 3: got {out["hit_points"].item()}'
    passed.append('case10 interrupted execution discards pending, no contamination')

    print(f'T-scoring PASS {len(passed)}/10:')
    for p in passed:
        print('  ok:', p)


if __name__ == '__main__':
    run()
