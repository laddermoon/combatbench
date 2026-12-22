"""League 环境层集成测试(V2.2.2 连续回合 + 五层计分,SPEC_V2_2_2 / REVIEW_V2_2_2 F2)。

V2.2.2 语义对照(V2.1 旧测试已全部重写):
  - 连续回合:倒地不终止,±r_down=20 定价后原地站立重置;
    唯一终止 = 随机截断/timeout(time_outs=1,bootstrap 处处一致);
  - 五层计分:strike 矩阵 [L,n,2,6,4](shin/mid/torso/head),踢表 0.5/1/3/5,拳表 0/0/3/5;
  - C3 重置协议:原地站立 + 面向对手 + ≥1m 间距 + idle 锚定(write→forward→anchor);
  - 奖励 = sign·K + shaping;K = hit_points + r_down×防守者倒地(挥空罚在零和核心外)。

分两层:
  逻辑层  —— 伪造 extras 驱动真实 scorer+assembly,逐分量精确验证;
  物理层  —— 真实 env 传送制造倒地,验证连续回合语义与 C3 重置协议端到端(含 F1/F5 回归)。
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_envs import LeagueCombatVecEnv, build_masked_actor  # noqa: E402
from specialist_common import build_masks, attack_clip_ids  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

_ENVS = {}


def make_league_env(agent_id=0, num_envs=2, **kwargs):
    """构造 league env 并按席位 bootstrap 版本池(随机初始权重,仅验证机制)。"""
    kwargs.setdefault('trunc_min', None)
    masks, n_attack = build_masks()
    env = LeagueCombatVecEnv(
        num_envs=num_envs, device=DEVICE, seed=0, lib=AMASS_RF,
        masks=masks, agent_id=agent_id, n_attack=n_attack, league_mode='specialist', **kwargs)
    for seat in range(n_attack + 1):
        opp = build_masked_actor(env.num_obs, env.n_choices, masks[seat], DEVICE, None)
        env.version_pool.add_actor((seat, 0), opp)
    allids = torch.arange(env.num_envs, device=DEVICE)
    env._reassign_opponents(allids)
    env._start_episode_segments(allids)
    return env


def get_env(agent_id=0, num_envs=2, **kwargs):
    """模块级缓存:env 构造重,相同配置复用(注意物理测试会弄脏状态,不复用)。"""
    key = (agent_id, num_envs, tuple(sorted(kwargs.items())))
    if key not in _ENVS:
        _ENVS[key] = make_league_env(agent_id=agent_id, num_envs=num_envs, **kwargs)
    return _ENVS[key]


def fake_extras(env, n, L=5):
    """伪造一个 macro 的逐控制步 extras——驱动真实 StrikeScorer.process_macro。"""
    dev = DEVICE
    _st = torch.zeros(L, n, 2, 6, 4, dtype=torch.bool, device=dev)   # V2.2.2: 4 目标层
    return {
        'strike_force_steps': _st,   # 与 strike_steps 同一张量:碰到==力过阈值命中
        # motion 默认 -1(非任何 clip)——zeros 会恰好等于 seat0 own clip(roundhouse=clip0)
        # 导致每个伪造用例都误触发执行状态机并跨用例污染。
        'motion_a_steps': torch.full((L, n), -1, dtype=torch.long, device=dev),
        'motion_b_steps': torch.full((L, n), -1, dtype=torch.long, device=dev),
        'frame_a_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'frame_b_steps': torch.zeros(L, n, dtype=torch.long, device=dev),
        'strike_steps': _st,
        'active_steps': torch.ones(L, n, dtype=torch.bool, device=dev),
        'fell_a': torch.zeros(n, dtype=torch.bool, device=dev),
        'fell_b': torch.zeros(n, dtype=torch.bool, device=dev),
        'locked_bnd_a': torch.ones(n, dtype=torch.bool, device=dev),  # 默认锁定(免 idle 干扰)
    }


def script_execution(env, ex, env_id, grp, with_hit):
    """编排一次完整执行:frame 5 起手(锁定)→ 窗口内(可命中)→ frame≥e 结束。"""
    own = int(attack_clip_ids()[0])          # 测试用攻击席位 0;env.scorer 构造时配置 rb=0
    s = int(env.h.atom_tab.c_atom_s[own]); e = int(env.h.atom_tab.c_atom_e[own])
    L = ex['motion_a_steps'].shape[0]
    assert L >= 4
    ex['motion_a_steps'][:, env_id] = own
    ex['frame_a_steps'][:, env_id] = e               # 默认停在 e(未锁定,防重启)
    ex['frame_a_steps'][0, env_id] = max(s - 2, 0)   # 窗口前锁定(locked_own: fr<e)
    ex['frame_a_steps'][1, env_id] = s + 2           # 窗口内
    ex['frame_a_steps'][2, env_id] = s + 3
    ex['frame_a_steps'][3, env_id] = e               # 到 e 释锁 → 执行完结结算
    if with_hit:
        ex['strike_steps'][1, env_id, 0, grp, 2] = True  # 窗口内躯干层命中(dim4 tier: 0shin/1mid/2torso/3head)
    return s, e


class TestRewardAssemblyV222(unittest.TestCase):
    """SPEC_V2_2_2 §C4/C7:rew = sign·K + shaping 逐分量精确验证(逻辑层,真实 scorer+assembly)。"""

    def setUp(self):
        # 逻辑用例共享缓存 env;scorer 执行状态跨用例清零,保证隔离。
        # miss_pen_mag 同样复位到 gen1 课表值(课表用例会改它)。
        from league_envs import miss_penalty_for_gen
        for env in _ENVS.values():
            env.scorer.exec_active.zero_()
            env.scorer.p_j.zero_()
            env.scorer.miss_pen_mag = miss_penalty_for_gen(1)

    def test_attacker_core_hit_exact(self):
        env = get_env(agent_id=0)
        n = 2
        ex = fake_extras(env, n)
        grp = 3  # seat0 roundhouse 主击打组 R_FOOT(脚权重 1.0 × 躯干层踢值 3 = 3.0)
        script_execution(env, ex, 0, grp, with_hit=True)
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)     # d<d_free → dist 项 0;locked → 无 idle
        rew, k_att, info = env._assemble_reward(ex, theta, d)
        # env0:躯干命中执行 → hit_points=+3,miss_pen=0;env1:全程 motion=-1 非 own clip → 无事件
        self.assertAlmostEqual(float(k_att[0]), 3.0, places=5)
        self.assertAlmostEqual(float(info['hit_points'][0]), 3.0, places=5)
        self.assertAlmostEqual(float(info['exec_starts'][0]), 1.0, places=5)
        self.assertAlmostEqual(float(info['exec_ends'][0]), 1.0, places=5)
        self.assertAlmostEqual(float(k_att[1]), 0.0, places=5)
        # F8:躯干命中应计入 tier_hits 的 torso 桶(dim1=2)
        self.assertAlmostEqual(float(info['tier_hits'][0][2]), 1.0, places=5)
        self.assertAlmostEqual(float(info['tier_hits'][0][0]), 0.0, places=5)
        # shaping 全零(theta=0,d<d_free,locked 无 idle,无倒地)→ rew == sign·K,攻击席位 sign=+1
        self.assertAlmostEqual(float(rew[0]), 3.0, places=5)
        self.assertAlmostEqual(float(rew[1]), 0.0, places=5)

    def test_attacker_whiff_penalty_exact(self):
        env = get_env(agent_id=0)
        env.scorer.miss_pen_mag = 1.0   # 固定量级测结算机制本身(课表见 test_miss_penalty_ramp_in)
        n = 2
        ex = fake_extras(env, n)
        grp = 3
        script_execution(env, ex, 0, grp, with_hit=False)   # 完整执行零接触
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)
        rew, k_att, info = env._assemble_reward(ex, theta, d)
        self.assertAlmostEqual(float(info['miss_pen'][0]), -1.0, places=5)
        self.assertAlmostEqual(float(info['misses'][0]), 1.0, places=5)
        self.assertAlmostEqual(float(k_att[0]), 0.0, places=5)     # 挥空罚在零和核心外
        self.assertAlmostEqual(float(rew[0]), -1.0, places=5)      # 攻击者本人仍吃罚

    def test_miss_penalty_ramp_in(self):
        """挥空罚课表:gen1-4=0 / 5-8=0.05 / 9+=0.1,经 set_generation 应用到 scorer。"""
        from league_envs import miss_penalty_for_gen
        for g, want in ((1, 0.0), (4, 0.0), (5, 0.05), (8, 0.05), (9, 0.1), (16, 0.1)):
            self.assertAlmostEqual(miss_penalty_for_gen(g), want, places=6)
        env = get_env(agent_id=0)
        n = 2
        for gen, expect_pen in ((1, 0.0), (5, -0.05), (9, -0.1)):
            env.set_generation(gen)
            self.assertAlmostEqual(float(env.scorer.miss_pen_mag), -expect_pen if expect_pen else 0.0, places=6)
            ex = fake_extras(env, n)
            script_execution(env, ex, 0, 3, with_hit=False)
            theta = torch.zeros(n, device=DEVICE)
            d = torch.full((n,), 0.5, device=DEVICE)
            _rew, _k, info = env._assemble_reward(ex, theta, d)
            self.assertAlmostEqual(float(info['miss_pen'][0]), expect_pen, places=5,
                                   msg=f'gen{gen} 挥空罚应为 {expect_pen}')
            self.assertAlmostEqual(float(info['misses'][0]), 1.0, places=5)
            env.scorer.exec_active.zero_()
            env.scorer.p_j.zero_()

    def test_idle_penalty_distance_gate(self):
        env = get_env(agent_id=0)
        n = 2
        # free(未锁定)+ 近距离 → idle 罚;同 free + 远距离 → 无罚
        ex = fake_extras(env, n)
        ex['locked_bnd_a'][:] = False
        theta = torch.zeros(n, device=DEVICE)
        d_in = torch.full((n,), 0.5, device=DEVICE)    # < d_atk=1.0
        d_out = torch.full((n,), 1.5, device=DEVICE)   # > d_atk
        _, _, info_in = env._assemble_reward(ex, theta, d_in)
        rew_out, _, info_out = env._assemble_reward(ex, theta, d_out)
        self.assertAlmostEqual(float(info_in['idle_pen'][0]), env.c_idle, places=6)
        self.assertAlmostEqual(float(info_out['idle_pen'][0]), 0.0, places=6)
        # 远距离还有 dist shaping(d>d_free):rew = -w_dist*(1.5-0.7),不含 idle
        expect = -env.w_dist * (1.5 - env.d_free)
        self.assertAlmostEqual(float(rew_out[0]), expect, places=5)

    def test_attacker_fall_weak_penalty(self):
        env = get_env(agent_id=0)
        n = 2
        ex = fake_extras(env, n)
        ex['fell_a'][0] = True   # 攻击者自己倒地:w_fs 弱惩罚,不进 K
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)
        rew, k_att, info = env._assemble_reward(ex, theta, d)
        self.assertAlmostEqual(float(k_att[0]), 0.0, places=5)         # 不进 K
        self.assertAlmostEqual(float(rew[0]), -env.w_fs, places=5)     # shaping 弱惩罚

    def test_defender_fall_adds_r_down(self):
        """V2.2.2 C4:防守者倒地 → K += r_down=20(不再 100,不再终止)。"""
        env = get_env(agent_id=0)
        self.assertAlmostEqual(env.r_down, 20.0, places=5)   # C4 定价钉死
        n = 2
        ex = fake_extras(env, n)
        ex['fell_b'][0] = True   # 防守者(robot_b)倒地 → K += r_down
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)
        rew, k_att, info = env._assemble_reward(ex, theta, d)
        self.assertAlmostEqual(float(k_att[0]), 20.0, places=4)
        self.assertAlmostEqual(float(rew[0]), 20.0, places=4)

    def test_defender_seat_sign_flip(self):
        envd = get_env(agent_id=13)  # 防守席位(n_attack=13 → seat13)
        n = 2
        ex = fake_extras(envd, n)
        ex['fell_a'][0] = True   # 防守席位学习者=防守者=robot_a,自己倒地 → K_att=+r_down(攻击者视角)
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)
        rew, k_att, info = envd._assemble_reward(ex, theta, d)
        self.assertAlmostEqual(float(k_att[0]), envd.r_down, places=4)   # K 是攻击者视角,符号不变
        self.assertAlmostEqual(float(rew[0]), -envd.r_down, places=4)    # 防守者奖励 = -K
        # 防守席位无 idle、无 w_fs 项
        self.assertAlmostEqual(float(info['idle_pen'][0]), 0.0, places=6)

    def test_defender_constraint_coefficients_asymmetric(self):
        envd = get_env(agent_id=13)
        enva = get_env(agent_id=0)
        self.assertAlmostEqual(envd.w_face, 0.5, places=6)
        self.assertAlmostEqual(envd.w_dist, 0.2, places=6)
        self.assertAlmostEqual(enva.w_face, 0.05, places=6)
        self.assertAlmostEqual(enva.w_dist, 0.02, places=6)

    def test_defender_wide_front_band_and_free_distance(self):
        envd = get_env(agent_id=13)
        enva = get_env(agent_id=0)
        # 防守者:前方 ±90° 全免,d_free=0.85
        self.assertAlmostEqual(envd.theta_lo, -math.pi / 2, places=6)
        self.assertAlmostEqual(envd.theta_hi, math.pi / 2, places=6)
        self.assertAlmostEqual(envd.d_free, 0.85, places=6)
        # 攻击者不变:右前 [30°,90°] 扇区,d_free=0.7
        self.assertAlmostEqual(enva.theta_lo, 0.5236, places=4)
        self.assertAlmostEqual(enva.theta_hi, 1.5708, places=4)
        self.assertAlmostEqual(enva.d_free, 0.7, places=6)

    def test_defender_gets_nothing_from_attacker_whiff(self):
        envd = get_env(agent_id=13)
        n = 2
        envd.scorer.miss_pen_mag = 1.0
        allids = torch.arange(n, device=DEVICE)
        envd.scorer.set_attacker(allids, 0, [0] * n)   # 借 rb=0 通道编排一次完整挥空
        ex = fake_extras(envd, n)
        script_execution(envd, ex, 0, 3, with_hit=False)
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)
        rew, k_att, info = envd._assemble_reward(ex, theta, d)
        self.assertAlmostEqual(float(info['miss_pen'][0]), -1.0, places=5)
        self.assertAlmostEqual(float(k_att[0]), 0.0, places=5)
        self.assertAlmostEqual(float(rew[0]), 0.0, places=5)   # 防守者不因对方挥空得分
        envd.scorer.set_attacker(allids, 1, [0] * n)
        envd.scorer.exec_active.zero_()
        envd.scorer.p_j.zero_()


def teleport_lying(env, rb, env_rows, z=0.30, yaw=0.0, xy=None):
    """传送为平躺姿态制造倒地:绕 x 轴 90° 旋转(叠加整体 yaw)+ 低 z。
    直立压低会让腿部深度穿模被求解器暴力弹起(v1 陷地弹飞 bug 同款),
    z 可能在控制步测量前弹回阈值上;平躺无穿模,z 稳定低于 0.45。"""
    which = 'robot_a' if rb == 0 else 'robot_b'
    ent = env.h.env.scene[which]
    ids = torch.as_tensor(env_rows, dtype=torch.long, device=DEVICE)
    k = len(ids)
    cur = ent.data.body_link_pos_w[ids, 0, :].clone()
    pos = torch.zeros(k, 3, device=DEVICE)
    if xy is None:
        pos[:, 0] = cur[:, 0]; pos[:, 1] = cur[:, 1]
    else:
        pos[:, 0] = xy[0]; pos[:, 1] = xy[1]
    pos[:, 2] = z
    # q = yaw(z) ⊗ roll(x):(cy·cr, cy·sr, sy·sr, sy·cr)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cr, sr = math.cos(math.pi / 4), math.sin(math.pi / 4)
    quat = torch.zeros(k, 4, device=DEVICE)
    quat[:, 0] = cy * cr; quat[:, 1] = cy * sr; quat[:, 2] = sy * sr; quat[:, 3] = sy * cr
    root = torch.cat([pos, quat, torch.zeros(k, 6, device=DEVICE)], dim=-1)
    ent.write_root_state_to_sim(root, ids)
    env.h.env.sim.forward()


def teleport_standing(env, rb, env_rows, xy, yaw=0.0):
    """传送为直立姿态(零速度)到指定 xy——测试用对手摆位。"""
    which = 'robot_a' if rb == 0 else 'robot_b'
    ent = env.h.env.scene[which]
    ids = torch.as_tensor(env_rows, dtype=torch.long, device=DEVICE)
    k = len(ids)
    pos = torch.zeros(k, 3, device=DEVICE)
    pos[:, 0] = xy[0]; pos[:, 1] = xy[1]; pos[:, 2] = 0.79
    quat = torch.zeros(k, 4, device=DEVICE)
    quat[:, 0] = math.cos(yaw / 2); quat[:, 3] = math.sin(yaw / 2)
    root = torch.cat([pos, quat, torch.zeros(k, 6, device=DEVICE)], dim=-1)
    ent.write_root_state_to_sim(root, ids)
    env.h.env.sim.forward()


def cont_actions(env):
    return env.h.a_cont_of[env.h.current_anchors(0)].clamp(min=0).unsqueeze(-1).clone()


class TestContinuousRoundPhysical(unittest.TestCase):
    """物理层:传送制造倒地,验证 V2.2.2 C2 连续回合语义端到端。"""

    def test_defender_fall_not_terminal_priced_reset(self):
        env = make_league_env(agent_id=0, num_envs=2)   # 独立实例(物理状态会被弄脏)
        teleport_lying(env, rb=1, env_rows=[0], z=0.30)  # 防守者=robot_b 平躺到倒地阈值下
        _, _, dones, ex = env.step(cont_actions(env))
        self.assertEqual(float(ex['fell_b'][0]), 1.0, '防守者倒地事件应被检测')
        # C2:倒地不再终止——无 done、无真终止、无 bootstrap 截断
        self.assertEqual(float(dones[0]), 0.0, 'C2:倒地不终止回合')
        self.assertEqual(float(ex['terminated_any'][0]), 0.0)
        self.assertEqual(float(ex['time_outs'][0]), 0.0)
        self.assertGreater(int(env.episode_length_buf[0]), 0, '回合继续(episode_length 不复位)')
        # C4:±20 定价进 K
        self.assertGreaterEqual(float(ex['k_att'][0]), 20.0 - 1e-4, 'K 应含 +r_down=20')
        self.assertLess(float(ex['k_att'][0]), 30.0, 'K 不应含旧的 100 定价')
        # C3:倒地者已被原地站立重置(z 回到站立高度)
        z_b = float(env.h.env.scene['robot_b'].data.body_link_pos_w[0, 0, 2])
        self.assertGreater(z_b, 0.6, f'重置后应站立,z={z_b:.3f}')
        # env1 未倒地,不受影响
        self.assertEqual(float(dones[1]), 0.0)
        self.assertEqual(float(ex['fell_b'][1]), 0.0)

    def test_attacker_fall_not_terminal_reset(self):
        env = make_league_env(agent_id=0, num_envs=2)
        teleport_lying(env, rb=0, env_rows=[0], z=0.30)  # 攻击者=robot_a 平躺
        _, _, dones, ex = env.step(cont_actions(env))
        self.assertEqual(float(ex['fell_a'][0]), 1.0, '攻击者倒地事件应被检测')
        self.assertEqual(float(dones[0]), 0.0, '攻击者倒地不终止')
        self.assertEqual(float(ex['terminated_any'][0]), 0.0)
        self.assertGreater(int(env.episode_length_buf[0]), 0, '回合继续')
        z_a = float(env.h.env.scene['robot_a'].data.body_link_pos_w[0, 0, 2])
        self.assertGreater(z_a, 0.6, f'重置后应站立,z={z_a:.3f}')


class TestC3ResetProtocol(unittest.TestCase):
    """物理层:C3 倒地原地站立重置协议(REVIEW_V2_2_2 F1/F5/F9 回归)。"""

    @classmethod
    def setUpClass(cls):
        cls.env = make_league_env(agent_id=0, num_envs=2)

    def _reset_and_measure(self, rb, env_rows):
        env = self.env
        ids = torch.as_tensor(env_rows, dtype=torch.long, device=DEVICE)
        empty = torch.tensor([], dtype=torch.long, device=DEVICE)
        if rb == 0:
            env.h.reset_fallen_in_place(ids, empty)
        else:
            env.h.reset_fallen_in_place(empty, ids)
        which = 'robot_a' if rb == 0 else 'robot_b'
        ent = env.h.env.scene[which]
        return ent

    def test_standing_height_and_idle_pose(self):
        env = self.env
        teleport_lying(env, rb=0, env_rows=[0, 1], z=0.30)
        ent = self._reset_and_measure(rb=0, env_rows=[0, 1])
        for row in (0, 1):
            z = float(ent.data.body_link_pos_w[row, 0, 2])
            self.assertGreater(z, 0.6, f'env{row} 重置后 z={z:.3f} 应站立')
            self.assertLess(z, 1.0, f'env{row} 重置后 z={z:.3f} 不应悬空')

    def test_face_opponent_after_reset(self):
        env = self.env
        teleport_lying(env, rb=0, env_rows=[0], z=0.30)
        ent = self._reset_and_measure(rb=0, env_rows=[0])
        opp = env.h.env.scene['robot_b']
        pa = ent.data.body_link_pos_w[0, 0, :2]
        pb = opp.data.body_link_pos_w[0, 0, :2]
        to_opp = pb - pa
        want_yaw = math.atan2(float(to_opp[1]), float(to_opp[0]))
        q = ent.data.body_link_quat_w[0, 0]
        w, x, y, z = [float(v) for v in q]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        diff = abs((yaw - want_yaw + math.pi) % (2 * math.pi) - math.pi)
        self.assertLess(diff, 0.15, f'重置后 yaw={yaw:.3f} 应面向对手 {want_yaw:.3f}')

    def test_min_spacing_enforced(self):
        """倒地位置距对手 <1m 时,重置后间距恰好撑到 1m(勾股公式修复回归)。"""
        env = self.env
        teleport_standing(env, rb=1, env_rows=[0], xy=(1.0, 0.0))   # robot_b 直立于 (1,0)
        teleport_lying(env, rb=0, env_rows=[0], z=0.30, xy=(0.5, 0.0))  # a 倒于 0.5m 处
        ent = self._reset_and_measure(rb=0, env_rows=[0])
        pa2 = ent.data.body_link_pos_w[0, 0, :2]
        pb2 = env.h.env.scene['robot_b'].data.body_link_pos_w[0, 0, :2]
        dist = float((pa2 - pb2).norm())
        self.assertGreaterEqual(dist, 0.99, f'重置后间距 {dist:.3f} 应 ≥1m')

    def test_in_place_position(self):
        """C3 原地性:间距已 ≥1m 时位置不动(±10cm 容差)。"""
        env = self.env
        teleport_standing(env, rb=1, env_rows=[1], xy=(2.5, 0.0))   # 对手 2.5m 外
        teleport_lying(env, rb=0, env_rows=[1], z=0.30, xy=(0.0, 0.0))
        self._reset_and_measure(rb=0, env_rows=[1])
        xy_after = env.h.env.scene['robot_a'].data.body_link_pos_w[1, 0, :2]
        moved = float((xy_after - torch.tensor([0.0, 0.0], device=DEVICE)).norm())
        self.assertLess(moved, 0.10, f'间距充足时应原地站立,位移 {moved:.3f}')

    def test_f1_anchor_uses_post_reset_pose(self):
        """F1 回归:两 env 机器人位姿完全一致、唯躺地 yaw 不同(2.5 vs -1.0),
        重置后锚 yaw 必须一致。bug 形态:jump_anchor 在 forward 前执行,
        锚读取躺地派生位姿,锚 yaw 随躺地 yaw 变化(差 3.5 rad)。"""
        env = self.env
        for row, lying_yaw in ((0, 2.5), (1, -1.0)):
            teleport_standing(env, rb=1, env_rows=[row], xy=(1.0, 0.0))
            teleport_lying(env, rb=0, env_rows=[row], z=0.30, yaw=lying_yaw, xy=(-1.0, 0.0))
        self._reset_and_measure(rb=0, env_rows=[0, 1])
        y0 = float(env.h.graph_lib.yaw[0, 0])
        y1 = float(env.h.graph_lib.yaw[1, 0])
        diff = abs((y0 - y1 + math.pi) % (2 * math.pi) - math.pi)
        self.assertLess(diff, 0.15,
                        f'F1 回归:躺地 yaw 2.5 vs -1.0 的锚 yaw 差 {diff:.3f} 应≈0(锚定须用重置后位姿)')

    def test_f5_non_fallen_robot_untouched(self):
        """F5 回归:只重置倒地者,另一方 pos/quat 状态不动。"""
        env = self.env
        teleport_standing(env, rb=1, env_rows=[0], xy=(1.0, 0.0))
        ent_b = env.h.env.scene['robot_b']
        pos_before = ent_b.data.body_link_pos_w[0, 0].clone()
        quat_before = ent_b.data.body_link_quat_w[0, 0].clone()
        teleport_lying(env, rb=0, env_rows=[0], z=0.30, xy=(-1.0, 0.0))
        self._reset_and_measure(rb=0, env_rows=[0])
        pos_after = ent_b.data.body_link_pos_w[0, 0]
        quat_after = ent_b.data.body_link_quat_w[0, 0]
        pos_diff = float((pos_before - pos_after).abs().max())
        quat_diff = float((quat_before - quat_after).abs().max())
        self.assertLess(pos_diff, 1e-5, f'F5 回归:未倒地 robot_b 位置不应被动,差 {pos_diff}')
        self.assertLess(quat_diff, 1e-5, f'F5 回归:未倒地 robot_b 朝向不应被动,差 {quat_diff}')


class TestTruncationV222(unittest.TestCase):
    def test_random_truncation_exact_step(self):
        env = make_league_env(agent_id=0, num_envs=2, trunc_min=3, trunc_max=3)
        for _ in range(2):
            _, _, dones, ex = env.step(cont_actions(env))
            self.assertFalse(bool(dones.any()))
            self.assertFalse(bool(ex['time_outs'].any()))
        _, _, dones, ex = env.step(cont_actions(env))
        self.assertTrue(bool(dones.all()))
        self.assertTrue(bool(ex['time_outs'].all()), '随机截断是 truncation,应 bootstrap')
        self.assertTrue(bool(ex['random_trunc'].all()))
        self.assertTrue(bool((env.episode_length_buf == 0).all()))
        self.assertTrue(bool((env.trunc_T == 3).all()), 'trunc_T 重抽后仍为 3(min=max)')

    def test_only_termination_is_truncation(self):
        """C2:连续世界无真终止——正常流程 terminated_any 恒 0、done 必伴 time_outs。"""
        env = make_league_env(agent_id=0, num_envs=2, trunc_min=4, trunc_max=6)
        for _ in range(8):
            _, _, dones, ex = env.step(cont_actions(env))
            self.assertFalse(bool(ex['terminated_any'].any()), 'C2:真终止路径已消亡')
            both = (dones.bool()) & (~ex['time_outs'].bool())
            self.assertFalse(bool(both.any()), 'C2:任何 done 都必须是 bootstrap 截断')
            if bool(dones.all()):
                break


if __name__ == '__main__':
    unittest.main()
