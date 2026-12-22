"""League 环境层集成测试(V2.1 打击计分制,SPEC_V2_1)。

V2.1 语义对照(旧 V2.0 伤害制测试已全部重写):
  - KO/HP 制删除——防守者倒地 = 真终止(±R_down,time_outs=0 不 bootstrap);
  - 攻击者倒地不终止,仅 w_fs 弱惩罚(SPEC §6);
  - 奖励 = sign·K + shaping;K = 命中计分(hit_points+miss_pen) + R_down×防守者倒地;
  - 随机截断语义不变(truncation,time_outs=1)。

分两层:
  逻辑层  —— 伪造 extras 驱动真实 scorer+assembly,逐分量精确验证;
  物理层  —— 真实 env 传送制造倒地,验证终止语义端到端。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_envs import LeagueCombatVecEnv, build_masked_actor  # noqa: E402
from specialist_common import build_masks, attack_clip_ids  # noqa: E402
from strike_parts import seat_group_matrix  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from graph_harness import yaw_quat_torch  # noqa: E402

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
    _st = torch.zeros(L, n, 2, 6, 2, dtype=torch.bool, device=dev)
    return {
        'strike_force_steps': _st,   # 与 strike_steps 同一张量:旧用例碰到==力过阈值命中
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
        ex['strike_steps'][1, env_id, 0, grp, 1] = True  # 窗口内核心命中(dir0=A击B)
    return s, e


class TestRewardAssemblyV21(unittest.TestCase):
    """SPEC §6:rew = sign·K + shaping 逐分量精确验证(逻辑层,真实 scorer+assembly)。"""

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
        grp = 3  # seat0 roundhouse 主击打组 R_FOOT(脚权重 1.0 × 核心 tier 3 = 3.0;R_SHIN=5 为小腿 0.5 权重)
        script_execution(env, ex, 0, grp, with_hit=True)
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)     # d<d_free → dist 项 0;locked → 无 idle
        rew, k_att, info = env._assemble_reward(ex, theta, d)
        # env0:核心命中执行 → hit_points=+3,miss_pen=0;env1:全程 motion=0 非 own clip → 无事件
        self.assertAlmostEqual(float(k_att[0]), 3.0, places=5)
        self.assertAlmostEqual(float(info['hit_points'][0]), 3.0, places=5)
        self.assertAlmostEqual(float(info['exec_starts'][0]), 1.0, places=5)
        self.assertAlmostEqual(float(info['exec_ends'][0]), 1.0, places=5)
        self.assertAlmostEqual(float(k_att[1]), 0.0, places=5)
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
        self.assertAlmostEqual(float(k_att[0]), 0.0, places=5)     # V2.2.1:挥空罚移出零和核心
        self.assertAlmostEqual(float(rew[0]), -1.0, places=5)      # 攻击者本人仍吃罚

    def test_miss_penalty_ramp_in(self):
        """V2.2.1 挥空罚课表:gen1-4=0 / 5-8=0.05 / 9+=0.1,经 set_generation 应用到 scorer。"""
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
        # free(未锁定)+ 近距离 → idle 罚;同 free + 远距离 → 无罚(SPEC §6.2)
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
        env = get_env(agent_id=0)
        n = 2
        ex = fake_extras(env, n)
        ex['fell_b'][0] = True   # 防守者(robot_b)倒地 → K += R_down
        theta = torch.zeros(n, device=DEVICE)
        d = torch.full((n,), 0.5, device=DEVICE)
        rew, k_att, info = env._assemble_reward(ex, theta, d)
        self.assertAlmostEqual(float(k_att[0]), env.r_down, places=4)
        self.assertAlmostEqual(float(rew[0]), env.r_down, places=4)

    def test_defender_seat_sign_flip(self):
        envd = get_env(agent_id=13)  # 防守席位(n_attack=13 → seat13)
        n = 2
        ex = fake_extras(envd, n)
        ex['fell_a'][0] = True   # 防守席位学习者=防守者=robot_a,自己倒地 → K_att=+R_down(攻击者视角)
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
        import math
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
        self.assertAlmostEqual(float(rew[0]), 0.0, places=5)   # V2.2.1:防守者不因对方挥空得分
        envd.scorer.set_attacker(allids, 1, [0] * n)
        envd.scorer.exec_active.zero_()
        envd.scorer.p_j.zero_()


class TestFallTerminationPhysical(unittest.TestCase):
    """物理层:传送制造倒地,验证 SPEC §5 终止语义端到端。"""

    def _teleport_z(self, env, rb, env_row, z):
        """传送为平躺姿态制造倒地:绕 x 轴 90° 旋转 + 低 z。
        直立压低会让腿部深度穿模被求解器暴力弹起(v1 陷地弹飞 bug 同款),
        z 可能在控制步测量前弹回阈值上;平躺无穿模,z 稳定低于 0.45。"""
        which = 'robot_a' if rb == 0 else 'robot_b'
        ent = env.h.env.scene[which]
        ids = torch.arange(env.num_envs, device=DEVICE)
        pos = torch.zeros(env.num_envs, 3, device=DEVICE)
        pos[:, 2] = 0.79
        pos[env_row, 2] = z
        # quat (w,x,y,z):绕 x 90° = (cos45, sin45, 0, 0);非目标行保持直立
        quat = torch.zeros(env.num_envs, 4, device=DEVICE)
        quat[:, 0] = 1.0
        quat[env_row, 0] = 2 ** 0.5 / 2
        quat[env_row, 1] = 2 ** 0.5 / 2
        root = torch.cat([pos, quat, torch.zeros(env.num_envs, 6, device=DEVICE)], dim=-1)
        ent.write_root_state_to_sim(root, ids)
        env.h.env.sim.forward()

    def test_defender_fall_terminal_no_bootstrap(self):
        env = make_league_env(agent_id=0, num_envs=2)   # 独立实例(物理状态会被弄脏)
        self._teleport_z(env, rb=1, env_row=0, z=0.30)  # 防守者=robot_b 平躺到倒地阈值下
        actions = env.h.a_cont_of[env.h.current_anchors(0)].clamp(min=0).unsqueeze(-1).clone()
        _, _, dones, ex = env.step(actions)
        self.assertEqual(float(ex['fell_b'][0]), 1.0, '防守者倒地事件应被检测')
        self.assertEqual(float(dones[0]), 1.0)
        self.assertEqual(float(ex['terminated_any'][0]), 1.0, '倒地 = 真终止')
        self.assertEqual(float(ex['time_outs'][0]), 0.0, '真终止不 bootstrap')
        self.assertEqual(int(env.episode_length_buf[0]), 0, '回合应已复位')
        self.assertGreater(float(ex['k_att'][0]), 90.0, 'K 应含 +R_down=100')
        # env1 未倒地,不受影响
        self.assertEqual(float(dones[1]), 0.0)

    def test_attacker_fall_not_terminal(self):
        env = make_league_env(agent_id=0, num_envs=2)
        self._teleport_z(env, rb=0, env_row=0, z=0.30)  # 攻击者=robot_a 平躺
        actions = env.h.a_cont_of[env.h.current_anchors(0)].clamp(min=0).unsqueeze(-1).clone()
        _, _, dones, ex = env.step(actions)
        self.assertEqual(float(ex['fell_a'][0]), 1.0, '攻击者倒地事件应被检测')
        self.assertEqual(float(dones[0]), 0.0, '攻击者倒地不终止(SPEC §5)')
        self.assertEqual(float(ex['terminated_any'][0]), 0.0)
        self.assertGreater(int(env.episode_length_buf[0]), 0, '回合继续')


class TestTruncationV21(unittest.TestCase):
    def test_random_truncation_exact_step(self):
        env = make_league_env(agent_id=0, num_envs=2, trunc_min=3, trunc_max=3)
        # cont 跟随驱动:锁定/free 态都合法(零动作会在锁定期触发不变量——机制正确履职)
        def cont_actions():
            return env.h.a_cont_of[env.h.current_anchors(0)].clamp(min=0).unsqueeze(-1).clone()
        for _ in range(2):
            _, _, dones, ex = env.step(cont_actions())
            self.assertFalse(bool(dones.any()))
            self.assertFalse(bool(ex['time_outs'].any()))
        _, _, dones, ex = env.step(cont_actions())
        self.assertTrue(bool(dones.all()))
        self.assertTrue(bool(ex['time_outs'].all()), '随机截断是 truncation,应 bootstrap')
        self.assertTrue(bool(ex['random_trunc'].all()))
        self.assertTrue(bool((env.episode_length_buf == 0).all()))
        self.assertTrue(bool((env.trunc_T == 3).all()), 'trunc_T 重抽后仍为 3(min=max)')


if __name__ == '__main__':
    unittest.main()
