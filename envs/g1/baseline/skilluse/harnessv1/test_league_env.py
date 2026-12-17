"""League 环境层集成冒烟测试:终止语义/随机截断/奖励参数化。

这些测试会真实构造 mjlab combat 环境,比普通单测慢;默认用 2-4 个 env 控制开销。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rslrl_adapter import MacroCombatVecEnv, AMASS_RF  # noqa: E402

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'


def make_env(num_envs=2, **kwargs):
    env = MacroCombatVecEnv(num_envs=num_envs, device=DEVICE, seed=0, lib=AMASS_RF, **kwargs)
    actor = env._make_actor().to(DEVICE).eval()
    env.opp_pool = [actor]
    env.opp_assign.zero_()
    return env


class TestTerminationAndTruncation(unittest.TestCase):
    def test_random_truncation_exact_step_and_hp_reset(self):
        env = make_env(num_envs=2, trunc_min=3, trunc_max=3)
        actions = torch.zeros(env.num_envs, 1, device=DEVICE)
        for _ in range(2):
            _, _, dones, ex = env.step(actions)
            self.assertFalse(bool(dones.any()))
            self.assertFalse(bool(ex['time_outs'].any()))
        # 人为制造非零 HP 损耗;随机截断的显式 env.reset 必须复位 combat_damage。
        env.h.env.scene['combat_damage'].hp_a[:] = 50.0
        _, _, dones, ex = env.step(actions)
        self.assertTrue(bool(dones.all()))
        self.assertTrue(bool(ex['time_outs'].all()))
        self.assertTrue(bool(ex['random_trunc'].all()))
        self.assertTrue(bool((env.episode_length_buf == 0).all()))
        hp_a = env.h.env.scene['combat_damage'].hp_a
        self.assertTrue(bool((hp_a == 100.0).all()))
        # 下一回合 trunc_T 已重抽;trunc_min=trunc_max=3 时仍恒为 3
        self.assertTrue(bool((env.trunc_T == 3).all()))

    def test_ko_is_terminal_not_timeout(self):
        env = make_env(num_envs=2, trunc_min=None)
        env.h.env.scene['combat_damage'].hp_a[0] = 0.0
        actions = torch.zeros(env.num_envs, 1, device=DEVICE)
        _, _, dones, ex = env.step(actions)
        self.assertEqual(float(dones[0]), 1.0)
        self.assertEqual(float(ex['terminated_any'][0]), 1.0)
        self.assertEqual(float(ex['time_outs'][0]), 0.0)
        self.assertEqual(float(ex['random_trunc'][0]), 0.0)
        self.assertEqual(int(env.episode_length_buf[0]), 0)


class TestRewardParameterization(unittest.TestCase):
    def test_default_reward_matches_manual_legacy_formula(self):
        env = make_env(num_envs=2)
        actions = torch.zeros(env.num_envs, 1, device=DEVICE)
        _, rew, _, ex = env.step(actions)
        manual = 100.0 * (ex['dmg_dealt'] - ex['dmg_taken']) - ex['p_face'] - ex['p_dist'] - ex['p_fall']
        self.assertTrue(torch.allclose(rew, manual, atol=1e-6))

    def test_asymmetric_reward_matches_manual_formula(self):
        env = make_env(num_envs=2, w_dealt=100.0, w_taken=50.0)
        actions = torch.zeros(env.num_envs, 1, device=DEVICE)
        _, rew, _, ex = env.step(actions)
        manual = 100.0 * ex['dmg_dealt'] - 50.0 * ex['dmg_taken'] - ex['p_face'] - ex['p_dist'] - ex['p_fall']
        self.assertTrue(torch.allclose(rew, manual, atol=1e-6))

        env2 = make_env(num_envs=2, w_dealt=0.0, w_taken=50.0, w_dist=0.02)
        _, rew2, _, ex2 = env2.step(actions)
        manual2 = -50.0 * ex2['dmg_taken'] - ex2['p_face'] - ex2['p_dist'] - ex2['p_fall']
        self.assertTrue(torch.allclose(rew2, manual2, atol=1e-6))


if __name__ == '__main__':
    unittest.main()
