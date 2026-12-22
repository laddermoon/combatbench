"""league_pool 纯单元测试(不依赖 mjlab 物理环境)。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_pool import Ledger, PFSPSampler, SegmentTracker, VersionPool  # noqa: E402


class TestLedger(unittest.TestCase):
    def test_outcome_pure_sign_theta_retired(self):
        """V2.1 签判定制(SPEC_V2_1 §9):纯符号判定,θ 退役——Z>0 胜 / Z<0 负 / Z=0 平。"""
        led = Ledger('attacker', theta=0.02, t_max=300)
        self.assertEqual(led.outcome(0.011, 150), 1.0)
        self.assertEqual(led.outcome(0.001, 150), 1.0, '任意正 margin 即胜,无死区')
        self.assertEqual(led.outcome(0.0, 150), 0.5)
        self.assertEqual(led.outcome(-0.001, 150), 0.0)
        self.assertEqual(led.outcome(-0.011, 150), 0.0)
        # 段长不再缩放阈值(θ 退役):L=300 同口径
        self.assertEqual(led.outcome(0.015, 300), 1.0)
        self.assertEqual(led.outcome(0.0, 300), 0.5)

    def test_record_and_decay(self):
        led = Ledger('attacker', theta=0.02, t_max=300)
        r = led.record((1, 2), 150, dealt=0.02, taken=0.0)  # m=.04 > .01 => win
        self.assertEqual(r['x'], 1.0)
        self.assertAlmostEqual(led.n[(1, 2)], 0.5)
        self.assertAlmostEqual(led.S[(1, 2)], 0.5)
        led.decay(0.7)
        self.assertAlmostEqual(led.n[(1, 2)], 0.35)
        self.assertAlmostEqual(led.S[(1, 2)], 0.35)

    def test_margin_roles(self):
        """V2.1:dealt 通道 = 攻击者视角 K 和 Z;攻击者 margin=Z,防守者=−Z(零和),taken 弃用。"""
        self.assertAlmostEqual(Ledger('attacker').margin(0.3, 0.2), 0.3)
        self.assertAlmostEqual(Ledger('defender').margin(0.3, 0.2), -0.3)
        self.assertAlmostEqual(Ledger('meta').margin(0.3, 0.2), 0.3)
        # 零和一致性:同一 Z 双边 ledger 符号相反
        z = 0.17
        self.assertAlmostEqual(Ledger('attacker').margin(z, 0.0) + Ledger('defender').margin(z, 0.0), 0.0)

    def test_shrinkage_prior_unplayed_equals_seat_mean(self):
        led = Ledger('meta', n0=4.0)
        # dealt=0 → margin=0 → 平局 x=0.5(纯符号判定);造全负需 dealt<0
        led.record((1, 1), 300, dealt=-1.0, taken=0.0)
        xbar = led.seat_mean(1)
        self.assertEqual(xbar, 0.0)
        # 未交手版本 exactly 使用席位均值,而不是 0.5 全局先验
        self.assertEqual(led.xhat((1, 2)), xbar)
        # 无该席位数据时席位均值退化为 0.5
        self.assertEqual(led.xhat((2, 1)), 0.5)

    def test_state_dict_roundtrip(self):
        led = Ledger('attacker', theta=0.03, n0=5, t_max=300)
        led.record((2, 1), 100, 0.1, 0.0)
        state = led.state_dict()
        led2 = Ledger('attacker', theta=0.03, n0=5, t_max=300)
        led2.load_state_dict(state)
        self.assertEqual(led2.n[(2, 1)], led.n[(2, 1)])
        self.assertEqual(led2.S[(2, 1)], led.S[(2, 1)])


class TestPFSPSampler(unittest.TestCase):
    def test_gen1_degenerate(self):
        led = Ledger('attacker')
        sam = PFSPSampler(led, n_attack=13, rng=np.random.default_rng(0))
        self.assertEqual(sam.specialist_version_probs(3, 1), {0: 1.0})
        keys = sam.sample_specialist_keys(0, 1, 32)
        self.assertEqual(len(keys), 32)
        self.assertTrue(all(g == 0 for _, g in keys))

    def test_specialist_version_distribution(self):
        led = Ledger('attacker')
        sam = PFSPSampler(led, n_attack=13, eta=0.1)
        for gen in (2, 3, 8):
            q = sam.specialist_version_probs(4, gen)
            self.assertAlmostEqual(sum(q.values()), 1.0, places=12)
            self.assertEqual(sorted(q), list(range(1, gen)))  # gen0 退出
            floor = 0.5 * 0.1 / (gen - 1)
            self.assertGreaterEqual(min(q.values()), floor - 1e-12)
            self.assertGreaterEqual(q[gen - 1], 0.5)

    def test_specialist_seat_distribution(self):
        led = Ledger('attacker')
        sam = PFSPSampler(led, n_attack=13, attack_defender_prob=0.7)
        pa = sam.specialist_seat_probs(0)
        self.assertAlmostEqual(pa[13], 0.7)
        self.assertTrue(np.allclose(pa[:13], 0.3 / 13))
        pd = sam.specialist_seat_probs(13)
        self.assertAlmostEqual(pd[13], 0.0)
        self.assertTrue(np.allclose(pd[:13], 1.0 / 13))

    def test_meta_mixture(self):
        led = Ledger('meta')
        sam = PFSPSampler(led, n_attack=13)
        keys = [(s, g) for s in range(14) for g in range(1, 17)]
        q = sam.meta_probs(keys, final_gen=16)
        self.assertEqual(len(q), 224)
        self.assertAlmostEqual(sum(q.values()), 1.0, places=12)
        # ledger 为空时 PFSP 均匀:终版概率 = .2/14 + .7/224 + .1/224
        expected_latest = 0.2 / 14 + 0.8 / 224
        expected_old = 0.8 / 224
        self.assertAlmostEqual(q[(0, 16)], expected_latest, places=12)
        self.assertAlmostEqual(q[(0, 1)], expected_old, places=12)
        sample = sam.sample_meta_keys(keys, 16, final_gen=16)
        self.assertEqual(len(sample), 16)
        self.assertTrue(all(k in q for k in sample))


class TestSegmentTracker(unittest.TestCase):
    def test_accumulate_before_finish(self):
        tr = SegmentTracker(2, device='cpu')
        tr.start(torch.tensor([0, 1]), [(1, 0), (2, 0)])
        tr.accumulate(torch.tensor([0.5, 0.25]), torch.tensor([0.1, 0.2]))
        tr.accumulate(torch.tensor([0.5, 0.25]), torch.tensor([0.1, 0.2]))
        recs = tr.finish(torch.tensor([0]))
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].length, 2)
        self.assertAlmostEqual(recs[0].dealt, 1.0)
        self.assertAlmostEqual(recs[0].taken, 0.2)
        # 另一 env 仍在进行中
        self.assertTrue(bool(tr.active[1]))
        with self.assertRaises(RuntimeError):
            tr.start(torch.tensor([1]), [(3, 0)])


class TestVersionPoolInference(unittest.TestCase):
    def test_masked_inference_10k_actions_are_legal(self):
        from tensordict import TensorDict
        from rslrl_v2.models import MLPModel
        from dyn_masked_categorical import DynMaskedCategorical as MaskedCategoricalDistribution

        device = 'cpu'
        num_obs = 7
        n_choices = 9
        legal = [1, 3, 7]
        dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
        actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(16, 16),
                         distribution_cfg={'class_name': MaskedCategoricalDistribution,
                                           'n_choices': n_choices})
        pool = VersionPool(device=device)
        pool.add_actor((0, 0), actor)
        total = 10_000
        batch = 200
        legal_set = set(legal)
        # V2: 动态掩码由调用方以 bias 形式注入(不再烘焙 legal_indices)
        bias = torch.full((batch, n_choices), -1e9, device=device)
        bias[:, legal] = 0.0
        for _ in range(total // batch):
            obs = torch.randn(batch, num_obs, device=device)
            assign = torch.zeros(batch, dtype=torch.long, device=device)
            acts = pool.infer(obs, assign, mask_bias=bias).cpu().tolist()
            self.assertTrue(all(a in legal_set for a in acts))
        # 漏传 mask_bias 必须 fail loud(动态掩码红线)
        with self.assertRaises(RuntimeError):
            pool.infer(torch.randn(batch, num_obs, device=device),
                       torch.zeros(batch, dtype=torch.long, device=device))


if __name__ == '__main__':
    unittest.main()
