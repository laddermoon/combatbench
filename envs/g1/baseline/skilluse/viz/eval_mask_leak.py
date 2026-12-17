"""掩码泄漏定量对照: elite_sm1 快照在真实 rollout 观测下,
对手裸logits采样(旧bug路径) vs 掩码采样(修复后) 的泄漏率与伤害差。

python eval_mask_leak.py --run-root <spec_root> --seats 0,5,13 --steps 300 --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'harnessv1'))
from specialist_eval import load_masked_actor  # noqa: E402
from specialist_common import build_masks, role_desc  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite'


def run_arm(h, learner, opp, obs_norm, masks, opp_seat, n_attack, steps, unmasked, legal_dev):
    """learner=robot_a(掩码固定防守专员), opp=robot_b 待测席位。
    返回 (非法动作率, opp输出伤害, learner输出伤害, 均距)"""
    legal = torch.zeros(h.n_anchors, dtype=torch.bool, device=legal_dev)
    legal[masks[opp_seat]] = True
    h.reset(); h.reset_macro()
    n_illegal = n_act = 0
    dealt_b = dealt_a = dist_sum = 0.0
    with torch.no_grad():
        for i in range(steps):
            obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
            a = learner(TensorDict({'policy': obs_a}, batch_size=[1])).squeeze(-1).long()
            if unmasked:
                logits = opp.mlp(obs_norm(obs_b))
                b = torch.distributions.Categorical(logits=logits).sample()
            else:
                b = opp(TensorDict({'policy': obs_b}, batch_size=[1])).squeeze(-1).long()
            n_illegal += (~legal[b]).sum().item(); n_act += b.numel()
            _, _, done, ex = h.macro_step(a, b)
            dealt_b += ex['dmg_taken'].item()   # b 输出 = a 被击
            dealt_a += ex['dmg_dealt'].item()
            dist_sum += h.pair_distance().mean().item()
            if done.any():
                h.reset_envs_macro(done.nonzero(as_tuple=False).squeeze(-1))
    return n_illegal / max(n_act, 1), dealt_b, dealt_a, dist_sum / steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--seats', default='0,5,13')
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    root = Path(args.run_root)
    dev = args.device
    masks, n_attack = build_masks()

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=1, device=dev, seed=0, auto_reset=False, lib=LIB)
    h.reset(); h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    learner, _ = load_masked_actor(root / f'agent{n_attack}' / 'final_policy.pt',
                                   num_obs, h.n_anchors, dev)   # 防守专员当固定对手
    print(f'learner(robot_a) = defender seat{n_attack} masked', flush=True)
    print(f"{'seat':>4} {'role':<26} {'arm':>8} {'illegal%':>9} {'opp_dmg':>8} {'lrn_dmg':>8} {'dist':>5}")
    for seat in [int(x) for x in args.seats.split(',')]:
        opp, blob = load_masked_actor(root / f'agent{seat}' / 'final_policy.pt',
                                      num_obs, h.n_anchors, dev)
        role = blob.get('role', f'agent{seat}')
        for unmasked in (True, False):
            r = run_arm(h, learner, opp, opp.obs_normalizer, masks, seat,
                        n_attack, args.steps, unmasked, dev)
            arm = 'UNMASKED' if unmasked else 'masked'
            print(f'{seat:>4} {role:<26} {arm:>8} {r[0]*100:>8.1f}% {r[1]:>8.3f} {r[2]:>8.3f} {r[3]:>5.2f}',
                  flush=True)
    h.env.close()


if __name__ == '__main__':
    main()
