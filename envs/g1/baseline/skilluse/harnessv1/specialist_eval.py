"""专员验收门评估(specialist_eval.py)。

对阵协议:攻击专员 i(robot_a) vs 防守专员(robot_b),24 envs × 300 macros。
测量:
  - 伤害交换/胜负(攻击有效性 & 防守质量)
  - 攻击专员动作类别直方图(应以其固定招式为主要攻击)
  - 防守专员防守类别多样性(block/dodge/duck 使用分布,防单一动作 cheese)

用法(每进程负责若干专员,并行):
  python specialist_eval.py --run-root runs/spec_v1 --seats 0,1,2 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import cont_bias  # noqa: E402
from specialist_common import build_masks  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v2'


def load_masked_actor(path, num_obs, n_choices, device):
    from rsl_rl.models import MLPModel
    from masked_categorical import MaskedCategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    blob = torch.load(path, map_location='cpu', weights_only=False)
    legal = blob.get('legal_indices')
    dist = {'class_name': MaskedCategoricalDistribution, 'n_choices': n_choices,
            'legal_indices': legal}
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(512, 512),
                     distribution_cfg=dist)
    actor.load_state_dict(blob['actor'])
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, blob


@torch.no_grad()
def act_sample(actor, obs):
    td = TensorDict({'policy': obs}, batch_size=[obs.shape[0]])
    return actor(td, stochastic_output=True).squeeze(-1).long()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--seats', required=True, help='逗号分隔的攻击专员席位')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', choices=('supermimic', 'cordev', 'vendor'), default='supermimic')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300)
    args = p.parse_args()

    root = Path(args.run_root)
    dev = args.device

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats
    n_anchors = h.n_anchors
    a_cats = h.a_cats  # 锚点类别名列表

    defender, _ = load_masked_actor(root / 'agent20' / 'final_policy.pt', num_obs, n_anchors, dev)

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    report = {}
    for seat in [int(s) for s in args.seats.split(',')]:
        atk, blob = load_masked_actor(root / f'agent{seat}' / 'final_policy.pt', num_obs, n_anchors, dev)
        role = blob.get('role', f'agent{seat}')
        h.reset()
        h.reset_macro()
        dealt = torch.zeros(args.nenv, device=dev)
        taken = torch.zeros(args.nenv, device=dev)
        atk_hist = Counter()
        def_hist = Counter()
        with torch.no_grad():
            for t in range(args.macros):
                act_a = cont_bias.biased_act(atk, obs_cat(0), h, 0)
                act_b = cont_bias.biased_act(defender, obs_cat(1), h, 1)
                for idx in act_a.cpu().tolist():
                    atk_hist[a_cats[idx]] += 1
                for idx in act_b.cpu().tolist():
                    def_hist[a_cats[idx]] += 1
                _, _, _, ex = h.macro_step(act_a, act_b)
                dealt += ex['dmg_dealt']
                taken += ex['dmg_taken']
        net = (dealt - taken).cpu()
        wins = (net > 0.05).sum().item()
        losses = (net < -0.05).sum().item()
        tot_a = sum(atk_hist.values()) or 1
        tot_d = sum(def_hist.values()) or 1
        atk_cats = {c: round(atk_hist.get(c, 0) / tot_a, 3) for c in
                    ('jab', 'cross', 'hook', 'uppercut', 'backfist', 'front_kick', 'roundhouse',
                     'push_kick', 'sidekick', 'back_kick', 'crescent_kick', 'spinning_back_kick',
                     'double_kick', 'capoeira')}
        atk_cats = {k: v for k, v in atk_cats.items() if v > 0.005}
        def_cats = {c: round(def_hist.get(c, 0) / tot_d, 3) for c in ('block', 'dodge', 'duck')}
        res = {
            'role': role,
            'net_per_ep': (net.sum() / args.nenv).item(),
            'dealt_per_ep': (dealt.sum() / args.nenv).item(),
            'taken_per_ep': (taken.sum() / args.nenv).item(),
            'wins': wins, 'losses': losses, 'draws': args.nenv - wins - losses,
            'attack_usage': atk_cats,
            'defender_usage': def_cats,
        }
        print(f"  seat{seat} {role}: net {res['net_per_ep']:+.3f} "
              f"(dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f}) "
              f"W{wins}/L{losses}/D{res['draws']}\n    atk{atk_cats} def{def_cats}", flush=True)
        report[f'agent{seat}'] = res

    out = root / f'eval_seats{args.seats.replace(",", "_")}.json'
    json.dump(report, open(out, 'w'), indent=1)
    print(f'[eval] saved -> {out}', flush=True)


if __name__ == '__main__':
    main()
