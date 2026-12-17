"""主策略 vs 21 专员逐一对阵评估:main_eval.py --seats 0,1,2 --out-prefix xxx

主策略(robot_a, 无掩码全动作空间) vs 专员(robot_b, 各自掩码),24 并行 env 各打一局。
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

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v2'
SPEC_ROOT = HERE / 'runs' / 'spec_v2'
DEFAULT_MAIN = HERE / 'runs' / 'main_v1' / 'final_policy.pt'


def load_main_actor(path, num_obs, n_choices, device):
    from rsl_rl.models import MLPModel
    from actor_categorical import CategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    blob = torch.load(path, map_location='cpu', weights_only=False)
    dist = {'class_name': CategoricalDistribution, 'n_choices': n_choices}
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(512, 512),
                     distribution_cfg=dist)
    actor.load_state_dict(blob['actor'])
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


def load_spec_actor(path, num_obs, n_choices, device):
    from rsl_rl.models import MLPModel
    from masked_categorical import MaskedCategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    blob = torch.load(path, map_location='cpu', weights_only=False)
    dist = {'class_name': MaskedCategoricalDistribution, 'n_choices': n_choices,
            'legal_indices': blob['legal_indices']}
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


@torch.no_grad()
def run_match(h, main, spec, nenv, macros, dev):
    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)
    dealt = torch.zeros(nenv, device=dev)
    taken = torch.zeros(nenv, device=dev)
    dist_sum = torch.zeros(nenv, device=dev)
    main_hist = Counter()
    for t in range(macros):
        act_a = act_sample(main, obs_cat(0))
        act_b = act_sample(spec, obs_cat(1))
        for idx in act_a.cpu().tolist():
            main_hist[h.a_cats[idx]] += 1
        _, _, _, ex = h.macro_step(act_a, act_b)
        dealt += ex['dmg_dealt']
        taken += ex['dmg_taken']
        dist_sum += h.pair_distance().squeeze(-1) if h.pair_distance().dim() > 1 else h.pair_distance()
    net = (dealt - taken).cpu()
    return {
        'dealt_per_ep': dealt.mean().item(), 'taken_per_ep': taken.mean().item(),
        'net_mean': net.mean().item(),
        'wins': int((net > 0.05).sum()), 'losses': int((net < -0.05).sum()),
        'draws': int((net.abs() <= 0.05).sum()),
        'avg_dist': (dist_sum / macros).mean().item(),
        'main_hist': dict(main_hist),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seats', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', choices=('supermimic', 'cordev', 'vendor'), default='supermimic')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--out-prefix', required=True)
    p.add_argument('--main-path', default=str(DEFAULT_MAIN))
    p.add_argument('--spec-root', default=str(SPEC_ROOT))
    args = p.parse_args()

    dev = args.device
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    main_actor = load_main_actor(args.main_path, num_obs, h.n_anchors, dev)
    report = {}
    for seat in [int(s) for s in args.seats.split(',')]:
        spec, blob = load_spec_actor(Path(args.spec_root) / f'agent{seat}' / 'final_policy.pt',
                                     num_obs, h.n_anchors, dev)
        h.reset()
        h.reset_macro()
        res = run_match(h, main_actor, spec, args.nenv, args.macros, dev)
        res['role'] = blob.get('role', f'agent{seat}')
        report[f'seat{seat}'] = res
        print(f"[eval] seat{seat} {res['role']}: net {res['net_mean']:+.3f} "
              f"W{res['wins']}/L{res['losses']}/D{res['draws']} "
              f"dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f} "
              f"dist {res['avg_dist']:.2f}m", flush=True)
    json.dump(report, open(f'{args.out_prefix}.json', 'w'), indent=1)
    print(f'[eval] saved {args.out_prefix}.json', flush=True)


if __name__ == '__main__':
    main()
