"""元组合主策略 vs 21 专员评估。meta 选专员 → 专员执行,记录切换行为统计。"""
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
from main_eval import load_spec_actor, act_sample, SPEC_ROOT, LIB  # noqa: E402
from train_main import load_frozen_specialists  # noqa: E402

META_PATH = HERE / 'runs' / 'meta_spec_v1' / 'final_policy.pt'


def load_meta_actor(path, num_obs, device):
    from rsl_rl.models import MLPModel
    from actor_categorical import CategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    blob = torch.load(path, map_location='cpu', weights_only=False)
    dist = {'class_name': CategoricalDistribution, 'n_choices': 21}
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(512, 512),
                     distribution_cfg=dist)
    actor.load_state_dict(blob['actor'])
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


@torch.no_grad()
def run_match(h, meta, skills, spec, nenv, macros, dev):
    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)
    dealt = torch.zeros(nenv, device=dev)
    taken = torch.zeros(nenv, device=dev)
    dist_sum = torch.zeros(nenv, device=dev)
    pick_hist = Counter()
    switches = torch.zeros(nenv, device=dev)
    persist_sum = torch.zeros(nenv, device=dev)  # 连续同选长度累加
    cur_len = torch.ones(nenv, device=dev)
    prev_pick = torch.full((nenv,), -1, dtype=torch.long, device=dev)
    for t in range(macros):
        obs_a = obs_cat(0)
        meta_pick = act_sample(meta, obs_a)
        for idx in meta_pick.cpu().tolist():
            pick_hist[idx] += 1
        sw = (meta_pick != prev_pick) & (prev_pick >= 0)
        switches += sw.float()
        persist_sum += torch.where(sw, cur_len, torch.zeros_like(cur_len))
        cur_len = torch.where(sw, torch.ones_like(cur_len), cur_len + 1)
        prev_pick = meta_pick
        # 技能执行
        act_a = torch.zeros(nenv, dtype=torch.long, device=dev)
        for seat in range(len(skills)):
            sel = (meta_pick == seat).nonzero(as_tuple=False).squeeze(-1)
            if len(sel) == 0:
                continue
            td = TensorDict({'policy': obs_a[sel]}, batch_size=[len(sel)])
            act_a[sel] = skills[seat](td, stochastic_output=True).squeeze(-1).long()
        act_b = act_sample(spec, obs_cat(1))
        _, _, _, ex = h.macro_step(act_a, act_b)
        dealt += ex['dmg_dealt']
        taken += ex['dmg_taken']
        d = h.pair_distance()
        dist_sum += d.squeeze(-1) if d.dim() > 1 else d
    net = (dealt - taken).cpu()
    return {
        'dealt_per_ep': dealt.mean().item(), 'taken_per_ep': taken.mean().item(),
        'net_mean': net.mean().item(),
        'wins': int((net > 0.05).sum()), 'losses': int((net < -0.05).sum()),
        'draws': int((net.abs() <= 0.05).sum()),
        'avg_dist': (dist_sum / macros).mean().item(),
        'switch_per_ep': (switches / macros).mean().item(),  # 每 macro 切换率
        'avg_persist': (persist_sum.sum() / switches.sum().clamp(min=1)).item(),
        'pick_hist': {str(k): v for k, v in pick_hist.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seats', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', choices=('supermimic', 'cordev', 'vendor'), default='supermimic')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--out-prefix', required=True)
    p.add_argument('--meta-path', default=str(META_PATH))
    p.add_argument('--spec-root', default=str(SPEC_ROOT))
    args = p.parse_args()

    dev = args.device
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    meta = load_meta_actor(args.meta_path, num_obs, dev)
    skills, _ = load_frozen_specialists(num_obs, h.n_anchors, dev, args.spec_root)
    report = {}
    for seat in [int(s) for s in args.seats.split(',')]:
        spec, blob = load_spec_actor(Path(args.spec_root) / f'agent{seat}' / 'final_policy.pt',
                                     num_obs, h.n_anchors, dev)
        h.reset()
        h.reset_macro()
        res = run_match(h, meta, skills, spec, args.nenv, args.macros, dev)
        res['role'] = blob.get('role', f'agent{seat}')
        report[f'seat{seat}'] = res
        print(f"[eval] seat{seat} {res['role']}: net {res['net_mean']:+.3f} "
              f"W{res['wins']}/L{res['losses']}/D{res['draws']} "
              f"dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f} "
              f"sw {res['switch_per_ep']:.2f} persist {res['avg_persist']:.1f}", flush=True)
    json.dump(report, open(f'{args.out_prefix}.json', 'w'), indent=1)
    print(f'[eval] saved {args.out_prefix}.json', flush=True)


if __name__ == '__main__':
    main()
