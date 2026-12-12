"""元控制器评估(meta_eval.py)。

部署语义与训练一致:每 COMMIT 个 macro 步做一次 4 选 1 决策,窗口内连贯执行。
对阵 4 个单风格,统计净伤害/胜负/选择分布/切换率。
关键诊断:选择分布是否随对手风格变化(好版本=看菜下饭,坏版本=恒选最强)。

用法:
  python meta_eval.py --div-root runs/div4_v1 --meta-ckpt runs/meta_v1/model_800.pt \
      [--nenv 24] [--commit 5]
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
from diversity_metrics import load_actor_ckpt  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf'


def load_meta_actor(path, num_obs, device):
    from rsl_rl.models import MLPModel
    from actor_categorical import CategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(512, 512),
                     distribution_cfg={'class_name': CategoricalDistribution, 'n_choices': 4})
    blob = torch.load(path, map_location='cpu', weights_only=False)
    sd = blob.get('actor') or blob.get('actor_state_dict') or blob['model_state_dict']
    actor.load_state_dict(sd)
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


@torch.no_grad()
def style_anchors(actor, obs):
    logits = actor.mlp(actor.obs_normalizer(obs))
    return torch.distributions.Categorical(logits=logits).sample()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--div-root', required=True)
    p.add_argument('--meta-ckpt', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--commit', type=int, default=5)
    args = p.parse_args()

    root = Path(args.div_root)
    dev = args.device

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    styles = [load_actor_ckpt(root / f'agent{i}' / 'final_policy.pt', num_obs, h.n_anchors, dev)
              for i in range(4)]
    meta = load_meta_actor(args.meta_ckpt, num_obs, dev)
    print('[eval] styles x4 + meta loaded', flush=True)

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    def run_match(opp_actor, label):
        h.reset()
        h.reset_macro()
        nenv = args.nenv
        env_dealt = torch.zeros(nenv, device=dev)
        env_taken = torch.zeros(nenv, device=dev)
        sel_counts = Counter()
        switches = 0
        prev_sel = None
        with torch.no_grad():
            for t in range(args.macros):
                if t % args.commit == 0:
                    obs = obs_cat(0)
                    logits = meta.mlp(meta.obs_normalizer(obs))
                    sel = torch.distributions.Categorical(logits=logits).sample()
                    if prev_sel is not None:
                        switches += (sel != prev_sel).sum().item()
                    prev_sel = sel
                    for s in sel.cpu().tolist():
                        sel_counts[s] += 1
                obs = obs_cat(0)
                act = torch.zeros(nenv, dtype=torch.long, device=dev)
                for k in range(4):
                    mask = (sel == k).nonzero(as_tuple=False).squeeze(-1)
                    if len(mask):
                        act[mask] = style_anchors(styles[k], obs[mask])
                act_b = style_anchors(opp_actor, obs_cat(1))
                _, _, _, ex = h.macro_step(act, act_b)
                env_dealt += ex['dmg_dealt']
                env_taken += ex['dmg_taken']
        net = (env_dealt - env_taken).cpu()
        wins = (net > 0.05).sum().item()
        losses = (net < -0.05).sum().item()
        draws = len(net) - wins - losses
        tot = sum(sel_counts.values()) or 1
        n_decisions = (args.macros // args.commit) * nenv
        res = {
            'label': label,
            'dealt_per_ep': (env_dealt.sum() / nenv).item(),
            'taken_per_ep': (env_taken.sum() / nenv).item(),
            'net_per_ep': (net.sum() / nenv).item(),
            'wins': wins, 'losses': losses, 'draws': draws,
            'sel_hist': {str(k): sel_counts.get(k, 0) / tot for k in range(4)},
            'switch_rate': switches / max(n_decisions, 1),
        }
        print(f"  {label}: net {res['net_per_ep']:+.3f} "
              f"(dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f}) "
              f"W{wins}/L{losses}/D{draws} sel{[round(res['sel_hist'][str(k)],2) for k in range(4)]} "
              f"sw {res['switch_rate']:.2f}", flush=True)
        return res

    print(f'\n== meta({args.meta_ckpt}) vs 单风格 ==', flush=True)
    report = {}
    for j in range(4):
        res = run_match(styles[j], f'meta_vs_agent{j}')
        report[res['label']] = res

    out = Path(args.meta_ckpt).parent / f'meta_eval_{Path(args.meta_ckpt).stem}.json'
    json.dump(report, open(out, 'w'), indent=1)
    print(f'\n[eval] saved -> {out}', flush=True)


if __name__ == '__main__':
    main()
