"""critic 路由策略评估(critic_router_eval.py)。

实验设计:
  路由策略:每 macro 步,4 个 critic 各评一遍 V(s),选最高者对应的 actor 出动作
  对照:随机路由(每 macro 步均匀随机选 actor)——分离"路由智能"与"多变性收益"
  对阵:两种路由各自 vs 4 个单策略,nenv 并行局,统计净伤害/胜负/选择分布/切换率

用法:
  python critic_router_eval.py --run-root runs/div4_v1 [--nenv 24] [--macros 300]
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
from diversity_metrics import load_actor_ckpt, policy_logits  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf'


def load_critic(path, num_obs, device):
    from rsl_rl.models import MLPModel
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    critic = MLPModel(dummy, {'critic': ['policy']}, 'critic', 1, hidden_dims=(512, 512))
    blob = torch.load(path, map_location='cpu', weights_only=False)
    critic.load_state_dict(blob['critic'])
    critic.to(device).eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    return critic


@torch.no_grad()
def critic_value(critic, obs):
    return critic.mlp(critic.obs_normalizer(obs)).squeeze(-1)


@torch.no_grad()
def actor_sample(actor, obs):
    logits = actor.mlp(actor.obs_normalizer(obs))
    return torch.distributions.Categorical(logits=logits).sample()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300, help='单局长度(300=30s)')
    args = p.parse_args()

    root = Path(args.run_root)
    dev = args.device

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    actors, critics = [], []
    for i in range(4):
        fp = root / f'agent{i}' / 'final_policy.pt'
        actors.append(load_actor_ckpt(fp, num_obs, h.n_anchors, dev))
        critics.append(load_critic(fp, num_obs, dev))
    print('[eval] 4 actors + 4 critics loaded')

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    def run_match(mode, opp_actor, label):
        """mode: 'critic' 路由 | 'random' 随机路由。返回统计 dict。"""
        h.reset()
        h.reset_macro()
        nenv = args.nenv
        env_dealt = torch.zeros(nenv, device=dev)
        env_taken = torch.zeros(nenv, device=dev)
        ep_results = []  # (dealt-taken) per episode
        sel_counts = Counter()
        switches = 0
        prev_sel = None
        with torch.no_grad():
            for t in range(args.macros):
                obs = obs_cat(0)
                if mode == 'critic':
                    vals = torch.stack([critic_value(c, obs) for c in critics], dim=1)  # [nenv,4]
                    sel = vals.argmax(dim=1)  # [nenv]
                else:
                    sel = torch.randint(4, (nenv,), device=dev)
                if prev_sel is not None:
                    switches += (sel != prev_sel).sum().item()
                prev_sel = sel
                for s in sel.cpu().tolist():
                    sel_counts[s] += 1
                # 按选择分组的批量推理
                act = torch.zeros(nenv, dtype=torch.long, device=dev)
                for k in range(4):
                    mask = (sel == k).nonzero(as_tuple=False).squeeze(-1)
                    if len(mask):
                        act[mask] = actor_sample(actors[k], obs[mask])
                act_b = actor_sample(opp_actor, obs_cat(1))
                _, _, _, ex = h.macro_step(act, act_b)
                env_dealt += ex['dmg_dealt']
                env_taken += ex['dmg_taken']
        net = (env_dealt - env_taken).cpu()
        wins = (net > 0.05).sum().item()
        losses = (net < -0.05).sum().item()
        draws = len(net) - wins - losses
        tot_sel = sum(sel_counts.values()) or 1
        res = {
            'label': label,
            'dealt_per_ep': (env_dealt.sum() / nenv).item(),
            'taken_per_ep': (env_taken.sum() / nenv).item(),
            'net_per_ep': (net.sum() / nenv).item(),
            'wins': wins, 'losses': losses, 'draws': draws,
            'sel_hist': {str(k): sel_counts.get(k, 0) / tot_sel for k in range(4)},
            'switch_rate': switches / max(args.macros * nenv, 1),
        }
        print(f"  {label}: net {res['net_per_ep']:+.3f}/ep "
              f"(dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f}) "
              f"W{wins}/L{losses}/D{draws} sel{[round(res['sel_hist'][str(k)],2) for k in range(4)]} "
              f"sw {res['switch_rate']:.2f}")
        return res

    report = {}
    for mode in ('critic', 'random'):
        print(f'\n== {mode} 路由 vs 单策略 ==')
        for j in range(4):
            res = run_match(mode, actors[j], f'{mode}_router_vs_agent{j}')
            report[res['label']] = res

    out = root / 'critic_router_eval.json'
    json.dump(report, open(out, 'w'), indent=1)
    print(f'\n[eval] saved -> {out}')


if __name__ == '__main__':
    main()
