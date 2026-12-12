"""tier2 标尺阶梯赛(tier2_ladder.py)。

每个整千 checkpoint 的 4 风格(robot_a) vs 固定标尺:meta-v2 元策略(robot_b,commit=1)。
净伤害统一从 checkpoint 视角报告(正 = checkpoint 赢 meta)。
- 曲线随 u 上升 = 风格强度在涨,拐点即收敛点
- u10000 行的绝对值 = 元策略 vs  contemporaneous 风格的真实强度

用法(按 agent 并行):
  python tier2_ladder.py --agent-id 0 --div-root runs/div4_v1 \
      --meta-ckpt runs/meta_v2_commit1/meta_final.pt --out runs/tier2/agent0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from diversity_metrics import load_actor_ckpt  # noqa: E402
from meta_eval import load_meta_actor, style_anchors  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf'


def find_ckpt(agent_dir: Path, update: int):
    for f in agent_dir.glob(f'gen*_u{update}.pt'):
        return f
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--agent-id', type=int, required=True)
    p.add_argument('--div-root', required=True)
    p.add_argument('--meta-ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300)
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
    print(f'[tier2 a{args.agent_id}] meta + styles loaded', flush=True)

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    @torch.no_grad()
    def meta_anchors_b():
        """元策略扮演 robot_b:每 macro 选风格 → 风格出锚点。"""
        obs = obs_cat(1)
        logits = meta.mlp(meta.obs_normalizer(obs))
        sel = torch.distributions.Categorical(logits=logits).sample()
        act = torch.zeros(args.nenv, dtype=torch.long, device=dev)
        for k in range(4):
            mask = (sel == k).nonzero(as_tuple=False).squeeze(-1)
            if len(mask):
                act[mask] = style_anchors(styles[k], obs[mask])
        return act

    @torch.no_grad()
    def run_match(ckpt_actor, label):
        h.reset()
        h.reset_macro()
        nenv = args.nenv
        dealt = torch.zeros(nenv, device=dev)
        taken = torch.zeros(nenv, device=dev)
        for t in range(args.macros):
            act_a = style_anchors(ckpt_actor, obs_cat(0))
            act_b = meta_anchors_b()
            _, _, _, ex = h.macro_step(act_a, act_b)
            dealt += ex['dmg_dealt']
            taken += ex['dmg_taken']
        net = (dealt - taken).cpu()
        wins = (net > 0.05).sum().item()
        losses = (net < -0.05).sum().item()
        res = {
            'label': label,
            'net_per_ep': (net.sum() / nenv).item(),
            'dealt_per_ep': (dealt.sum() / nenv).item(),
            'taken_per_ep': (taken.sum() / nenv).item(),
            'wins': wins, 'losses': losses, 'draws': nenv - wins - losses,
        }
        print(f"  {label}: net {res['net_per_ep']:+.3f} "
              f"(dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f}) "
              f"W{wins}/L{losses}/D{res['draws']}", flush=True)
        return res

    agent_dir = root / f'agent{args.agent_id}'
    report = {}
    for u in range(1000, 10001, 1000):
        ck = find_ckpt(agent_dir, u)
        if ck is None:
            print(f'  u{u}: checkpoint missing, skip', flush=True)
            continue
        actor = load_actor_ckpt(ck, num_obs, h.n_anchors, dev)
        report[f'u{u}'] = run_match(actor, f'a{args.agent_id}_u{u}_vs_meta')

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, 'w'), indent=1)
    print(f'[tier2 a{args.agent_id}] saved -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
