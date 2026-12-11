"""多样性验收评估(diversity_metrics.py)。

用法:
  python diversity_metrics.py --run-root runs/div4_xxx [--nenv 64] [--macros 150]

产出(打印 + 存 run_root/metrics_report.json):
1. 两两 JS 距离矩阵:matched states(同一组对抗局面的 obs)上 4 策略动作分布的 JS 均值
2. 语义类别直方图:每 agent 自由对抗中选择的锚点类别分布
3. 交叉胜率矩阵:4x4,每对 N 局,按净伤害判胜
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from repel_ppo import js_divergence_logits  # noqa: E402


def load_actor_ckpt(path, num_obs, n_choices, device):
    from rslrl_adapter import MacroCombatVecEnv, AMASS_RF
    # 借 adapter 的 _make_actor 工厂(不建 env,直接构造)
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from actor_categorical import CategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1,
                     hidden_dims=(512, 512),
                     distribution_cfg={'class_name': CategoricalDistribution, 'n_choices': n_choices})
    blob = torch.load(path, map_location='cpu', weights_only=False)
    sd = blob['actor'] if 'actor' in blob else blob
    actor.load_state_dict(sd)
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


@torch.no_grad()
def policy_logits(actor, obs):
    return actor.mlp(actor.obs_normalizer(obs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--nenv', type=int, default=64)
    p.add_argument('--macros', type=int, default=150)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    root = Path(args.run_root)
    dev = args.device

    # ---- 加载 4 个 agent 的 final(或最新 gen) ----
    actors = []
    for i in range(4):
        fp = root / f'agent{i}' / 'final_policy.pt'
        if not fp.exists():
            gens = sorted((root / f'agent{i}').glob('gen*.pt'))
            fp = gens[-1]
        # num_obs/n_choices 从 harness 推
        actors.append((i, fp))
    print(f'[metrics] ckpts: {[str(f) for _, f in actors]}')

    # ---- 建共享 harness(每次只用一个组合,复用 env) ----
    from graph_harness import GraphHarness
    LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf'
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB)
    h.reset()
    h.reset_macro()

    # obs 维度 = 完整 env actor obs(152) + n_cats,与 adapter 拼接方式一致
    n_cats = h.n_cats
    num_obs = h._last_obs['actor_a'].shape[-1] + n_cats
    actors = [(i, load_actor_ckpt(f, num_obs, h.n_anchors, dev)) for i, f in actors]
    print(f'[metrics] obs_dim={num_obs} n_cats={n_cats} n_anchors={h.n_anchors}')

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    # ---- 1&2: 两两组合自由对抗,收集 matched obs + 类别统计 ----
    js_accum = {}
    cat_counts = {i: Counter() for i in range(4)}
    pairs = [(0, 1), (2, 3)]  # 两轮覆盖全部 4 个 agent 的样本
    all_obs = []
    all_pick = {i: [] for i in range(4)}
    n_pairs_rounds = [(0, 1), (2, 3), (0, 2), (1, 3)]
    for ia, ib in n_pairs_rounds:
        h.reset()
        h.reset_macro()
        aa_actor, ab_actor = actors[ia][1], actors[ib][1]
        for t in range(args.macros):
            oa, ob = obs_cat(0), obs_cat(1)
            la, lb = policy_logits(aa_actor, oa), policy_logits(ab_actor, ob)
            act_a = torch.distributions.Categorical(logits=la).sample()
            act_b = torch.distributions.Categorical(logits=lb).sample()
            all_obs.append(oa.cpu())
            all_pick[ia].append((la.cpu(), act_a.cpu()))
            all_pick[ib].append((lb.cpu(), act_b.cpu()))
            cur_a = h.current_anchors(0)
            cur_b = h.current_anchors(1)
            cats_a = [h.a_cats[x] for x in act_a[:8].cpu().tolist()]
            for c in cats_a:
                cat_counts[ia][c] += 1
            cats_b = [h.a_cats[x] for x in act_b[:8].cpu().tolist()]
            for c in cats_b:
                cat_counts[ib][c] += 1
            h.macro_step(act_a, act_b)

    # matched states 上两两 JS
    obsmat = torch.cat(all_obs, dim=0).to(dev)[:2000]  # 上限 2000 状态
    logits_all = [policy_logits(actors[i][1], obsmat) for i in range(4)]
    js_mat = torch.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            if i != j:
                js_mat[i, j] = js_divergence_logits(logits_all[i], logits_all[j]).mean()
    print('\n[metrics] 两两 JS 距离矩阵(ln2≈0.693 上界):')
    print(js_mat.cpu().numpy().round(3))

    print('\n[metrics] 语义类别分布(每 agent top8):')
    for i in range(4):
        tot = sum(cat_counts[i].values()) or 1
        top = cat_counts[i].most_common(8)
        print(f'  agent{i}: ' + ' '.join(f'{c}:{n/tot*100:.0f}%' for c, n in top))

    # ---- 3: 交叉胜率(净伤害定胜负,仅对角组合各打一轮) ----
    print('\n[metrics] 交叉对抗(净伤害 dealt-taken,正=行胜):')
    win_mat = torch.zeros(4, 4)
    for ia in range(4):
        for ib in range(4):
            if ia == ib:
                continue
            h.reset()
            h.reset_macro()
            aa_actor, ab_actor = actors[ia][1], actors[ib][1]
            dealt = taken = 0.0
            for t in range(min(args.macros, 150)):
                oa, ob = obs_cat(0), obs_cat(1)
                act_a = torch.distributions.Categorical(logits=policy_logits(aa_actor, oa)).sample()
                act_b = torch.distributions.Categorical(logits=policy_logits(ab_actor, ob)).sample()
                _, _, _, ex = h.macro_step(act_a, act_b)
                dealt += ex['dmg_dealt'].mean().item()
                taken += ex['dmg_taken'].mean().item()
            win_mat[ia, ib] = dealt - taken
    print(win_mat.cpu().numpy().round(2))

    report = {
        'js_matrix': js_mat.cpu().tolist(),
        'net_damage_matrix': win_mat.cpu().tolist(),
        'cat_hist': {str(i): dict(cat_counts[i]) for i in range(4)},
    }
    out = root / 'metrics_report.json'
    json.dump(report, open(out, 'w'), indent=1)
    print(f'\n[metrics] saved -> {out}')


if __name__ == '__main__':
    main()
