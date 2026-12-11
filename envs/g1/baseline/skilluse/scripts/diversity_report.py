"""多样性训练阶段报告工具(diversity_report.py)——一键出指标+视频矩阵。

用法:
  python diversity_report.py --run-root runs/div4_v1                 # 全量:指标+6配对视频
  python diversity_report.py --run-root runs/div4_v1 --no-videos     # 只要指标
  python diversity_report.py --run-root runs/div4_v1 --pairs 0-1,2-3 --seconds 20

输出到 run_root/reports/u<最新代数>/:
  metrics.json       JS距离矩阵/净伤害矩阵/类别分布/视频局内统计
  agent{i}_vs_agent{j}.mp4   配对对战视频(25fps)

单进程复用同一 harness,6 对视频约 10-15 分钟;--no-videos 模式 3-5 分钟。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from repel_ppo import js_divergence_logits  # noqa: E402
from diversity_metrics import load_actor_ckpt, policy_logits  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf'


def latest_gen_ckpt(agent_dir: Path):
    gens = list(agent_dir.glob('gen*.pt'))
    fp = agent_dir / 'final_policy.pt'
    if fp.exists() and not gens:
        return fp
    if fp.exists():
        return fp
    if not gens:
        raise SystemExit(f'no ckpt in {agent_dir}')
    return max(gens, key=lambda p: int(re.search(r'u(\d+)', p.stem).group(1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--nenv', type=int, default=64, help='指标采样的并行 env 数')
    p.add_argument('--macros', type=int, default=150, help='指标采样 macro 步数(15s/局)')
    p.add_argument('--pairs', default=None, help='视频配对,如 0-1,2-3;默认全部 6 对')
    p.add_argument('--seconds', type=int, default=30, help='每对视频时长')
    p.add_argument('--no-videos', action='store_true')
    args = p.parse_args()

    root = Path(args.run_root)
    dev = args.device

    # ---- ckpt 收集 ----
    ckpts = []
    for i in range(4):
        fp = latest_gen_ckpt(root / f'agent{i}')
        m = re.search(r'u(\d+)', fp.stem)
        ckpts.append((i, fp, int(m.group(1)) if m else 0))
    tag = max(u for _, _, u in ckpts)
    outdir = root / 'reports' / f'u{tag:05d}'
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'[report] ckpts: ' + ' '.join(f'a{i}@u{u}' for i, _, u in ckpts) + f' -> {outdir}')

    # ---- harness ----
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=LIB,
                     render_mode='rgb_array')
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats
    actors = {i: load_actor_ckpt(fp, num_obs, h.n_anchors, dev) for i, fp, _ in ckpts}

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    # ============ 指标:matched-state JS + 类别分布 + 净伤害矩阵 ============
    all_obs = []
    cat_counts = {i: Counter() for i in range(4)}
    win_mat = torch.zeros(4, 4)
    pair_rounds = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    print('[report] 指标采样中(6 配对 x %d macro)...' % args.macros)
    with torch.no_grad():
        for ia, ib in pair_rounds:
            h.reset()
            h.reset_macro()
            dealt = taken = 0.0
            for t in range(args.macros):
                oa, ob = obs_cat(0), obs_cat(1)
                la = policy_logits(actors[ia], oa)
                lb = policy_logits(actors[ib], ob)
                act_a = torch.distributions.Categorical(logits=la).sample()
                act_b = torch.distributions.Categorical(logits=lb).sample()
                all_obs.append(oa.cpu())
                for x in act_a[:8].cpu().tolist():
                    cat_counts[ia][h.a_cats[x]] += 1
                for x in act_b[:8].cpu().tolist():
                    cat_counts[ib][h.a_cats[x]] += 1
                _, _, _, ex = h.macro_step(act_a, act_b)
                dealt += ex['dmg_dealt'].mean().item()
                taken += ex['dmg_taken'].mean().item()
            win_mat[ia, ib] = dealt - taken
            win_mat[ib, ia] = taken - dealt

    obsmat = torch.cat(all_obs, dim=0).to(dev)[:3000]
    with torch.no_grad():
        logits_all = [policy_logits(actors[i], obsmat) for i in range(4)]
    js_mat = torch.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            if i != j:
                js_mat[i, j] = js_divergence_logits(logits_all[i], logits_all[j]).mean()

    print('\n== 两两 JS 距离矩阵(上界 ln2≈0.69)==')
    print('     ' + ''.join(f'  a{j}' for j in range(4)))
    for i in range(4):
        print(f'a{i}:  ' + ''.join(f'{js_mat[i,j]:.3f} ' for j in range(4)))
    mean_js = (js_mat.sum() / 12).item()
    print(f'平均 pairwise JS: {mean_js:.3f}')

    print('\n== 语义类别分布(top5)==')
    cat_report = {}
    for i in range(4):
        tot = sum(cat_counts[i].values()) or 1
        top = cat_counts[i].most_common(5)
        cat_report[str(i)] = {c: n / tot for c, n in cat_counts[i].most_common()}
        print(f'  agent{i}: ' + ' '.join(f'{c}:{n/tot*100:.0f}%' for c, n in top))

    print('\n== 净伤害矩阵(正=行胜,15s x %d macro)== ' % args.macros)
    print(win_mat.cpu().numpy().round(2))

    report = {
        'ckpts': {str(i): str(fp) for i, fp, _ in ckpts},
        'js_matrix': js_mat.cpu().tolist(),
        'js_mean': mean_js,
        'net_damage_matrix': win_mat.cpu().tolist(),
        'cat_hist': cat_report,
        'videos': {},
    }

    # ============ 视频矩阵 ============
    if not args.no_videos:
        import imageio.v2 as imageio
        if args.pairs:
            pairs = [tuple(int(x) for x in pr.split('-')) for pr in args.pairs.split(',')]
        else:
            pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        macros = args.seconds * 10
        print(f'\n[report] 渲染 {len(pairs)} 对视频 x {args.seconds}s...')
        # 视频用单 env 重建
        h.env.close()
        h = GraphHarness(num_envs=1, device=dev, auto_reset=False, lib=LIB,
                         render_mode='rgb_array')
        h.reset()
        h.reset_macro()
        for ia, ib in pairs:
            out = outdir / f'agent{ia}_vs_agent{ib}.mp4'
            writer = imageio.get_writer(str(out), fps=25, codec='libx264', quality=8)
            h.render_hook = lambda: writer.append_data(h.env.render())
            h.reset()
            h.reset_macro()
            dealt = taken = 0.0
            with torch.no_grad():
                for t in range(macros):
                    oa = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
                    ob = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
                    act_a = actors[ia](TensorDict({'policy': oa}, batch_size=[1])).squeeze(-1).long()
                    act_b = actors[ib](TensorDict({'policy': ob}, batch_size=[1])).squeeze(-1).long()
                    _, _, done, ex = h.macro_step(act_a, act_b)
                    dealt += ex['dmg_dealt'].item()
                    taken += ex['dmg_taken'].item()
                    if done.any():
                        h.reset_envs_macro(done.nonzero(as_tuple=False).squeeze(-1))
            h.render_hook = None
            writer.close()
            report['videos'][f'{ia}v{ib}'] = {'dealt': dealt, 'taken': taken, 'file': str(out)}
            print(f'  agent{ia} vs agent{ib}: dealt {dealt:.2f} / taken {taken:.2f} -> {out.name}')

    json.dump(report, open(outdir / 'metrics.json', 'w'), indent=1)
    print(f'\n[report] saved -> {outdir / "metrics.json"}')


if __name__ == '__main__':
    main()
