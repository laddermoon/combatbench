"""League 终版 27 视频矩阵生成。

给定一个完整 League 训练结果目录,生成两类对战视频:

1. Fighter vs Defender(13 个):最终攻击专员 seat0..12 分别 vs 最终防守专员 seat13
   红方 robot_a = 攻击专员,蓝方 robot_b = 防守专员
2. Meta vs 最终 Seats(14 个):最终 meta 分别 vs 最终 seat0..13
   红方 robot_a = meta(动态选择 G(final) 冻结专员执行),蓝方 robot_b = 最终 seat

合计 13 + 14 = 27 个 mp4 + final_matrix_summary.json。

专员策略来源:`<run-dir>/spec/agentX/final_policy.pt`(终版专员);
meta 执行器来源:`<run-dir>/sync/gen<final>/seatXX.pt`(与训练时 meta 所见一致)。

示例:
  CUDA_VISIBLE_DEVICES=1 python viz_league_final_matrix.py \
    --run-dir ../harnessv1/runs/league_v1_sm_formal --workers 6

要求 run-dir 训练已完成(14 个 final_policy.pt + meta/final_policy.pt 齐全);
否则会明确报错缺失哪些文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
HARNESS = HERE.parent / 'harnessv1'
sys.path.insert(0, str(HARNESS))

N_ATTACK = 13
N_SEATS = 14


def detect_final_gen(sync_dir: Path) -> int:
    gens = []
    for d in sync_dir.iterdir():
        if d.is_dir() and d.name.startswith('gen'):
            try:
                gens.append(int(d.name[3:]))
            except ValueError:
                pass
    if not gens:
        raise FileNotFoundError(f'{sync_dir} 下没有任何 genXX 目录')
    for g in sorted(gens, reverse=True):
        seats = list((sync_dir / f'gen{g:02d}').glob('seat*.pt'))
        if len(seats) >= N_SEATS:
            return g
    raise FileNotFoundError(f'{sync_dir} 没有任何 genXX 目录凑齐 {N_SEATS} 个 seat 快照')


def resolve_tracker(run_dir: Path, cli_tracker: str) -> str:
    """tracker 解析优先级:显式 CLI > run_dir/league_config.json > supermimic 回退。

    通用性约定:train_league.sh 自 seed 版本起会把 tracker 写入 league_config.json,
    因此无论 supermimic 还是其它 tracker 训练的结果目录,本脚本都开箱即用。
    老结果目录(无 config)按 supermimic 处理——现有 formal/repeat1 均为 supermimic,
    回退对它们是事实正确的;若未来遇到无 config 的非 supermimic 目录,应手工补写
    league_config.json 或显式传 --tracker。
    """
    if cli_tracker != 'auto':
        return cli_tracker
    cfg_path = run_dir / 'league_config.json'
    if cfg_path.exists():
        try:
            cfg = json.load(open(cfg_path))
        except json.JSONDecodeError as e:
            raise ValueError(f'{cfg_path} 不是合法 JSON: {e}')
        t = cfg.get('tracker')
        if t:
            print(f'[viz-matrix] tracker 自动检测: {t} (来自 {cfg_path.name})', flush=True)
            return t
        raise KeyError(f'{cfg_path} 缺少 tracker 字段;请修正 config 或显式传 --tracker')
    print('[viz-matrix] 无 league_config.json,tracker 回退默认 supermimic', flush=True)
    return 'supermimic'


def validate_run_dir(run_dir: Path, need_meta: bool = True) -> list[str]:
    missing = []
    for seat in range(N_SEATS):
        p = run_dir / 'spec' / f'agent{seat}' / 'final_policy.pt'
        if not p.exists():
            missing.append(str(p))
    if need_meta:
        p = run_dir / 'meta' / 'final_policy.pt'
        if not p.exists():
            missing.append(str(p))
    return missing


# ---------------- 单个 worker 进程内的全局缓存 ----------------
G = {}


def worker_init(run_dir: str, out_dir: str, steps: int, seed: int,
                device: str, tracker: str, final_gen: int):
    """每个 worker 进程只建一次 harness,并缓存 actor,避免 27 次重复初始化。"""
    import random

    import numpy as np
    import torch

    from graph_harness import GraphHarness
    from league_envs import load_version_actor
    from meta_spec_eval import load_meta_actor
    from rslrl_adapter import AMASS_RF
    from specialist_common import build_masks
    from train_league_meta import load_league_skills

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    h = GraphHarness(num_envs=1, device=device, seed=seed, auto_reset=True,
                     render_mode='rgb_array', lib=AMASS_RF, tracker=tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    run_dir = Path(run_dir)
    sync_dir = run_dir / 'sync'
    masks, n_attack = build_masks()
    assert n_attack == N_ATTACK, f'seat 定义变化: n_attack={n_attack}'

    finals = {}
    for seat in range(N_SEATS):
        actor, blob = load_version_actor(run_dir / 'spec' / f'agent{seat}' / 'final_policy.pt',
                                         num_obs, h.n_anchors, device)
        finals[seat] = (actor, blob)

    skills = load_league_skills(sync_dir, final_gen, N_SEATS, num_obs, h.n_anchors, device)
    meta, meta_blob = load_meta_actor(run_dir / 'meta' / 'final_policy.pt',
                                      num_obs, len(skills), device)

    G.update(h=h, num_obs=num_obs, finals=finals, skills=skills, meta=meta,
             out_dir=Path(out_dir), steps=steps, device=device, seed=seed)


def _obs_cat(h, rb):
    import torch
    base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
    return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)


def _rollout_video(tag, act_a_fn, act_b_fn, meta_info):
    """共用 rollout 渲染循环。act_a_fn/act_b_fn 是 (obs)->action 或 actor。

    这里直接传 actor 模块:用 act_sample 随机采样,与训练/评估口径一致。
    """
    import imageio.v2 as imageio
    import torch
    from main_eval import act_sample

    h = G['h']
    steps = G['steps']
    out = G['out_dir'] / f'{tag}.mp4'
    writer = imageio.get_writer(str(out), fps=25, codec='libx264', quality=8)
    h.reset()
    h.reset_macro()
    h.render_hook = lambda: writer.append_data(h.env.render())

    dealt = taken = dist_sum = 0.0
    falls_a = falls_b = terms = timeouts = 0
    picks = Counter()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(steps):
            obs_a = _obs_cat(h, 0)
            obs_b = _obs_cat(h, 1)
            if meta_info is None:
                a = act_sample(act_a_fn, obs_a)
            else:
                # meta 选技能,G(final) 冻结专员执行
                pick = act_sample(act_a_fn, obs_a)
                picks[int(pick.item())] += 1
                from tensordict import TensorDict
                td = TensorDict({'policy': obs_a}, batch_size=[1])
                a = G['skills'][int(pick.item())](td, stochastic_output=True).squeeze(-1).long()
            b = act_sample(act_b_fn, obs_b)
            _, _, _, ex = h.macro_step(a, b)
            dealt += float(ex['dmg_dealt'].sum().item())
            taken += float(ex['dmg_taken'].sum().item())
            falls_a += int(ex['fell_a'].sum().item())
            falls_b += int(ex['fell_b'].sum().item())
            terms += int(ex['terminated_any'].sum().item())
            timeouts += int(ex['timeout_any'].sum().item())
            dist_sum += float(h.pair_distance().mean().item())
    h.render_hook = None
    writer.close()

    total_picks = max(sum(picks.values()), 1)
    summary = {
        'video': str(out),
        'macros': steps,
        'dealt': dealt,
        'taken': taken,
        'net': dealt - taken,
        'avg_dist': dist_sum / steps,
        'falls_a': falls_a,
        'falls_b': falls_b,
        'terminated_events': terms,
        'timeout_events': timeouts,
        'wall_time_s': time.time() - t0,
    }
    if picks:
        summary['meta_pick_counts'] = {str(k): v for k, v in sorted(picks.items())}
        summary['meta_pick_frac'] = {str(k): v / total_picks for k, v in sorted(picks.items())}
    return tag, summary


def run_job(job):
    kind, seat = job
    if kind == 'fighter':
        atk, _ = G['finals'][seat]
        dfd, _ = G['finals'][N_SEATS - 1]
        tag = f'fighter_seat{seat:02d}_vs_defender'
        r = _rollout_video(tag, atk, dfd, None)
    elif kind == 'meta':
        opp, _ = G['finals'][seat]
        tag = f'meta_vs_seat{seat:02d}_final'
        r = _rollout_video(tag, G['meta'], opp, {'meta': True})
    else:
        raise ValueError(f'未知 job kind: {kind}')
    tag, summary = r
    print(f"[viz-matrix] {tag}: net {summary['net']:+.3f} dealt {summary['dealt']:.3f} "
          f"taken {summary['taken']:.3f} dist {summary['avg_dist']:.2f}m "
          f"({summary['wall_time_s']:.0f}s)", flush=True)
    return tag, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True, help='League 训练结果目录(含 spec/ sync/ meta/)')
    p.add_argument('--out-dir', default=None, help='默认 <run-dir>/videos_final_matrix')
    p.add_argument('--steps', type=int, default=300, help='每个视频 macro 数(300 约 60 秒)')
    p.add_argument('--workers', type=int, default=6, help='并行 worker 进程数(共享本机可见 GPU)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0', help='进程内视角的设备;用 CUDA_VISIBLE_DEVICES 控制物理卡')
    p.add_argument('--tracker', default='auto', help="默认 auto:读 run-dir/league_config.json,无 config 回退 supermimic")
    p.add_argument('--final-gen', type=int, default=None, help='meta 执行器代;默认自动检测 sync 下最大完整 gen')
    args = p.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f'run-dir 不存在: {run_dir}')
    missing = validate_run_dir(run_dir)
    if missing:
        raise FileNotFoundError(
            '训练结果不完整,缺少以下文件(训练完成后才能生成矩阵视频):\n  ' + '\n  '.join(missing))
    sync_dir = run_dir / 'sync'
    final_gen = args.final_gen if args.final_gen is not None else detect_final_gen(sync_dir)
    tracker = resolve_tracker(run_dir, args.tracker)

    out_dir = Path(args.out_dir) if args.out_dir else run_dir / 'videos_final_matrix'
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [('fighter', seat) for seat in range(N_ATTACK)] + \
           [('meta', seat) for seat in range(N_SEATS)]
    assert len(jobs) == 27

    print(f'[viz-matrix] run_dir={run_dir}', flush=True)
    print(f'[viz-matrix] out_dir={out_dir} final_gen={final_gen} jobs={len(jobs)} '
          f'workers={args.workers} steps={args.steps} tracker={tracker}', flush=True)

    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    t0 = time.time()
    summaries = {}
    workers = max(1, min(args.workers, len(jobs)))
    with ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx,
            initializer=worker_init,
            initargs=(str(run_dir), str(out_dir), args.steps, args.seed,
                      args.device, tracker, final_gen)) as pool:
        for tag, summary in pool.map(run_job, jobs):
            summaries[tag] = summary

    summary_path = out_dir / 'final_matrix_summary.json'
    payload = {
        'run_dir': str(run_dir),
        'final_gen': final_gen,
        'tracker': tracker,
        'steps': args.steps,
        'seed': args.seed,
        'n_videos': len(summaries),
        'total_wall_time_s': time.time() - t0,
        'videos': dict(sorted(summaries.items())),
    }
    with open(summary_path, 'w') as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    print(f'[viz-matrix] 完成 {len(summaries)}/27,总耗时 {time.time() - t0:.0f}s', flush=True)
    print(f'[viz-matrix] summary: {summary_path}', flush=True)


if __name__ == '__main__':
    main()
