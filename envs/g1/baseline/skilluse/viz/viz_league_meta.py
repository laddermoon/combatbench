"""League meta 对战视频生成。

红方 robot_a = League meta(动态选择 G16 冻结专员执行);
蓝方 robot_b = sync 版本池中指定 (seat,gen) 对手。

示例:
  python viz_league_meta.py \
    --league-root /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv1/runs/league_v1_sm_formal \
    --out-dir /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv1/runs/league_v1_sm_formal/videos \
    --opponents 13:16,12:16,elite:13 --steps 300 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
HARNESS = HERE.parent / 'harnessv1'
sys.path.insert(0, str(HARNESS))

from league_envs import load_version_actor  # noqa: E402
from main_eval import act_sample  # noqa: E402
from meta_spec_eval import load_meta_actor  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from train_league_meta import load_league_skills  # noqa: E402


def parse_opponents(text: str):
    """返回 (kind,seat,gen);kind=sync 时为 seat:gen,kind=elite 时为 elite:seat。"""
    out = []
    for item in text.split(','):
        item = item.strip()
        if not item:
            continue
        if item.startswith('elite:'):
            out.append(('elite', int(item.split(':', 1)[1]), None))
        else:
            seat_s, gen_s = item.split(':', 1)
            out.append(('sync', int(seat_s), int(gen_s)))
    if not out:
        raise ValueError('--opponents 为空;格式 seat:gen,seat:gen 或 elite:seat')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--league-root', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--opponents', default='13:16', help='逗号列表 seat:gen,如 13:16,12:16')
    p.add_argument('--final-gen', type=int, default=16)
    p.add_argument('--meta-path', default=None, help='默认 <league-root>/meta/final_policy.pt')
    p.add_argument('--steps', type=int, default=300, help='macro 数;300 macro 约 30 秒真实时间')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', default='supermimic')
    p.add_argument('--elite-root', default=str(HARNESS / 'runs' / 'elite_sm1' / 'spec'))
    args = p.parse_args()

    league_root = Path(args.league_root)
    sync_dir = league_root / 'sync'
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(args.meta_path) if args.meta_path else league_root / 'meta' / 'final_policy.pt'
    opponents = parse_opponents(args.opponents)

    dev = args.device
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=1, device=dev, seed=args.seed, auto_reset=True,
                     render_mode='rgb_array', lib=AMASS_RF, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    masks, n_attack = build_masks()
    n_seats = n_attack + 1
    skills = load_league_skills(sync_dir, args.final_gen, n_seats, num_obs, h.n_anchors, dev)
    meta, _ = load_meta_actor(meta_path, num_obs, len(skills), dev)

    import imageio.v2 as imageio
    summaries = {}
    for kind, seat, gen in opponents:
        if not (0 <= seat < n_seats):
            raise ValueError(f'opponent seat 越界: {seat}')
        if kind == 'elite':
            opp_path = Path(args.elite_root) / f'agent{seat}' / 'final_policy.pt'
            tag = f'elite_seat{seat:02d}'
            default_role = f'elite_agent{seat}'
        else:
            opp_path = sync_dir / f'gen{gen:02d}' / f'seat{seat:02d}.pt'
            tag = f'seat{seat:02d}_gen{gen:02d}'
            default_role = f'seat{seat}'
        if not opp_path.exists():
            raise FileNotFoundError(f'缺少对手版本: {opp_path}')
        opp, blob = load_version_actor(opp_path, num_obs, h.n_anchors, dev)
        role = blob.get('role', default_role)
        out = out_dir / f'meta_vs_{tag}.mp4'
        writer = imageio.get_writer(str(out), fps=25, codec='libx264', quality=8)
        h.reset()
        h.reset_macro()
        h.render_hook = lambda: writer.append_data(h.env.render())

        dealt = taken = dist_sum = 0.0
        falls_a = falls_b = terms = timeouts = 0
        picks = Counter()
        t0 = time.time()
        with torch.no_grad():
            for step in range(args.steps):
                obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
                obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
                pick = act_sample(meta, obs_a)
                picks[int(pick.item())] += 1
                td = TensorDict({'policy': obs_a}, batch_size=[1])
                act_a = skills[int(pick.item())](td, stochastic_output=True).squeeze(-1).long()
                act_b = act_sample(opp, obs_b)
                _, _, _, ex = h.macro_step(act_a, act_b)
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
        summaries[tag] = {
            'video': str(out),
            'opponent_role': role,
            'macros': args.steps,
            'dealt': dealt,
            'taken': taken,
            'net': dealt - taken,
            'avg_dist': dist_sum / args.steps,
            'falls_meta': falls_a,
            'falls_opponent': falls_b,
            'terminated_events': terms,
            'timeout_events': timeouts,
            'meta_pick_counts': {str(k): v for k, v in sorted(picks.items())},
            'meta_pick_frac': {str(k): v / total_picks for k, v in sorted(picks.items())},
            'wall_time_s': time.time() - t0,
        }
        print(f'[viz] {out.name}: net {dealt - taken:+.3f} dealt {dealt:.3f} '
              f'taken {taken:.3f} dist {dist_sum / args.steps:.2f}m', flush=True)

    summary_path = out_dir / 'meta_video_summary.json'
    merged = {}
    if summary_path.exists():
        try:
            merged = json.load(open(summary_path))
        except json.JSONDecodeError:
            merged = {}
    merged.update(summaries)
    with open(summary_path, 'w') as f:
        json.dump(merged, f, indent=1, sort_keys=True)
    h.env.close()
    print(f'[viz] summary: {summary_path}', flush=True)


if __name__ == '__main__':
    main()
