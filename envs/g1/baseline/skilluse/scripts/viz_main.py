"""主策略 vs 专员 视频: viz_main.py --seat 12 --out xxx.mp4
红方 = 主策略(robot_a), 蓝方 = 专员(robot_b)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from main_eval import load_main_actor, load_spec_actor, act_sample, DEFAULT_MAIN, SPEC_ROOT, LIB  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seat', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tracker', choices=('gencoord', 'vendor'), default='gencoord')
    args = p.parse_args()

    dev = 'cuda:0'
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=1, device=dev, seed=args.seed, auto_reset=False,
                     render_mode='rgb_array', lib=LIB, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    main_actor = load_main_actor(DEFAULT_MAIN, num_obs, h.n_anchors, dev)
    spec, blob = load_spec_actor(SPEC_ROOT / f'agent{args.seat}' / 'final_policy.pt',
                                 num_obs, h.n_anchors, dev)
    print(f'[viz] main vs {blob.get("role")}', flush=True)

    import imageio.v2 as imageio
    writer = imageio.get_writer(args.out, fps=25, codec='libx264', quality=8)
    h.render_hook = lambda: writer.append_data(h.env.render())

    dealt = taken = dist_sum = 0.0
    with torch.no_grad():
        for i in range(args.steps):
            obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
            a = act_sample(main_actor, obs_a)
            b = act_sample(spec, obs_b)
            _, _, done, ex = h.macro_step(a, b)
            dealt += ex['dmg_dealt'].item()
            taken += ex['dmg_taken'].item()
            dist_sum += h.pair_distance().mean().item()
            if done.any():
                break
    writer.close()
    print(f'打击 {dealt:.3f} 被击 {taken:.3f} 平均距离 {dist_sum/(i+1):.2f}m', flush=True)
    print(f'video: {args.out}', flush=True)


if __name__ == '__main__':
    main()
