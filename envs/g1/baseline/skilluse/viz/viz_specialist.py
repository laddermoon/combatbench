"""专员对局视频(viz_specialist.py):攻击专员 vs 防守专员 30s。

  python viz_specialist.py --run-root runs/spec_v1 --seat 12 --out /tmp/jab_vs_def.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'harnessv1'))  # viz/ 独立目录,代码件在 harnessv1
from specialist_eval import load_masked_actor  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v2'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--seat', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tracker', choices=('supermimic', 'cordev', 'vendor'), default='supermimic')
    p.add_argument('--defender', default=None, help='override defender policy path')
    args = p.parse_args()

    root = Path(args.run_root)
    dev = 'cuda:0'
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=1, device=dev, seed=args.seed, auto_reset=False,
                     render_mode='rgb_array', lib=LIB, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    atk, blob = load_masked_actor(root / f'agent{args.seat}' / 'final_policy.pt', num_obs, h.n_anchors, dev)
    dfd, _ = load_masked_actor(args.defender or (root / 'agent20' / 'final_policy.pt'), num_obs, h.n_anchors, dev)
    role = blob.get('role', f'agent{args.seat}')
    print(f'[viz] {role} vs defender')

    import imageio.v2 as imageio
    writer = imageio.get_writer(args.out, fps=25, codec='libx264', quality=8)
    h.render_hook = lambda: writer.append_data(h.env.render())

    dealt = taken = dist_sum = 0.0
    nenv = 1
    with torch.no_grad():
        for i in range(args.steps):
            obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
            a = atk(TensorDict({'policy': obs_a}, batch_size=[nenv])).squeeze(-1).long()
            b = dfd(TensorDict({'policy': obs_b}, batch_size=[nenv])).squeeze(-1).long()
            _, _, done, ex = h.macro_step(a, b)
            dealt += ex['dmg_dealt'].item()
            taken += ex['dmg_taken'].item()
            dist_sum += h.pair_distance().mean().item()
            if done.any():
                h.reset_envs_macro(done.nonzero(as_tuple=False).squeeze(-1))
    h.render_hook = None
    writer.close()
    h.env.close()
    print(f'打击 {dealt:.3f} 被击 {taken:.3f} 平均距离 {dist_sum/args.steps:.2f}m')
    print(f'video: {args.out}')


if __name__ == '__main__':
    main()
