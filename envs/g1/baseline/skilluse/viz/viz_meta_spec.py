"""元组合主策略 vs 指定专员视频。

红方=meta+冻结专员执行(robot_a)，蓝方=指定专员(robot_b)。
示例:
  python viz_meta_spec.py --seat 12 --meta-path runs/meta_smfull_v1/final_policy.pt \
    --spec-root runs/spec_smfull_v1 --out /tmp/meta_vs_12.mp4 --tracker gencoord
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'harnessv1'))  # viz/ 独立目录,代码件在 harnessv1
from main_eval import load_spec_actor, act_sample, LIB  # noqa: E402
from meta_spec_eval import load_meta_actor  # noqa: E402
from train_main import load_frozen_specialists  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seat', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--meta-path', required=True)
    p.add_argument('--spec-root', required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tracker', choices=('supermimic', 'cordev', 'vendor'), default='supermimic')
    args = p.parse_args()

    dev = 'cuda:0'
    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=1, device=dev, seed=args.seed, auto_reset=False,
                     render_mode='rgb_array', lib=LIB, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    meta = load_meta_actor(args.meta_path, num_obs, dev)
    skills, _ = load_frozen_specialists(num_obs, h.n_anchors, dev, args.spec_root)
    spec, blob = load_spec_actor(Path(args.spec_root) / f'agent{args.seat}' / 'final_policy.pt',
                                 num_obs, h.n_anchors, dev)
    print(f'[viz] meta vs {blob.get("role")}', flush=True)

    import imageio.v2 as imageio
    writer = imageio.get_writer(args.out, fps=25, codec='libx264', quality=8)
    h.render_hook = lambda: writer.append_data(h.env.render())

    dealt = taken = dist_sum = 0.0
    with torch.no_grad():
        for i in range(args.steps):
            obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
            pick = act_sample(meta, obs_a)
            td = TensorDict({'policy': obs_a}, batch_size=[1])
            a = skills[int(pick.item())](td, stochastic_output=True).squeeze(-1).long()
            b = act_sample(spec, obs_b)
            _, _, done, ex = h.macro_step(a, b)
            dealt += ex['dmg_dealt'].item()
            taken += ex['dmg_taken'].item()
            dist_sum += h.pair_distance().mean().item()
            if done.any():
                break
    h.render_hook = None
    writer.close()
    h.env.close()
    print(f'打击 {dealt:.3f} 被击 {taken:.3f} 平均距离 {dist_sum/(i+1):.2f}m', flush=True)
    print(f'video: {args.out}', flush=True)


if __name__ == '__main__':
    main()
