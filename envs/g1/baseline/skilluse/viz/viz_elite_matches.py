"""批量对局视频: 每个攻击专员 vs 防守专员一局(ELITE 库,最新可用 checkpoint)。

用法: python viz_elite_matches.py --run-root runs/elite_sm1/spec --out-dir runs/elite_sm1/videos \
        --seats 0,1,2 --device cuda:0
checkpoint 选取: final_policy.pt 优先,否则最新 genXXX_uYYYY.pt(补 legal_indices)。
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
from specialist_common import build_masks  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite'


def latest_ckpt(agent_dir: Path, seat: int, masks):
    """final_policy.pt 优先;否则最新 gen 文件,注入 legal_indices 后存 /tmp。"""
    fp = agent_dir / 'final_policy.pt'
    if fp.exists():
        return str(fp), 'final'
    gens = sorted(agent_dir.glob('gen*_u*.pt'), key=lambda p: int(p.stem.split('_u')[1]))
    assert gens, f'{agent_dir} 无可用 checkpoint'
    src = gens[-1]
    blob = torch.load(src, map_location='cpu', weights_only=False)
    if blob.get('legal_indices') is None:
        blob['legal_indices'] = masks[seat]
    tmp = Path('/tmp') / f'viz_ckpt_seat{seat}.pt'
    torch.save(blob, tmp)
    return str(tmp), src.stem


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--seats', required=True, help='攻击席位逗号列表,如 0,1,2')
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    root = Path(args.run_root)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    dev = args.device
    masks, n_attack = build_masks()
    dfd_seat = n_attack

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=1, device=dev, seed=args.seed, auto_reset=False,
                     render_mode='rgb_array', lib=LIB)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    dfd_path, dfd_tag = latest_ckpt(root / f'agent{dfd_seat}', dfd_seat, masks)
    dfd, _ = load_masked_actor(dfd_path, num_obs, h.n_anchors, dev)
    print(f'[viz] defender = seat{dfd_seat} ({dfd_tag})', flush=True)

    import imageio.v2 as imageio
    summary = []
    for seat in [int(x) for x in args.seats.split(',')]:
        atk_path, atk_tag = latest_ckpt(root / f'agent{seat}', seat, masks)
        atk, blob = load_masked_actor(atk_path, num_obs, h.n_anchors, dev)
        role = blob.get('role', f'agent{seat}')
        out = outdir / f'seat{seat:02d}_vs_defender.mp4'
        writer = imageio.get_writer(str(out), fps=25, codec='libx264', quality=8)
        h.reset()
        h.reset_macro()
        h.render_hook = lambda: writer.append_data(h.env.render())
        dealt = taken = dist_sum = 0.0
        with torch.no_grad():
            for i in range(args.steps):
                obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
                obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
                a = atk(TensorDict({'policy': obs_a}, batch_size=[1])).squeeze(-1).long()
                b = dfd(TensorDict({'policy': obs_b}, batch_size=[1])).squeeze(-1).long()
                _, _, done, ex = h.macro_step(a, b)
                dealt += ex['dmg_dealt'].item()
                taken += ex['dmg_taken'].item()
                dist_sum += h.pair_distance().mean().item()
                if done.any():
                    h.reset_envs_macro(done.nonzero(as_tuple=False).squeeze(-1))
        h.render_hook = None
        writer.close()
        line = f'seat{seat:02d} {role} ({atk_tag}): 打击{dealt:.3f} 被击{taken:.3f} 均距{dist_sum/args.steps:.2f}m'
        print(line, flush=True)
        summary.append(line)
    with open(outdir / f'summary_{args.seats.replace(",", "_")}.txt', 'w') as f:
        f.write('\n'.join(summary) + '\n')
    h.env.close()


if __name__ == '__main__':
    main()
