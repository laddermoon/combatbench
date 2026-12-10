"""P3a 冒烟:harness 接线验证——随机/顺播高层策略,出视频。

用法:
  python smoke_harness.py --mode continue --steps 600 --video out.mp4
  python smoke_harness.py --mode random-prior --steps 600   # 按先验采样跳转
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from graph_harness import GraphHarness, LIB

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='continue', choices=['continue', 'random-prior', 'random-uniform'])
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--video', default=str(HERE / 'smoke_out.mp4'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    h = GraphHarness(num_envs=1, device=args.device, seed=args.seed)
    # 重建带 render 的 env
    from mjlab_combat import make_g1_combat_env
    h.env.close()
    h.env = make_g1_combat_env(num_envs=1, device=args.device, seed=args.seed,
                               render_mode='rgb_array', auto_reset=False)
    h.reset()

    import imageio.v2 as imageio
    writer = imageio.get_writer(args.video, fps=50, codec='libx264', quality=8)
    frame = h.env.render()
    if frame is not None:
        writer.append_data(frame)

    # 先验矩阵(可选)
    prior_path = LIB / 'prior_matrix.npz'
    import scipy.sparse as sp
    prior = None
    if args.mode == 'random-prior' and prior_path.exists():
        try:
            prior = sp.load_npz(prior_path)
        except Exception:
            z = np.load(prior_path)
            prior = sp.csr_matrix(z['data'] if 'data' in z else z[z.files[0]])

    n_entries = len(h.entry_fids)
    jump_count = 0
    for step in range(args.steps):
        entries = []
        for rb in (0, 1):
            cur = h.current_entries(rb)[0].item()
            if args.mode == 'continue':
                cont = h.cont_of[cur].item()
                if cont >= 0:
                    entries.append(torch.tensor([cont], device=args.device))
                else:
                    entries.append(torch.randint(0, n_entries, (1,), device=args.device))
            elif args.mode == 'random-uniform':
                entries.append(torch.randint(0, n_entries, (1,), device=args.device))
            else:  # random-prior:顺播 90%,跳转按先验行采样
                cont = h.cont_of[cur].item()
                if cont >= 0 and np.random.rand() < 0.9:
                    entries.append(torch.tensor([cont], device=args.device))
                elif prior is not None:
                    try:
                        row = prior[cur]
                        idx, dat = row.indices, row.data
                    except Exception:
                        idx, dat = [], None
                    if len(idx) and dat is not None and dat.sum() > 0:
                        w = dat / dat.sum()
                        entries.append(torch.tensor([int(np.random.choice(idx, p=w))], device=args.device))
                    else:
                        entries.append(torch.randint(0, n_entries, (1,), device=args.device))
                else:
                    entries.append(torch.randint(0, n_entries, (1,), device=args.device))
        cur_a = h.current_entries(0)[0].item()
        h.step(entries[0], entries[1])
        new_a = h.current_entries(0)[0].item()
        cont_a = h.cont_of[cur_a].item()
        if new_a != cont_a:
            jump_count += 1
        frame = h.env.render()
        if frame is not None:
            writer.append_data(frame)
        if step % 100 == 0:
            cat = h.entry_cats[new_a]
            print(f'step {step}: entry={new_a} cat={cat} jumps={jump_count}')
    writer.close()
    print(f'done: {args.video}, total jumps(a): {jump_count}')

if __name__ == '__main__':
    main()
