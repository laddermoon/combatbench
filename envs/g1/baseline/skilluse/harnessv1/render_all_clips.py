"""render_all_clips.py: 通过 harness 接口渲染动作库全部技能 clip 的跟踪视频。

机制:对每个 clip,把 robot_a 跳到该 clip 首锚点,之后每个 macro 都选择
continuation 锚点(无缝顺播),tracker 跟踪到底;robot_b 保持 idle。
逐控制步渲染,输出每 clip 一个 mp4(h264)。

用法:
  python render_all_clips.py --out-dir clipviz_v2 [--tracker gencoord] [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from graph_harness import GraphHarness  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', required=True)
    p.add_argument('--tracker', default='gencoord')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--lib', default=str(AMASS_RF))
    p.add_argument('--fps', type=int, default=50)
    p.add_argument('--tail-macros', type=int, default=2, help='clip播完后追加的macro数(观察收势)')
    args = p.parse_args()

    import json
    import imageio.v2 as imageio

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    h = GraphHarness(num_envs=1, device=args.device, render_mode='rgb_array',
                     lib=args.lib, tracker=args.tracker)
    h.reset()
    h.reset_macro()

    # clip 分组:motion_id → (clip名, 首锚点, 帧数)
    meta = json.load(open(Path(args.lib) / 'clips_meta.json'))
    idle = h.a_idle
    n_anchor_report = []
    for mid, m in enumerate(meta):
        cname = m['name']
        T = m['nframes']
        # 该 clip 的全部锚点索引(motion 内 frame%5==0 处)
        anchor_rows = (h.a_motion == mid).nonzero(as_tuple=False).squeeze(-1)
        if len(anchor_rows) == 0:
            print(f'[skip] {cname}: 无锚点')
            continue
        a0 = anchor_rows[0].expand(1)  # 首锚点(批量维=1)

        writer = imageio.get_writer(str(outdir / f'{cname}.mp4'), fps=args.fps,
                                    codec='libx264', quality=8,
                                    ffmpeg_params=['-pix_fmt', 'yuv420p'])
        h.render_hook = lambda: writer.append_data(h.env.render())

        # 全 reset 后跳 robot_a 到本 clip 首锚点;robot_b 跳 idle
        h.reset_macro()
        rb_a, rb_b = 0, 1
        env0 = torch.zeros(1, dtype=torch.long, device=args.device)
        h._jump_anchor(env0, rb_a, a0)
        idle_arr = torch.full((1,), idle, dtype=torch.long, device=args.device)
        h._jump_anchor(env0, rb_b, idle_arr)

        # macro 数 = ceil(T/macro_len) + 收尾
        n_macro = (T + h.macro_len - 1) // h.macro_len + args.tail_macros
        for _ in range(n_macro):
            # robot_a 永远选 continuation(顺播到底);robot_b 保持 idle
            cur = h.current_anchors(rb_a)
            cont = h.a_cont_of[cur].clamp(min=0)
            aa = torch.where(h.a_cont_of[cur] >= 0, cont, cur)
            bb = idle_arr
            h.macro_step(aa, bb)
        h.render_hook = None
        writer.close()
        n_anchor_report.append((cname, len(anchor_rows), T))
        print(f'[clip] {cname}: {len(anchor_rows)}锚点 {T}帧 → {cname}.mp4', flush=True)

    print(f'[done] {len(n_anchor_report)} clips → {outdir}')


if __name__ == '__main__':
    main()
