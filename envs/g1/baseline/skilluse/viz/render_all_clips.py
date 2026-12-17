"""render_all_clips.py: 通过 harness 接口渲染动作库全部技能 clip 的跟踪视频。

机制:对每个 clip,把 robot_a 跳到该 clip 首锚点,之后每个 macro 都选择
continuation 锚点(无缝顺播),tracker 跟踪到底;robot_b 保持 idle。
逐控制步渲染,输出每 clip 一个 mp4(h264)。

特性:
  - 逐 clip 容错:单个失败不影响其余,结果写 report.json
  - 断点续渲:已存在的 mp4 跳过(--overwrite 强制重渲)
  - --tracker 走适配器注册表,任何已注册 tracker 直接可用

用法:
  python render_all_clips.py --tracker gencoord --out-dir clipviz/gencoord
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'harnessv1'))  # viz/ 独立目录,代码件在 harnessv1

from graph_harness import GraphHarness  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', required=True)
    p.add_argument('--tracker', default='supermimic')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--lib', default=str(AMASS_RF))
    p.add_argument('--fps', type=int, default=50)
    p.add_argument('--tail-macros', type=int, default=2)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    import json
    import traceback

    import imageio.v2 as imageio

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    report = {'tracker': args.tracker, 'clips': {}, 'fatal': None}

    try:
        h = GraphHarness(num_envs=1, device=args.device, render_mode='rgb_array',
                         lib=args.lib, tracker=args.tracker)
        h.reset()
        h.reset_macro()
    except Exception as e:
        report['fatal'] = f'construct: {type(e).__name__}: {e}'
        json.dump(report, open(outdir / 'report.json', 'w'), indent=1)
        print(f'[fatal] {args.tracker} 构造失败: {e}', flush=True)
        return

    meta = json.load(open(Path(args.lib) / 'clips_meta.json'))
    idle = h.a_idle
    n_ok = 0
    for mid, m in enumerate(meta):
        cname = m['name']
        T = m['nframes']
        if (outdir / f'{cname}.mp4').exists() and not args.overwrite:
            report['clips'][cname] = 'exists'
            continue
        try:
            anchor_rows = (h.a_motion == mid).nonzero(as_tuple=False).squeeze(-1)
            if len(anchor_rows) == 0:
                report['clips'][cname] = 'no_anchor'
                print(f'[skip] {cname}: 无锚点', flush=True)
                continue
            a0 = anchor_rows[0].expand(1)

            writer = imageio.get_writer(str(outdir / f'{cname}.mp4'), fps=args.fps,
                                        codec='libx264', quality=8,
                                        ffmpeg_params=['-pix_fmt', 'yuv420p'])
            h.render_hook = lambda: writer.append_data(h.env.render())

            h.reset()          # env级reset:清除上一clip可能的终止态(否则连锁失败)
            h.reset_macro()
            env0 = torch.zeros(1, dtype=torch.long, device=args.device)
            h._jump_anchor(env0, 0, a0)
            idle_arr = torch.full((1,), idle, dtype=torch.long, device=args.device)
            h._jump_anchor(env0, 1, idle_arr)

            n_macro = (T + h.macro_len - 1) // h.macro_len + args.tail_macros
            term_at = None
            for mi in range(n_macro):
                cur = h.current_anchors(0)
                cont = h.a_cont_of[cur].clamp(min=0)
                aa = torch.where(h.a_cont_of[cur] >= 0, cont, cur)
                try:
                    h.macro_step(aa, idle_arr)
                except RuntimeError as e:
                    if 'must be reset' in str(e):
                        term_at = mi  # episode终止(摔倒等)——视频到此为止,这本身是tracker失败信号
                        break
                    raise
            h.render_hook = None
            writer.close()
            report['clips'][cname] = 'ok' if term_at is None else f'terminated@macro{term_at}/{n_macro}'
            n_ok += 1
            print(f'[clip] {cname} ok', flush=True)
        except Exception as e:
            h.render_hook = None
            report['clips'][cname] = f'{type(e).__name__}: {str(e)[:200]}'
            print(f'[clip-fail] {cname}: {type(e).__name__}: {str(e)[:120]}', flush=True)
            traceback.print_exc()

    json.dump(report, open(outdir / 'report.json', 'w'), indent=1)
    print(f'[done] {args.tracker}: {n_ok}/{len(meta)} clips → {outdir}', flush=True)


if __name__ == '__main__':
    main()
