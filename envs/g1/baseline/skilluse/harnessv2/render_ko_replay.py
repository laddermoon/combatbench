# render_ko_replay.py — 单遍法:16 env 全程渲染录制,结束后按 KO macro 裁剪 [KO-6s, KO+2s]。
# 不做跨遍复刻(GPU 原子序非确定性使逐位复刻不可达),录制当趟真实发生的 KO 即可。
import argparse, json
from pathlib import Path
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--atk-tracker', required=True)
    ap.add_argument('--def-tracker', required=True)
    ap.add_argument('--atk-run', required=True)
    ap.add_argument('--def-run', required=True)
    ap.add_argument('--seat', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--macros', type=int, default=300)
    args = ap.parse_args()

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    import cross_eval_v22 as ce
    from graph_harness import GraphHarness

    dev, n = args.device, 16
    masks, _ = ce.build_masks()
    h = GraphHarness(num_envs=n, device=dev, lib=ce.AMASS_RF, seed=0,
                     render_mode='rgb_array', auto_reset=True, tracker=args.atk_tracker)
    if args.def_tracker != args.atk_tracker:
        from tracker_base import make_tracker
        h.tracker = ce.DualTracker(h, h.tracker, make_tracker(args.def_tracker, None, dev, n, h.action_spec))
    idx = h.reset_pool['idle_idx']
    for k in ('joint_pos', 'joint_vel', 'root_quat', 'root_z', 'lin_vel', 'ang_vel'):
        h.reset_pool[k] = h.reset_pool[k][idx]
    h.reset_pool['nogetup_idx'] = torch.arange(len(idx), device=h.device)
    h.defender_rb = 1
    h.reset()
    h.reset_macro()

    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3
    def_actor, _ = ce.load_version_actor(ce.policy_path(args.def_run, ce.DEF_SEAT), num_obs, h.n_anchors, dev)
    def_free = ce.seat_free_bias(h, masks, ce.DEF_SEAT, dev)
    atk_actor, _ = ce.load_version_actor(ce.policy_path(args.atk_run, args.seat), num_obs, h.n_anchors, dev)
    atk_free = ce.seat_free_bias(h, masks, args.seat, dev)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [ce.SEED_BASE + i for i in range(n)]
    ce.seeded_reset(h, seeds, dev=args.device)
    torch.manual_seed(1000 + args.seat)

    rd = h.env._offline_renderer
    state = {'writers': {}, 'ko_macro': {}}

    def render_hook():
        for env_i in range(n):
            rd._env_ids = (env_i,)
            rd.update(h.env.sim.data)
            arr = np.asarray(rd.render())
            if arr.dtype != np.uint8:
                arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
            pim = Image.fromarray(arr)
            dr = ImageDraw.Draw(pim)
            tag = '  KO!' if env_i in state['ko_macro'] else ''
            dr.rectangle([0, 0, 560, 16], fill=(0, 0, 0))
            dr.text((2, 2), f"env{env_i} seed{seeds[env_i]} ATK {args.atk_tracker} seat{args.seat} vs DEF {args.def_tracker}{tag}",
                    fill=(255, 80, 80) if tag else (255, 255, 255))
            w = state['writers'].get(env_i)
            if w is None:
                w = imageio.get_writer(str(out_dir / f'env{env_i:02d}_full.mp4'), fps=50, codec='libx264', quality=7)
                state['writers'][env_i] = w
            w.append_data(np.asarray(pim))

    h.render_hook = render_hook
    with torch.no_grad():
        for m in range(args.macros):
            act_a = ce.infer(h, atk_actor, 0, atk_free, n)
            act_b = ce.infer(h, def_actor, 1, def_free, n)
            _o, _r, dn, ex = h.macro_step(act_a, act_b)
            for env_i in ex['fell_b'].bool().nonzero(as_tuple=False).squeeze(-1).tolist():
                state['ko_macro'].setdefault(env_i, m)
            if (m + 1) % 50 == 0:
                print(f'[replay] macro {m+1}/{args.macros} KO={len(state["ko_macro"])}', flush=True)
    for w in state['writers'].values():
        w.close()

    import subprocess
    kept = []
    for env_i in range(n):
        full = out_dir / f'env{env_i:02d}_full.mp4'
        if env_i not in state['ko_macro']:
            if full.exists(): full.unlink()
            continue
        ko_t = (state['ko_macro'][env_i] + 1) * ce.MACRO_S
        t0 = max(0.0, ko_t - 6.0)
        out = out_dir / f'seat{args.seat:02d}_env{env_i:02d}_KO.mp4'
        subprocess.run(['ffmpeg', '-v', 'quiet', '-y', '-ss', f'{t0:.2f}', '-i', str(full),
                        '-t', '8', '-c:v', 'libx264', '-crf', '20', str(out)], check=True)
        full.unlink()
        kept.append({'env': env_i, 'seed': seeds[env_i], 'ko_time_s': round(ko_t, 1), 'clip': str(out)})
    print('[replay] RESULT ' + json.dumps({'kept': kept, 'n_ko': len(kept)}), flush=True)


if __name__ == '__main__':
    main()
