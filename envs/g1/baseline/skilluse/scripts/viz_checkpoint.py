"""从 checkpoint 出演示视频(高频使用工具)。

用法:
  python viz_checkpoint.py --run-dir runs/rslrl_v4_1210_172537          # 自动取最新 model_*.pt
  python viz_checkpoint.py --ckpt runs/xxx/model_400.pt --out /tmp/a.mp4
  python viz_checkpoint.py --run-dir runs/xxx --opponent self            # 自博弈(默认=最新gen快照)
  python viz_checkpoint.py --run-dir runs/xxx --steps 150                # 15秒(默认300=30s)

输出: mp4 视频(25fps,0.5x 慢放) + 终端打印伤害/距离/朝向诊断。
"""
import argparse
import re
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def latest_ckpt(run_dir):
    cks = list(Path(run_dir).glob('model_*.pt'))
    if not cks:
        raise SystemExit(f'no model_*.pt in {run_dir}')
    return max(cks, key=lambda p: int(re.search(r'(\d+)', p.stem).group(1)))


def load_sd(path):
    sd = torch.load(path, map_location='cuda:0', weights_only=False)
    return sd.get('actor_state_dict', sd.get('actor', sd))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', default=None)
    p.add_argument('--ckpt', default=None)
    p.add_argument('--opponent', default='auto', help='auto|self|none 或 ckpt 路径')
    p.add_argument('--out', default=None)
    p.add_argument('--steps', type=int, default=300, help='macro 步数(300=30s)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lib', default='amass_rf', choices=['v4', 'amass_rf'])
    args = p.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else latest_ckpt(args.run_dir)
    out = args.out or str(ckpt.parent / f'viz_{ckpt.stem}.mp4')

    from graph_harness import GraphHarness
    from rslrl_adapter import MacroCombatVecEnv, V4, AMASS_RF  # noqa: F401  (复用其 _make_actor 构造)

    dev = 'cuda:0'
    lib = AMASS_RF if args.lib == 'amass_rf' else V4
    h = GraphHarness(num_envs=1, device=dev, seed=args.seed,
                     auto_reset=False, render_mode='rgb_array', lib=lib)
    h.reset()
    h.reset_macro()

    # ---- 学习者 ----
    env_shell = MacroCombatVecEnv.__new__(MacroCombatVecEnv)  # 仅借构造器,不起环境
    env_shell.num_obs = h._last_obs['actor_a'].shape[-1] + h.cat_onehot_macro(0).shape[-1]
    env_shell.num_actions = 1
    env_shell.n_choices = h.n_anchors
    env_shell.device = dev
    actor = env_shell._make_actor().to(dev)
    actor.load_state_dict(load_sd(ckpt))
    actor.eval()
    print(f'[viz] learner: {ckpt}')

    # ---- 对手 ----
    if args.opponent == 'auto':
        gens = sorted(ckpt.parent.glob('opponent_gen*.pt'))
        opp_path = gens[-1] if gens else None
    elif args.opponent == 'self':
        opp_path = ckpt
    elif args.opponent == 'none':
        opp_path = None
    else:
        opp_path = Path(args.opponent)
    opponent = env_shell._make_actor().to(dev)
    if opp_path:
        opponent.load_state_dict(load_sd(opp_path))
        print(f'[viz] opponent: {opp_path}')
    else:
        print('[viz] opponent: 随机初始化(gen0 等效)')

    # ---- 视频 ----
    import imageio.v2 as imageio
    writer = imageio.get_writer(out, fps=25, codec='libx264', quality=8)
    h.render_hook = lambda: writer.append_data(h.env.render())

    dmg_dealt = dmg_taken = 0.0
    dist_sum = face_sum = 0.0
    dmg = h.env.scene['combat_damage']
    nenv = 1
    with torch.no_grad():
        for i in range(args.steps):
            obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
            a = actor(TensorDict({'policy': obs_a}, batch_size=[nenv])).squeeze(-1).long()
            b = opponent(TensorDict({'policy': obs_b}, batch_size=[nenv])).squeeze(-1).long()
            _, _, done, ex = h.macro_step(a, b)
            dmg_dealt += ex['dmg_dealt'].item()
            dmg_taken += ex['dmg_taken'].item()
            dist_sum += h.pair_distance().mean().item()
            xa, ya, _ = h._robot_state('robot_a')
            xb, _, _ = h._robot_state('robot_b')
            dxy = xb - xa
            ang = torch.atan2(dxy[:, 1], dxy[:, 0])
            face_sum += ((ya - ang + torch.pi) % (2 * torch.pi) - torch.pi).abs().mean().item()
            if done.any():
                h.reset_envs_macro(done.nonzero(as_tuple=False).squeeze(-1))
    h.render_hook = None
    writer.close()
    h.env.close()

    n = args.steps
    print(f'=== {ckpt.stem} ({n*0.1:.0f}s) ===')
    print(f'打击伤害: {dmg_dealt:.3f}   被击伤害: {dmg_taken:.3f}')
    print(f'平均距离: {dist_sum/n:.2f}m   平均朝向误差: {face_sum/n*57.3:.0f}°')
    print(f'video: {out}')


if __name__ == '__main__':
    main()
