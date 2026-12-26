"""训练产物可视化验证:回放 adapter 策略 vs 冻结靶子,录像供人工审查。
测量仪器的诚实性检验——数字可以说谎(接触 farming),眼睛不会。
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from runtime.adapterworld import AdapterWorld
from runtime.strike import ATTACK_CLIPS
from train_skill_adapter import load_target_pool, build_actor

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True, help='adapter 产物目录(含 policy.pt)')
    ap.add_argument('--attack-clip', required=True, choices=sorted(ATTACK_CLIPS.keys()))
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    pool = load_target_pool(HERE / 'targets', args.device)
    world = AdapterWorld(
        num_envs=1, device=args.device, seed=args.seed,
        base_libdir=HERE / 'data' / 'base_library', attack_dir=HERE / 'data' / 'attack_clips',
        attack_clip=args.attack_clip, target_pool=pool, render_mode='rgb_array')
    ckpt = torch.load(Path(args.adapter) / 'policy.pt', weights_only=False, map_location=args.device)
    actor = build_actor(int(ckpt['num_obs']), int(ckpt['n_actions']), args.device)
    actor.load_state_dict({k[len('mlp.'):]: v for k, v in ckpt['actor'].items()})

    import imageio.v2 as imageio
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=25, codec='libx264', quality=8)

    world.reset()
    n_macros = int(args.seconds * 10)
    hit_count = 0
    exec_count = 0
    was_locked = False
    for m in range(n_macros):
        obs = world.obs(0)
        with torch.no_grad():
            logits = actor(obs)
            act_a = torch.distributions.Categorical(logits=logits).sample()
        obs_b = world.obs(1)
        with torch.no_grad():
            t = pool[int(world.opp_target_idx[0])]
            logits_b = t['actor'](obs_b)
            act_b = torch.distributions.Categorical(logits=logits_b).sample()
        obs2, rew, done, term, tout, info = world.step_macro(act_a, act_b)
        locked = bool(world.atom_locked[0])
        if locked and not was_locked:
            exec_count += 1
        was_locked = locked
        if float(info['settle'][0]) > 0:
            hit_count += 1
            print(f'macro {m}: HIT settle {float(info["settle"][0]):.1f} rew {float(rew[0]):.2f}')
        if m % 2 == 0:  # 25fps(控制步 50Hz,macro 内渲染首尾控制步会更多,简化:每 macro 2 帧近似)
            frame = world.env.render()
            if frame is not None:
                writer.append_data(frame)
        if m % 50 == 0:
            print(f'macro {m}: rew {float(rew[0]):.2f} locked_frac {float(info["locked_frac"]):.2f}')
    writer.close()
    print(f'VIDEO -> {out};execs(lock 进入次数) {exec_count}, hit macros {hit_count}')

if __name__ == '__main__':
    main()
