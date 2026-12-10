"""macro 策略评估:加载 checkpoint,部署模式(argmax 融合分布),出视频+指标。

用法:
  python eval_macro.py --ckpt runs/xxx/checkpoint_it0500.pt --video out.mp4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from graph_harness import GraphHarness, LIB  # noqa: E402
from train_ppo_macro import HighPolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--video', default=None)
    p.add_argument('--macros', type=int, default=300, help='评估 macro 步数(300=30s)')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    dev = args.device

    ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    n_entries = 420
    obs_dim = 167
    net = HighPolicy(obs_dim, n_entries).to(dev)
    net.load_state_dict(ckpt['model'])
    net.eval()
    print('loaded it%d' % ckpt.get('iter', -1))

    h = GraphHarness(num_envs=1, device=dev, seed=0)
    writer = None
    if args.video:
        from mjlab_combat import make_g1_combat_env
        h.env.close()
        h.env = make_g1_combat_env(num_envs=1, device=dev, seed=0,
                                   render_mode='rgb_array', auto_reset=False)
        import imageio.v2 as imageio
        writer = imageio.get_writer(args.video, fps=10, codec='libx264', quality=8)
    h.reset()
    h.reset_macro()

    prior = torch.as_tensor(np.load(LIB / 'prior_macro_norm.npy'), dtype=torch.float32, device=dev)

    def obs_now():
        return torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)

    def dummy_entries():
        cur_b = h.current_anchors(1)
        cont = h.a_cont_of[cur_b]
        stay = torch.full_like(cur_b, h.a_idle)
        return torch.where(cont >= 0, cont.clamp(min=0), stay)

    damage = h.env.scene['combat_damage']
    n_jumps = 0
    cats_used = {}
    dmg_dealt = 0.0
    for mi in range(args.macros):
        with torch.no_grad():
            logits, _ = net(obs_now())
            pi = torch.softmax(logits, dim=-1)
            cur = h.current_anchors(0)
            fused = prior[cur] + pi
            probs = fused / fused.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            act = probs.argmax(dim=-1)  # 部署 argmax
        cont = h.a_cont_of[cur]
        is_cont = ((cont >= 0) & (act == cont.clamp(min=0))).item()
        if not is_cont:
            n_jumps += 1
        cat = h.a_cats[cur[0].item()]
        cats_used[cat] = cats_used.get(cat, 0) + 1
        d_before = damage.damage_taken_b_total.item() if hasattr(damage, 'damage_taken_b_total') else 0.0
        h.macro_step(act, dummy_entries())
        if hasattr(damage, 'damage_taken_b_total'):
            dmg_dealt = damage.damage_taken_b_total.item()
        if writer:
            frame = h.env.render()
            if frame is not None:
                writer.append_data(frame)
    if writer:
        writer.close()
    print('=== eval: %d macros (%.1fs) ===' % (args.macros, args.macros * 0.1))
    print('jumps: %d/%d (%.2f/macro)' % (n_jumps, args.macros, n_jumps / args.macros))
    print('dmg dealt to dummy: %.2f' % dmg_dealt)
    top = sorted(cats_used.items(), key=lambda kv: -kv[1])[:6]
    print('top cats:', ', '.join('%s:%d' % kv for kv in top))
    if args.video:
        print('video:', args.video)


if __name__ == '__main__':
    main()
