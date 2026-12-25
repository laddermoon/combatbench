"""训练版 defender 行为视频:defender 独立库世界,红方随机对手 vs 蓝方训练 defender。

复用 eval_v3 渲染管线;观测/掩码/对手构造与 train_defender.py 完全一致。
用法:
  python video_defender.py --policy def_01/final_policy.pt --lib run_root/dynlib_def --out /tmp/def.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from dyn_masked_categorical import NEG_INF  # noqa: E402
from graph_harness import GraphHarness  # noqa: E402
from league_envs import load_version_actor, build_masked_actor  # noqa: E402
from v3_roles import build_role_masks  # noqa: E402

SUPERMIMIC_CKPT = '/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt'


def seat_free_bias(h, mask_legal, device):
    tab = h.atom_tab
    legal = torch.zeros(h.n_anchors, dtype=torch.bool, device=device)
    legal[torch.as_tensor(sorted(mask_legal), dtype=torch.long, device=device)] = True
    free = legal & ~tab.a_is_interior
    bias = torch.full((h.n_anchors,), float(NEG_INF), device=device)
    bias[free] = 0.0
    return bias


def infer(h, actor, rb, free_bias, n):
    obs_base = h._last_obs[f'actor_{"a" if rb == 0 else "b"}']
    obs = torch.cat((obs_base, h.cat_onehot_macro(rb), h._lock_obs_features(rb)), dim=-1)
    locked, cont = h.lock_state(rb)
    bias = free_bias.unsqueeze(0).expand(n, -1).clone()
    if bool(locked.any()):
        ids = locked.nonzero(as_tuple=False).squeeze(-1)
        bias[ids] = float(NEG_INF)
        bias[ids, cont[ids]] = 0.0
    actor.distribution.set_batch_bias(bias)
    td = TensorDict({'policy': obs}, batch_size=[n])
    return actor(td, stochastic_output=True).squeeze(-1).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True)
    ap.add_argument('--lib', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    os.environ.setdefault('V3_SKILL_SPEC', str(HERE / 'run_root' / 'skill_spec.yaml'))
    dev = args.device
    lib = Path(args.lib).resolve()
    masks = build_role_masks(lib)
    h = GraphHarness(num_envs=1, device=dev, lib=str(lib), seed=args.seed,
                     render_mode='rgb_array', auto_reset=False,
                     tracker='supermimic',
                     tracker_pair=(('supermimic', SUPERMIMIC_CKPT), ('supermimic', SUPERMIMIC_CKPT)))
    h.defender_rb = 1
    h.reset()
    h.reset_macro()

    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3
    def_actor, _ = load_version_actor(args.policy, num_obs, h.n_anchors, dev)
    def_free = seat_free_bias(h, masks[1], dev)
    torch.manual_seed(7000)
    opp_actor = build_masked_actor(num_obs, h.n_anchors, masks[0], dev)
    opp_free = seat_free_bias(h, masks[0], dev)

    state = {}
    def render_hook():
        img = h.env.render()
        arr = np.asarray(img[0] if isinstance(img, (list, tuple)) else img)
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        pim = Image.fromarray(arr)
        dr = ImageDraw.Draw(pim)
        dr.rectangle([0, 0, 860, 16], fill=(0, 0, 0))
        tag = 'DEF DOWN' if state.get('def_down') else ''
        dr.text((2, 2), f"random mover (red) vs trained defender (blue) {tag}",
                fill=(255, 80, 80) if tag else (255, 255, 255))
        state['vid'].append_data(np.asarray(pim))
    h.render_hook = render_hook

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state['vid'] = imageio.get_writer(str(out), fps=50, codec='libx264', quality=8)
    macros = int(args.seconds / 0.1)
    with torch.no_grad():
        for m in range(macros):
            act_a = infer(h, opp_actor, 0, opp_free, 1)
            act_b = infer(h, def_actor, 1, def_free, 1)
            _o, _r, dn, ex = h.macro_step(act_a, act_b)
            state['def_down'] = bool(ex['fell_b'][0])
            fa = ex['fell_a'].bool().nonzero(as_tuple=False).squeeze(-1)
            fb = ex['fell_b'].bool().nonzero(as_tuple=False).squeeze(-1)
            if len(fa) or len(fb):
                h.reset_fallen_in_place(fa, fb)
            if m % 50 == 0:
                print(f'  {m}/{macros} macro steps', flush=True)
    state['vid'].close()
    print(f'[done] {out}')


if __name__ == '__main__':
    main()
