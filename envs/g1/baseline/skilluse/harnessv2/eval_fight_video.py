"""训练产物实战视频:两个席位的版本快照按真实动态掩码推理对战,
逐帧标注打击判定(窗口/命中类型)——人工目检命中真实性(C4 问题的证据链)。

用法:
  python eval_fight_video.py --run runs/league_v2_1_supermimic --gen 2 \
      --atk-seat 0 --def-seat 13 --out runs/strike_validation/fight_gen2_seat0.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).parent))
from graph_harness import GraphHarness  # noqa: E402
from league_envs import load_version_actor  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from dyn_masked_categorical import NEG_INF  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite'


def seat_free_bias(h, masks, seat, device):
    tab = h.atom_tab
    legal = torch.zeros(h.n_anchors, dtype=torch.bool, device=device)
    legal[torch.as_tensor(list(masks[seat]), dtype=torch.long, device=device)] = True
    free = legal & ~tab.a_is_interior
    bias = torch.full((h.n_anchors,), float(NEG_INF), device=device)
    bias[free] = 0.0
    return bias


def infer(h, actor, rb, free_bias, device):
    """单 env 推理:obs = actor_x + onehot + lockfeat;掩码 = free_bias + 锁定 singleton。"""
    obs_base = h._last_obs[f'actor_{"a" if rb == 0 else "b"}']
    obs = torch.cat((obs_base, h.cat_onehot_macro(rb), h._lock_obs_features(rb)), dim=-1)
    locked, cont = h.lock_state(rb)
    bias = free_bias.unsqueeze(0).expand(obs.shape[0], -1).clone()
    if bool(locked.any()):
        ids = locked.nonzero(as_tuple=False).squeeze(-1)
        bias[ids] = float(NEG_INF)
        bias[ids, cont[ids]] = 0.0
    actor.distribution.set_batch_bias(bias)
    td = TensorDict({'policy': obs}, batch_size=[obs.shape[0]])
    act = actor(td, stochastic_output=True)
    return act.squeeze(-1).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--atk-policy', default=None, help='直接指定攻击者 policy 文件(覆盖 sync/gen 路径)')
    ap.add_argument('--def-policy', default=None, help='直接指定防守者 policy 文件')
    ap.add_argument('--gen', type=int, default=2)
    ap.add_argument('--atk-seat', type=int, default=0)
    ap.add_argument('--def-seat', type=int, default=13)
    ap.add_argument('--out', required=True)
    ap.add_argument('--macros', type=int, default=120)   # 12 秒
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    dev = args.device
    masks, n_attack = build_masks()
    h = GraphHarness(num_envs=1, device=dev, lib=AMASS_RF, render_mode='rgb_array',
                     auto_reset=False, tracker='supermimic')
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3
    run = Path(args.run)
    if args.atk_policy and args.def_policy:
        atk_path, def_path = Path(args.atk_policy), Path(args.def_policy)
    else:
        atk_path = run / 'sync' / f'gen{args.gen:02d}' / f'seat{args.atk_seat:02d}.pt'
        def_path = run / 'sync' / f'gen{args.gen:02d}' / f'seat{args.def_seat:02d}.pt'
    atk_actor, _ = load_version_actor(atk_path, num_obs, h.n_anchors, dev)
    def_actor, _ = load_version_actor(def_path, num_obs, h.n_anchors, dev)
    atk_free = seat_free_bias(h, masks, args.atk_seat, dev)
    def_free = seat_free_bias(h, masks, args.def_seat, dev)
    print(f'loaded atk seat{args.atk_seat} / def seat{args.def_seat} gen{args.gen}', flush=True)

    own_clip = None
    if args.atk_seat < n_attack:
        from specialist_common import attack_clip_ids
        own_clip = int(attack_clip_ids()[args.atk_seat])
    s = int(h.atom_tab.c_atom_s[own_clip]) if own_clip is not None else 0
    e = int(h.atom_tab.c_atom_e[own_clip]) if own_clip is not None else 0

    h.reset()
    h.reset_macro()
    # 控制频率 = 50Hz(sim dt 0.005 × decimation 4)——逐控制步渲染 + fps=50 = 实时流畅播放。
    # 必须在 render_hook 里渲染:macro_step 一次性跑完 5 个控制步,
    # 事后循环渲染只会得到同一姿态的重复帧(幻灯片)。
    vid = imageio.get_writer(args.out, fps=50, codec='libx264', quality=8)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hit_events = []
    locked_idle_seen = {'exec': 0, 'hit_core': 0, 'hit_limb': 0}
    state = {'macro_i': -1}
    atk_dir = 0  # 攻击者 = robot_a → 方向 0

    def render_hook():
        # hook 在 env.step 之后、帧指针推进之前触发:
        # (motion, frame) 即本控制步正在播放的参考帧,与 harness 逐控制步记录语义一致
        frame_id = int(h.frame_id[0, 0])
        motion = int(h.motion_id[0, 0])
        strike = h._strike_sensor.step_hits[0]
        in_win = own_clip is not None and motion == own_clip and s <= frame_id < e
        img = h.env.render()
        arr = img[0] if isinstance(img, (list, tuple)) else img
        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        pim = Image.fromarray(arr)
        dr = ImageDraw.Draw(pim)
        core = bool(strike[atk_dir, :, 1].any())
        limb = bool(strike[atk_dir, :, 0].any())
        tag = ''
        if in_win and core:
            tag = 'CORE HIT'
            locked_idle_seen['hit_core'] += 1
        elif in_win and limb:
            tag = 'limb hit'
            locked_idle_seen['hit_limb'] += 1
        elif in_win:
            tag = 'window'
        elif core or limb:
            tag = 'contact(out-of-win!)'
        txt = f"m{state['macro_i']} f{frame_id} mo{motion} {tag}"
        dr.rectangle([0, 0, 330, 16], fill=(0, 0, 0))
        dr.text((2, 2), txt, fill=(255, 80, 80) if 'CORE' in tag else (255, 255, 255))
        vid.append_data(np.asarray(pim))
        if (core or limb) and in_win:
            hit_events.append((state['macro_i'], frame_id, 'core' if core else 'limb'))

    h.render_hook = render_hook

    for macro_i in range(args.macros):
        state['macro_i'] = macro_i
        act_a = infer(h, atk_actor, 0, atk_free, dev)
        act_b = infer(h, def_actor, 1, def_free, dev)
        _o, _r, dn, ex = h.macro_step(act_a, act_b)
        # 攻击者出手次数统计(跳入 entry 边沿)
        locked_idle_seen['exec'] += int(ex['jump_entry_a'].sum().item())
        if bool(dn.any()):
            print(f'  [done at macro {macro_i}] reset', flush=True)
            h.reset_envs_macro(torch.arange(1, device=dev))
    h.render_hook = None
    vid.close()
    print(f"exec entries={locked_idle_seen['exec']} core_steps={locked_idle_seen['hit_core']} "
          f"limb_steps={locked_idle_seen['hit_limb']} hit_events={len(hit_events)}", flush=True)
    print('video:', args.out, flush=True)


if __name__ == '__main__':
    main()
