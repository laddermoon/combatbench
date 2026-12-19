"""接触回放验证(SPEC_V2_1 §13 验证交付物):固定站姿防守者 + 攻击者回放 roundhouse,
多距离档位,输出接触标注视频供人工目检命中判定正确性。

用法: python replay_strike_validation.py --device cuda:0 --out runs/strike_validation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from graph_harness import GraphHarness, yaw_quat_torch, quat_mul_torch  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite'


def set_pose(h, rb, xy, yaw):
    which = 'robot_a' if rb == 0 else 'robot_b'
    ent = h.env.scene[which]
    ids = torch.arange(1, device=h.device)
    pos = ent.data.root_link_pose_w[:, :3].clone()
    pos[:, 0] = xy[0]
    pos[:, 1] = xy[1]
    quat = yaw_quat_torch(torch.tensor([yaw], device=h.device))
    root = torch.cat([pos, quat, torch.zeros(1, 6, device=h.device)], dim=-1)
    ent.write_root_state_to_sim(root, ids)
    # 清零关节速度保持站姿
    ent.write_joint_state_to_sim(ent.data.default_joint_pos[:1], torch.zeros_like(ent.data.default_joint_pos[:1]), env_ids=ids)
    h.env.sim.forward()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default='runs/strike_validation')
    ap.add_argument('--distances', default='0.9,1.4,2.2')
    ap.add_argument('--macros', type=int, default=40)
    args = ap.parse_args()

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    h = GraphHarness(num_envs=1, device=args.device, lib=LIB, render_mode='rgb_array', auto_reset=False)
    tab = h.atom_tab

    # roundhouse_leading_right = clip 0;entry 锚点 = clip0 frame<=s 的第一个锚点
    clip0 = 0
    entry_anchors = [i for i in range(h.n_anchors)
                     if int(h.a_motion[i]) == clip0 and bool(tab.a_is_entry[i])]
    idle_anchor = h.a_idle
    s, e = int(tab.c_atom_s[clip0]), int(tab.c_atom_e[clip0])
    print(f'clip0 window [{s},{e}), entry anchors {entry_anchors}', flush=True)
    entry0 = entry_anchors[0]

    summary = {}
    for d in [float(x) for x in args.distances.split(',')]:
        h.reset()
        h.reset_macro()
        # 传送后必须重跳锚点:anchor_at_jump 按机器人当前位姿重算锚定变换,
        # 否则参考轨迹仍指向随机初始位置,距离标签失真(首轮验证踩坑)。
        set_pose(h, 0, (-d / 2, 0.0), 0.0)
        set_pose(h, 1, (d / 2, 0.0), np.pi)
        ids = torch.arange(1, device=h.device)
        for rb in (0, 1):
            cur = h.current_anchors(rb)
            h._jump_anchor(ids, rb, cur)

        vid = imageio.get_writer(str(out_dir / f'roundhouse_d{d}.mp4'), fps=20, codec='libx264', quality=8)
        events = []
        frame_count = 0
        for macro_i in range(args.macros):
            acts = []
            for rb in (0, 1):
                locked, cont = h.lock_state(rb)
                if rb == 0:
                    a = cont.clone() if bool(locked.any()) else torch.tensor([entry0], device=h.device)
                else:
                    a = cont.clone() if bool(locked.any()) else torch.tensor([idle_anchor], device=h.device)
                acts.append(a)
            _obs, _r, _dn, ex = h.macro_step(acts[0], acts[1])
            # 每个 macro 结束后校正双方位置(抑制参考漂移累积,保持档位几何)
            locked_a, _ = h.lock_state(0)
            if not bool(locked_a.any()):
                set_pose(h, 0, (-d / 2, 0.0), 0.0)
                set_pose(h, 1, (d / 2, 0.0), np.pi)
                for rb in (0, 1):
                    cur = h.current_anchors(rb)
                    h._jump_anchor(ids, rb, cur)
            # 逐控制步渲染+接触标注
            for l in range(h.macro_len):
                frame = h.env.render()
                if frame is None:
                    continue
                fr = int(ex['frame_a_steps'][l, 0])
                mo = int(ex['motion_a_steps'][l, 0])
                hits = ex['strike_steps'][l, 0]  # [2,4,2]
                in_win = mo == clip0 and s <= fr < e
                hit_core = bool(hits[0, :, 1].any())
                hit_limb = bool(hits[0, :, 0].any())
                img = Image.fromarray(frame)
                dr = ImageDraw.Draw(img)
                txt = f'd={d} macro{macro_i} f{fr} mo{mo}' + (' WIN' if in_win else '')
                if hit_core:
                    txt += ' CORE-HIT'
                elif hit_limb:
                    txt += ' limb-hit'
                dr.rectangle([0, 0, 520, 22], fill=(0, 0, 0))
                dr.text((4, 4), txt, fill=(255, 80, 80) if hit_core else ((255, 200, 60) if hit_limb else (220, 220, 220)))
                vid.append_data(np.array(img))
                frame_count += 1
                if (hit_core or hit_limb) and in_win:
                    events.append({'macro': macro_i, 'step': l, 'frame': fr,
                                   'core': hit_core, 'limb': hit_limb})
                elif (hit_core or hit_limb) and not in_win:
                    events.append({'macro': macro_i, 'step': l, 'frame': fr,
                                   'core': hit_core, 'limb': hit_limb, 'out_of_window': True})
        vid.close()
        core_n = sum(1 for x in events if x['core'] and not x.get('out_of_window'))
        limb_n = sum(1 for x in events if x['limb'] and not x['core'] and not x.get('out_of_window'))
        oow_n = sum(1 for x in events if x.get('out_of_window'))
        summary[str(d)] = {'core_contact_steps': core_n, 'limb_contact_steps': limb_n,
                           'out_of_window_contacts': oow_n, 'events': events[:40]}
        print(f'd={d}: core_steps={core_n} limb_steps={limb_n} out_of_window={oow_n} frames={frame_count}', flush=True)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('videos + summary.json written to', out_dir, flush=True)


if __name__ == '__main__':
    main()
