"""接触回放验证 v2(SPEC_V2_1 验证交付物)。

v1 教训(用户目检发现):
  1. 踢腿方向朝哪由 clip 内容决定,不是按站位猜——先空放测脚轨迹,再把防守者放到真实落点;
  2. set_pose 保留随机池帧 z(含起身低帧)→ 陷地弹飞;z 必须显式写站立高度;
  3. 逐 macro 重传送清零速度会破坏踢腿动力链——只做初始放置,播放中不干预。

设计:
  Phase A 测量:攻击者 solo 空放 roundhouse,记录窗口内右脚 bodypose 轨迹,
               取相对骨盆 xy 伸展最远帧的脚位置 = 落点 apex。
  Phase B 命中档:防守者骨盆放在 apex 处(验证接触被检出,标注 core/limb)。
  Phase C 挥空档:防守者放在 apex 前方再加 0.8m 处(预期零接触,验证不误报)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from graph_harness import GraphHarness, yaw_quat_torch  # noqa: E402

LIB = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite'
STAND_Z = 0.79  # G1 站立骨盆高度近似


def set_pose(h, rb, xy, yaw, z=STAND_Z):
    """传送机器人到指定位姿;z 显式站立高度(修 v1 陷地 bug),关节回 default,速度清零。"""
    which = 'robot_a' if rb == 0 else 'robot_b'
    ent = h.env.scene[which]
    ids = torch.arange(1, device=h.device)
    pos = torch.tensor([[xy[0], xy[1], z]], device=h.device)
    quat = yaw_quat_torch(torch.tensor([yaw], device=h.device))
    root = torch.cat([pos, quat, torch.zeros(1, 6, device=h.device)], dim=-1)
    ent.write_root_state_to_sim(root, ids)
    ent.write_joint_state_to_sim(ent.data.default_joint_pos[:1],
                                 torch.zeros_like(ent.data.default_joint_pos[:1]), env_ids=ids)
    h.env.sim.forward()


def reanchor(h):
    """传送后重跳当前锚点刷新锚定变换(anchor_at_jump 按当前位姿重算)。"""
    ids = torch.arange(1, device=h.device)
    for rb in (0, 1):
        cur = h.current_anchors(rb)
        h._jump_anchor(ids, rb, cur)


def drive_anchors(h, entry0, idle_anchor):
    """free → 攻击者进 entry/防守者 idle;locked → cont(不变量合法)。"""
    acts = []
    for rb in (0, 1):
        locked, cont = h.lock_state(rb)
        if bool(locked.any()):
            acts.append(cont.clone())
        else:
            acts.append(torch.tensor([entry0 if rb == 0 else idle_anchor], device=h.device))
    return acts


def run_round(h, entry0, idle_anchor, n_macro, record_foot=False, render_fn=None):
    """跑 n_macro 个 macro;返回逐控制步事件列表(含 strike/frame/motion/可选脚位)。"""
    foot_body = 'right_ankle_roll_link'
    events = []
    for macro_i in range(n_macro):
        a0, a1 = drive_anchors(h, entry0, idle_anchor)
        _obs, _r, _dn, ex = h.macro_step(a0, a1)
        for l in range(h.macro_len):
            evt = {'macro': macro_i, 'step': l,
                   'frame': int(ex['frame_a_steps'][l, 0]),
                   'motion': int(ex['motion_a_steps'][l, 0]),
                   'strike': ex['strike_steps'][l, 0].clone(),
                   'active': bool(ex['active_steps'][l, 0])}
            if record_foot:
                ent = h.env.scene['robot_a']
                bi = ent.body_names.index(foot_body)
                evt['foot_pos'] = ent.data.body_link_pos_w[0, bi, :].detach().cpu().numpy().copy()
                evt['pelvis_pos'] = ent.data.body_link_pos_w[0, 0, :].detach().cpu().numpy().copy()
            if render_fn is not None:
                render_fn(evt)
            events.append(evt)
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default='runs/strike_validation')
    ap.add_argument('--macros', type=int, default=20)
    args = ap.parse_args()

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    h = GraphHarness(num_envs=1, device=args.device, lib=LIB, render_mode='rgb_array', auto_reset=False)
    tab = h.atom_tab
    clip0 = 0
    entry_anchors = [i for i in range(h.n_anchors)
                     if int(h.a_motion[i]) == clip0 and bool(tab.a_is_entry[i])]
    idle_anchor = h.a_idle
    s, e = int(tab.c_atom_s[clip0]), int(tab.c_atom_e[clip0])
    entry0 = entry_anchors[0]
    print(f'clip0 window [{s},{e}) entry0={entry0}', flush=True)

    # ---------- Phase A:solo 空放测脚轨迹 ----------
    h.reset()
    h.reset_macro()
    set_pose(h, 0, (0.0, 0.0), 0.0)
    set_pose(h, 1, (-1.8, 0.0), np.pi)  # 身后 1.8m(地板有限,不能出界)
    reanchor(h)
    ev = run_round(h, entry0, idle_anchor, args.macros, record_foot=True)
    win = [x for x in ev if x['motion'] == clip0 and s <= x['frame'] < e and 'foot_pos' in x]
    if not win:
        raise RuntimeError('窗口内无记录——回放驱动失败')
    # apex = 相对骨盆 xy 伸展最远的帧
    best = max(win, key=lambda x: float(np.linalg.norm(x['foot_pos'][:2] - x['pelvis_pos'][:2])))
    apex_xy = best['foot_pos'][:2]
    apex_frame = best['frame']
    reach = float(np.linalg.norm(apex_xy - best['pelvis_pos'][:2]))
    print(f'[A] apex frame={apex_frame} foot_xy={apex_xy.round(3)} reach={reach:.3f} '
          f'pelvis_xy={best["pelvis_pos"][:2].round(3)}', flush=True)

    # ---------- 渲染+判定公共逻辑 ----------
    def render_round(tag, defender_xy, defender_yaw):
        h.reset()
        h.reset_macro()
        set_pose(h, 0, (0.0, 0.0), 0.0)
        set_pose(h, 1, defender_xy, defender_yaw)
        reanchor(h)
        vid = imageio.get_writer(str(out_dir / f'{tag}.mp4'), fps=20, codec='libx264', quality=8)
        hits_log = []

        def render_fn(evt):
            frame = h.env.render()
            if frame is None:
                return
            hits = evt['strike']
            hit_core = bool(hits[0, :, 1].any())
            hit_limb = bool(hits[0, :, 0].any())
            in_win = evt['motion'] == clip0 and s <= evt['frame'] < e
            img = Image.fromarray(frame)
            dr = ImageDraw.Draw(img)
            txt = f"{tag} m{evt['macro']} f{evt['frame']}" + (' WIN' if in_win else ' ---')
            if hit_core:
                txt += ' CORE-HIT'
            elif hit_limb:
                txt += ' limb-hit'
            dr.rectangle([0, 0, 560, 22], fill=(0, 0, 0))
            color = (255, 80, 80) if hit_core else ((255, 200, 60) if hit_limb else (220, 220, 220))
            dr.text((4, 4), txt, fill=color)
            vid.append_data(np.array(img))
            if (hit_core or hit_limb) and evt['active']:
                hits_log.append({'macro': evt['macro'], 'step': evt['step'], 'frame': evt['frame'],
                                 'core': hit_core, 'limb': hit_limb, 'in_window': in_win})

        run_round(h, entry0, idle_anchor, args.macros, render_fn=render_fn)
        vid.close()
        n_core = sum(1 for x in hits_log if x['core'] and x['in_window'])
        n_limb = sum(1 for x in hits_log if x['limb'] and not x['core'] and x['in_window'])
        n_oow = sum(1 for x in hits_log if not x['in_window'])
        print(f'[{tag}] core={n_core} limb={n_limb} out_of_window={n_oow} total_hit_events={len(hits_log)}', flush=True)
        return {'core': n_core, 'limb': n_limb, 'oow': n_oow, 'events': hits_log[:60]}

    # ---------- Phase B:命中档——防守者骨盆放在 apex ----------
    # 防守者面向攻击者(yaw 指向原点);骨盆 xy 直接放在 apex,躯干厚度保证脚穿进碰撞体
    dx, dy = float(apex_xy[0]), float(apex_xy[1])
    def_yaw = float(np.arctan2(-dy, -dx))  # 面向原点(攻击者)
    res_hit = render_round(f'v2_hit_at_apex', (dx, dy), def_yaw)

    # ---------- Phase C:挥空档——apex 沿背离攻击者方向再远 0.8m ----------
    norm = float(np.linalg.norm(apex_xy)) or 1.0
    far_xy = (dx + 0.8 * dx / norm, dy + 0.8 * dy / norm)
    far_yaw = float(np.arctan2(-far_xy[1], -far_xy[0]))
    res_miss = render_round(f'v2_miss_beyond', far_xy, far_yaw)

    summary = {'apex_frame': apex_frame, 'apex_xy': [dx, dy], 'reach': reach,
               'hit_round': res_hit, 'miss_round': res_miss}
    (out_dir / 'summary_v2.json').write_text(json.dumps(summary, indent=1))
    print('written:', out_dir / 'summary_v2.json', flush=True)


if __name__ == '__main__':
    main()
