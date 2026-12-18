"""track_render_clips.py: tracker 全 clip 单机器人跟踪视频(参考视频格式)。

与 render_all_clips.py 的区别:不在竞技场里直接渲染双机器人,而是
  Phase1(GPU): harness 物理跟踪 rollout,逐控制步录制 robot_a 的
               root pos/quat + joint_pos → 存成与 amass_core_v1 同格式的 npz
  Phase2(CPU): 复用 data/amass/scripts/render_reference_clips.py 运动学回放渲染,
               输出与 v2_base/videos 完全同款的单机器人跟踪相机视频

视频语义: 红=无,只有一个机器人,画面为 tracker **实际物理跟踪结果**(含摔倒/漂移),
与参考视频并排即可肉眼判断跟踪质量。robot_b 在物理环境中仍按 idle 运行,但会被移到远处且不参与画面。

用法:
  python track_render_clips.py --tracker gencoord --out-dir clipviz_ref/gencoord --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'harnessv1'))  # viz/ 独立目录,代码件在 harnessv1

from graph_harness import GraphHarness  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402

RENDERER = '/data1/mono/things/combatbench/envs/g1/baseline/data/amass/scripts/render_reference_clips.py'
G1_XML_DIR = '/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'


def xml_joint_order():
    """g1.xml(含ground场景)的关节顺序——输出npz的列序基准。"""
    import re

    import mujoco
    def inner(path):
        return re.search(r'<mujoco[^>]*>(.*)</mujoco>', Path(path).read_text(), re.S).group(1)
    robot = inner(G1_XML_DIR).replace('meshdir="assets"', f'meshdir="{Path(G1_XML_DIR).parent / "assets"}"')
    ground = inner('/data1/mono/things/combatbench/envs/g1/ground_flat.xml')
    m = mujoco.MjModel.from_xml_string(f'<mujoco>{ground}{robot}</mujoco>')
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', required=True)
    p.add_argument('--tracker', default='supermimic')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--lib', default=str(AMASS_RF))
    p.add_argument('--fps', type=int, default=50)
    p.add_argument('--tail-macros', type=int, default=2)
    p.add_argument('--render-workers', type=int, default=4)
    p.add_argument('--clips', default='', help='逗号分隔的 clip 名过滤;空表示全部')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    import json
    import subprocess
    import traceback

    outdir = Path(args.out_dir)
    recdir = outdir / 'rec_npz'
    recdir.mkdir(parents=True, exist_ok=True)
    report = {'tracker': args.tracker, 'clips': {}, 'fatal': None}

    try:
        h = GraphHarness(num_envs=1, device=args.device, render_mode=None,
                         lib=args.lib, tracker=args.tracker)
        h.reset()
        h.reset_macro()
    except Exception as e:
        report['fatal'] = f'construct: {type(e).__name__}: {e}'
        json.dump(report, open(outdir / 'report.json', 'w'), indent=1)
        print(f'[fatal] {args.tracker} 构造失败: {e}', flush=True)
        return

    # entity 关节序 → xml 关节序 的列置换(按名字,通常恒等,稳妥起见仍算)
    xml_j = xml_joint_order()
    ent_j = list(h.env.scene['robot_a'].joint_names) if hasattr(h.env.scene['robot_a'], 'joint_names') \
        else list(h.env.scene['robot_a'].data.joint_names) if hasattr(h.env.scene['robot_a'].data, 'joint_names') else None
    if ent_j is None:
        # mjlab entity: 从 action spec 拿(harness 已断言 entity 序 == target 序)
        ent_j = list(h.action_spec.joint_names_entity)
    perm = [ent_j.index(n) for n in xml_j]

    meta = json.load(open(Path(args.lib) / 'clips_meta.json'))
    manifest = json.load(open(Path(args.lib) / 'padded_clips' / 'manifest.json'))
    lib_mid_of = {Path(c['file']).stem: i for i, c in enumerate(manifest['clips'])}
    only_clips = {x for x in args.clips.split(',') if x}
    idle = h.a_idle
    n_ok = 0
    ent = h.env.scene['robot_a']
    ent_b = h.env.scene['robot_b']

    rec_pos, rec_quat, rec_jp = [], [], []

    def record_hook():
        rec_pos.append(ent.data.body_link_pos_w[0, 0].cpu().numpy().copy())
        rec_quat.append(ent.data.body_link_quat_w[0, 0].cpu().numpy().copy())
        rec_jp.append(ent.data.joint_pos[0].cpu().numpy().copy())

    for mid, m in enumerate(meta):
        cname = m['name']
        if only_clips and cname not in only_clips:
            continue
        T = m['nframes']
        if (outdir / f'{cname}.mp4').exists() and not args.overwrite:
            report['clips'][cname] = 'exists'
            continue
        try:
            if cname not in lib_mid_of:
                report['clips'][cname] = 'not_in_manifest'
                print(f'[skip] {cname}: 不在 padded_clips manifest', flush=True)
                continue
            lib_mid = lib_mid_of[cname]
            anchor_rows = (h.a_motion == lib_mid).nonzero(as_tuple=False).squeeze(-1)
            if len(anchor_rows) == 0:
                report['clips'][cname] = 'no_anchor'
                print(f'[skip] {cname}: 无锚点', flush=True)
                continue
            a0 = anchor_rows[0].expand(1)

            rec_pos.clear(); rec_quat.clear(); rec_jp.clear()
            h.render_hook = record_hook

            h.reset()
            h.reset_macro()
            env0 = torch.zeros(1, dtype=torch.long, device=args.device)
            # 显式顺移 robot_a 到 clip 首帧参考状态(原始世界坐标)。
            # 注意:harness 的 _jump_anchor 只做重锚定记账、从不顺移(combat 训练的正确设计,
            # 顺移=作弊);但评测视频需要机器人从参考起始姿态开始,否则开头是随机初始化姿态。
            # 顺移后再 jump,锚定变换近似恒等,参考在原始坐标系播放——与参考真值视频完全同起点。
            mid_t = torch.full((1,), lib_mid, dtype=torch.long, device=args.device)
            f0_t = torch.zeros(1, dtype=torch.long, device=args.device)
            libf = h.graph_lib.lib.get_frame(mid_t, f0_t)
            pos = libf['body_pos_w'][:, 0, :]
            quat = libf['body_quat_w'][:, 0, :]
            lv = libf['body_lin_vel_w'][:, 0, :] if 'body_lin_vel_w' in libf else torch.zeros_like(pos)
            av = libf['body_ang_vel_w'][:, 0, :] if 'body_ang_vel_w' in libf else torch.zeros_like(pos)
            zero_lv = torch.zeros_like(lv)
            zero_av = torch.zeros_like(av)
            ent.write_root_state_to_sim(torch.cat([pos, quat, zero_lv, zero_av], dim=-1), env0)
            ent.write_root_com_velocity_to_sim(torch.cat([lv, av], dim=-1), env0)
            jp_lib, jv_lib = libf['joint_pos'], libf['joint_vel']
            ent_names = list(h.action_spec.joint_names_entity)
            lib_names = list(h.action_spec.joint_names_library)
            if ent_names != lib_names:
                p2e = torch.as_tensor([lib_names.index(n) for n in ent_names], device=args.device)
                jp_lib, jv_lib = jp_lib[:, p2e], jv_lib[:, p2e]
            ent.write_joint_state_to_sim(jp_lib, jv_lib, env_ids=env0)
            b_pos = ent_b.data.body_link_pos_w[:, 0, :].clone()
            b_quat = ent_b.data.body_link_quat_w[:, 0, :].clone()
            xy = pos[0, :2]
            away = -xy / xy.norm().clamp(min=1e-6) if xy.norm() > 0.1 else torch.tensor([1.0, 0.0], device=xy.device)
            b_pos[:, :2] = away * 2.6
            b_zero = torch.zeros_like(b_pos)
            ent_b.write_root_state_to_sim(torch.cat([b_pos, b_quat, b_zero, b_zero], dim=-1), env0)
            h.env.sim.forward()
            h._jump_anchor(env0, 0, a0)
            idle_arr = torch.full((1,), idle, dtype=torch.long, device=args.device)
            h._jump_anchor(env0, 1, idle_arr)

            n_macro = (T + h.macro_len - 1) // h.macro_len + args.tail_macros
            term_at = None
            for mi in range(n_macro):
                cur = h.current_anchors(0)
                cont = torch.where(cur >= 0, h.a_cont_of[cur.clamp(min=0)],
                                   torch.full_like(cur, -1))
                # 无续播(末锚点/padding 尾):回本 clip 末锚点,保持渲染同 clip 尾部;
                # 修复前 off-anchor 被 clamp 成 anchor0,非 clip0 会错跳进 clip0(C3)
                aa = torch.where(cont >= 0, cont,
                                 h.a_last_of_motion[h.motion_id[:, 0]])
                try:
                    h.macro_step(aa, idle_arr)
                except RuntimeError as e:
                    if 'must be reset' in str(e):
                        term_at = mi
                        break
                    raise
            h.render_hook = None

            if len(rec_jp) < 5:
                report['clips'][cname] = 'too_short'
                print(f'[clip-fail] {cname}: 录制帧数过少 {len(rec_jp)}', flush=True)
                continue
            jp = np.stack(rec_jp)[:, perm]  # (T,29) 重排到 xml 序
            np.savez(recdir / f'{cname}.npz',
                     joint_pos=jp.astype(np.float32),
                     body_pos_w=np.stack(rec_pos)[:, None, :].astype(np.float32),
                     body_quat_w=np.stack(rec_quat)[:, None, :].astype(np.float32),
                     joint_names=np.array(xml_j),
                     fps=np.array([float(args.fps)], dtype=np.float32))
            report['clips'][cname] = 'ok' if term_at is None else f'terminated@macro{term_at}/{n_macro}'
            n_ok += 1
            print(f'[rec] {cname} ok ({len(rec_jp)}帧)', flush=True)
        except Exception as e:
            h.render_hook = None
            report['clips'][cname] = f'{type(e).__name__}: {str(e)[:200]}'
            print(f'[clip-fail] {cname}: {type(e).__name__}: {str(e)[:120]}', flush=True)
            traceback.print_exc()

    # Phase2: 复用参考渲染器(CPU 运动学回放,单机器人跟踪相机)
    print('[render] 调用 render_reference_clips.py ...', flush=True)
    cmd = [sys.executable, RENDERER,
           '--input-dir', str(recdir), '--output-dir', str(outdir),
           '--workers', str(args.render_workers), '--exclude', '__none__']
    if args.overwrite:
        cmd.append('--overwrite')
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2000:], flush=True)
    if r.returncode != 0:
        report['fatal'] = f'render: {r.stderr[-300:]}'
        print(f'[render-fail] {r.stderr[-500:]}', flush=True)

    json.dump(report, open(outdir / 'report.json', 'w'), indent=1)
    print(f'[done] {args.tracker}: {n_ok}/{len(meta)} clips → {outdir}', flush=True)


if __name__ == '__main__':
    main()
