"""track_probe_batch.py: harness 语境零干扰跟踪探针(批量版)。

29 envs 各分配一段 clip 并行播放,单遍测全库。输出每 clip 每关节误差,
重点区分 hip_pitch(踢腿主发力关节)与其他关节。
用法: python track_probe_batch.py --tracker heft --out probe.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'trackers'))

from graph_harness import GraphHarness  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tracker', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', required=True)
    p.add_argument('--rotate', type=float, default=0.0, help='初始化后额外偏航旋转(rad),测试锚定变换路径')
    args = p.parse_args()
    dev = args.device

    meta = json.load(open(Path(str(AMASS_RF)) / 'clips_meta.json'))
    names = [c['name'] for c in meta]
    nclips = len(names)

    h = GraphHarness(num_envs=nclips, device=dev, auto_reset=False, lib=AMASS_RF,
                     tracker=args.tracker)
    lib = h.graph_lib
    lengths = lib.lengths().cpu()
    perm = [list(h.action_spec.joint_names_library).index(j) for j in h.action_spec.joint_names_entity]

    h.reset()
    h.reset_macro()
    ids = torch.arange(nclips, device=dev)
    # robot_b 全部移远 + 重新锚定(零接触)
    ent_b = h.env.scene['robot_b']
    rs = torch.cat((ent_b.data.root_link_pos_w, ent_b.data.root_link_quat_w,
                    ent_b.data.root_link_lin_vel_w, ent_b.data.root_link_ang_vel_w), dim=-1).clone()
    rs[:, 0] = 8.0
    rs[:, 1] = 8.0
    ent_b.write_root_state_to_sim(rs)
    xy_b, yaw_b, _ = h._robot_state('robot_b')
    lib.anchor_at_jump(ids, 1, h.motion_id[ids, 1], h.frame_id[ids, 1], xy_b[ids], yaw_b[ids])
    # robot_a: env i 精确初始化到 clip i 首锚点帧(Continuation 协议要求从锚点开始)
    a_motion = h.a_motion.cpu()
    a_frame = h.a_frame.cpu()
    first_f = []
    for c in range(nclips):
        sel = (a_motion == c).nonzero()
        first_f.append(int(a_frame[sel].min()) if len(sel) else 0)
    m = ids.clone()
    f = torch.as_tensor(first_f, dtype=torch.long, device=dev)
    xy, yaw, _ = h._robot_state('robot_a')
    lib.anchor_at_jump(ids, 0, m, f, xy[ids], yaw[ids])
    h.motion_id[ids, 0] = m
    h.frame_id[ids, 0] = f

    maxlen = int(lengths.max())
    nmacro = maxlen // 5 + 2
    je_sum = torch.zeros(nclips, 29)
    re_sum = torch.zeros(nclips)
    cnt = torch.zeros(nclips)
    minz = torch.full((nclips,), 9.0)
    jn = h.action_spec.joint_names_entity
    hip = [i for i, n in enumerate(jn) if 'hip_pitch' in n]

    for t in range(nmacro):
        cur = h.current_anchors(0).clone()
        cont = torch.where(cur >= 0, h.a_cont_of[cur.clamp(min=0)],
                           torch.full_like(cur, -1))
        act_a = torch.where(cont >= 0, cont, torch.full_like(cont, h.a_idle))
        cur_b = h.current_anchors(1).clone()
        cont_b = torch.where(cur_b >= 0, h.a_cont_of[cur_b.clamp(min=0)],
                             torch.full_like(cur_b, -1))
        act_b = torch.where(cont_b >= 0, cont_b, torch.full_like(cont_b, h.a_idle))
        h.macro_step(act_a, act_b)
        fr = h.frame_id[:, 0]
        active = fr < lengths.to(dev) - 1
        ref = lib.get_frame(h.motion_id[:, 0], h.frame_id[:, 0], 0)
        jp_ref = ref['joint_pos'][:, perm]
        jp_act = h.env.scene['robot_a'].data.joint_pos
        je = (jp_act - jp_ref).abs()
        rp_err = (h.env.scene['robot_a'].data.body_link_pos_w[:, 0] - ref['body_pos_w'][:, 0]).norm(dim=-1)
        pz = h.env.scene['robot_a'].data.body_link_pos_w[:, 0, 2]
        a_f = active.float()
        je_sum += je * a_f[:, None]
        re_sum += rp_err * a_f
        cnt += a_f
        minz = torch.minimum(minz, torch.where(active, pz, torch.full_like(pz, 9.0)))
        if not active.any():
            break

    cnt = cnt.clamp(min=1)
    je_mean = je_sum / cnt[:, None]
    results = {}
    for c in range(nclips):
        hip_ma = je_mean[c, hip].mean().item() if hip else 0.0
        oth = je_mean[c, [i for i in range(29) if i not in hip]].mean().item()
        results[names[c]] = {
            'joint_mae': je_mean[c].mean().item(),
            'hip_pitch_mae': hip_ma,
            'other_mae': oth,
            'root_err': (re_sum[c] / cnt[c]).item(),
            'min_pelvis_z': minz[c].item(),
            'frames': int(cnt[c].item()), 'clip_len': int(lengths[c]),
        }
        print(f"[probe] {names[c][:45]:<45} jmae={results[names[c]]['joint_mae']:.3f} "
              f"hip={hip_ma:.3f} root={results[names[c]]['root_err']:.3f} "
              f"minz={results[names[c]]['min_pelvis_z']:.2f}", flush=True)
    jmaes = [v['joint_mae'] for v in results.values()]
    summary = {
        'tracker': args.tracker,
        'mean_joint_mae': sum(jmaes) / len(jmaes),
        'mean_hip_pitch_mae': sum(v['hip_pitch_mae'] for v in results.values()) / nclips,
        'mean_other_mae': sum(v['other_mae'] for v in results.values()) / nclips,
        'mean_root_err': sum(v['root_err'] for v in results.values()) / nclips,
        'n_fallen': sum(1 for v in results.values() if v['min_pelvis_z'] < 0.3),
        'clips': results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as fo:
        json.dump(summary, fo, indent=1)
    print(f"[probe] {args.tracker}: jmae {summary['mean_joint_mae']:.4f} hip {summary['mean_hip_pitch_mae']:.4f} "
          f"other {summary['mean_other_mae']:.4f} root {summary['mean_root_err']:.3f} fallen {summary['n_fallen']}/29", flush=True)


if __name__ == '__main__':
    main()
