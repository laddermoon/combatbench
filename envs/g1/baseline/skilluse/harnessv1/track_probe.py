"""track_probe.py: harness 语境零干扰跟踪探针。

与 eval_tracker_clips(单机器人精确初始化、无锚定)不同,本探针走 GraphHarness 全套
实战路径:锚定变换 + 帧指针连续推进 + 双机器人在场(robot_b 移远,零接触)。
回答的问题:tracker 在 harness 输入分布下还能不能追好 clip?
  - 误差低 → 集成无恙,实战差是抗扰问题(H2)
  - 误差高 → harness 集成路径有 tracker 特异的输入失配(H1)

用法: python track_probe.py --tracker heft --out /tmp/probe_heft.json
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
    args = p.parse_args()
    dev = args.device

    h = GraphHarness(num_envs=1, device=dev, auto_reset=False, lib=AMASS_RF,
                     tracker=args.tracker)
    lib = h.graph_lib
    meta = json.load(open(Path(str(AMASS_RF)) / 'clips_meta.json'))
    names = [c['name'] for c in meta]
    nclips = len(names)
    lengths = lib.lengths().cpu()
    # 库关节序 → entity 序 perm(与 obs 同基准)
    perm = [list(h.action_spec.joint_names_library).index(j) for j in h.action_spec.joint_names_entity]

    results = {}
    for c in range(nclips):
        L = int(lengths[c])
        h.reset()
        h.reset_macro()
        # robot_b 移远(零接触);robot_a 跳到 clip c 第 0 帧锚定
        ent_b = h.env.scene['robot_b']
        rs = ent_b.data.root_state_w.clone() if hasattr(ent_b.data, 'root_state_w') else torch.cat(
            (ent_b.data.root_link_pos_w, ent_b.data.root_link_quat_w,
             ent_b.data.root_link_lin_vel_w, ent_b.data.root_link_ang_vel_w), dim=-1)
        rs[:, 0] = 8.0  # 地面 10x10m 内(竞技场半径 2.5m,零接触)
        rs[:, 1] = 8.0
        ent_b.write_root_state_to_sim(rs)
        ids = torch.zeros(1, dtype=torch.long, device=dev)
        # teleport 后必须重新锚定 robot_b 参考,否则 tracker 朝 8m 外的参考发力爆炸
        xy_b, yaw_b, _ = h._robot_state('robot_b')
        h.graph_lib.anchor_at_jump(ids, 1, h.motion_id[ids, 1], h.frame_id[ids, 1], xy_b[ids], yaw_b[ids])
        m = torch.full((1,), c, dtype=torch.long, device=dev)
        f = torch.zeros(1, dtype=torch.long, device=dev)
        xy, yaw, _ = h._robot_state('robot_a')
        lib.anchor_at_jump(ids, 0, m, f, xy[ids], yaw[ids])
        h.motion_id[ids, 0] = m
        h.frame_id[ids, 0] = f

        jerrs, rerrs, pelvis_z = [], [], []
        pj = torch.zeros(29)
        nmacro = int(L / 10) + 2  # macro_len=5控制步@50Hz? 按宏步覆盖整段+余量
        nmacro = int(L / 5) + 2
        for t in range(nmacro):
            cur = h.current_anchors(0).clone()
            cur_b = h.current_anchors(1).clone()
            cur = torch.where(cur < 0, torch.full_like(cur, h.a_idle), cur)
            cur_b = torch.where(cur_b < 0, torch.full_like(cur_b, h.a_idle), cur_b)
            h.macro_step(cur, cur_b)
            fr = h.frame_id[0, 0].item()
            if h.motion_id[0, 0].item() != c:
                break  # 被意外打断(不应发生)
            ref = lib.get_frame(h.motion_id[:, 0], h.frame_id[:, 0], 0)
            jp_ref = ref['joint_pos'][0, perm]
            jp_act = h.env.scene['robot_a'].data.joint_pos[0]
            je = (jp_act - jp_ref).abs()
            jerrs.append(je.mean().item())
            pj += je.cpu()
            rp_ref = ref['body_pos_w'][0, 0]
            rp_act = h.env.scene['robot_a'].data.body_link_pos_w[0, 0]
            rerrs.append((rp_act - rp_ref).norm().item())
            pelvis_z.append(rp_act[2].item())
            if fr >= L - 1:
                break
        cname = names[c] if names else str(c)
        jn = h.action_spec.joint_names_entity
        hip = [i for i, n in enumerate(jn) if 'hip_pitch' in n]
        results[cname] = {
            'joint_mae': sum(jerrs) / max(1, len(jerrs)),
            'hip_pitch_mae': (pj[hip] / max(1, len(jerrs))).mean().item() if hip else 0.0,
            'other_mae': (pj[[i for i in range(29) if i not in hip]] / max(1, len(jerrs))).mean().item(),
            'root_err': sum(rerrs) / max(1, len(rerrs)),
            'min_pelvis_z': min(pelvis_z),
            'frames': len(jerrs), 'clip_len': L,
            'completed': len(jerrs) * 5 >= L - 10,
        }
        print(f"[probe] {cname}: jmae={results[cname]['joint_mae']:.4f} "
              f"root={results[cname]['root_err']:.3f} minz={results[cname]['min_pelvis_z']:.2f}", flush=True)

    ok = [v['joint_mae'] for v in results.values()]
    summary = {
        'tracker': args.tracker,
        'mean_joint_mae': sum(ok) / len(ok),
        'worst_clip': max(results.items(), key=lambda kv: kv[1]['joint_mae'])[0],
        'worst_jmae': max(v['joint_mae'] for v in results.values()),
        'clips': results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as fo:
        json.dump(summary, fo, indent=1)
    print(f"[probe] {args.tracker}: mean jmae {summary['mean_joint_mae']:.4f} "
          f"worst {summary['worst_clip']} {summary['worst_jmae']:.4f}", flush=True)


if __name__ == '__main__':
    main()
