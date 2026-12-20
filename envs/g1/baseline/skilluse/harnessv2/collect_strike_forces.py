"""真实接触力数据采集(collect_strike_forces.py)——V2.3 攻击质量系数设计的数据基础。

用训练好的联赛策略对战(V2.1 final policies),逐物理 substep(200Hz)记录
打击部位↔对手接触的力-时间曲线;逐控制步(50Hz)记录运动学上下文
(motion/frame 用于窗口归属,全身速度用于 onset 速度, pelvis pos/vel 用于位移效应)。

输出 .pt:
  contacts:   [R,8] float32——(substep, env, geom0, geom1, fx, fy, fz)按时间排序
  geom_roles: [ngeom] int32——sensor 角色位表(离线解析方向/组/目标类)
  geom_names: list[str]
  ctrl:       [C, nenv, ...]——substep_align/motion/frame/pelvis_pos/pelvis_vel/body_vel
  meta:       dict(席位/策略路径/采样率等)

用法:
  python collect_strike_forces.py --atk-seat 0 --macros 1200 --num-envs 16 \
      --out runs/strike_force_data/seat00.pt --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from graph_harness import GraphHarness  # noqa: E402
from league_envs import load_version_actor  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from eval_fight_video import infer, seat_free_bias  # noqa: E402

V21_RUN = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2/runs/league_v2_1_supermimic'


class ForceRecorder:
    """sensor.force_record_hook 回调:逐 substep 收集打击相关接触力行(GPU 累积,末尾一次落盘)。"""

    def __init__(self, sensor):
        self.sensor = sensor
        self.rows = []           # list of [k,7] tensors(substep, env, geom0, geom1, fxyz)
        self.substep = 0         # 全局 substep 计数(每 update 调用 +1,跨 world 共享时钟)
        self.n_strike_rows = 0

    def __call__(self, valid, geom, worldid, forces):
        t = self.substep
        self.substep += 1
        if not bool(valid.any()):
            return
        g0, g1 = geom[:, 0].long(), geom[:, 1].long()
        safe0 = torch.where(valid, g0, torch.zeros_like(g0))
        safe1 = torch.where(valid, g1, torch.zeros_like(g1))
        roles = self.sensor._roles
        r0, r1 = roles[safe0], roles[safe1]
        # 打击相关 = 一方带 striker bit(0-7) 且另一方带目标 bit(8-11)
        strike_pair = valid & (
            (((r0 & 0xFF) != 0) & ((r1 & 0xF00) != 0)) |
            (((r1 & 0xFF) != 0) & ((r0 & 0xF00) != 0)))
        if not bool(strike_pair.any()):
            return
        idx = strike_pair.nonzero(as_tuple=False).squeeze(-1)
        k = idx.shape[0]
        rows = torch.zeros(k, 7, dtype=torch.float32, device=forces.device)
        rows[:, 0] = float(t)
        rows[:, 1] = worldid[idx].float()
        rows[:, 2] = g0[idx].float()
        rows[:, 3] = g1[idx].float()
        rows[:, 4:7] = forces[idx]
        self.rows.append(rows)
        self.n_strike_rows += k

    def flush(self):
        if not self.rows:
            return torch.zeros(0, 7)
        return torch.cat(self.rows, dim=0).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--atk-seat', type=int, required=True)
    ap.add_argument('--def-seat', type=int, default=13)
    ap.add_argument('--atk-policy', default=None)
    ap.add_argument('--def-policy', default=None)
    ap.add_argument('--macros', type=int, default=1200)   # 120s sim
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    dev = args.device
    masks, n_attack = build_masks()
    # auto_reset=True:回合终止行由 mjlab 在 step 边界自动物理复位——
    # auto_reset=False 会在回合终止后拒绝后续 step(120s 采集必踩;eval 视频短于回合从未触发)。
    # episode 边界在离线分析时按对齐信息切分,对力数据无影响。
    h = GraphHarness(num_envs=args.num_envs, device=dev, lib=AMASS_RF,
                     render_mode=None, auto_reset=True, tracker='supermimic')
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3
    run = Path(V21_RUN)
    atk_path = Path(args.atk_policy) if args.atk_policy else run / 'spec' / f'agent{args.atk_seat}' / 'final_policy.pt'
    def_path = Path(args.def_policy) if args.def_policy else run / 'spec' / f'agent{args.def_seat}' / 'final_policy.pt'
    atk_actor, _ = load_version_actor(atk_path, num_obs, h.n_anchors, dev)
    def_actor, _ = load_version_actor(def_path, num_obs, h.n_anchors, dev)
    atk_free = seat_free_bias(h, masks, args.atk_seat, dev)
    def_free = seat_free_bias(h, masks, args.def_seat, dev)
    print(f'[collect] atk={atk_path.name}(seat{args.atk_seat}) def={def_path.name}(seat{args.def_seat})', flush=True)

    rec = ForceRecorder(h._strike_sensor)
    h._strike_sensor.force_record_hook = rec

    # ---- 逐控制步上下文(render_hook 每控制步在 macro_step 内触发) ----
    ent_a = h.env.scene['robot_a']
    ent_b = h.env.scene['robot_b']
    ctrl_rows = {'substep_align': [], 'motion_a': [], 'motion_b': [], 'frame_a': [], 'frame_b': [],
                 'pelvis_pos_a': [], 'pelvis_pos_b': [], 'pelvis_vel_a': [], 'pelvis_vel_b': [],
                 'geom_vel_a': [], 'geom_vel_b': []}

    def ctrl_hook():
        # geom_lin_vel_w:geom 级线速度——打击部位表面的真实速度(onset 速度的权威来源)
        ctrl_rows['substep_align'].append(rec.substep)
        ctrl_rows['motion_a'].append(h.motion_id[:, 0].clone())
        ctrl_rows['motion_b'].append(h.motion_id[:, 1].clone())
        ctrl_rows['frame_a'].append(h.frame_id[:, 0].clone())
        ctrl_rows['frame_b'].append(h.frame_id[:, 1].clone())
        ctrl_rows['pelvis_pos_a'].append(ent_a.data.body_link_pos_w[:, 0, :].detach().clone())
        ctrl_rows['pelvis_pos_b'].append(ent_b.data.body_link_pos_w[:, 0, :].detach().clone())
        ctrl_rows['pelvis_vel_a'].append(ent_a.data.body_link_lin_vel_w[:, 0, :].detach().clone())
        ctrl_rows['pelvis_vel_b'].append(ent_b.data.body_link_lin_vel_w[:, 0, :].detach().clone())
        ctrl_rows['geom_vel_a'].append(ent_a.data.geom_lin_vel_w.detach().clone())
        ctrl_rows['geom_vel_b'].append(ent_b.data.geom_lin_vel_w.detach().clone())

    h.render_hook = ctrl_hook

    sensor_imp_total = 0.0   # V2.3 交叉校验:sensor 在线冲量(dir0,全组全区)总和
    for macro_i in range(args.macros):
        act_a = infer(h, atk_actor, 0, atk_free, dev)
        act_b = infer(h, def_actor, 1, def_free, dev)
        _o, _r, dn, ex = h.macro_step(act_a, act_b)
        sensor_imp_total += float(ex['impulse_steps'][:, :, 0].sum().item()) if args.atk_seat >= 0 else 0.0
        if (macro_i + 1) % 200 == 0:
            print(f'[collect] macro {macro_i + 1}/{args.macros} contact_rows={rec.n_strike_rows}', flush=True)
    h.render_hook = None
    h._strike_sensor.force_record_hook = None
    ct = rec.flush()
    off_imp = float(ct[:, 4:7].norm(dim=1).clamp(max=2000.0).sum().item()) * 0.005 if len(ct) else 0.0
    print(f'[collect] impulse cross-check: sensor_online(dir0)={sensor_imp_total:.2f} N.s  raw_offline(all dirs)={off_imp:.2f} N.s', flush=True)

    geom_names = list(h._strike_sensor.geom_names)
    body_names = list(ent_a.body_names) if hasattr(ent_a, 'body_names') else []

    out = {
        'contacts': rec.flush(),                       # [R,7]
        'geom_roles': h._strike_sensor._roles.cpu(),   # [ngeom] int32
        'geom_names': geom_names,
        'body_names': body_names,
        'ctrl': {k: (torch.stack(v).cpu() if torch.is_tensor(v[0]) else torch.tensor(v))
                 for k, v in ctrl_rows.items() if v},
        'meta': {
            'atk_seat': args.atk_seat, 'def_seat': args.def_seat,
            'atk_policy': str(atk_path), 'def_policy': str(def_path),
            'macros': args.macros, 'num_envs': args.num_envs,
            'physics_dt': 0.005, 'substep_per_ctrl': 4, 'ctrl_dt': 0.02,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'[collect] done: contact_rows={rec.n_strike_rows} ctrl_steps={len(ctrl_rows["substep_align"])} -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
