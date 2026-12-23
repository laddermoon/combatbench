"""跨 tracker 对战评估 worker(V2.2 打击计分口径)。

一个进程负责一个 (攻击 tracker X, 防守 tracker Y) 配对,两种模式:
  --mode stats : 16 并行 env × 13 个攻击席位,StrikeScorer 统计命中/挥空/击倒,输出 stats.json。\n         V2.2.2 协议:所有 env 同一标准站姿开局(2m 面对面),唯一差异=采样/物理噪声;\n         倒地不终结——原地站立重置(与训练同机制),回合打满 30s。
  --mode video : 1 env,13 个攻击席位各出一段 15 秒 50fps 对战视频

实现:不改 GraphHarness。DualTracker 门面按 rb 分发 act()(rb0=攻击者 tracker X,rb1=防守者 tracker Y),
harness 主循环零改动(与 harnessv1/cross_tracker_eval.py 同法)。X==Y(自对战)时不套门面,与训练口径一致。
策略:攻击者 = X 的 run 的 spec/agent{seat}/final_policy.pt;防守者 = Y 的 run 的 spec/agent13/final_policy.pt。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dyn_masked_categorical import NEG_INF  # noqa: E402
from graph_harness import GraphHarness  # noqa: E402
from league_envs import load_version_actor  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from specialist_common import attack_clip_ids, build_masks  # noqa: E402

N_ATTACK = 1
DEF_SEAT = 1


class DualTracker:
    """按 rb 分发到两个子 tracker 的门面(rb0=攻击者侧,rb1=防守者侧)。"""

    needs_raw_window = False

    def __init__(self, harness, tracker_a, tracker_b):
        self.h = harness
        self.ta = tracker_a
        self.tb = tracker_b

    def act(self, entity, window, rb):
        t = self.ta if rb == 0 else self.tb
        if getattr(t, 'needs_raw_window', True):
            w = self.h.graph_lib.build_raw_ref_window(
                self.h.motion_id[:, rb], self.h.frame_id[:, rb], rb, t.ref_spec)
        else:
            w = None
        return t.act(entity, w, rb)

    def reset(self, env_ids, rb=None):
        if rb is None or rb == 0:
            self.ta.reset(env_ids, 0)
        if rb is None or rb == 1:
            self.tb.reset(env_ids, 1)


def seat_free_bias(h, masks, seat, device):
    tab = h.atom_tab
    legal = torch.zeros(h.n_anchors, dtype=torch.bool, device=device)
    legal[torch.as_tensor(list(masks[seat]), dtype=torch.long, device=device)] = True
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


def build_harness(args, n, render):
    h = GraphHarness(num_envs=n, device=args.device, lib=AMASS_RF, seed=0,
                     render_mode='rgb_array' if render else None,
                     auto_reset=not render, tracker=args.atk_tracker,
                     tracker_pair=((args.atk_tracker,None),(args.def_tracker,None)))
    # V2.2.1 eval:攻防双方均从严格站立开局(reset_pool 只留 idle/stance 帧,无起身帧、无运动中帧)。
    idx = h.reset_pool['idle_idx']
    for k in ('joint_pos', 'joint_vel', 'root_quat', 'root_z', 'lin_vel', 'ang_vel'):
        h.reset_pool[k] = h.reset_pool[k][idx]
    h.reset_pool['nogetup_idx'] = torch.arange(len(idx), device=h.device)
    h.defender_rb = 1
    h.reset()
    h.reset_macro()
    return h


SEED_BASE = 100
MACRO_S = 0.1   # 每 macro 5 控制步 × 0.02s


def seeded_reset(h, seeds, dev):
    """V2.2.2 eval 协议:固定标准站立开局——所有 env 完全相同,只有后续采样/物理噪声不同。

    双方用同一标准 idle 帧(reset_pool 第 0 帧,eval 池已裁剪为纯 idle),
    robot_a 在 (-1,0) 朝 +x,robot_b 在 (+1,0) 朝 -x:相距 2m 面对面,零速度。
    seeds 参数保留仅为接口兼容(姿态/位置不再随种子变化)。
    """
    from graph_harness import yaw_quat_torch, quat_mul_torch, HIST
    h.reset()
    h.reset_macro()
    dev = h.device
    n = h.num_envs
    allids = torch.arange(n, device=dev)
    zero3 = torch.zeros(n, 3, device=dev)
    for rb, x0, yaw0 in ((0, -1.0, 0.0), (1, 1.0, float(torch.pi))):
        which = 'robot_a' if rb == 0 else 'robot_b'
        ent = h.env.scene[which]
        sel = torch.zeros(n, dtype=torch.long, device=dev)   # reset_pool 第 0 帧 = 标准站姿
        yq = yaw_quat_torch(torch.full((n,), yaw0, device=dev))
        quat = quat_mul_torch(yq, h.reset_pool['root_quat'][sel])
        pos_xy = torch.zeros(n, 2, device=dev); pos_xy[:, 0] = x0
        root_state = torch.cat([
            torch.cat([pos_xy, h.reset_pool['root_z'][sel, None]], dim=-1),
            quat, zero3, zero3], dim=-1)
        ent.write_root_state_to_sim(root_state, allids)
        jp = h.reset_pool['joint_pos'][sel][:, h._jmap]
        ent.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=allids)
        # F1 修复:先 forward 刷新派生运动学,再锚定——否则锚在随机初始化位姿上
        h.env.sim.forward()
        h._jump_anchor(allids, rb, torch.full((n,), h.a_idle, dtype=torch.long, device=dev))
    h.env.sim.forward()
    h.down_a[allids] = False
    h.down_b[allids] = False
    cur = h._make_obs()
    h.history[allids] = cur[allids][:, :, None, :].expand(-1, -1, HIST, -1).clone()


def seat_list(args):
    return [int(x) for x in args.seats.split(',')] if args.seats else list(range(N_ATTACK))


def policy_path(run, seat):
    return Path(run) / 'final_policy.pt'



def extras_nclips(h):
    """harness 的 clip 总数(motion id 空间)。"""
    return h.atom_tab.c_atom_s.shape[0]


def part_aggregate(grp):
    """6 组( L/R hand/foot/shin )命中或碰到步数合并左右 -> hand/foot/shin。"""
    g = grp.double()
    return {'hand': float(g[0] + g[1]), 'foot': float(g[2] + g[3]), 'shin': float(g[4] + g[5])}


def defender_action_share(h, hist):
    """防守者 clip 时间占比按 subtype(cat)聚合。hist: 控制步计数/clip。"""
    import json as _json
    meta = _json.load(open(h.libdir / 'clips_meta.json'))
    share = {}
    tot = float(hist.sum())
    if tot <= 0:
        return {}
    for cid, m in enumerate(meta):
        cat = 'idle' if m['subtype'] == 'stance' else m['subtype']
        share[cat] = share.get(cat, 0.0) + float(hist[cid]) / tot
    return {k: round(v, 4) for k, v in sorted(share.items(), key=lambda kv: -kv[1]) if v > 0.001}


def run_stats(args):
    from strike_parts import seat_group_matrix
    from strike_scoring import StrikeScorer
    dev, n = args.device, args.nenv
    masks, _ = build_masks()
    h = build_harness(args, n, render=False)
    if (h.libdir / 'v3_library.json').exists():
        from v3_roles import build_role_masks
        masks = build_role_masks(h.libdir)
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3
    def_actor, _ = load_version_actor(policy_path(args.def_run, DEF_SEAT), num_obs, h.n_anchors, dev)
    def_free = seat_free_bias(h, masks, DEF_SEAT, dev)
    if (h.libdir / 'v3_library.json').exists():
        import os
        from skill_spec import load_skill_spec
        from v3_strike import seat_group_matrix_from_skill
        groups = seat_group_matrix_from_skill(load_skill_spec(os.environ['V3_SKILL_SPEC']))
    else:
        groups, _w = seat_group_matrix()
    scorer = StrikeScorer(n, h.atom_tab, attack_clip_ids(), torch.as_tensor(groups), dev)
    scorer.miss_pen_mag = 0.0
    arange = torch.arange(n, device=dev)
    seeds = [SEED_BASE + i for i in range(n)]
    seats_out = {}
    for seat in seat_list(args):
        atk_actor, _ = load_version_actor(policy_path(args.atk_run, seat), num_obs, h.n_anchors, dev)
        atk_free = seat_free_bias(h, masks, seat, dev)
        seeded_reset(h, seeds, dev)
        torch.manual_seed(1000 + seat)
        scorer.set_attacker(arange, 0, [seat] * n)
        scorer.end_episode(arange)
        acc = {k: 0.0 for k in ('hit_points', 'exec_starts', 'exec_ends', 'core_hits', 'limb_hits',
                                'misses', 'ko', 'fell_a', 'dist_sum', 'alive_macros', 'graze_ends')}
        # V2.2.2 连续回合:ko=防守者倒计数(不终结),fell_a=攻击者自摔;回合全部打满。
        grp_touch = torch.zeros(6, dtype=torch.float64)
        grp_hit = torch.zeros(6, dtype=torch.float64)
        tier_acc = torch.zeros(4, dtype=torch.float64)   # F8: shin/mid/torso/head
        n_clips = int(extras_nclips(h))
        def_clip_hist = torch.zeros(n_clips, dtype=torch.float64)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        with torch.no_grad():
            for m in range(args.macros):
                act_a = infer(h, atk_actor, 0, atk_free, n)
                act_b = infer(h, def_actor, 1, def_free, n)
                _o, _r, dn, ex = h.macro_step(act_a, act_b)
                sc = scorer.process_macro(ex)
                w = alive.float()
                for k in ('hit_points', 'exec_starts', 'exec_ends', 'core_hits', 'limb_hits', 'misses', 'graze_ends'):
                    acc[k] += float((sc[k] * w).sum().item())
                grp_touch += (sc['grp_touch_steps'] * w[:, None]).sum(dim=0).double().cpu()
                grp_hit += (sc['grp_hit_steps'] * w[:, None]).sum(dim=0).double().cpu()
                tier_acc += (sc['tier_hits'] * w[:, None]).sum(dim=0).double().cpu()
                mo_b = ex['motion_b_steps']   # [L,n] 防守者逐控制步 clip
                for cl in range(mo_b.shape[0]):
                    ids = mo_b[cl][alive]
                    def_clip_hist += torch.bincount(ids.cpu(), minlength=n_clips).double()
                ko = ex['fell_b'].bool() & alive
                acc['ko'] += float(ko.sum().item())
                acc['fell_a'] += float((ex['fell_a'].bool() & alive).sum().item())
                acc['alive_macros'] += float(w.sum().item())
                d = h.pair_distance()
                acc['dist_sum'] += float(((d.squeeze(-1) if d.dim() > 1 else d) * w).sum().item())
                # V2.2.2 C3:倒地不终结——原地站立重置(与训练同一机制),回合打满 30s。
                fell_a_rows = (ex['fell_a'].bool() & ~dn.bool()).nonzero(as_tuple=False).squeeze(-1)
                fell_b_rows = (ex['fell_b'].bool() & ~dn.bool()).nonzero(as_tuple=False).squeeze(-1)
                if len(fell_a_rows) or len(fell_b_rows):
                    h.reset_fallen_in_place(fell_a_rows, fell_b_rows)
                if bool(dn.any()):   # mjlab timeout auto-reset 行:scorer 回合清理,env 已自动新开局
                    scorer.end_episode(dn.nonzero(as_tuple=False).squeeze(-1))
        sim_min = max(acc['alive_macros'], 1e-9) * MACRO_S / 60.0
        ends = max(acc['exec_ends'], 1e-9)
        hits = acc['core_hits'] + acc['limb_hits']
        ends_safe = max(acc['exec_ends'], 1e-9)
        part = part_aggregate(grp_hit)   # 命中步数按 hand/foot/shin 合并左右
        ptch = part_aggregate(grp_touch)
        def_act = defender_action_share(h, def_clip_hist)
        seats_out[str(seat)] = {
            **acc,
            'hit_points_per_min': acc['hit_points'] / sim_min,
            'exec_per_min': acc['exec_starts'] / sim_min,
            'hit_rate': (1.0 - acc['misses'] / ends) if acc['exec_ends'] > 0 else None,
            'core_share': acc['core_hits'] / max(hits, 1e-9),
            'miss_rate': acc['misses'] / ends,
            'graze_rate': acc['graze_ends'] / ends_safe,
            'hit_steps_by_part': {k: round(v, 1) for k, v in part.items()},
            'touch_steps_by_part': {k: round(v, 1) for k, v in ptch.items()},
            'pass_rate_by_part': {k: round(part[k] / ptch[k], 3) if ptch[k] > 0 else None for k in part},
            'defender_action_share': def_act,
            'tier_hits': {k: round(float(tier_acc[i]), 1) for i, k in enumerate(('shin', 'mid', 'torso', 'head'))},
            'head_hit_share': float(tier_acc[3] / max(tier_acc.sum(), 1e-9)),
            'knockdowns_per_min': acc['ko'] / sim_min,
            'attacker_falls_per_min': acc['fell_a'] / sim_min,
            'knockdown_income_share': (20.0 * acc['ko']) / max(acc['hit_points'] + 20.0 * acc['ko'], 1e-9),
            'd_mean': acc['dist_sum'] / max(acc['alive_macros'], 1e-9),
            'total_score_per_round': acc['hit_points'] / n,
            'total_score_with_ko_per_round': (acc['hit_points'] + 20.0 * acc['ko']) / n,   # V2.2.2 击倒 ±20
        }
        r = seats_out[str(seat)]
        print(f'[stats] {args.atk_tracker}->{args.def_tracker} seat{seat}: '
              f'pts/min {r["hit_points_per_min"]:.2f} hit {r["hit_rate"] or 0:.2f} miss {r["miss_rate"]:.2f} '
              f'kd/min {r["knockdowns_per_min"]:.2f} score/round {r["total_score_per_round"]:.2f}', flush=True)
    res = {'atk_tracker': args.atk_tracker, 'def_tracker': args.def_tracker,
           'atk_run': str(args.atk_run), 'def_run': str(args.def_run),
           'nenv': n, 'macros': args.macros, 'seeds': seeds, 'seats': seats_out}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print(f'[stats] saved {args.out}', flush=True)


def run_video(args):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from strike_parts import load_strike_table
    dev = args.device
    masks, _ = build_masks()
    rows = load_strike_table()
    h = build_harness(args, 1, render=True)
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3
    def_actor, _ = load_version_actor(policy_path(args.def_run, DEF_SEAT), num_obs, h.n_anchors, dev)
    def_free = seat_free_bias(h, masks, DEF_SEAT, dev)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {'ko': False}

    def render_hook():
        seat = state['seat']
        own = state['own']
        s, e = state['s'], state['e']
        frame_id = int(h.frame_id[0, 0])
        motion = int(h.motion_id[0, 0])
        strike = h._strike_sensor.step_hits[0]
        in_win = motion == own and s <= frame_id < e
        img = h.env.render()
        arr = np.asarray(img[0] if isinstance(img, (list, tuple)) else img)
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        pim = Image.fromarray(arr)
        dr = ImageDraw.Draw(pim)
        core = bool(strike[0, :, 2:].any())   # V2.2.2 四层: torso/head=核心
        limb = bool(strike[0, :, :2].any())  # shin/mid=肢体
        tag = 'CORE HIT' if (in_win and core) else 'limb hit' if (in_win and limb) else 'window' if in_win else ''
        if state.get('ko'):
            tag = 'KO!'
        dr.rectangle([0, 0, 520, 16], fill=(0, 0, 0))
        dr.text((2, 2), f"ATK {args.atk_tracker} seat{seat} {rows[seat]['clip_name'][-24:]} vs DEF {args.def_tracker}  {tag}",
                fill=(255, 80, 80) if ('CORE' in tag or 'KO' in tag) else (255, 255, 255))
        state['vid'].append_data(np.asarray(pim))

    h.render_hook = render_hook
    for seat in seat_list(args):
        atk_actor, _ = load_version_actor(policy_path(args.atk_run, seat), num_obs, h.n_anchors, dev)
        atk_free = seat_free_bias(h, masks, seat, dev)
        own = int(attack_clip_ids()[seat])
        state.update(seat=seat, own=own, s=int(h.atom_tab.c_atom_s[own]), e=int(h.atom_tab.c_atom_e[own]))
        seeded_reset(h, [SEED_BASE], dev)
        torch.manual_seed(2000 + seat)
        path = out_dir / f'seat{seat:02d}.mp4'
        state['vid'] = imageio.get_writer(str(path), fps=50, codec='libx264', quality=8)
        # V2.2.2 连续回合:倒地不终止,原地重置继续录满 30s;KO 标记只作瞬时 overlay。
        with torch.no_grad():
            for m in range(args.macros):
                act_a = infer(h, atk_actor, 0, atk_free, 1)
                act_b = infer(h, def_actor, 1, def_free, 1)
                _o, _r, dn, ex = h.macro_step(act_a, act_b)
                state['ko'] = bool(ex['fell_b'][0])
                fa = ex['fell_a'].bool().nonzero(as_tuple=False).squeeze(-1)
                fb = ex['fell_b'].bool().nonzero(as_tuple=False).squeeze(-1)
                if len(fa) or len(fb):
                    h.reset_fallen_in_place(fa, fb)
                if bool(dn.any()):
                    break
        state['vid'].close()
        print(f'[video] {args.atk_tracker}->{args.def_tracker} seat{seat} -> {path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('stats', 'video'), required=True)
    ap.add_argument('--atk-tracker', required=True)
    ap.add_argument('--def-tracker', required=True)
    ap.add_argument('--atk-run', required=True, help='攻击者所属 league run 根目录')
    ap.add_argument('--def-run', required=True, help='防守者所属 league run 根目录')
    ap.add_argument('--nenv', type=int, default=16)
    ap.add_argument('--macros', type=int, default=300)
    ap.add_argument('--seats', default=None, help='逗号分隔席位子集(调试用),默认全部 13 个')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True, help='stats: 输出 json 路径;video: 输出目录')
    args = ap.parse_args()
    (run_stats if args.mode == 'stats' else run_video)(args)


if __name__ == '__main__':
    main()
