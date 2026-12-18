"""League 标定:重评 elite_sm1,估计 θ 与 def-dist-ref。

协议(实现说明 §6.1):
  每攻击席位 seat0..12 (robot_a) vs elite_sm1 agent13 防守 (robot_b),
  64 env × 300 macro,关闭随机截断。KO/超时后按 harness 语义随机状态重开;
  margin 只统计完整结束的回合,评测末尾未完结残段单独计数不进分布。

输出 calib.json 同时保留足够原始统计,便于人工复核 θ 的选择依据。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_envs import load_version_actor, harness_seat_bias  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from specialist_common import build_masks  # noqa: E402

ELITE_SM1 = HERE / 'runs' / 'elite_sm1' / 'spec'


@torch.no_grad()
def act_sample(actor, obs, bias):
    # V2: 动态掩码必注——锁定期 singleton cont,自由期 role \ interior
    actor.distribution.set_batch_bias(bias)
    td = TensorDict({'policy': obs}, batch_size=[obs.shape[0]])
    return actor(td, stochastic_output=True).squeeze(-1).long()


@torch.no_grad()
def eval_one_seat(h, atk, defender, seat: int, nenv: int, macros: int, device: str,
                  atk_role=None, def_role=None):
    """评估一个攻击席位;返回完整回合列表与按 env×300macro 归一的均值。"""
    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        # P0-1 连带:观测必须含锁定特征,与训练口径一致(174 维)
        return torch.cat((base, h.cat_onehot_macro(rb), h._lock_obs_features(rb)), dim=-1)

    h.reset()
    h.reset_macro()
    dealt_cur = torch.zeros(nenv, device=device)
    taken_cur = torch.zeros(nenv, device=device)
    len_cur = torch.zeros(nenv, dtype=torch.long, device=device)
    dealt_total = torch.zeros(nenv, device=device)
    taken_total = torch.zeros(nenv, device=device)
    dist_sum = torch.zeros(nenv, device=device)
    episodes = []
    incomplete = 0

    for _ in range(macros):
        bias_a = harness_seat_bias(h, 0, atk_role, nenv, device)
        bias_b = harness_seat_bias(h, 1, def_role, nenv, device)
        act_a = act_sample(atk, obs_cat(0), bias_a)
        act_b = act_sample(defender, obs_cat(1), bias_b)
        _, _, done, ex = h.macro_step(act_a, act_b)
        dealt_cur += ex['dmg_dealt']
        taken_cur += ex['dmg_taken']
        len_cur += 1
        dealt_total += ex['dmg_dealt']
        taken_total += ex['dmg_taken']
        d = h.pair_distance()
        dist_sum += d.squeeze(-1) if d.dim() > 1 else d
        did = done.nonzero(as_tuple=False).squeeze(-1)
        if len(did):
            for env_id in did.cpu().tolist():
                episodes.append({
                    'env_id': int(env_id),
                    'length': int(len_cur[env_id].item()),
                    'dealt': float(dealt_cur[env_id].item()),
                    'taken': float(taken_cur[env_id].item()),
                })
            h.reset_envs_macro(did)
            dealt_cur[did] = 0.0
            taken_cur[did] = 0.0
            len_cur[did] = 0

    incomplete = int((len_cur > 0).sum().item())
    return {
        'seat': int(seat),
        'episodes': episodes,
        'incomplete_episodes': incomplete,
        # 与旧 specialist_eval 同口径:固定 300 macro 窗口内,按 env 平均的总伤害。
        'mean_dealt_per_env300': float((dealt_total.sum() / nenv).item()),
        'mean_taken_per_env300': float((taken_total.sum() / nenv).item()),
        'mean_dist_per_macro': float((dist_sum.sum() / (nenv * macros)).item()),
    }


def quantiles(values, qs=(0.05, 0.1, 0.25, 0.5, 0.9, 0.95, 1.0)):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {f'P{int(q * 100)}': None for q in qs}
    return {f'P{int(q * 100)}': float(np.quantile(arr, q)) for q in qs}


def summarize_margins(all_eps):
    out = {}
    for role in ('attacker', 'defender'):
        if role == 'attacker':
            m = np.asarray([2.0 * e['dealt'] - e['taken'] for e in all_eps], dtype=np.float64)
        else:
            m = np.asarray([-e['taken'] for e in all_eps], dtype=np.float64)
        out[role] = {
            'count': int(m.size),
            'mean': float(m.mean()) if m.size else None,
            'margin_quantiles': quantiles(m),
            'abs_margin_quantiles': quantiles(np.abs(m), qs=(0.05, 0.1, 0.25, 0.5, 0.9, 0.95, 1.0)),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec-root', default=str(ELITE_SM1))
    p.add_argument('--out', default=None, help='默认 <spec-root>/../calib.json')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', default='supermimic')
    p.add_argument('--nenv', type=int, default=64)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--seats', default=None, help='攻击席位子集,逗号分隔;默认全部 0..n_attack-1')
    args = p.parse_args()

    spec_root = Path(args.spec_root)
    defender_path = spec_root / 'agent13' / 'final_policy.pt'
    if not defender_path.exists():
        raise FileNotFoundError(f'elite_sm1 防守专员不存在: {defender_path}')

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=args.device, auto_reset=True,
                     lib=AMASS_RF, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3  # +3 锁定特征(规格 §3)
    defender, _ = load_version_actor(defender_path, num_obs, h.n_anchors, args.device)

    if args.seats is None:
        seats = list(range(13))
    else:
        seats = [int(x) for x in args.seats.split(',')]

    seat_masks, n_attack = build_masks()
    def_role = seat_masks[n_attack]
    per_seat = {}
    all_eps = []
    dist_weighted_sum = 0.0
    dist_weight_count = 0
    t0 = time.time()
    for seat in seats:
        path = spec_root / f'agent{seat}' / 'final_policy.pt'
        if not path.exists():
            raise FileNotFoundError(f'缺少攻击专员: {path}')
        atk, _ = load_version_actor(path, num_obs, h.n_anchors, args.device)
        res = eval_one_seat(h, atk, defender, seat, args.nenv, args.macros, args.device,
                            atk_role=seat_masks[seat], def_role=def_role)
        eps = res.pop('episodes')
        margins_att = [2.0 * e['dealt'] - e['taken'] for e in eps]
        margins_def = [-e['taken'] for e in eps]
        res['episode_count'] = len(eps)
        res['mean_dealt_per_completed_episode'] = float(np.mean([e['dealt'] for e in eps])) if eps else None
        res['mean_taken_per_completed_episode'] = float(np.mean([e['taken'] for e in eps])) if eps else None
        res['attacker_abs_margin_quantiles'] = quantiles(np.abs(margins_att), qs=(0.05, 0.1, 0.25, 0.5))
        res['defender_abs_margin_quantiles'] = quantiles(np.abs(margins_def), qs=(0.05, 0.1, 0.25, 0.5))
        per_seat[str(seat)] = res
        all_eps.extend(eps)
        dist_weighted_sum += res['mean_dist_per_macro'] * args.nenv * args.macros
        dist_weight_count += args.nenv * args.macros
        print(f'[calib] seat{seat}: eps={len(eps)} dealt300={res["mean_dealt_per_env300"]:.4f} '
              f'd={res["mean_dist_per_macro"]:.3f}', flush=True)

    if not all_eps:
        raise RuntimeError('没有任何完整回合,无法标定')

    totals = np.asarray([e['dealt'] + e['taken'] for e in all_eps], dtype=np.float64)
    zero_contact = totals == 0.0
    positive = totals[~zero_contact]
    # “无实质接触”的代理:非零接触回合中总伤害最低四分位。 θ 取该组 |m| 的 P95 上沿。
    # 零接触回合 margin 恒为 0,不提供非零噪声地板;原始计数一并输出供人工复核。
    if positive.size:
        low_cut = float(np.quantile(positive, 0.25))
        low_mask = (totals > 0.0) & (totals <= low_cut)
    else:
        low_cut = 0.0
        low_mask = np.zeros_like(zero_contact, dtype=bool)
    att_m = np.asarray([2.0 * e['dealt'] - e['taken'] for e in all_eps], dtype=np.float64)
    if low_mask.any():
        suggested_theta = float(np.quantile(np.abs(att_m[low_mask]), 0.95))
    else:
        suggested_theta = 0.0

    calib = {
        'protocol': {
            'spec_root': str(spec_root), 'nenv': args.nenv, 'macros': args.macros,
            'seats': seats, 'tracker': args.tracker,
            'margin_attacker': '2*dealt-taken', 'margin_defender': '-taken',
        },
        'per_seat': per_seat,
        'all_completed_episodes': {
            'count': len(all_eps),
            'zero_contact_count': int(zero_contact.sum()),
            'zero_contact_frac': float(zero_contact.mean()),
            'low_contact_definition': '0 < dealt+taken <= Q25(dealt+taken | positive); theta=P95(|m_attacker|) on this subset',
            'low_contact_cut_total_damage': low_cut,
            'low_contact_count': int(low_mask.sum()),
            'suggested_theta': suggested_theta,
            **summarize_margins(all_eps),
        },
        'def_dist_ref': float(dist_weighted_sum / max(dist_weight_count, 1)),
        'wall_time_s': float(time.time() - t0),
    }
    out = Path(args.out) if args.out else spec_root.parent / 'calib.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(calib, f, indent=1, sort_keys=True)
    print(f'[calib] saved {out}; suggested_theta={suggested_theta:.6g}, '
          f'def_dist_ref={calib["def_dist_ref"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
