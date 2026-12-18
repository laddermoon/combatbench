"""League 固定参照评测:gen 曲线 vs elite_sm1 冻结专员。

实现说明 §6.2:
  - sync/gen01..G/seat00..12.pt: vs elite_sm1 agent13,64 env × 300 macro → dealt/taken
  - seat13 各代: vs elite_sm1 13 个攻击专员均匀抽,64 env → taken
  - 输出 ref_curve.csv + ref_curve.png
多卡并行方式:每个进程用 --device/--seats/--gens/--out-prefix 切分任务,脚本本身不做隐式并行。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_calib import eval_one_seat  # noqa: E402
from league_envs import load_version_actor, harness_seat_bias  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402

ELITE_SM1 = HERE / 'runs' / 'elite_sm1' / 'spec'


@torch.no_grad()
def act_sample(actor, obs, bias):
    actor.distribution.set_batch_bias(bias)
    td = TensorDict({'policy': obs}, batch_size=[obs.shape[0]])
    return actor(td, stochastic_output=True).squeeze(-1).long()


@torch.no_grad()
def eval_defender_vs_elite_attackers(h, defender, attackers, nenv: int, macros: int, device: str,
                                     rng: np.random.Generator, def_role=None, atk_roles=None):
    """seat13 版本(robot_a) vs elite_sm1 攻击专员池(robot_b,均匀分派)。"""
    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        # P0-1 连带:观测必须含锁定特征,与训练口径一致(174 维)
        return torch.cat((base, h.cat_onehot_macro(rb), h._lock_obs_features(rb)), dim=-1)

    h.reset()
    h.reset_macro()
    assign = torch.as_tensor(rng.choice(len(attackers), size=nenv, replace=True),
                             dtype=torch.long, device=device)
    dealt_total = torch.zeros(nenv, device=device)
    taken_total = torch.zeros(nenv, device=device)
    dealt_cur = torch.zeros(nenv, device=device)
    taken_cur = torch.zeros(nenv, device=device)
    len_cur = torch.zeros(nenv, dtype=torch.long, device=device)
    episodes = []
    for _ in range(macros):
        obs_a = obs_cat(0)
        bias_a = harness_seat_bias(h, 0, def_role, nenv, device)
        act_a = act_sample(defender, obs_a, bias_a)
        obs_b = obs_cat(1)
        act_b = torch.zeros(nenv, dtype=torch.long, device=device)
        for idx in torch.unique(assign).cpu().tolist():
            sel = (assign == idx).nonzero(as_tuple=False).squeeze(-1)
            bias_b = harness_seat_bias(h, 1, atk_roles[idx], nenv, device)
            act_b[sel] = act_sample(attackers[idx], obs_b[sel], bias_b[sel])
        _, _, done, ex = h.macro_step(act_a, act_b)
        dealt_cur += ex['dmg_dealt']
        taken_cur += ex['dmg_taken']
        dealt_total += ex['dmg_dealt']
        taken_total += ex['dmg_taken']
        len_cur += 1
        did = done.nonzero(as_tuple=False).squeeze(-1)
        if len(did):
            for env_id in did.cpu().tolist():
                episodes.append({'length': int(len_cur[env_id].item()),
                                 'dealt': float(dealt_cur[env_id].item()),
                                 'taken': float(taken_cur[env_id].item())})
            h.reset_envs_macro(did)
            # 回合结束重新均匀抽 elite 攻击对手。
            assign[did] = torch.as_tensor(rng.choice(len(attackers), size=len(did), replace=True),
                                          dtype=torch.long, device=device)
            dealt_cur[did] = 0.0
            taken_cur[did] = 0.0
            len_cur[did] = 0
    return {
        'mean_dealt_per_env300': float((dealt_total.sum() / nenv).item()),
        'mean_taken_per_env300': float((taken_total.sum() / nenv).item()),
        'episode_count': len(episodes),
        'mean_taken_per_completed_episode': float(np.mean([e['taken'] for e in episodes])) if episodes else None,
    }


def parse_list(value, cast=int):
    if value is None:
        return None
    return [cast(x) for x in str(value).split(',') if str(x).strip()]


def make_png(rows, calib, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 5))
    attack_rows = [r for r in rows if r['role'] == 'attacker']
    defender_rows = [r for r in rows if r['role'] == 'defender']
    for seat in sorted({r['seat'] for r in attack_rows}):
        rr = sorted([r for r in attack_rows if r['seat'] == seat], key=lambda x: x['gen'])
        ax0.plot([r['gen'] for r in rr], [r['mean_dealt_per_env300'] for r in rr],
                 marker='o', ms=2, label=f's{seat}')
        base = calib.get('per_seat', {}).get(str(seat), {}).get('mean_dealt_per_env300')
        if base is not None:
            color = ax0.lines[-1].get_color()
            ax0.axhline(base, color=color, ls='--', alpha=0.35)
    ax0.set_title('attack specialists: dealt vs gen (dashed=elite_sm1)')
    ax0.set_xlabel('gen')
    ax0.set_ylabel('mean dealt / env / 300macro')
    ax0.legend(ncol=3, fontsize=7)
    ax0.grid(alpha=0.25)

    for seat in sorted({r['seat'] for r in defender_rows}):
        rr = sorted([r for r in defender_rows if r['seat'] == seat], key=lambda x: x['gen'])
        ax1.plot([r['gen'] for r in rr], [r['mean_taken_per_env300'] for r in rr],
                 marker='o', ms=2, label=f's{seat} taken')
    # defender 没有直接同口径 elite baseline(elite_sm1 防守也是 vs 13 攻击者,
    # calib 只记录 mean_taken_per_env300 的逐攻击席均值;这里画平均虚线作参照)。
    vals = [v.get('mean_taken_per_env300') for v in calib.get('per_seat', {}).values()
            if v.get('mean_taken_per_env300') is not None]
    if vals:
        ax1.axhline(float(np.mean(vals)), color='black', ls='--', alpha=0.5,
                    label='elite_sm1 mean taken ref')
    ax1.set_title('defender: taken vs gen')
    ax1.set_xlabel('gen')
    ax1.set_ylabel('mean taken / env / 300macro')
    ax1.legend(fontsize=7)
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sync-dir', required=True)
    p.add_argument('--elite-root', default=str(ELITE_SM1))
    p.add_argument('--calib', default=str(HERE / 'runs' / 'elite_sm1' / 'calib.json'))
    p.add_argument('--out-prefix', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', default='auto',
                   help='tracker 注册名;auto=从 sync-dir 父目录 league_config.json 检测,无 config 回退 supermimic')
    p.add_argument('--nenv', type=int, default=64)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--gens', default=None, help='默认 1..16;逗号列表用于多卡切分')
    p.add_argument('--seats', default=None, help='默认全部席位 0..13;逗号列表用于多卡切分')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    sync_dir = Path(args.sync_dir)
    elite_root = Path(args.elite_root)

    # tracker 解析:显式 CLI > league_config.json 自动检测 > supermimic 回退(与 viz_league_final_matrix 同约定)
    if args.tracker == 'auto':
        cfg_path = sync_dir.parent / 'league_config.json'
        if cfg_path.exists():
            tracker = json.load(open(cfg_path)).get('tracker')
            if not tracker:
                raise KeyError(f'{cfg_path} 缺少 tracker 字段;请修正 config 或显式传 --tracker')
            print(f'[league-ref-eval] tracker 自动检测: {tracker} (来自 {cfg_path.name})', flush=True)
        else:
            tracker = 'supermimic'
            print('[league-ref-eval] 无 league_config.json,tracker 回退默认 supermimic', flush=True)
        args.tracker = tracker
    gens = parse_list(args.gens) or list(range(1, 17))
    seats = parse_list(args.seats) or list(range(14))

    calib_path = Path(args.calib)
    if not calib_path.exists():
        raise FileNotFoundError(f'缺少 calib.json(先跑 league_calib.py): {calib_path}')
    calib = json.load(open(calib_path))

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=args.device, auto_reset=True,
                     lib=AMASS_RF, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3  # +3 锁定特征(规格 §3)
    elite_defender, _ = load_version_actor(elite_root / 'agent13' / 'final_policy.pt',
                                           num_obs, h.n_anchors, args.device)
    elite_attackers = []
    for seat in range(13):
        actor, _ = load_version_actor(elite_root / f'agent{seat}' / 'final_policy.pt',
                                      num_obs, h.n_anchors, args.device)
        elite_attackers.append(actor)
    seat_masks, n_attack = build_masks()
    def_role = seat_masks[n_attack]

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.time()
    for seat in seats:
        for gen in gens:
            path = sync_dir / f'gen{gen:02d}' / f'seat{seat:02d}.pt'
            if not path.exists():
                raise FileNotFoundError(f'缺少 league 版本: {path}')
            actor, _ = load_version_actor(path, num_obs, h.n_anchors, args.device)
            if seat <= 12:
                res = eval_one_seat(h, actor, elite_defender, seat, args.nenv, args.macros, args.device,
                                    atk_role=seat_masks[seat], def_role=def_role)
                res.pop('episodes', None)
                role = 'attacker'
            else:
                res = eval_defender_vs_elite_attackers(h, actor, elite_attackers,
                                                       args.nenv, args.macros, args.device, rng,
                                                       def_role=def_role,
                                                       atk_roles=[seat_masks[s] for s in range(len(elite_attackers))])
                role = 'defender'
            row = {'role': role, 'seat': seat, 'gen': gen, **res}
            rows.append(row)
            print(f'[ref-eval] seat{seat} gen{gen}: dealt={row["mean_dealt_per_env300"]:.4f} '
                  f'taken={row["mean_taken_per_env300"]:.4f}', flush=True)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix('.csv')
    fieldnames = sorted({k for row in rows for k in row})
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    png_path = out_prefix.with_suffix('.png')
    make_png(rows, calib, png_path)
    print(f'[ref-eval] saved {csv_path} and {png_path} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
