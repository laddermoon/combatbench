"""元组合主策略评估。

两种模式:
  1) 旧模式: --spec-root + --seats,meta vs elite/旧专员 final_policy.pt;
  2) League 模式: --league-root,执行侧从 sync/gen{final-gen}/seat*.pt 装载,
     对手为 224 池分层抽样(每席位:终版 + 随机 2 个历史 gen),逐个对手版本评估,
     输出 W/L/D、dealt/taken、席位使用率与 min-over-opponents 场均净伤兜底指标。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import cont_bias  # noqa: E402
from main_eval import load_spec_actor, act_sample, SPEC_ROOT, LIB  # noqa: E402
from train_main import load_frozen_specialists  # noqa: E402
from league_envs import load_version_actor  # noqa: E402
from train_league_meta import load_league_skills  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402

META_PATH = HERE / 'runs' / 'meta_spec_v1' / 'final_policy.pt'


def load_meta_actor(path, num_obs, n_choices, device):
    from rsl_rl.models import MLPModel
    from actor_categorical import CategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    blob = torch.load(path, map_location='cpu', weights_only=False)
    dist = {'class_name': CategoricalDistribution, 'n_choices': int(n_choices)}
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(512, 512),
                     distribution_cfg=dist)
    actor.load_state_dict(blob['actor'])
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, blob


@torch.no_grad()
def run_match(h, meta, skills, spec, nenv, macros, dev, det=False):
    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)
    dealt = torch.zeros(nenv, device=dev)
    taken = torch.zeros(nenv, device=dev)
    dist_sum = torch.zeros(nenv, device=dev)
    pick_hist = Counter()
    switches = torch.zeros(nenv, device=dev)
    persist_sum = torch.zeros(nenv, device=dev)  # 连续同选长度累加
    cur_len = torch.ones(nenv, device=dev)
    prev_pick = torch.full((nenv,), -1, dtype=torch.long, device=dev)
    for t in range(macros):
        obs_a = obs_cat(0)
        if det:
            meta_pick = cont_bias.actor_logits(meta, obs_a).argmax(dim=1)
            cand0 = cont_bias.candidates(h, 0)
            cand1 = cont_bias.candidates(h, 1)
        else:
            meta_pick = act_sample(meta, obs_a)
        for idx in meta_pick.cpu().tolist():
            pick_hist[idx] += 1
        sw = (meta_pick != prev_pick) & (prev_pick >= 0)
        switches += sw.float()
        persist_sum += torch.where(sw, cur_len, torch.zeros_like(cur_len))
        cur_len = torch.where(sw, torch.ones_like(cur_len), cur_len + 1)
        prev_pick = meta_pick
        # 技能执行
        act_a = torch.zeros(nenv, dtype=torch.long, device=dev)
        for seat in torch.unique(meta_pick).cpu().tolist():
            sel = (meta_pick == seat).nonzero(as_tuple=False).squeeze(-1)
            if len(sel) == 0:
                continue
            if det:
                act_a[sel] = cont_bias.det_forward(skills[seat], obs_a[sel], cand0[sel])
            else:
                td = TensorDict({'policy': obs_a[sel]}, batch_size=[len(sel)])
                act_a[sel] = cont_bias.biased_act(skills[seat], td['policy'], h, 0, sel)
        if det:
            act_b = cont_bias.det_forward(spec, obs_cat(1), cand1)
        else:
            act_b = cont_bias.biased_act(spec, obs_cat(1), h, 1)
        _, _, _, ex = h.macro_step(act_a, act_b)
        dealt += ex['dmg_dealt']
        taken += ex['dmg_taken']
        d = h.pair_distance()
        dist_sum += d.squeeze(-1) if d.dim() > 1 else d
    net = (dealt - taken).cpu()
    total_picks = max(sum(pick_hist.values()), 1)
    return {
        'dealt_per_ep': dealt.mean().item(), 'taken_per_ep': taken.mean().item(),
        'net_mean': net.mean().item(),
        'wins': int((net > 0.05).sum()), 'losses': int((net < -0.05).sum()),
        'draws': int((net.abs() <= 0.05).sum()),
        'avg_dist': (dist_sum / macros).mean().item(),
        'switch_per_ep': (switches / macros).mean().item(),  # 每 macro 切换率
        'avg_persist': (persist_sum.sum() / switches.sum().clamp(min=1)).item(),
        'pick_hist': {str(k): v for k, v in pick_hist.items()},
        'seat_usage_frac': {str(k): v / total_picks for k, v in sorted(pick_hist.items())},
    }


def stratified_league_keys(n_seats: int, final_gen: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """每席位:终版 + 随机 2 个历史 gen。"""
    if final_gen < 2:
        raise ValueError('league 分层评估需要 final_gen>=2,否则没有历史 gen 可抽')
    keys = []
    for seat in range(n_seats):
        keys.append((seat, final_gen))
        hist = rng.choice(np.arange(1, final_gen), size=2, replace=False)
        for g in sorted(int(x) for x in hist):
            keys.append((seat, g))
    return keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seats', default=None, help='旧模式必填;逗号分隔对手专员席位')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--tracker', default='auto',
                   help='tracker 注册名;auto=从 league_root/league_config.json 检测,无 config 回退 supermimic')
    p.add_argument('--nenv', type=int, default=24)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--out-prefix', required=True)
    p.add_argument('--meta-path', default=None)
    p.add_argument('--spec-root', default=str(SPEC_ROOT))
    p.add_argument('--league-root', default=None)
    p.add_argument('--elite-opponents', default=None,
                   help='逗号席位(如 13,12,4,10);league 模式下对手改用 elite 冻结专员')
    p.add_argument('--elite-root', default=str(HERE / 'runs' / 'elite_sm1' / 'spec'))
    p.add_argument('--final-gen', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--deterministic', action='store_true',
                   help='部署语义:所有策略 argmax 输出;q>0 时混合覆盖仍作为环境规则生效')
    args = p.parse_args()

    dev = args.device
    league_mode = args.league_root is not None
    if not league_mode and args.seats is None:
        raise ValueError('旧模式必须提供 --seats;league 模式使用 --league-root')

    # tracker 解析:显式 CLI > league_config.json 自动检测 > supermimic 回退(与 viz_league_final_matrix 同约定)
    tracker = args.tracker
    if tracker == 'auto':
        cfg_path = Path(args.league_root) / 'league_config.json' if league_mode else None
        if cfg_path is not None and cfg_path.exists():
            tracker = json.load(open(cfg_path)).get('tracker')
            if not tracker:
                raise KeyError(f'{cfg_path} 缺少 tracker 字段;请修正 config 或显式传 --tracker')
            print(f'[meta-spec-eval] tracker 自动检测: {tracker} (来自 {cfg_path.name})', flush=True)
        else:
            tracker = 'supermimic'
            print('[meta-spec-eval] 无 league_config.json,tracker 回退默认 supermimic', flush=True)
    args.tracker = tracker

    from graph_harness import GraphHarness
    # league/elite 策略动作空间是 467 锚点;旧 v2 spec 是 656 锚点。两种模式不能用同一个库。
    lib = AMASS_RF if league_mode else LIB
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=lib, tracker=args.tracker)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    report = {}
    if league_mode:
        league_root = Path(args.league_root)
        sync_dir = league_root / 'sync'
        masks, n_attack = build_masks()
        n_seats = n_attack + 1
        meta_path = Path(args.meta_path) if args.meta_path else league_root / 'meta' / 'final_policy.pt'
        if not meta_path.exists():
            raise FileNotFoundError(f'meta policy 不存在: {meta_path}')
        skills = load_league_skills(sync_dir, args.final_gen, n_seats, num_obs, h.n_anchors, dev)
        meta, _meta_blob = load_meta_actor(meta_path, num_obs, len(skills), dev)
        rng = np.random.default_rng(args.seed)
        keys = stratified_league_keys(n_seats, args.final_gen, rng)
        if args.elite_opponents:
            elite_seats = [int(x) for x in args.elite_opponents.split(',')]
            opponent_list = [(f'elite_seat{seat}',
                              Path(args.elite_root) / f'agent{seat}' / 'final_policy.pt')
                             for seat in elite_seats]
        else:
            opponent_list = [(f'seat{seat}_gen{gen}', sync_dir / f'gen{gen:02d}' / f'seat{seat:02d}.pt')
                             for seat, gen in keys]
        aggregate = {'wins': 0, 'losses': 0, 'draws': 0, 'dealt_sum_weighted': 0.0, 'taken_sum_weighted': 0.0}
        min_net = float('inf')
        min_key = None
        for key, opp_path in opponent_list:
            if not opp_path.exists():
                raise FileNotFoundError(f'缺少对手版本: {opp_path}')
            spec, blob = load_version_actor(opp_path, num_obs, h.n_anchors, dev)
            h.reset()
            h.reset_macro()
            res = run_match(h, meta, skills, spec, args.nenv, args.macros, dev, det=args.deterministic)
            res['role'] = blob.get('role', key)
            report[key] = res
            aggregate['wins'] += res['wins']
            aggregate['losses'] += res['losses']
            aggregate['draws'] += res['draws']
            aggregate['dealt_sum_weighted'] += res['dealt_per_ep']
            aggregate['taken_sum_weighted'] += res['taken_per_ep']
            if res['net_mean'] < min_net:
                min_net = res['net_mean']
                min_key = key
            print(f"[eval-league] {key}: net {res['net_mean']:+.3f} "
                  f"W{res['wins']}/L{res['losses']}/D{res['draws']} "
                  f"dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f}", flush=True)
        n_keys = len(opponent_list)
        report['aggregate'] = {
            'sampling': 'deterministic' if args.deterministic else 'stochastic',
            'opponent_count': n_keys,
            'episodes_per_opponent': args.nenv,
            'wins': aggregate['wins'], 'losses': aggregate['losses'], 'draws': aggregate['draws'],
            'mean_dealt_per_ep': aggregate['dealt_sum_weighted'] / n_keys,
            'mean_taken_per_ep': aggregate['taken_sum_weighted'] / n_keys,
            'min_net_over_opponents': min_net,
            'min_net_opponent': min_key,
            'stratified_keys': [[int(s), int(g)] for s, g in keys] if not args.elite_opponents else None,
            'elite_opponents': args.elite_opponents,
        }
    else:
        meta_path = Path(args.meta_path) if args.meta_path else META_PATH
        skills, _ = load_frozen_specialists(num_obs, h.n_anchors, dev, args.spec_root)
        meta, _meta_blob = load_meta_actor(meta_path, num_obs, len(skills), dev)
        for seat in [int(s) for s in args.seats.split(',')]:
            spec, blob = load_spec_actor(Path(args.spec_root) / f'agent{seat}' / 'final_policy.pt',
                                         num_obs, h.n_anchors, dev)
            h.reset()
            h.reset_macro()
            res = run_match(h, meta, skills, spec, args.nenv, args.macros, dev, det=args.deterministic)
            res['role'] = blob.get('role', f'agent{seat}')
            report[f'seat{seat}'] = res
            print(f"[eval] seat{seat} {res['role']}: net {res['net_mean']:+.3f} "
                  f"W{res['wins']}/L{res['losses']}/D{res['draws']} "
                  f"dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f} "
                  f"sw {res['switch_per_ep']:.2f} persist {res['avg_persist']:.1f}", flush=True)

    out = f'{args.out_prefix}.json'
    with open(out, 'w') as f:
        json.dump(report, f, indent=1)
    print(f'[eval] saved {out}', flush=True)


if __name__ == '__main__':
    main()
