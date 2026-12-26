#!/usr/bin/env python3
"""Defender 训练入口(V32DefenderSpec 实现)。

结构:连续世界步进 + 逐 env episode 组装 + episodic PPO。
收集语义:
  - defender 只在窗口内决策;窗口开启 macro 的观测为 episode 初始态
  - 终局奖励 = −(窗口内 attacker 命中结算 + 击倒定价),censor(截断)作废丢弃
  - 每 update 收集固定 world macros,完成 episode 入批,未完成结转
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1')

from runtime.defenderworld import DefenderWorld, CLOSE_SETTLE, CLOSE_INTERRUPT, CLOSE_DEF_FELL, CLOSE_CENSOR  # noqa: E402
from runtime.eppo import EpisodicPPO, EpisodeBatch  # noqa: E402
from runtime.pool import load_adapter_units, load_custody_target  # noqa: E402


def collect(world: DefenderWorld, ppo: EpisodicPPO, n_macros: int,
            carry: dict, device: str) -> tuple[list[dict], dict, dict]:
    """收集 n_macros 个 world macro。返回 (完成 episodes, 结转 carry, 统计)。
    carry: {env: {'obs': list, 'actions': list, 'logprobs': list}} 跨 update 结转。"""
    n = world.num_envs
    bufs = carry  # 复用结转缓冲
    episodes = []
    stats = {'damage_sum': 0.0, 'n_close_settle': 0, 'n_close_interrupt': 0,
             'n_close_def_fell': 0, 'n_censor': 0, 'n_opened': 0,
             'window_len_sum': 0, 'transitions': 0, 'inwin_frac_sum': 0.0}
    for _m in range(n_macros):
        opened, inwin = world.resolve_boundary()
        obs = world.obs(0)
        stats['n_opened'] += int(opened.sum())
        stats['inwin_frac_sum'] += float(inwin.float().mean())
        # defender 推理(in-window env 批量)
        acts_full = torch.zeros(n, dtype=torch.long, device=device)
        lp_full = torch.zeros(n, device=device)
        if bool(inwin.any()):
            with torch.no_grad():
                a, lp = ppo.act(obs[inwin])
            acts_full[inwin] = a
            lp_full[inwin] = lp
        # episode 初始化(新开启)
        if bool(opened.any()):
            ids = opened.nonzero(as_tuple=False).squeeze(-1)
            for e in ids.tolist():
                bufs[e] = {'obs': [], 'actions': [], 'logprobs': []}
        # 记录本 macro 转移(在窗 env)——obs/act/lp 快照
        if bool(inwin.any()):
            ids = inwin.nonzero(as_tuple=False).squeeze(-1).tolist()
            obs_cpu = obs[ids].clone()
            act_cpu = acts_full[ids].clone()
            lp_cpu = lp_full[ids].clone()
            for j, e in enumerate(ids):
                if e in bufs:
                    bufs[e]['obs'].append(obs_cpu[j])
                    bufs[e]['actions'].append(act_cpu[j])
                    bufs[e]['logprobs'].append(lp_cpu[j])
            stats['transitions'] += len(ids)
        world.apply_defender(acts_full)
        events = world.step_control()
        # 关窗结算
        closed = events['closed']
        if bool(closed.any()):
            ids = closed.nonzero(as_tuple=False).squeeze(-1).tolist()
            for e in ids:
                reason = int(events['close_reason'][e])
                if e not in bufs:
                    continue
                buf = bufs.pop(e)
                if reason == CLOSE_CENSOR or len(buf['obs']) == 0:
                    stats['n_censor'] += 1
                    continue
                ret = -float(events['settle'][e])  # 纯零和取反
                episodes.append({
                    'obs': torch.stack(buf['obs']),
                    'actions': torch.stack(buf['actions']),
                    'logprobs': torch.stack(buf['logprobs']),
                    'ret': ret,
                })
                stats['damage_sum'] += float(events['settle'][e])
                stats['window_len_sum'] += len(buf['obs'])
                if reason == CLOSE_SETTLE:
                    stats['n_close_settle'] += 1
                elif reason == CLOSE_INTERRUPT:
                    stats['n_close_interrupt'] += 1
                elif reason == CLOSE_DEF_FELL:
                    stats['n_close_def_fell'] += 1
    stats['inwin_frac'] = stats['inwin_frac_sum'] / max(n_macros, 1)
    return episodes, bufs, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', default='supermimic')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--macros-per-update', type=int, default=32)
    ap.add_argument('--num-updates', type=int, default=300)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--lr', type=float, default=3e-4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v32 = HERE

    print(f'[train_defender] loading pool...', flush=True)
    units = load_adapter_units(v32, args.device)
    custody = load_custody_target(v32, args.device)
    print(f'[train_defender] pool: {len(units)} units', flush=True)
    world = DefenderWorld(
        num_envs=args.num_envs, device=args.device, seed=args.seed,
        base_libdir=str(v32 / 'data/base_library'),
        attack_dir=str(v32 / 'data/attack_clips'),
        tracker=args.tracker, adapter_units=units, custody_actor=custody)
    world.reset()
    n_obs = world.obs(0).shape[-1]
    n_actions = int(world.lib.n_anchors)
    ppo = EpisodicPPO(n_obs, n_actions, args.device, lr=args.lr)
    print(f'[train_defender] obs={n_obs} actions={n_actions} — start', flush=True)

    carry = {}
    log = open(out_dir / 'train_metrics.jsonl', 'w')
    t0 = time.time()
    for upd in range(1, args.num_updates + 1):
        episodes, carry, st = collect(world, ppo, args.macros_per_update, carry, args.device)
        if len(episodes) < 8:
            print(f'[upd {upd}] only {len(episodes)} episodes — skip update', flush=True)
            continue
        batch = EpisodeBatch(episodes, args.device)
        pst = ppo.update(batch)
        n_ep = len(episodes)
        mean_ret = sum(ep['ret'] for ep in episodes) / n_ep
        mean_len = st['window_len_sum'] / max(n_ep, 1)
        mean_dmg = st['damage_sum'] / max(n_ep, 1)
        rec = {
            'upd': upd, 'n_episodes': n_ep, 'mean_ret': round(mean_ret, 3),
            'mean_damage': round(mean_dmg, 3), 'mean_winlen': round(mean_len, 1),
            'inwin_frac': round(st['inwin_frac'], 3),
            'close_settle': st['n_close_settle'], 'close_interrupt': st['n_close_interrupt'],
            'close_def_fell': st['n_close_def_fell'], 'censor': st['n_censor'],
            'kl': round(pst['approx_kl'], 4), 'entropy': round(pst['entropy'], 3),
            'clipfrac': round(pst['clipfrac'], 3), 'loss_vf': round(pst['loss_vf'], 3),
            'elapsed': round(time.time() - t0, 1),
        }
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(f"[upd {upd}/{args.num_updates}] ep={n_ep} ret={mean_ret:.2f} dmg={mean_dmg:.2f} "
              f"len={mean_len:.1f} inwin={st['inwin_frac']:.2f} kl={pst['approx_kl']:.3f} "
              f"({rec['elapsed']}s)", flush=True)
        if upd % 50 == 0 or upd == args.num_updates:
            torch.save({'actor': ppo.actor.state_dict(), 'critic': ppo.critic.state_dict(),
                        'num_obs': n_obs, 'n_actions': n_actions},
                       out_dir / 'policy.pt')
    # 单元元数据
    meta = {
        'schema': 'v32.unit/v1', 'unit_type': 'defender', 'tracker': args.tracker,
        'seed': args.seed, 'updates': args.num_updates, 'n_actions': n_actions,
        'pool': 'adapter_pool_full64',
    }
    (out_dir / 'unit_meta.json').write_text(json.dumps(meta, indent=1))
    torch.save({'actor': ppo.actor.state_dict(), 'critic': ppo.critic.state_dict(),
                'num_obs': n_obs, 'n_actions': n_actions}, out_dir / 'policy.pt')
    print(f'[train_defender] done in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
