"""League 专员训练:代际 barrier + PFSP 对手池 + 热切换。

用法(单席位进程;编排见 train_league.sh):
  python train_league_specialist.py --agent-id 0 \
    --sync-dir runs/league_x/sync --run-dir runs/league_x/spec/agent0 --device cuda:0

--resume-gen g: 从 run_dir/gen{g:02d}/ckpt.pt 恢复 runner+ledger,装载 gen<=g 版本池,
从 Gen g+1 继续。单进程死亡=全局失败,续跑是唯一恢复手段。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_envs import LeagueCombatVecEnv  # noqa: E402
from league_sync import (load_league_checkpoint, save_league_checkpoint,  # noqa: E402
                         wait_barrier, write_version_snapshot)
from rslrl_adapter import AMASS_RF  # noqa: E402
from specialist_common import build_masks  # noqa: E402



def cpu_state_dict(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def atomic_torch_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    import os
    os.replace(tmp, path)


def write_stats(path: Path, stats: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(stats, f, indent=1, sort_keys=True)


def update_defender_escape(is_defender: bool, gen: int, d_mean: float,
                           def_dist_ref, def_dist_factor: float,
                           warmup_gen: int, runaway_count: int,
                           triggered: bool):
    """更新防守逃跑计数。

    只有 gen >= warmup_gen 才计入连续超阈值代数。早期策略尚未训练时,
    双方天然距离较远,不能把那段距离当成逃跑证据。
    返回 (runaway_count, triggered, trigger_event, counting_active)。
    """
    counting_active = gen >= warmup_gen
    trigger_event = False
    if is_defender and def_dist_ref is not None and not triggered and counting_active:
        if d_mean > def_dist_factor * def_dist_ref:
            runaway_count += 1
        else:
            runaway_count = 0
        if runaway_count >= 2:
            triggered = True
            trigger_event = True
    return runaway_count, triggered, trigger_event, counting_active


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--agent-id', type=int, required=True)
    p.add_argument('--attacker-tracker', default='supermimic')
    p.add_argument('--defender-tracker', default='supermimic')
    p.add_argument('--attacker-checkpoint', default=None)
    p.add_argument('--defender-checkpoint', default=None)
    p.add_argument('--sync-dir', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--num-steps', type=int, default=16, help='每 env 每 update 的 macro 步数(PPO rollout 长度)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seat-list', type=str, default='',
                   help='C8: 本 run 参与席位逗号表(含防守席,如 0,5,9,13);空 = 全部 14 席')
    # 奖励权重:V1 默认攻击 100/50 非对称;V1.1 ablation 用 --attack-w-taken 0 去掉攻击者被击惩罚。
    p.add_argument('--gen-count', type=int, default=16)
    p.add_argument('--updates-per-gen', type=int, default=50)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume-gen', type=int, default=None)
    # truncation / PFSP 超参(方案默认值)
    p.add_argument('--trunc-min', type=int, default=150)
    p.add_argument('--trunc-max', type=int, default=300)
    p.add_argument('--theta', type=float, default=0.0287304)
    p.add_argument('--pfsp-p', type=float, default=2.0)
    p.add_argument('--pfsp-eta', type=float, default=0.1)
    p.add_argument('--ledger-decay', type=float, default=0.7)
    p.add_argument('--ledger-n0', type=float, default=4.0)
    p.add_argument('--attack-defender-prob', type=float, default=1.0)  # V2.1: 攻击者只打防守者
    # V2.1 计分超参(SPEC_V2_1 §11)
    p.add_argument('--r-down', type=float, default=20.0)
    p.add_argument('--c-idle', type=float, default=0.02)
    p.add_argument('--d-atk', type=float, default=1.0)
    p.add_argument('--w-fs', type=float, default=0.5)
    # 防守逃跑预案
    p.add_argument('--def-dist-ref', type=float, default=1.1994)
    p.add_argument('--def-dist-factor', type=float, default=1.5)
    p.add_argument('--def-escape-warmup', type=int, default=4,
                   help='从该代数(含)才开始累计防守逃跑;默认 Gen4,避免未训练策略因初始站位误触发')
    # barrier
    p.add_argument('--barrier-timeout', type=float, default=1800.0)
    p.add_argument('--barrier-interval', type=float, default=2.0)
    return p.parse_args()


def make_cfg(n_choices, num_steps=16):
    """V2 PPO 配置(规格 §5):γ=0.995,λ=0.97,num_steps=16;其余沿用 League V1。

    分布不再烘焙 legal_indices——动态掩码由 runner/env 每步注入;
    角色身份以 legal_indices 元数据形式保存在版本文件中(仅标识用途)。
    """
    from rslrl_v2.algorithms.ppo import PPO
    from dyn_masked_categorical import DynMaskedCategorical
    return {
        'algorithm': {
            'class_name': PPO,
            'clip_param': 0.2,
            'num_learning_epochs': 5,
            'num_mini_batches': 4,
            'value_loss_coef': 1.0,
            'entropy_coef': 0.03,
            'gamma': 0.995,
            'lam': 0.97,
            'max_grad_norm': 1.0,
            'use_clipped_value_loss': True,
            'desired_kl': 0.01,
            'schedule': 'fixed',
            'learning_rate': 3e-4,
        },
        'actor': {
            'class_name': 'rslrl_v2.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
            'distribution_cfg': {'class_name': DynMaskedCategorical,
                                 'n_choices': n_choices},
        },
        'critic': {
            'class_name': 'rslrl_v2.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
        },
        'num_steps_per_env': num_steps,
        'save_interval': 50,
        'obs_groups': {'actor': ['policy'], 'critic': ['policy']},
        'multi_gpu': None,
    }


def main():
    args = parse_args()
    dynamic_v3 = (Path(os.environ.get('SKILL_LIB','')) / 'v3_library.json').exists()
    if dynamic_v3:
        from v3_roles import build_role_masks, tracker_pair_for_learner
        masks, n_attack = build_role_masks(os.environ['SKILL_LIB']), 1
        from tracker_meta import resolve_tracker_checkpoint
        args.attacker_checkpoint = resolve_tracker_checkpoint(args.attacker_tracker, args.attacker_checkpoint)
        args.defender_checkpoint = resolve_tracker_checkpoint(args.defender_tracker, args.defender_checkpoint)
    else:
        masks, n_attack = build_masks()
    n_seats = n_attack + 1
    # C8:本 run 的参与席位(含防守席);空 = 全部连续席位(向后兼容)。
    seat_list = ([int(x) for x in args.seat_list.split(',') if x.strip() != '']
                 if args.seat_list else list(range(n_seats)))
    if n_attack not in seat_list:
        raise ValueError(f'C8: 防守席 {n_attack} 必须在 seat-list 内: {seat_list}')
    if args.agent_id not in seat_list:
        raise ValueError(f'agent-id {args.agent_id} 不在本 run 席位列表 {seat_list}')
    active_attack_seats = sorted(s for s in seat_list if s != n_attack)
    role = 'defender' if args.agent_id == n_attack else 'attacker'
    legal = masks[args.agent_id]
    is_defender = args.agent_id == n_attack
    _dyn = Path(os.environ.get('SKILL_LIB', ''))
    _v3info = json.load(open(_dyn / 'v3_library.json')) if (_dyn / 'v3_library.json').exists() else {}
    version_metadata = {
        'skill_spec': os.environ.get('V3_SKILL_SPEC'),
        'dynlib': os.environ.get('SKILL_LIB'),
        'dynlib_hash': _v3info.get('dynlib_hash') or (_dyn.name if str(_dyn) else None),
        'skill_hash': None,
        'tracker_pair': {
            'attacker': [args.attacker_tracker, args.attacker_checkpoint],
            'defender': [args.defender_tracker, args.defender_checkpoint],
        },
    }
    if dynamic_v3:
        if not os.environ.get('V3_SKILL_SPEC'):
            raise RuntimeError('V3 dynamic library 训练需要 V3_SKILL_SPEC')
        from skill_spec import load_skill_spec
        _sp = load_skill_spec(os.environ['V3_SKILL_SPEC'])
        version_metadata['skill_id'] = _sp.skill_id
        version_metadata['skill_hash'] = _sp.skill_hash

    gen_count = 3 if args.smoke else args.gen_count
    updates_per_gen = 2 if args.smoke else args.updates_per_gen

    # league_config 由编排 shell 写入;trainer 启动时校验自身生效超参与之一致,
    # 防止 shell 硬编码与 trainer 默认值未来演进后静默失真。
    cfg_path = Path(args.run_dir).parent / 'league_config.json'
    if cfg_path.exists():
        cfg = json.load(open(cfg_path))
        ct = cfg.get('training', {})
        checks = {
            'num_envs': (int(args.num_envs), ct.get('num_envs')),
            'base_seed': (int(args.seed), ct.get('base_seed')),
            'gen_count': (int(gen_count), ct.get('gen_count')),
            'updates_per_gen': (int(updates_per_gen), ct.get('updates_per_gen')),
            'trunc_min': (int(args.trunc_min), ct.get('trunc_min')),
            'trunc_max': (int(args.trunc_max), ct.get('trunc_max')),
        }
        cp = ct.get('pfsp', {})
        for key, actual in (('p', args.pfsp_p), ('eta', args.pfsp_eta),
                            ('attack_defender_prob', args.attack_defender_prob),
                            ('ledger_decay', args.ledger_decay), ('ledger_n0', args.ledger_n0)):
            checks[f'pfsp.{key}'] = (float(actual), cp.get(key))
        bad = {k: v for k, v in checks.items() if v[1] is not None and float(v[0]) != float(v[1])}
        if bad:
            raise ValueError(f'trainer 生效超参与 {cfg_path} 不一致,拒绝启动: {bad}')
    if args.resume_gen is not None and not (1 <= args.resume_gen < gen_count):
        raise ValueError(f'--resume-gen 必须 ∈ [1,{gen_count - 1}], got {args.resume_gen}')

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)

    seed = args.seed + args.agent_id * 101
    # 显式控制本进程全部主要 RNG,使 --seed 实验具有可解释的复现语义。
    # CUDA kernel 原子序仍可能存在底层非确定性,但采样/初始化/探索噪声均由 seed 控制。
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env = LeagueCombatVecEnv(
        num_envs=args.num_envs, device=args.device, seed=seed, lib=AMASS_RF,
        masks=masks, agent_id=args.agent_id, n_attack=n_attack, league_mode='specialist',
        active_attack_seats=active_attack_seats,
        theta=args.theta, pfsp_p=args.pfsp_p, pfsp_eta=args.pfsp_eta,
        ledger_n0=args.ledger_n0, attack_defender_prob=args.attack_defender_prob,
        seed_offset=917,
        w_dist=0.02, d_free=0.7,
        r_down=args.r_down, c_idle=args.c_idle, d_atk=args.d_atk, w_fs=args.w_fs,
        trunc_min=args.trunc_min, trunc_max=args.trunc_max,
        tracker_pair=(tracker_pair_for_learner(args.agent_id,n_attack,
                      (args.attacker_tracker,args.attacker_checkpoint),
                      (args.defender_tracker,args.defender_checkpoint)) if dynamic_v3 else None))
    print(f'[league-spec{args.agent_id}|{role}] env ready: legal={len(legal)} '
          f'nenv={args.num_envs} seed={seed} trunc=[{args.trunc_min},{args.trunc_max}]', flush=True)

    from rslrl_v2.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg(n_choices=env.n_choices, num_steps=args.num_steps)
    runner = OnPolicyRunner(env, cfg, log_dir=str(run_dir), device=args.device)
    print(f'[league-spec{args.agent_id}|{role}] runner ready', flush=True)

    tb = SummaryWriter(log_dir=str(run_dir / 'league_tb'), flush_secs=10)
    def_runaway_count = 0
    def_escape_triggered = False
    start_gen = 1

    if args.resume_gen is None:
        sd0 = cpu_state_dict(runner.alg._raw_actor)
        write_version_snapshot(sync_dir, args.agent_id, 0, sd0, legal, role, metadata=version_metadata)
        print(f'[league-spec{args.agent_id}|{role}] gen00 written, waiting barrier', flush=True)
    else:
        ckpt_path = run_dir / f'gen{args.resume_gen:02d}' / 'ckpt.pt'
        if not ckpt_path.exists():
            raise FileNotFoundError(f'--resume-gen {args.resume_gen} 但 checkpoint 不存在: {ckpt_path}')
        blob = load_league_checkpoint(runner, ckpt_path, args.device)
        if 'ledger' not in blob:
            raise KeyError(f'{ckpt_path} 缺少 ledger state,不能按 league 语义续跑')
        env.ledger.load_state_dict(blob['ledger'])
        infos = blob.get('infos') or {}
        def_runaway_count = int(infos.get('def_runaway_count', 0))
        def_escape_triggered = bool(infos.get('def_escape_triggered', False))
        if def_escape_triggered:
            env.w_dist = 0.2
        env.load_gens_through(sync_dir, args.resume_gen, min_gen=0)
        start_gen = args.resume_gen + 1
        print(f'[league-spec{args.agent_id}|{role}] resumed gen{args.resume_gen}, '
              f'continue at gen{start_gen}', flush=True)

    wait_barrier(sync_dir, 0, seat_list,
                 timeout_s=args.barrier_timeout, interval_s=args.barrier_interval)

    for gen in range(start_gen, gen_count + 1):
        loaded = env.load_gen_from_sync(sync_dir, gen - 1)
        if gen >= 2:
            env.ledger.decay(args.ledger_decay)
        env.set_generation(gen)
        env.hot_swap()
        print(f'[league-spec{args.agent_id}|{role}] Gen{gen} start: '
              f'pool={len(env.version_pool)} loaded_new={loaded}', flush=True)

        t0 = time.time()
        runner.learn(num_learning_iterations=updates_per_gen, init_at_random_ep_len=False)
        wall = time.time() - t0

        sd = cpu_state_dict(runner.alg._raw_actor)
        write_version_snapshot(sync_dir, args.agent_id, gen, sd, legal, role, metadata=version_metadata)

        # 代边界是本代段的终点;先关段再取 stats,避免段统计滞后一代。
        env.close_open_segments()
        stats = env.pop_stats(wall_time_s=wall, iter_count=updates_per_gen)
        # 防守者逃跑预案:warmup 后连续 2 代 d_mean 超阈值,从下一代起 w_dist=0.2,只切换一次。
        def_runaway_count, def_escape_triggered, escape_event, escape_counting = update_defender_escape(
            is_defender, gen, stats['d_mean'], args.def_dist_ref, args.def_dist_factor,
            args.def_escape_warmup, def_runaway_count, def_escape_triggered)
        if escape_event:
            env.w_dist = 0.2
        stats['def_escape_warmup'] = args.def_escape_warmup
        stats['def_escape_counting_active'] = escape_counting
        stats['def_runaway_count'] = def_runaway_count
        stats['def_escape_triggered'] = def_escape_triggered
        stats['def_escape_event_this_gen'] = escape_event
        stats['next_w_dist'] = float(env.w_dist)
        write_stats(run_dir / f'gen{gen:02d}' / 'stats.json', stats)

        infos = {
            'agent_id': args.agent_id,
            'role': role,
            'gen': gen,
            'ledger': env.ledger.state_dict(),
            'def_runaway_count': def_runaway_count,
            'def_escape_triggered': def_escape_triggered,
            'w_dist': float(env.w_dist),
        }
        save_league_checkpoint(runner, run_dir / f'gen{gen:02d}' / 'ckpt.pt', infos)

        step = gen * updates_per_gen
        tb.add_scalar('league/H_q', stats['H_q_mean'], step)
        tb.add_scalar('league/d_mean', stats['d_mean'], step)
        tb.add_scalar('league/x_hat_mean_def', stats['x_hat_mean_def'], step)
        tb.add_scalar('league/x_hat_mean_att', stats['x_hat_mean_att'], step)
        tb.flush()
        print(f'[league-spec{args.agent_id}|{role}] Gen{gen} done: '
              f'{wall:.1f}s ({wall / max(updates_per_gen, 1):.2f}s/iter) '
              f'd_mean={stats["d_mean"]:.3f} Hq={stats["H_q_mean"]:.3f} '
              f'w_dist_next={env.w_dist:.3f}; waiting barrier', flush=True)
        wait_barrier(sync_dir, gen, seat_list,
                     timeout_s=args.barrier_timeout, interval_s=args.barrier_interval)

    atomic_torch_save({'actor': runner.alg.actor.state_dict(),
                       'critic': runner.alg.critic.state_dict(),
                       'role': role, 'agent_id': args.agent_id,
                       'legal_indices': legal},
                      run_dir / 'final_policy.pt')
    tb.close()
    print(f'[league-spec{args.agent_id}|{role}] DONE final_policy=π_{args.agent_id},{gen_count}',
          flush=True)


if __name__ == '__main__':
    main()
