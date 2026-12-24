"""EXP001 exploitability 探针训练器:单 learner vs 严格冻结的 final policy。

语义(EXP001 文档):冻结侧单实例入池、永不刷新、无 PFSP;训练侧 warm(16 代权重)
或 cold(从零)。除冻结/无 gen 结构外,reward/掩码/锁定/计分与正式训练逐点一致——
miss_penalty 取终值 gen16=-0.1(均衡策略是在该课表终值下训出的,probe 必须同制)。

产出 final_policy.pt 与 league 版本文件同格式,可直接被 eval_v3 复用。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True, help='源 assay run root(读 config 与 frozen policy)')
    ap.add_argument('--probe-role', choices=('attacker', 'defender'), required=True,
                    help='训练侧角色;冻结侧为另一角色')
    ap.add_argument('--init', choices=('warm', 'cold'), default='warm')
    ap.add_argument('--num-updates', type=int, default=300)
    ap.add_argument('--num-envs', type=int, default=1024)
    ap.add_argument('--num-steps', type=int, default=16, help='PPO rollout 步数(V3.1 非对称拓扑)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--frozen-policy', default=None, help='覆盖默认 run-root 内 frozen policy 路径')
    ap.add_argument('--init-from', default=None, help='覆盖 warm init 来源(用于续训 probe 产物)')
    args = ap.parse_args()

    run_root = Path(args.run_root)
    cfg = json.load(open(run_root / 'league_config.json'))
    # 复刻 assay 训练时环境:dynlib + skill spec 必须从 run root 恢复,与 eval_v3 同一契约
    os.environ['SKILL_LIB'] = cfg['base_library']['dynlib_path']
    os.environ['V3_SKILL_SPEC'] = str(run_root / 'skill_spec.yaml')

    from league_envs import LeagueCombatVecEnv, load_version_actor
    from v3_roles import build_role_masks, tracker_pair_for_learner

    n_attack = 1
    masks = build_role_masks(cfg['base_library']['dynlib_path'])
    is_atk = args.probe_role == 'attacker'
    agent_id = 0 if is_atk else n_attack
    opp_seat = n_attack if is_atk else 0
    learner_role = args.probe_role
    frozen_path = Path(args.frozen_policy) if args.frozen_policy else \
        run_root / ('defender' if is_atk else 'attacker') / 'final_policy.pt'
    if not frozen_path.exists():
        raise FileNotFoundError(f'冻结 policy 不存在: {frozen_path}')
    init_path = Path(args.init_from) if args.init_from else run_root / args.probe_role / 'final_policy.pt'
    if args.init == 'warm' and not init_path.exists():
        raise FileNotFoundError(f'warm init 源缺失: {init_path}')

    seed = args.seed + agent_id * 101
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # tracker 对偶与正式训练同构:学习者 robot 槽位由 agent_id 决定,frozen 侧角色 tracker
    # 必须与 assay 一致(supermimic×supermimic 时无差异,异构 assay 必须保持)。
    pair = tracker_pair_for_learner(agent_id, n_attack,
                                    (cfg['trackers']['attacker']['name'], cfg['trackers']['attacker']['checkpoint']),
                                    (cfg['trackers']['defender']['name'], cfg['trackers']['defender']['checkpoint']))
    env = LeagueCombatVecEnv(
        num_envs=args.num_envs, device=args.device, seed=seed,
        lib=os.environ['SKILL_LIB'], masks=masks, agent_id=agent_id, n_attack=n_attack,
        league_mode='specialist', active_attack_seats=[0],
        theta=0.0287304, pfsp_p=2.0, pfsp_eta=0.1, ledger_n0=4.0, attack_defender_prob=1.0,
        seed_offset=917, w_dist=0.02, d_free=0.85,
        theta_lo=-1.5708, theta_hi=1.5708,
        r_down=20.0, c_idle=0.02, d_atk=1.0, w_fs=0.5,
        trunc_min=150, trunc_max=300, tracker_pair=pair)
    # 均衡策略训于 miss 课表终值;probe 必须同制,否则测的是另一个游戏。
    # set_generation(16) 同时设好 miss_pen 终值与 current_train_gen。
    env.set_generation(16)
    env.scorer.miss_pen_mag = 0.0   # 协议决议(V31Spec §4.2):挥空罚全程置零,课表不再适用

    # ---- 冻结对手:单实例入池,采样单调化,永不刷新 ----
    frozen_actor, _blob = load_version_actor(frozen_path, env.num_obs, env.n_choices, args.device)
    env.version_pool.add_actor((opp_seat, 99), frozen_actor)
    env._sample_keys = lambda count: [(opp_seat, 99)] * count   # 冻结语义核心:唯一键
    env.hot_swap()   # 开初始段——league 训练在 gen 边界做,probe 启动时做一次

    from rslrl_v2.runners.on_policy_runner import OnPolicyRunner
    sys.path.insert(0, str(HERE))
    from train_league_specialist import make_cfg, cpu_state_dict
    cfg_ppo = make_cfg(n_choices=env.n_choices, num_steps=args.num_steps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, cfg_ppo, log_dir=str(out_dir), device=args.device)
    if args.init == 'warm':
        _fa, blob = load_version_actor(init_path, env.num_obs, env.n_choices, args.device)
        runner.alg._raw_actor.load_state_dict(blob['actor'])
        print(f'[probe-{args.probe_role}] warm init <- {init_path}', flush=True)
    print(f'[probe-{args.probe_role}] frozen={frozen_path} updates={args.num_updates} '
          f'nenv={args.num_envs} seed={args.seed}', flush=True)

    runner.learn(num_learning_iterations=args.num_updates)

    legal = sorted(masks[agent_id])
    torch.save({'actor': cpu_state_dict(runner.alg._raw_actor),
                'role': learner_role, 'agent_id': agent_id,
                'legal_indices': legal},
               out_dir / 'final_policy.pt')
    meta = {'probe_role': learner_role, 'init': args.init, 'num_updates': args.num_updates,
            'seed': args.seed, 'frozen_policy': str(frozen_path), 'source_run': str(run_root)}
    json.dump(meta, open(out_dir / 'probe_meta.json', 'w'), indent=2)
    print(f'[probe-{args.probe_role}] DONE -> {out_dir}/final_policy.pt', flush=True)


if __name__ == '__main__':
    main()
