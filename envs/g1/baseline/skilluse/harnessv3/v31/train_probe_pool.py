"""V3.1 多对手池 probe 训练器:单 learner vs 冻结对手池(加权采样)。

与 train_probe.py 的差异仅在对手侧:单实例冻结 -> 池化多冻结对手。
核心技术依据(已核实):LeagueCombatVecEnv 的冻结语义由 version_pool 装载 +
`_sample_keys` 分布钩子共同决定——probe 的单对手只是池的退化情形,
本脚本恢复池的多元性,对手全部为冻结 artifact,永不刷新。

权重模式:
  uniform    —— 均匀(基线对照);
  inv_income —— 按 learner 对各对手的在线 hit_points 速率反比加权
                (w_i ∝ 1/(rate_i+eps),混 uniform_floor 均匀下限),
                对齐 min-over-defenders 指标的 max-min 优化方向(V31_DESIGN §2.1 补丁)。
                仅 attacker 角色有意义(防守方 hit_points 语义相反),defender+inv_income 拒绝启动。

在线收入归因:monkeypatch env.step,按 scorer 输出对象 identity 去重(每个 macro 计一次),
按 env.opp_assign 归属到对手 key。不改 league_envs 任何代码(C1/C2 红线)。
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
sys.path.insert(0, str(HERE.parent))   # harnessv3 本体模块


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True, help='源 assay run root(读 config 契约)')
    ap.add_argument('--probe-role', choices=('attacker', 'defender'), required=True)
    ap.add_argument('--pool', required=True, nargs='+',
                    help='冻结对手 policy 路径列表(final_policy.pt 格式)')
    ap.add_argument('--weight-mode', choices=('uniform', 'inv_income'), default='uniform')
    ap.add_argument('--inv-eps', type=float, default=0.5, help='反比加权 eps(防除零/未采样冷启动)')
    ap.add_argument('--uniform-floor', type=float, default=0.1, help='均匀混合下限 eta')
    ap.add_argument('--init', choices=('warm', 'cold'), default='warm')
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--num-updates', type=int, default=300)
    ap.add_argument('--num-envs', type=int, default=1024)
    ap.add_argument('--num-steps', type=int, default=16)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    if args.weight_mode == 'inv_income' and args.probe_role != 'attacker':
        raise ValueError('inv_income 加权仅 attacker 角色有定义(hit_points 为攻击方计分)')

    run_root = Path(args.run_root)
    cfg = json.load(open(run_root / 'league_config.json'))
    os.environ['SKILL_LIB'] = cfg['base_library']['dynlib_path']
    os.environ['V3_SKILL_SPEC'] = str(run_root / 'skill_spec.yaml')

    from league_envs import LeagueCombatVecEnv, load_version_actor
    from v3_roles import build_role_masks, tracker_pair_for_learner

    n_attack = 1
    masks = build_role_masks(cfg['base_library']['dynlib_path'])
    is_atk = args.probe_role == 'attacker'
    agent_id = 0 if is_atk else n_attack
    opp_seat = n_attack if is_atk else 0
    init_path = Path(args.init_from) if args.init_from else run_root / args.probe_role / 'final_policy.pt'
    if args.init == 'warm' and not init_path.exists():
        raise FileNotFoundError(f'warm init 源缺失: {init_path}')
    pool_paths = [Path(p) for p in args.pool]
    for p in pool_paths:
        if not p.exists():
            raise FileNotFoundError(f'池对手 policy 不存在: {p}')

    seed = args.seed + agent_id * 101
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pair = tracker_pair_for_learner(agent_id, n_attack,
                                    (cfg['trackers']['attacker']['name'], cfg['trackers']['attacker']['checkpoint']),
                                    (cfg['trackers']['defender']['name'], cfg['trackers']['defender']['checkpoint']))
    env = LeagueCombatVecEnv(
        num_envs=args.num_envs, device=args.device, seed=seed,
        lib=os.environ['SKILL_LIB'], masks=masks, agent_id=agent_id, n_attack=n_attack,
        league_mode='specialist', active_attack_seats=[0],
        theta=0.0287304, pfsp_p=2.0, pfsp_eta=0.1, ledger_n0=4.0, attack_defender_prob=1.0,
        seed_offset=917, w_dist=0.02, d_free=0.7,
        r_down=20.0, c_idle=0.02, d_atk=1.0, w_fs=0.5,
        trunc_min=150, trunc_max=300, tracker_pair=pair)
    env.set_generation(16)

    # ---- 对手池装载:全部冻结,key=(opp_seat, 100+i) ----
    keys = []
    for i, p in enumerate(pool_paths):
        actor, _blob = load_version_actor(p, env.num_obs, env.n_choices, args.device)
        key = (opp_seat, 100 + i)
        env.version_pool.add_actor(key, actor)
        keys.append(key)

    # ---- 在线收入归因(inv_income 用):monkeypatch step,identity 去重 ----
    income_sum = {k: 0.0 for k in keys}
    macro_cnt = {k: 0.0 for k in keys}
    state = {'last_sc': None}
    orig_step = env.step

    def step_with_tracking(actions):
        out = orig_step(actions)
        sc = getattr(env, '_last_scorer_out', None)
        if sc is not None and sc is not state['last_sc'] and 'hit_points' in sc:
            state['last_sc'] = sc
            hp = sc['hit_points'].detach().float().cpu().numpy()
            assign = env.opp_assign.detach().cpu().numpy()
            pool_keys = env.version_pool.keys
            for env_i in range(len(hp)):
                k = pool_keys[int(assign[env_i])]
                if k in income_sum:
                    income_sum[k] += float(hp[env_i])
                    macro_cnt[k] += 1.0
        return out

    if args.weight_mode == 'inv_income':
        env.step = step_with_tracking

    rng = np.random.default_rng(seed)

    def pool_sample_keys(count):
        if args.weight_mode == 'uniform' or len(keys) == 1:
            idxs = rng.integers(0, len(keys), size=int(count))
        else:
            rates = np.array([income_sum[k] / max(macro_cnt[k], 1.0) for k in keys])
            w = 1.0 / (rates + args.inv_eps)
            w = w / w.sum()
            eta = args.uniform_floor
            q = (1.0 - eta) * w + eta / len(keys)
            idxs = rng.choice(len(keys), size=int(count), p=q)
        return [keys[int(i)] for i in idxs]

    env._sample_keys = pool_sample_keys
    env.hot_swap()

    from rslrl_v2.runners.on_policy_runner import OnPolicyRunner
    from train_league_specialist import make_cfg, cpu_state_dict
    cfg_ppo = make_cfg(n_choices=env.n_choices, num_steps=args.num_steps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, cfg_ppo, log_dir=str(out_dir), device=args.device)
    if args.init == 'warm':
        _fa, blob = load_version_actor(init_path, env.num_obs, env.n_choices, args.device)
        runner.alg._raw_actor.load_state_dict(blob['actor'])
        print(f'[pool-probe-{args.probe_role}] warm init <- {init_path}', flush=True)
    print(f'[pool-probe-{args.probe_role}] pool={len(keys)} mode={args.weight_mode} '
          f'updates={args.num_updates} nenv={args.num_envs} seed={args.seed}', flush=True)

    runner.learn(num_learning_iterations=args.num_updates)

    legal = sorted(masks[agent_id])
    torch.save({'actor': cpu_state_dict(runner.alg._raw_actor),
                'role': args.probe_role, 'agent_id': agent_id,
                'legal_indices': legal},
               out_dir / 'final_policy.pt')
    rates = {f'{k[0]}:{k[1]}': income_sum[k] / max(macro_cnt[k], 1.0) for k in keys}
    meta = {'probe_role': args.probe_role, 'init': args.init, 'num_updates': args.num_updates,
            'seed': args.seed, 'pool': [str(p) for p in pool_paths],
            'weight_mode': args.weight_mode, 'final_income_rates': rates,
            'macro_counts': {f'{k[0]}:{k[1]}': macro_cnt[k] for k in keys},
            'source_run': str(run_root)}
    json.dump(meta, open(out_dir / 'probe_meta.json', 'w'), indent=2)
    print(f'[pool-probe-{args.probe_role}] DONE -> {out_dir}/final_policy.pt rates={rates}', flush=True)


if __name__ == '__main__':
    main()
