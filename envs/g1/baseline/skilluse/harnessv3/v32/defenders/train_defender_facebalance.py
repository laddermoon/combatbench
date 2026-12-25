"""V32 极简 defender 训练:奖励 = 面向对手(-w_face*theta) + 不摔倒(-r_down*fell_self)。

从 v31/train_probe_pool.py 裁剪而来,去掉:inv_income 加权/在线收入归因/权重模式
(对手池固定均匀采样);episode 随机截断收窄到 3-5s(30-50 macro 步,0.1s/macro);
奖励经实例级 monkeypatch 替换——去掉 k_core(被打计分/对方倒地)与距离 shaping,
只保留朝向与自身倒地两项。其余(PPO、池化冻结对手、版本文件格式)与 probe 完全一致,
产物可直接作为后续 attacker 训练的 defender 对手池。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))   # harnessv3 本体模块


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True, help='源 assay run root(读 config 契约)')
    ap.add_argument('--pool', required=True, nargs='+',
                    help='冻结对手 policy 路径列表(final_policy.pt 格式,attacker 角色)')
    ap.add_argument('--init', choices=('warm', 'cold'), default='cold')
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--num-updates', type=int, default=300)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=8)
    ap.add_argument('--trunc-min', type=int, default=30, help='episode 最短 macro 步(≈3s)')
    ap.add_argument('--trunc-max', type=int, default=50, help='episode 最长 macro 步(≈5s)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    cfg = json.load(open(run_root / 'league_config.json'))
    os.environ['SKILL_LIB'] = cfg['base_library']['dynlib_path']
    os.environ['V3_SKILL_SPEC'] = str(run_root / 'skill_spec.yaml')

    from league_envs import LeagueCombatVecEnv, load_version_actor
    from v3_roles import build_role_masks, tracker_pair_for_learner

    n_attack = 1
    masks = build_role_masks(cfg['base_library']['dynlib_path'])
    agent_id = n_attack          # defender 席位
    opp_seat = 0                 # 对手 = attacker 席位
    init_path = Path(args.init_from) if args.init_from else run_root / 'defender' / 'final_policy.pt'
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
        seed_offset=917, w_dist=0.02, d_free=0.85,
        theta_lo=-1.5708, theta_hi=1.5708,
        r_down=20.0, c_idle=0.02, d_atk=1.0, w_fs=0.5,
        trunc_min=args.trunc_min, trunc_max=args.trunc_max, tracker_pair=pair)
    env.set_generation(16)
    env.scorer.miss_pen_mag = 0.0

    # ---- 极简奖励:面向对手 + 不摔倒(去掉 k_core 与距离项)----
    def _simple_reward(self, extras, theta, d):
        fell_self = extras['fell_a'].float() if self._defender_rb() == 0 else extras['fell_b'].float()
        rew = -self.w_face * theta - self.r_down * fell_self
        return rew, torch.zeros_like(theta), {}
    env._assemble_reward = types.MethodType(_simple_reward, env)

    # ---- 对手池装载:全部冻结,key=(opp_seat, 100+i),均匀采样 ----
    keys = []
    for i, p in enumerate(pool_paths):
        actor, _blob = load_version_actor(p, env.num_obs, env.n_choices, args.device)
        key = (opp_seat, 100 + i)
        env.version_pool.add_actor(key, actor)
        keys.append(key)

    rng = np.random.default_rng(seed)

    def pool_sample_keys(count):
        idxs = rng.integers(0, len(keys), size=int(count))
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
        print(f'[facebalance-def] warm init <- {init_path}', flush=True)
    print(f'[facebalance-def] pool={len(keys)} updates={args.num_updates} '
          f'nenv={args.num_envs} trunc=[{args.trunc_min},{args.trunc_max}] seed={args.seed}', flush=True)

    runner.learn(num_learning_iterations=args.num_updates)

    legal = sorted(masks[agent_id])
    torch.save({'actor': cpu_state_dict(runner.alg._raw_actor),
                'role': 'defender', 'agent_id': agent_id,
                'legal_indices': legal},
               out_dir / 'final_policy.pt')
    meta = {'reward_mode': 'face_balance_only',
            'reward': 'rew = -w_face*theta - r_down*fell_self (k_core & dist shaping removed)',
            'w_face': env.w_face, 'r_down': env.r_down,
            'trunc': [args.trunc_min, args.trunc_max],
            'probe_role': 'defender', 'init': args.init, 'num_updates': args.num_updates,
            'seed': args.seed, 'pool': [str(p) for p in pool_paths],
            'source_run': str(run_root)}
    json.dump(meta, open(out_dir / 'probe_meta.json', 'w'), indent=2)
    print(f'[facebalance-def] DONE -> {out_dir}/final_policy.pt', flush=True)


if __name__ == '__main__':
    main()
