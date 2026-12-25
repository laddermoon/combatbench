"""V32 defender 最简训练器:独立动作库 + 朝向/不摔倒奖励 + 随机对手。

设计原则(v32 bootstrip 修订):
- defender 动作库独立于 attacker:run_root/dynlib_def 只有 14 个 movement/defense
  clip(195 锚点),无 attack/getup;n_choices 由库自身锚点数决定;
- 对手 = 进程内即时构造的随机 actor(不落盘、无物料依赖),双方同库;
- 奖励只有两项:rew = -w_face·theta - r_down·fell_self;
- episode 随机截断 3-5s(30-50 macro 步)。
产物 final_policy.pt 与 league 版本文件同格式(role=defender)。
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

HERE = Path(__file__).parent                       # v32/defenders
sys.path.insert(0, str(HERE.parent.parent))        # harnessv3 本体模块

DEFAULT_LIB = HERE / 'run_root' / 'dynlib_def'
# supermimic 低层 tracker(双方共用;环境基础件,不属本包物料)
SUPERMIMIC_CKPT = '/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(DEFAULT_LIB), help='defender 独立动作库')
    ap.add_argument('--num-updates', type=int, default=300)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=8)
    ap.add_argument('--trunc-min', type=int, default=30)
    ap.add_argument('--trunc-max', type=int, default=50)
    ap.add_argument('--num-opponents', type=int, default=8, help='随机对手个数(行为多样性)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    lib = str(Path(args.lib).resolve())
    os.environ['SKILL_LIB'] = lib
    # scorer 构造强制要求 spec(league_envs 硬编码);防守训练无攻击执行,scorer 全程闲置,
    # spec 仅作身体分组元数据占位,不参与奖励(奖励已被 monkeypatch 替换)。
    os.environ.setdefault('V3_SKILL_SPEC', str(HERE / 'run_root' / 'skill_spec.yaml'))

    from league_envs import LeagueCombatVecEnv, build_masked_actor
    from v3_roles import build_role_masks

    masks = build_role_masks(Path(lib))
    n_attack = 1
    agent_id = n_attack      # defender 席位(robot_a)

    seed = args.seed + agent_id * 101
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))

    env = LeagueCombatVecEnv(
        num_envs=args.num_envs, device=args.device, seed=seed,
        lib=lib, masks=masks, agent_id=agent_id, n_attack=n_attack,
        league_mode='specialist', active_attack_seats=[0],
        theta=0.0287304, pfsp_p=2.0, pfsp_eta=0.1, ledger_n0=4.0, attack_defender_prob=1.0,
        seed_offset=917, w_dist=0.02, d_free=0.85,
        theta_lo=-1.5708, theta_hi=1.5708,
        r_down=20.0, c_idle=0.02, d_atk=1.0, w_fs=0.5,
        trunc_min=args.trunc_min, trunc_max=args.trunc_max,
        tracker_pair=(('supermimic', SUPERMIMIC_CKPT), ('supermimic', SUPERMIMIC_CKPT)))
    env.set_generation(16)
    env.scorer.miss_pen_mag = 0.0

    # ---- 极简奖励:面向对手 + 不摔倒 ----
    def _simple_reward(self, extras, theta, d):
        fell_self = extras['fell_a'].float() if self._defender_rb() == 0 else extras['fell_b'].float()
        rew = -self.w_face * theta - self.r_down * fell_self
        return rew, torch.zeros_like(theta), {}
    env._assemble_reward = types.MethodType(_simple_reward, env)

    # ---- 对手:进程内即时随机 actor(各 seed 不同初始化 → 行为多样)----
    keys = []
    for i in range(args.num_opponents):
        torch.manual_seed(7000 + i)
        actor = build_masked_actor(env.num_obs, env.n_choices, masks[0], args.device)
        key = (0, 100 + i)
        env.version_pool.add_actor(key, actor)
        keys.append(key)

    # 学习者初始化种子(opponent 构造后重置,保证可复现)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rng = np.random.default_rng(seed)

    def uniform_keys(count):
        idxs = rng.integers(0, len(keys), size=int(count))
        return [keys[int(i)] for i in idxs]

    env._sample_keys = uniform_keys
    env.hot_swap()

    from rslrl_v2.runners.on_policy_runner import OnPolicyRunner
    from train_league_specialist import make_cfg, cpu_state_dict
    cfg_ppo = make_cfg(n_choices=env.n_choices, num_steps=args.num_steps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, cfg_ppo, log_dir=str(out_dir), device=args.device)
    print(f'[defender-v32] lib={Path(lib).name} n_choices={env.n_choices} num_obs={env.num_obs} '
          f'updates={args.num_updates} nenv={args.num_envs} trunc=[{args.trunc_min},{args.trunc_max}] '
          f'opps={args.num_opponents} seed={args.seed}', flush=True)

    runner.learn(num_learning_iterations=args.num_updates)

    legal = sorted(masks[agent_id])
    torch.save({'actor': cpu_state_dict(runner.alg._raw_actor),
                'role': 'defender', 'agent_id': agent_id,
                'legal_indices': legal},
               out_dir / 'final_policy.pt')
    meta = {'design': 'independent_defender_lib',
            'lib': lib, 'n_choices': env.n_choices, 'num_obs': env.num_obs,
            'reward': 'rew = -w_face*theta - r_down*fell_self',
            'w_face': env.w_face, 'r_down': env.r_down,
            'trunc': [args.trunc_min, args.trunc_max],
            'opponents': f'{args.num_opponents} inline random actors (seeds 7000+)',
            'num_updates': args.num_updates, 'seed': args.seed}
    json.dump(meta, open(out_dir / 'probe_meta.json', 'w'), indent=2)
    print(f'[defender-v32] DONE -> {out_dir}/final_policy.pt', flush=True)


if __name__ == '__main__':
    main()
