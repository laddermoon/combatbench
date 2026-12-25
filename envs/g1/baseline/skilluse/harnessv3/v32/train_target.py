"""V32 阶段1:靶子(target)训练器——PIPELINE_PLAN §6.1 的实现。

靶子 = 测量仪器而非选手:rew = -w_face·θ - r_down·fell_self(只有两项,协议本体不可调)。
对手 = 进程内即时构造的随机 actor(同剪辑表,均匀采样);双方低层 = supermimic。
剪辑表 = 本架 movement+defense(--stance 选择左右半边,锚点调度范式:动作空间=合法集本身)。

产物 = 自描述单元(policy.pt + unit_meta.json),见 PIPELINE_PLAN §3.2。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import random
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent                       # v32
sys.path.insert(0, str(HERE.parent))               # harnessv3 本体模块

DATA = HERE / 'data'
DEFAULT_LIB = DATA / 'base_library'
SUPERMIMIC_CKPT = '/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt'
W_FACE = 0.5   # 协议本体:面向奖励权重(不可调)
R_DOWN = 20.0  # 协议本体:自摔罚(不可调)


def stance_mask(canonical: dict, stance: str) -> list[int]:
    """本架 movement+defense 的锚点全集(排序连续区间)。"""
    b = canonical['blocks']
    m0, m1 = b[f'{stance}_movement']
    d0, d1 = b[f'{stance}_defense']
    return list(range(m0, d1 + 1))  # 块在编号上连续:movement 结束即 defense 开始


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(DEFAULT_LIB), help='底座库路径(含 canonical_map.json)')
    ap.add_argument('--stance', required=True, choices=['rs', 'ls'], help='站架:剪辑表取底座哪半边')
    ap.add_argument('--seed', type=int, required=True, help='逐靶不同')
    ap.add_argument('--num-updates', type=int, default=100)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=8)
    ap.add_argument('--trunc-min', type=int, default=30)
    ap.add_argument('--trunc-max', type=int, default=50)
    ap.add_argument('--num-opponents', type=int, default=8)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    lib = Path(args.lib).resolve()
    canonical = json.load(open(lib / 'canonical_map.json'))
    legal = stance_mask(canonical, args.stance)
    masks = {0: legal, 1: legal}  # 两座同表:对手也是靶子行为

    # scorer 构造在有 v3_library.json 时强制要求 spec(legacy v1 格式);
    # 靶子训练无攻击执行,scorer 全程闲置——spec 仅作占位,沿用 legacy 同款占位件。
    os.environ.setdefault('V3_SKILL_SPEC', str(HERE / 'defenders' / 'run_root' / 'skill_spec.yaml'))

    from league_envs import LeagueCombatVecEnv, build_masked_actor

    n_attack = 1
    agent_id = n_attack      # 学习者席位(robot_a)
    seed = args.seed + agent_id * 101
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))

    env = LeagueCombatVecEnv(
        num_envs=args.num_envs, device=args.device, seed=seed,
        lib=str(lib), masks=masks, agent_id=agent_id, n_attack=n_attack,
        league_mode='specialist', active_attack_seats=[0],
        theta=0.0287304, pfsp_p=2.0, pfsp_eta=0.1, ledger_n0=4.0, attack_defender_prob=1.0,
        seed_offset=917, w_dist=0.02, d_free=0.85,
        theta_lo=-1.5708, theta_hi=1.5708,
        r_down=R_DOWN, c_idle=0.02, d_atk=1.0, w_fs=0.5,
        trunc_min=args.trunc_min, trunc_max=args.trunc_max,
        tracker_pair=(('supermimic', SUPERMIMIC_CKPT), ('supermimic', SUPERMIMIC_CKPT)))
    env.set_generation(16)
    env.scorer.miss_pen_mag = 0.0

    # ---- 极简奖励(协议本体):面向对手 + 不摔倒 ----
    def _simple_reward(self, extras, theta, d):
        fell_self = extras['fell_a'].float() if self._defender_rb() == 0 else extras['fell_b'].float()
        rew = -self.w_face * theta - self.r_down * fell_self
        return rew, torch.zeros_like(theta), {}
    env._assemble_reward = types.MethodType(_simple_reward, env)

    # ---- 对手:进程内即时随机 actor(同剪辑表)----
    keys = []
    for i in range(args.num_opponents):
        torch.manual_seed(7000 + i)
        actor = build_masked_actor(env.num_obs, env.n_choices, legal, args.device)
        key = (0, 100 + i)
        env.version_pool.add_actor(key, actor)
        keys.append(key)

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
    print(f'[target-v32] stance={args.stance} n_choices={env.n_choices} num_obs={env.num_obs} '
          f'updates={args.num_updates} nenv={args.num_envs} trunc=[{args.trunc_min},{args.trunc_max}] '
          f'opps={args.num_opponents} seed={args.seed}', flush=True)

    runner.learn(num_learning_iterations=args.num_updates)

    # ---- 自描述单元产物(PIPELINE_PLAN §3.2)----
    libinfo = json.load(open(lib / 'v32_base_library.json'))
    clips_in_table = [c for c in canonical['clips']
                      if c['stance'] == args.stance]
    torch.save({'actor': cpu_state_dict(runner.alg._raw_actor),
                'legal_indices': sorted(legal),
                'num_obs': env.num_obs, 'n_choices': env.n_choices},
               out_dir / 'policy.pt')
    meta = {
        'schema': 'v32.unit/v1', 'unit_type': 'target', 'stance': args.stance,
        'tracker': {'name': 'supermimic', 'checkpoint': SUPERMIMIC_CKPT,
                    'checkpoint_sha256': hashlib.sha256(Path(SUPERMIMIC_CKPT).read_bytes()).hexdigest()
                    if Path(SUPERMIMIC_CKPT).exists() else 'missing'},
        'clip_list': [{'clip': c['name'], 'anchor_range': c['anchor_range'], 'n_anchor': c['n_anchor']}
                      for c in clips_in_table],
        'base_library_sha256': libinfo['base_library_sha256'],
        'reward': 'rew = -w_face*theta - r_down*fell_self(协议本体,零 shaping)',
        'w_face': W_FACE, 'r_down': R_DOWN,
        'training': {'script': 'train_target.py', 'seed': args.seed, 'updates': args.num_updates,
                     'num_envs': args.num_envs, 'num_steps': args.num_steps,
                     'trunc': [args.trunc_min, args.trunc_max],
                     'opponents': f'{args.num_opponents} inline random actors(seeds 7000+)'},
        'created': datetime.now(timezone.utc).isoformat(),
    }
    json.dump(meta, open(out_dir / 'unit_meta.json', 'w'), indent=2, ensure_ascii=False)
    print(f'[target-v32] DONE -> {out_dir}/policy.pt + unit_meta.json', flush=True)


if __name__ == '__main__':
    main()
