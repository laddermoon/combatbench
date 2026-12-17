"""主策略训练(benchmark harness 阶段二):train_main.py

设计:
  主策略 = 全动作空间(656 锚点,无掩码),对手 = spec_v2 的 21 个冻结专员
  (20 攻击 + 1 防守),每局均匀随机抽取。单进程单卡,固定预算 2000 update。
与专员训练差异:
  - 无快照同步(对手全程冻结,训练开头一次性加载)
  - 对手推理修复掩码泄漏:走带 mask 的 stochastic forward,不再裸 logits 采样
    (专员训练时对手偶尔会采到非法动作,防守者会"偷拳";主策略面对纯化对手)

用法:
  python train_main.py --run-dir runs/main_v1 --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from rslrl_adapter import MacroCombatVecEnv, AMASS_RF  # noqa: E402
from specialist_common import build_masks, role_of  # noqa: E402

SPEC_ROOT = HERE / 'runs' / 'spec_v2'
N_AGENTS = 21


def load_frozen_specialists(num_obs, n_choices, device, spec_root=SPEC_ROOT):
    """加载指定专员池全部 21 个冻结专员(带各自角色掩码的随机采样 actor)。"""
    from rsl_rl.models import MLPModel
    from masked_categorical import MaskedCategoricalDistribution
    pool, roles = [], []
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    import re as _re
    spec_root = Path(spec_root)
    seats = sorted(int(m.group(1)) for d in spec_root.iterdir()
                   if d.is_dir() and (m := _re.fullmatch(r'agent(\d+)', d.name))
                   and (d / 'final_policy.pt').exists())
    assert seats, f'no agent*/final_policy.pt under {spec_root}'
    n_seats = len(seats)
    for seat in seats:
        blob = torch.load(spec_root / f'agent{seat}' / 'final_policy.pt',
                          map_location='cpu', weights_only=False)
        legal = blob['legal_indices']
        dist = {'class_name': MaskedCategoricalDistribution, 'n_choices': n_choices,
                'legal_indices': list(legal)}
        actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1, hidden_dims=(512, 512),
                         distribution_cfg=dist)
        actor.load_state_dict(blob['actor'])
        actor.to(device).eval()
        for p in actor.parameters():
            p.requires_grad_(False)
        pool.append(actor)
        roles.append((role_of(seat, n_seats - 1), seat))
    return pool, roles


class MainVecEnv(MacroCombatVecEnv):
    """全动作空间主策略 vs 冻结专员池。"""

    p_defender = 0.0  # 0=均匀(v1); 0.4=防守者40%(v2 进攻课程修复)

    def _reassign_opponents(self, did):
        if len(did) == 0:
            return
        nseat = len(self.opp_pool)
        if self.p_defender <= 0:
            super()._reassign_opponents(did)
            return
        out = torch.randint(0, nseat - 1, (len(did),), device=self.device)
        use_def = torch.rand(len(did), device=self.device) < self.p_defender
        out[use_def] = nseat - 1
        self.opp_assign[did] = out

    def _opponent_anchors(self):
        """按每 env 分派的对手推理,经掩码分布随机采样(修复裸 logits 泄漏)。"""
        out = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        obs_b = self._obs_b()
        with torch.no_grad():
            for idx in range(len(self.opp_pool)):
                mask = (self.opp_assign == idx).nonzero(as_tuple=False).squeeze(-1)
                if len(mask) == 0:
                    continue
                td = TensorDict({'policy': obs_b[mask]}, batch_size=[len(mask)])
                act = self.opp_pool[idx](td, stochastic_output=True)
                out[mask] = act.squeeze(-1).long()
        return out


def make_cfg(num_steps=8):
    from rsl_rl.algorithms.ppo import PPO
    from actor_categorical import CategoricalDistribution
    return {
        'algorithm': {
            'class_name': PPO,
            'clip_param': 0.2,
            'num_learning_epochs': 5,
            'num_mini_batches': 4,
            'value_loss_coef': 1.0,
            'entropy_coef': 0.03,
            'gamma': 0.99,
            'lam': 0.95,
            'max_grad_norm': 1.0,
            'use_clipped_value_loss': True,
            'desired_kl': 0.01,
            'schedule': 'fixed',
            'learning_rate': 3e-4,
        },
        'actor': {
            'class_name': 'rsl_rl.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
            'distribution_cfg': {'class_name': CategoricalDistribution, 'n_choices': 656},
        },
        'critic': {
            'class_name': 'rsl_rl.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
        },
        'num_steps_per_env': num_steps,
        'save_interval': 100,
        'obs_groups': {'actor': ['policy'], 'critic': ['policy']},
        'multi_gpu': None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--total-updates', type=int, default=2000)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--p-defender', type=float, default=0.0)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    env = MainVecEnv(num_envs=args.num_envs, device=args.device, seed=args.seed, lib=AMASS_RF,
                     w_dist=0.02, d_free=0.7)
    pool, roles = load_frozen_specialists(env.num_obs, env.n_choices, args.device)
    env.opp_pool = pool
    # 初始分派随机化(否则全部 env 开局都打 seat0)
    env.p_defender = args.p_defender
    env._reassign_opponents(torch.arange(env.num_envs, device=args.device))
    print(f'[main] env ready: nenv={args.num_envs}, opponents={len(pool)} frozen specialists',
          flush=True)

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg()
    runner = OnPolicyRunner(env, cfg, log_dir=str(run_dir), device=args.device)
    print('[main] runner ready', flush=True)

    total = 4 if args.smoke else args.total_updates
    save_every = 2 if args.smoke else 200
    t0 = time.time()
    done = 0
    while done < total:
        chunk = min(save_every, total - done)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
        done += chunk
        sd = {k: v.detach().cpu().clone() for k, v in runner.alg.actor.state_dict().items()}
        torch.save({'update': done, 'actor': sd}, run_dir / f'u{done:05d}.pt')
        print(f'[main] u{done} saved ({time.time()-t0:.0f}s)', flush=True)
        if args.smoke:
            break
    torch.save({'actor': runner.alg.actor.state_dict(), 'critic': runner.alg.critic.state_dict()},
               run_dir / 'final_policy.pt')
    print(f'[main] DONE in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
