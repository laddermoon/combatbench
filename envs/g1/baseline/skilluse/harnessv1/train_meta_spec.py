"""元组合主策略训练: train_meta_spec.py

元策略(21 选 1, commit=1 每 macro 重选) 组合 spec_v2 的 21 个冻结专员。
执行: 被选专员用自己的 masked actor 对当前观测 stochastic 推理出锚点动作。
对手: 与端到端主策略相同的冻结专员池 + 防守者 40% 加权(变量受控)。
动作空间 21 维 categorical,观测与专员相同(175d)。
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
from train_main import MainVecEnv, load_frozen_specialists  # noqa: E402

N_SKILLS = None  # 运行时由加载到的专员数推导


class MetaVecEnv(MainVecEnv):
    """元路由版本:learner 动作 = 选专员,内部翻译成锚点执行。"""

    skills = None  # 冻结专员库(我方执行侧)

    def step(self, actions):
        meta = actions.squeeze(-1).long()
        obs_a = self._obs_all()
        act_a = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        with torch.no_grad():
            for seat in range(len(self.skills)):
                sel = (meta == seat).nonzero(as_tuple=False).squeeze(-1)
                if len(sel) == 0:
                    continue
                td = TensorDict({'policy': obs_a[sel]}, batch_size=[len(sel)])
                act_a[sel] = self.skills[seat](td, stochastic_output=True).squeeze(-1).long()
        return super().step(act_a.unsqueeze(-1).float())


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
            'distribution_cfg': {'class_name': CategoricalDistribution, 'n_choices': N_SKILLS},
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
    p.add_argument('--p-defender', type=float, default=0.4)
    p.add_argument('--spec-root', default=str(HERE / 'runs' / 'spec_v2'))
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    env = MetaVecEnv(num_envs=args.num_envs, device=args.device, seed=args.seed, lib=AMASS_RF,
                     w_dist=0.02, d_free=0.7)
    # 执行侧与对手侧各自独立加载一份冻结专员(权重相同,对象独立)
    env.skills, _ = load_frozen_specialists(env.num_obs, env.n_choices, args.device, args.spec_root)
    global N_SKILLS
    N_SKILLS = len(env.skills)
    print(f'[meta] {N_SKILLS} specialists loaded', flush=True)
    pool, roles = load_frozen_specialists(env.num_obs, env.n_choices, args.device, args.spec_root)
    env.opp_pool = pool
    env.p_defender = args.p_defender
    env._reassign_opponents(torch.arange(env.num_envs, device=args.device))
    print(f'[meta] env ready: {N_SKILLS} skills, opponents={len(pool)}, '
          f'p_defender={args.p_defender}', flush=True)

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    runner = OnPolicyRunner(env, make_cfg(), log_dir=str(run_dir), device=args.device)
    print('[meta] runner ready', flush=True)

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
        print(f'[meta] u{done} saved ({time.time()-t0:.0f}s)', flush=True)
        if args.smoke:
            break
    torch.save({'actor': runner.alg.actor.state_dict(), 'critic': runner.alg.critic.state_dict()},
               run_dir / 'final_policy.pt')
    print(f'[meta] DONE in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
