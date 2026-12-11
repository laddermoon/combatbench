"""macro skilluse 高层策略训练(rsl-rl PPO + 冻结对手轮换,TRAINING_PLAN.md)。

用法:
  python train_rslrl.py --run-dir runs/v4_rslrl_xxx [--smoke]
"""
import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from rslrl_adapter import MacroCombatVecEnv, V4, AMASS_RF  # noqa: E402
from actor_categorical import CategoricalDistribution  # noqa: E402

ROTATE_EVERY = 200
TOTAL_UPDATES = 10000


def make_cfg(num_steps=32):
    return {
        'algorithm': {
            'class_name': 'rsl_rl.algorithms.ppo.PPO',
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
            'distribution_cfg': {'class_name': CategoricalDistribution, 'n_choices': 1024},
        },
        'critic': {
            'class_name': 'rsl_rl.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
        },
        'num_steps_per_env': num_steps,
        'save_interval': 50,
        'obs_groups': {'actor': ['policy'], 'critic': ['policy']},
        'multi_gpu': None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--num-envs', type=int, default=512)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--lib', default='amass_rf', choices=['v4', 'amass_rf'])
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    lib = AMASS_RF if args.lib == 'amass_rf' else V4
    env = MacroCombatVecEnv(num_envs=args.num_envs, device=args.device, seed=args.seed, lib=lib)
    print(f'[train] env ready: obs_dim={env.num_obs} nenv={args.num_envs}', flush=True)

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg()
    cfg['actor']['distribution_cfg']['n_choices'] = env.n_choices
    print(f'[train] lib={lib} n_choices={env.n_choices}', flush=True)
    runner = OnPolicyRunner(env, cfg, log_dir=str(run_dir), device=args.device)

    rotate_every = 2 if args.smoke else ROTATE_EVERY
    total = 4 if args.smoke else TOTAL_UPDATES
    done_updates = 0
    gen = 0
    t0 = time.time()
    while done_updates < total:
        chunk = min(rotate_every, total - done_updates)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
        done_updates += chunk
        # 轮换:当前学习者快照入 FSP 对手池(10席 FIFO)
        gen += 1
        sd = {k: v.detach().clone() for k, v in runner.alg._raw_actor.state_dict().items()}
        env.add_opponent(sd)
        torch.save({'gen': gen, 'update': done_updates, 'actor': sd},
                   run_dir / f'opponent_gen{gen:03d}_u{done_updates}.pt')
        print(f'[train] gen{gen} opponent frozen at u{done_updates} '
              f'({time.time()-t0:.0f}s elapsed)', flush=True)
        if args.smoke:
            break
    torch.save({'actor': runner.alg.actor.state_dict(), 'critic': runner.alg.critic.state_dict()},
               run_dir / 'final_policy.pt')
    print(f'[train] DONE in {time.time()-t0:.0f}s -> {run_dir}', flush=True)


if __name__ == '__main__':
    main()
