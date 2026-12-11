"""多样性分化训练:单进程入口(train_diversity.py --agent-id i)。

4 进程并行(每 agent 一 GPU),通过 sync/ 目录交换快照:
- 对手 = 其他 agent 最新快照(DiverseCombatVecEnv)
- 互斥目标 = 同上快照,RepelPPO 内计算 JS 散度损失
- 每 ROTATE_EVERY update:写自己快照 + 热加载他人快照 + 更新 λ

λ 时间表:u500 前 0;u500-1000 线性升至 0.1;之后 0.1 恒定。

用法:
  python train_diversity.py --agent-id 0 --sync-dir runs/div4_xxx/sync \
      --run-dir runs/div4_xxx/agent0 --device cuda:0
"""
import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from diversity_adapter import DiverseCombatVecEnv  # noqa: E402
from rslrl_adapter import AMASS_RF, V4  # noqa: E402
from actor_categorical import CategoricalDistribution  # noqa: E402
from diversity_sync import write_snapshot  # noqa: E402
from repel_ppo import RepelPPO  # noqa: E402

ROTATE_EVERY = 100
TOTAL_UPDATES = 10000
REPEL_MAX = 0.1
REPEL_RAMP_START = 500
REPEL_RAMP_END = 1000


def repel_lambda(u: int) -> float:
    import os
    force = os.environ.get('DIV_REPEL_LAMBDA')
    if force:
        return float(force)  # 调试/冒烟:强制恒定 λ
    if u < REPEL_RAMP_START:
        return 0.0
    if u >= REPEL_RAMP_END:
        return REPEL_MAX
    return REPEL_MAX * (u - REPEL_RAMP_START) / (REPEL_RAMP_END - REPEL_RAMP_START)


def make_cfg(num_steps=8):
    return {
        'algorithm': {
            'class_name': RepelPPO,  # 直接传类,runner 兼容 callable?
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
    p.add_argument('--agent-id', type=int, required=True)
    p.add_argument('--n-agents', type=int, default=4)
    p.add_argument('--sync-dir', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--lib', default='amass_rf', choices=['v4', 'amass_rf'])
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)

    lib = AMASS_RF if args.lib == 'amass_rf' else V4
    # 每 agent 种子错开:初始权重与 rollout 分布独立
    seed = args.seed + args.agent_id * 101
    env = DiverseCombatVecEnv(num_envs=args.num_envs, device=args.device, seed=seed, lib=lib,
                              sync_dir=sync_dir, agent_id=args.agent_id, n_agents=args.n_agents)
    print(f'[div{args.agent_id}] env ready: obs_dim={env.num_obs} nenv={args.num_envs}', flush=True)

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg()
    cfg['actor']['distribution_cfg']['n_choices'] = env.n_choices
    runner = OnPolicyRunner(env, cfg, log_dir=str(run_dir), device=args.device)
    assert isinstance(runner.alg, RepelPPO), type(runner.alg)
    print(f'[div{args.agent_id}] runner ready, n_choices={env.n_choices}', flush=True)

    # 启动即写 gen0 快照,保证其他进程立刻有对手
    sd0 = {k: v.detach().cpu().clone() for k, v in runner.alg._raw_actor.state_dict().items()}
    write_snapshot(sync_dir, args.agent_id, 0, 0, sd0)

    rotate_every = 2 if args.smoke else ROTATE_EVERY
    total = 4 if args.smoke else TOTAL_UPDATES
    done_updates = 0
    gen = 0
    t0 = time.time()
    while done_updates < total:
        # 每代开头:λ 时间表 + 热加载他人快照(对手 + 互斥目标一体)
        runner.alg.set_repel_lambda(repel_lambda(done_updates))
        loaded = env.refresh_opponents()
        repel_models = [env.opp_pool[k] for k, a in enumerate(env.opp_agents) if a >= 0]
        runner.alg.set_repel_targets(repel_models)
        if loaded:
            print(f'[div{args.agent_id}] u{done_updates}: loaded {loaded}, '
                  f'lambda={repel_lambda(done_updates):.3f}', flush=True)

        chunk = min(rotate_every, total - done_updates)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
        done_updates += chunk

        # 换代:写自己的快照供他人使用
        gen += 1
        sd = {k: v.detach().cpu().clone() for k, v in runner.alg._raw_actor.state_dict().items()}
        write_snapshot(sync_dir, args.agent_id, gen, done_updates, sd)
        torch.save({'gen': gen, 'update': done_updates, 'actor': sd},
                   run_dir / f'gen{gen:03d}_u{done_updates}.pt')
        print(f'[div{args.agent_id}] gen{gen} snapshot shared at u{done_updates} '
              f'({time.time()-t0:.0f}s elapsed)', flush=True)
        if args.smoke:
            break
    torch.save({'actor': runner.alg.actor.state_dict(), 'critic': runner.alg.critic.state_dict()},
               run_dir / 'final_policy.pt')
    print(f'[div{args.agent_id}] DONE in {time.time()-t0:.0f}s -> {run_dir}', flush=True)


if __name__ == '__main__':
    main()
