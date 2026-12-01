"""MimicKit 原版 PPO × Humanoid28 训练入口。

用法：
  PYTHONPATH=baseline/mimic28:. python3 baseline/mimic28/train_h28.py \
      --num-envs 128 --out baseline/runs/mimic28_v1 --max-samples 100000000

除 num_envs（CPU 物理约束）外全部参数用上游 deepmimic_humanoid_ppo_agent.yaml
原值——算法侧零差异，成败归因物理引擎。
"""
import argparse
import os
import sys

# OpenMP/BLAS 线程约束必须抢在 numpy/mujoco 加载前：
# worker 各吃 191%CPU 的过度订阅内耗实测腰斩吞吐——每 worker 单线程化
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, '..', '..'))
for p in (_HERE, _REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import yaml  # noqa: E402

from h28_vec_env import H28VecEnv  # noqa: E402
import learning.ppo_agent as ppo_agent  # noqa: E402
import learning.amp_agent as amp_agent  # noqa: E402
import util.mp_util as mp_util  # noqa: E402

_MIMICKIT = '/data1/mono/things/combatbench-research/learn/MimicKit'
AGENT_YAML = os.path.join(_MIMICKIT, 'data/agents/deepmimic_humanoid_ppo_agent.yaml')
AMP_AGENT_YAML = os.path.join(_MIMICKIT, 'data/agents/amp_humanoid_agent.yaml')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-envs', type=int, default=128)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--max-samples', type=int, default=100_000_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--algo', type=str, default='dm', choices=['dm', 'amp'],
                        help='dm=DeepMimic 模仿奖励；amp=对抗判别器驱动')
    parser.add_argument('--motion', type=str, default=None,
                        help='CoreClip npz 路径（默认 g13）')
    parser.add_argument('--workers', type=int, default=0,
                        help='>0 启用多进程分片并行（192核吞吐解法）')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    mp_util.init(0, 1, device, 6007)  # 单进程（上游 run.py 分布式初始化的退化形态）

    yaml_path = AMP_AGENT_YAML if args.algo == 'amp' else AGENT_YAML
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.smoke:
        config['iters_per_output'] = 2
        config['test_episodes'] = 2
        args.max_samples = args.num_envs * config['steps_per_iter'] * 3

    if args.algo == 'amp':
        if args.workers > 0:
            from h28_amp_env_mp import H28AmpEnvMP
            kwargs = dict(num_envs=args.num_envs, device=device,
                          num_workers=args.workers, seed=args.seed)
            if args.motion: kwargs['motion'] = args.motion
            env = H28AmpEnvMP(**kwargs)
        else:
            from h28_amp_env import H28AmpEnv
            kwargs = dict(num_envs=args.num_envs, device=device, seed=args.seed)
            if args.motion: kwargs['motion'] = args.motion
            env = H28AmpEnv(**kwargs)
        agent = amp_agent.AMPAgent(config, env, device)
    elif args.workers > 0:
        from h28_vec_env_mp import H28VecEnvMP
        kwargs = dict(num_envs=args.num_envs, device=device,
                      num_workers=args.workers, seed=args.seed)
        if args.motion: kwargs['motion'] = args.motion
        env = H28VecEnvMP(**kwargs)
        agent = ppo_agent.PPOAgent(config, env, device)
    else:
        kwargs = dict(num_envs=args.num_envs, device=device, seed=args.seed)
        if args.motion: kwargs['motion'] = args.motion
        env = H28VecEnv(**kwargs)
        agent = ppo_agent.PPOAgent(config, env, device)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'agent_config.yaml'), 'w') as f:
        yaml.safe_dump(config, f)

    agent.train_model(args.max_samples, args.out,
                      save_int_models=True, logger_type='txt')


if __name__ == '__main__':
    main()
