"""v32 阶段 1:靶子单元训练(v32 原生实现,零 legacy 栈依赖)。

RL 算法 = pip 官方 rsl_rl(ETH/NVIDIA,正确性由上游担保);
v32 自有的只有:世界、剪辑库、plain categorical 分布、VecEnv 薄适配。

语义契约(PIPELINE_PLAN §6.1):
  奖励 = -w_face·theta - r_down·fell_self(仅两项,无任何 shaping)
  对手 = 同剪辑表均匀随机 actor(模拟同类靶子行为多样性)
  单元 = 有序剪辑表(本架 movement+defense)+ supermimic tracker + 调度策略
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from runtime.categorical import CategoricalDistribution  # noqa: E402
from runtime.vecenv import TargetVecEnv  # noqa: E402
from runtime.world import TargetWorld  # noqa: E402

DATA = HERE / 'data'


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_cfg(n_choices: int, num_steps: int) -> dict:
    """PPO 配置:沿用 league 时代实证超参(γ=0.995,λ=0.97,ent=0.03)。"""
    from rsl_rl.algorithms.ppo import PPO
    return {
        'algorithm': {
            'class_name': PPO,
            'clip_param': 0.2,
            'num_learning_epochs': 5,
            'num_mini_batches': 4,
            'value_loss_coef': 1.0,
            'entropy_coef': 0.03,
            'gamma': 0.995,
            'lam': 0.97,
            'max_grad_norm': 1.0,
            'use_clipped_value_loss': True,
            'desired_kl': 0.01,
            'schedule': 'fixed',
            'learning_rate': 3e-4,
        },
        'actor': {
            'class_name': 'rsl_rl.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
            'distribution_cfg': {'class_name': CategoricalDistribution,
                                 'n_choices': n_choices},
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--stance', required=True, choices=['rs', 'ls'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=16, help='每 update 的 macro 步数')
    ap.add_argument('--num-updates', type=int, default=100)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--episode-length-s', type=float, default=4.0)
    ap.add_argument('--w-face', type=float, default=0.5)
    ap.add_argument('--r-down', type=float, default=20.0)
    ap.add_argument('--tracker', default='supermimic', help='tracker adapter 注册名')
    ap.add_argument('--tracker-ckpt', default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    libdir = DATA / 'base_library'
    world = TargetWorld(
        num_envs=args.num_envs, device=args.device, seed=args.seed,
        libdir=libdir, stance=args.stance,
        episode_length_s=args.episode_length_s,
        tracker=args.tracker, tracker_ckpt=args.tracker_ckpt,
        w_face=args.w_face, r_down=args.r_down)
    env = TargetVecEnv(world)
    env.reset()

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg(n_choices=world.n_actions, num_steps=args.num_steps)
    runner = OnPolicyRunner(env, cfg, log_dir=str(out / 'rslrl'), device=args.device)
    print(f'[target-v32] stance={args.stance} clips={len(world.clip_names)} '
          f'anchors={world.n_actions} obs={env.num_obs} envs={args.num_envs} '
          f'updates={args.num_updates} rsl_rl=pip官方', flush=True)

    runner.learn(num_learning_iterations=args.num_updates)

    # ---- 自描述单元产物(v32.unit/v1) ----
    clips_meta = {m['name']: m for m in json.loads((libdir / 'clips_meta.json').read_text())}
    clip_list = []
    for i, name in enumerate(world.clip_names):
        clip_list.append({
            'order': i, 'name': name,
            'npz_sha256': file_sha256(libdir / 'padded_clips' / f'{name}.npz'),
            'n_anchor': clips_meta[name]['n_anchor'], 'cat': clips_meta[name]['cat'],
        })
    actor = runner.alg.actor
    meta = {
        'schema': 'v32.unit/v1', 'unit_type': 'target', 'stance': args.stance,
        'clip_list': clip_list,
        'tracker': {'name': world.tracker_name,
                    'checkpoint': str(getattr(world.tracker, 'checkpoint', 'adapter-default'))},
        'reward': f'rew = -w_face*theta - r_down*fell_self (w_face={args.w_face}, r_down={args.r_down})',
        'training': {
            'seed': args.seed, 'updates': args.num_updates, 'num_envs': args.num_envs,
            'num_steps': args.num_steps, 'episode_length_s': args.episode_length_s,
            'rl_library': 'pip rsl_rl(ETH/NVIDIA 官方)',
            'runtime': 'v32-native(零 legacy 依赖)',
        },
        'interface': {'num_obs': env.num_obs, 'n_actions': world.n_actions,
                      'action_semantics': '单元剪辑表平铺锚点索引(压缩空间,无掩码)'},
    }
    torch.save({'actor': {k: v.cpu() for k, v in actor.state_dict().items()},
                'critic': {k: v.cpu() for k, v in runner.alg.critic.state_dict().items()},
                'num_obs': env.num_obs, 'n_actions': world.n_actions}, out / 'policy.pt')
    (out / 'unit_meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f'[target-v32] DONE -> {out}/policy.pt + unit_meta.json', flush=True)


if __name__ == '__main__':
    main()
