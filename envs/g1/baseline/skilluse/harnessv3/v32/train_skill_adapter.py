"""v32 阶段 2:SkillAdapter 训练(V32AdapterSpec 实现)。

对手 = 冻结靶子池(16 单元,均匀指派,回合内冻结)——单决策变量标准 RL:
靶子是环境动力学的一部分。靶子推理 = 中立观测(对手视角)→ 压缩锚点索引,
与其训练时结构完全一致。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from runtime.adapterworld import AdapterWorld  # noqa: E402
from runtime.categorical import CategoricalDistribution  # noqa: E402
from runtime.strike import ATTACK_CLIPS  # noqa: E402
from train_target import make_cfg, file_sha256  # noqa: E402

DATA = HERE / 'data'


def build_actor(obs_dim: int, n_actions: int, device: str) -> torch.nn.Module:
    """靶子推理 actor:与 rsl_rl MLPModel(512,512)同构的纯推理网络。"""
    net = torch.nn.Sequential(
        torch.nn.Linear(obs_dim, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 512), torch.nn.ELU(),
        torch.nn.Linear(512, n_actions),
    ).to(device)
    net.eval()
    return net


def load_target_pool(pool_dir: Path, device: str) -> list[dict]:
    """冻结靶子池:tgt_r00..07(stance_id 0)+ tgt_l00..07(stance_id 1)。"""
    pool = []
    for d in sorted(pool_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith('tgt_'):
            continue
        if not (d / 'policy.pt').exists():
            continue  # 训练中的靶子尚未产出——跳过(池快照语义)
        ckpt = torch.load(d / 'policy.pt', weights_only=False, map_location=device)
        stance_id = 0 if d.name.startswith('tgt_r') else 1
        actor = build_actor(int(ckpt['num_obs']), int(ckpt['n_actions']), device)
        # rsl_rl state dict 键带 'mlp.' 前缀,剥掉装入同构 Sequential
        sd = {k[len('mlp.'):]: v for k, v in ckpt['actor'].items()}
        actor.load_state_dict(sd)
        for prm in actor.parameters():
            prm.requires_grad_(False)
        pool.append({'name': d.name, 'actor': actor, 'stance_id': stance_id,
                     'sha256': file_sha256(d / 'policy.pt')})
    if not pool:
        raise RuntimeError(f'靶子池为空: {pool_dir}')
    return pool


def opponent_actions(world: AdapterWorld) -> torch.Tensor:
    """冻结靶子批量推理:按池索引分组,各组独立前向。"""
    n = world.num_envs
    out = torch.zeros(n, dtype=torch.long, device=world.device)
    obs_b = world.obs(1)
    idx = world.opp_target_idx
    with torch.no_grad():
        for ti, t in enumerate(world.target_pool):
            mask = idx == ti
            if not bool(mask.any()):
                continue
            logits = t['actor'](obs_b[mask])
            # 采样而非 argmax:随机策略本身就是冻结单元的身份
            # (argmax 是另一个策略——测量仪器的对手必须是冻结 artifact 本身)
            out[mask] = torch.distributions.Categorical(logits=logits).sample()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attack-clip', required=True, choices=sorted(ATTACK_CLIPS.keys()))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=16)
    ap.add_argument('--num-updates', type=int, default=100)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tracker', default='supermimic')
    ap.add_argument('--pool-dir', default=str(HERE / 'targets'))
    ap.add_argument('--lr', type=float, default=3e-4)
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(args.seed)

    pool = load_target_pool(Path(args.pool_dir), device)
    world = AdapterWorld(
        num_envs=args.num_envs, device=device, seed=args.seed,
        base_libdir=DATA / 'base_library', attack_dir=DATA / 'attack_clips',
        attack_clip=args.attack_clip, tracker=args.tracker, target_pool=pool)

    # ---- VecEnv 薄适配(与靶子训练同一契约) ----
    from runtime.vecenv import make_adapter_vecenv
    venv = make_adapter_vecenv(world, opponent_actions)
    venv.reset()
    cfg = make_cfg(world.n_actions, args.num_steps)
    cfg['algorithm']['learning_rate'] = args.lr

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(venv, cfg, log_dir=str(out_dir / 'rslrl'), device=args.device)
    short = ATTACK_CLIPS[args.attack_clip]['short']
    print(f'[adapter-{short}-s{args.seed}] clips={world.lib.n_clips} '
          f'actions={world.n_actions} envs={args.num_envs} pool={len(pool)}', flush=True)
    runner.learn(num_learning_iterations=args.num_updates)

    # ---- 产物(与靶子同格式,自描述单元) ----
    actor = runner.alg.actor
    torch.save({'actor': {k: v.cpu() for k, v in actor.state_dict().items()},
                'critic': {k: v.cpu() for k, v in runner.alg.critic.state_dict().items()},
                'num_obs': venv.num_obs, 'n_actions': world.n_actions},
               out_dir / 'policy.pt')
    meta = {
        'schema': 'v32.skill_adapter/v1',
        'attack_clip': args.attack_clip,
        'tracker': args.tracker,
        'seed': args.seed,
        'pool': [{'name': t['name'], 'sha256': t['sha256']} for t in pool],
        'n_actions': world.n_actions,
    }
    (out_dir / 'unit_meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f'[adapter-{short}-s{args.seed}] DONE -> {out_dir}/policy.pt', flush=True)


if __name__ == '__main__':
    main()
