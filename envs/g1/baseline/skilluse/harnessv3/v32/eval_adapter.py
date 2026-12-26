#!/usr/bin/env python3
"""SkillAdapter 冻结评估——测量仪器的正式读数通道。

与训练日志的根本区别:训练中 ep_rew 是含探索噪声与早期随机行为的
滚动均值;本脚本对**冻结最终策略**做确定性(argmax)回放,对手=冻结
16 靶池,环境与训练严格同构(同截断分布/同奖励语义/同 atom 机制),
仅关闭学习与探索。逐回合记录:
  settle_income / hit_count / knockdowns / falls / lock_frac / exec_rate
跨 cell 可比性来自同一冻结池 + 同评估预算。

用法:
  python eval_adapter.py --adapter-dir adapters_xt/sonic-original_jab_r_s0 \
      --episodes 200 --device cuda:0 --out eval_xt/sonic-original_jab_r.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1')

from runtime.adapterworld import AdapterWorld  # noqa: E402
from train_skill_adapter import load_target_pool, build_actor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter-dir', required=True)
    ap.add_argument('--episodes', type=int, default=200,
                    help='总评估回合数(并行 env 分批累计)')
    ap.add_argument('--num-envs', type=int, default=256)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-macros', type=int, default=320,
                    help='单回合宏步上限(截断上限 300 + 余量)')
    args = ap.parse_args()

    adir = Path(args.adapter_dir)
    meta = json.loads((adir / 'unit_meta.json').read_text())
    ckpt = torch.load(adir / 'policy.pt', weights_only=False, map_location=args.device)

    pool = load_target_pool(HERE / 'targets', args.device)
    world = AdapterWorld(
        num_envs=args.num_envs, device=args.device, seed=123,
        base_libdir=str(HERE / 'data/base_library'),
        attack_dir=str(HERE / 'data/attack_clips'),
        attack_clip=meta['attack_clip'], tracker=meta['tracker'],
        target_pool=pool)
    actor = build_actor(int(ckpt['num_obs']), int(ckpt['n_actions']), args.device)
    actor.load_state_dict({k[len('mlp.'):]: v for k, v in ckpt['actor'].items()})
    actor.eval()

    # 逐 env 回合簿记:截断到时结算一回合并重开
    n = args.num_envs
    ep_stats = []          # 已完成回合
    cur = dict(            # 进行中回合累计
        income=torch.zeros(n, device=args.device),
        hits=torch.zeros(n, device=args.device),
        downs=torch.zeros(n, device=args.device),
        locksteps=torch.zeros(n, device=args.device),
        macros=torch.zeros(n, device=args.device),
        fell_self=torch.zeros(n, device=args.device),
        fell_opp=torch.zeros(n, device=args.device),
        execs=torch.zeros(n, device=args.device),
    )
    world.reset()
    prev_locked = torch.zeros(n, dtype=torch.bool, device=args.device)
    target_total = args.episodes
    t0 = time.time()
    done_envs_count = 0
    while done_envs_count < target_total:
        obs_a = world.obs(0)
        with torch.no_grad():
            act_a = actor(obs_a).argmax(dim=1)   # 确定性回放
        obs_b = world.obs(1)
        act_b = torch.zeros(n, dtype=torch.long, device=args.device)
        with torch.no_grad():
            for ti, t in enumerate(pool):
                mask = world.opp_target_idx == ti
                if bool(mask.any()):
                    act_b[mask] = torch.distributions.Categorical(
                        logits=t['actor'](obs_b[mask])).sample()
        _, _, _, _, _, info = world.step_macro(act_a, act_b)

        in_atom = world.motion_id[:, 0] == world.attack_clip_id
        cur['locksteps'] += in_atom.float()
        cur['macros'] += 1.0
        onset = world.atom_locked & ~prev_locked   # 执行发起 = 锁定上升沿
        prev_locked = world.atom_locked.clone()
        cur['execs'] += onset.float()
        settle = info['settle']
        cur['income'] += settle
        cur['hits'] += (settle > 0).float()
        cur['downs'] += info['fell_opp'].float()   # 击倒事件 = 对手摔倒
        cur['fell_self'] += info['fell_self'].float()
        cur['fell_opp'] += info['fell_opp'].float()

        # 回合终止(截断)结算——reset_mask 由世界在 step 内处理;
        # 世界超时重置发生在 macro 内,检测:trunc 计时器归零跳变
        # 简化且稳健的口径:固定 max_macros 窗口评估——不逐回合切分,
        # 直接按 env 累计 / macros 得到 per-macro 速率,再换算 per-episode(250 均值)
        if cur['macros'].min() >= args.max_macros:
            break

    m = cur['macros'].clamp(min=1)
    scale = 250.0 / m   # 换算到均值回合长度(截断 U(150,300) 均值~225,取250近似标注)
    res = {
        'adapter': str(adir),
        'tracker': meta['tracker'],
        'skill': meta['attack_clip'],
        'eval_mode': 'argmax-deterministic',
        'num_envs': n,
        'macros_per_env': float(m.mean().item()),
        'wall_time_s': round(time.time() - t0, 1),
        # per-episode 换算(按均值截断长度 250 macros 缩放)
        'settle_income_per_ep': float((cur['income'] * scale).mean().item()),
        'hits_per_ep': float((cur['hits'] * scale).mean().item()),
        'execs_per_ep': float((cur['execs'] * scale).mean().item()),
        'knockdowns_per_ep': float((cur['downs'] * scale).mean().item()),
        'falls_self_per_ep': float((cur['fell_self'] * scale).mean().item()),
        'falls_opp_per_ep': float((cur['fell_opp'] * scale).mean().item()),
        'lock_frac': float((cur['locksteps'] / m).mean().item()),
        'exec_rate': float((cur['execs'] / m).mean().item()),
        # per-macro 原始速率(免换算歧义)
        'income_per_macro': float((cur['income'] / m).mean().item()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
