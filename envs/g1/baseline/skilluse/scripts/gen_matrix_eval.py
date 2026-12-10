"""代际 payoff 矩阵:v1 全部 gen 快照循环对战,判单调进化 vs 循环克制。

M[i,j] = gen_i 持 robot_a 对 gen_j 持 robot_b 的净伤害(dealt-taken,64envs均值)。
正对角线应为~0;若 i 排名严格随代际单调 → 单向演进;若出现循环(i>j>k>i)→ 非传递。
输出: runs/.../gen_matrix.npz + stdout 汇总
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

RUN = HERE / 'runs/rslrl_v4_nocap_1210_180646'
NENV = 64
STEPS = 300


def load_actor(env, path, dev):
    actor = env._make_actor().to(dev)
    sd = torch.load(path, map_location=dev, weights_only=False)
    actor.load_state_dict(sd.get('actor', sd.get('actor_state_dict', sd)))
    actor.eval()
    return actor


def play(env, actor_a, actor_b, dev):
    """一局 300 macro 步,返回 (净伤害, dealt, taken) 每 env 向量。"""
    nenv = env.num_envs
    env.reset()
    dealt = torch.zeros(nenv, device=dev)
    taken = torch.zeros(nenv, device=dev)
    with torch.no_grad():
        for _ in range(STEPS):
            obs_a = torch.cat((env.h._last_obs['actor_a'], env.h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((env.h._last_obs['actor_b'], env.h.cat_onehot_macro(1)), dim=-1)
            a = actor_a(TensorDict({'policy': obs_a}, batch_size=[nenv])).squeeze(-1).long()
            b = actor_b(TensorDict({'policy': obs_b}, batch_size=[nenv])).squeeze(-1).long()
            _, _, done, ex = env.h.macro_step(a, b)
            dealt += ex['dmg_dealt']
            taken += ex['dmg_taken']
            did = done.nonzero(as_tuple=False).squeeze(-1)
            if len(did):
                env.h.reset_envs_macro(did)
    return dealt - taken, dealt, taken


def main():
    dev = 'cuda:0'
    gens = sorted(RUN.glob('opponent_gen*.pt'))
    names = [re.search(r'gen(\d+)', p.name).group(1) for p in gens]
    n = len(gens)
    print(f'{n} 代快照: gen{names[0]}..gen{names[-1]}')

    from rslrl_adapter import MacroCombatVecEnv
    env = MacroCombatVecEnv(num_envs=NENV, device=dev, seed=0)
    actors = [load_actor(env, p, dev) for p in gens]

    M = np.zeros((n, n))       # 净伤害
    D = np.zeros((n, n))       # dealt
    T = np.zeros((n, n))       # taken
    W = np.zeros((n, n))       # 胜率(env 比例 dealt>taken)
    t0 = time.time()
    for i in range(n):
        for j in range(n):
            net, dealt, taken = play(env, actors[i], actors[j], dev)
            M[i, j] = net.mean().item()
            D[i, j] = dealt.mean().item()
            T[i, j] = taken.mean().item()
            W[i, j] = (net > 0).float().mean().item()
        print(f'[{time.time()-t0:.0f}s] gen{names[i]} 行完成: 场均净伤害 {M[i].mean():+.3f}', flush=True)

    np.savez(RUN / 'gen_matrix.npz', M=M, D=D, T=T, W=W, names=names)
    print(f'完成 {time.time()-t0:.0f}s -> {RUN}/gen_matrix.npz')


if __name__ == '__main__':
    main()
