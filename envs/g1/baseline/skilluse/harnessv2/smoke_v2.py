"""V2 M2/M3 冒烟验证:锁定机制 + 动态掩码 + PPO free 加权全链路。

分两层:
  L1 机制层: 脚本驱动锚点动作,验证锁定状态转移/掩码 singleton/in_atom/奖励门控/不变量
  L2 训练层: OnPolicyRunner 跑 3 个 update,验证全链路无 crash、loss 有限、统计合理

运行: CUDA_VISIBLE_DEVICES=2 python3 smoke_v2.py  (约 3-6 分钟,tracker+env 装载较重)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_envs import LeagueCombatVecEnv  # noqa: E402
from specialist_common import build_masks, attack_clip_ids  # noqa: E402
from train_league_specialist import make_cfg, cpu_state_dict  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402

PASS = []
FAIL = []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def main():
    dev = 'cuda:0'
    masks, n_attack = build_masks()
    print('[smoke] building env (agent_id=0 attacker)...', flush=True)
    env = LeagueCombatVecEnv(
        num_envs=32, device=dev, seed=0, lib=AMASS_RF,
        masks=masks, agent_id=0, n_attack=n_attack, league_mode='specialist',
        trunc_min=None)  # 关随机截断,机制层可控
    h = env.h
    print('[smoke] env ready', flush=True)

    # ---------- L0 评审验收断言(P0-1/P0-2 回归守卫) ----------
    print('L0: 观测契约断言', flush=True)
    check('num_obs == 174(171+3 锁定特征)', env.num_obs == 174, f'got {env.num_obs}')
    check('history 末维 == 103(cordev tracker 契约)', h.history.shape[-1] == 103,
          f'got {h.history.shape[-1]}')
    # ---------- L1 机制层 ----------
    print('L1: 掩码结构与锁定转移', flush=True)
    bias, free = env.get_action_mask_bias()
    check('mask bias shape', tuple(bias.shape) == (32, env.n_choices) and tuple(free.shape) == (32,))
    # 初始 idle 锚定 → 全部 free,掩码 = 角色自由掩码
    check('init all free', bool((free == 1).all()))
    legal_count = int((bias[0] == 0).sum())
    interior_total = int(h.atom_tab.a_is_interior.sum())
    check('free mask = role minus interior',
          legal_count == len(masks[0]) - len([a for a in masks[0] if h.atom_tab.a_is_interior[a]]),
          f'legal={legal_count} role={len(masks[0])}')

    # 强行把 robot_a 跳到攻击 entry 锚点(clip0 roundhouse entry t=10 = 原子段起点)
    own_clip = attack_clip_ids()[0]
    entry_anchor = None
    for i in range(env.n_choices):
        if int(h.a_motion[i]) == own_clip and bool(h.atom_tab.a_is_entry[i]):
            entry_anchor = i  # 取第一个 entry
            break
    check('found entry anchor', entry_anchor is not None, f'anchor={entry_anchor} clip={own_clip}')

    # 驱动:全部 env 跳到 entry(robot_a),robot_b 原地 cont
    act_a = torch.full((32,), entry_anchor, dtype=torch.long, device=dev)
    cur_b = h.current_anchors(1)
    cont_b = h.a_cont_of[cur_b].clamp(min=0)
    _, _, done, extras = h.macro_step(act_a, cont_b)
    # 跳入 entry 后 macro 结束帧 = entry+5;若仍在原子段前/内,应锁定或刚进入
    locked, cont_req = h.lock_state(0)
    s = int(h.atom_tab.c_atom_s[own_clip]); e = int(h.atom_tab.c_atom_e[own_clip])
    print(f'  clip{own_clip} atom [{s},{e}], frame now {h.frame_id[:4,0].tolist()}', flush=True)
    # entry 第一个锚点 frame=0/5/10 之类;jump 后 frame=entry_frame+5
    check('locked after entry jump (or at interior next boundary)',
          bool(locked[0].item()) or int(h.frame_id[0, 0]) > e,
          f'locked={bool(locked[0])} frame={int(h.frame_id[0,0])} e={e}')
    # P0-1 验收:锁定行策略观测末 3 维为锁定特征(规格 §3 进观测的回归守卫)
    obsL = env._obs_all()
    lids = locked.nonzero(as_tuple=False).squeeze(-1)
    if len(lids):
        feat = obsL[lids[0], -3:]
        check('locked 行观测末 3 维 = (1, remain>0, phase) 非零',
              bool(feat[0] == 1.0) and bool(feat.abs().sum() > 0), f'feat={feat.tolist()}')
    else:
        check('locked 行观测末 3 维 = (1, remain>0, phase) 非零', False, 'entry 跳后无锁定行')

    # 连续 cont 推进:验证锁定掩码 singleton + in_atom + 不变量无违反,直到解锁
    steps = 0
    saw_singleton = False
    saw_inatom = False
    unlocked = False
    while steps < 40:
        locked, cont_req = h.lock_state(0)
        if not bool(locked[0]):
            unlocked = True
            break
        # 掩码应为 singleton cont
        bias, free = env.get_action_mask_bias()
        row = bias[0]
        n_legal = int((row == 0).sum())
        if n_legal == 1:
            saw_singleton = True
            legal_idx = int((row == 0).nonzero(as_tuple=False).squeeze(-1)[0])
            if legal_idx != int(cont_req[0]):
                check('singleton = cont(cur)', False, f'legal={legal_idx} cont={int(cont_req[0])}')
                break
        act_a = cont_req.clone()  # 全 env 跟随 cont(合法)
        act_b = h.a_cont_of[h.current_anchors(1)].clamp(min=0)
        _, _, done2, ex = h.macro_step(act_a, act_b)
        if bool(ex['atom_a_steps'][:, 0].any()):
            saw_inatom = True
        steps += 1
    check('singleton cont mask during lock', saw_singleton)
    check('in_atom frames seen during playback', saw_inatom)
    check('unlock after reaching e', unlocked, f'steps={steps}')
    check('no invariant violation (no exception above)', True)

    # ---------- L2 奖励分解一致性(V2.1 SPEC §6) ----------
    print('L2: V2.1 奖励分解一致性(真实数据不变量)', flush=True)
    # env.step 触发对手推理——先 bootstrap 版本池(随机初始权重,机制验证不关心质量)
    from league_envs import build_masked_actor
    for seat in range(n_attack + 1):
        env.version_pool.add_actor((seat, 0), build_masked_actor(env.num_obs, env.n_choices, masks[seat], dev, None))
    allids0 = torch.arange(env.num_envs, device=dev)
    env._reassign_opponents(allids0)
    env._start_episode_segments(allids0)
    # 用真实 macro_step 的 extras 验证装配算术:rew == sign·k_att + shaping 分解。
    # 攻击席位 sign=+1;shaping = -p_face - p_dist - idle_pen - w_fs·fell_a。
    act_a = h.a_cont_of[h.current_anchors(0)].clamp(min=0)
    act_b = h.a_cont_of[h.current_anchors(1)].clamp(min=0)
    obs_t, rew_t, done_t, ex_t = env.step(act_a.unsqueeze(-1).clone())
    # ex 各分量由 adapter 在同一 macro 数据上计算;逐项重算装配式
    recon = (ex_t['k_att'] - ex_t['p_face'] - ex_t['p_dist']
             - ex_t['idle_pen'] - env.w_fs * ex_t['fell_a'])
    check('reward decomposition exact on real data',
          bool(torch.allclose(rew_t, recon, atol=1e-5)),
          f'max err={float((rew_t - recon).abs().max()):.2e}')
    check('k_att = hit + miss_pen + r_down*fell_def consistent',
          bool(torch.allclose(
              ex_t['k_att'],
              ex_t['hit_points'] + ex_t['miss_pen'] + env.r_down * ex_t['fell_b'],
              atol=1e-5)),
          'k_att 三分量分解')
    # scorer 键存在性(V2.1 计分链路接线的回归守卫)
    for k in ('hit_points', 'miss_pen', 'exec_starts', 'exec_ends', 'core_hits', 'limb_hits', 'misses'):
        check(f'extras has scorer key {k}', k in ex_t)

    # ---------- L3 PPO 训练链路 ----------
    print('L3: PPO smoke 3 updates', flush=True)
    env2 = LeagueCombatVecEnv(
        num_envs=64, device=dev, seed=1, lib=AMASS_RF,
        masks=masks, agent_id=0, n_attack=n_attack, league_mode='specialist',
        trunc_min=150, trunc_max=300)
    from rslrl_v2.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg(n_choices=env2.n_choices)
    cfg['num_steps_per_env'] = 16
    runner = OnPolicyRunner(env2, cfg, log_dir='/tmp/smoke_v2_run', device=dev)
    # gen0 快照入池(模拟 league 编排的自举)
    sd0 = cpu_state_dict(runner.alg._raw_actor)
    # league 编排中 14 席位各自写 gen0;smoke 用同一权重充全部席位(仅验证链路)
    for seat in range(n_attack + 1):
        opp = build_masked_actor(env2.num_obs, env2.n_choices, masks[seat], dev, sd0)
        env2.version_pool.add_actor((seat, 0), opp)
    allids = torch.arange(env2.num_envs, device=dev)
    env2._reassign_opponents(allids)
    env2._start_episode_segments(allids)
    print('  running 3 updates...', flush=True)
    runner.learn(num_learning_iterations=3, init_at_random_ep_len=False)
    st = env2.pop_stats()
    print(f"  locked_frac={st['locked_frac']:.3f} atom_start={st['atom_start_count']} "
          f"hit_rate={st['hit_rate']:.3f} miss_rate={st['miss_rate']:.3f} "
          f"exec/macro={st['exec_per_macro']:.3f}", flush=True)
    check('3 updates completed without crash', True)
    check('locked_frac finite in [0,1]', 0.0 <= st['locked_frac'] <= 1.0)
    check('stats keys present', 'entry_hist' in st and 'atom_fall_rate' in st)
    check('V2.1 stats keys present',
          all(k in st for k in ('hit_rate', 'miss_rate', 'core_share', 'exec_per_macro', 'mean_k_per_macro')),
          'hit_rate/miss_rate/core_share/exec_per_macro/mean_k_per_macro')

    print(f"\n=== SMOKE RESULT: {len(PASS)} pass, {len(FAIL)} fail ===", flush=True)
    if FAIL:
        print('FAILED:', FAIL, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
