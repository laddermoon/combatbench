"""M5 验证:评估链路(league_calib/league_ref_eval)动态掩码端到端。

合成随机权重版本文件,小规模驱动评估回路,验证:
  - 评估推理全程动态掩码注入无 crash
  - locked 期评估动作 == cont(不变量在评估路径同样成立)
  - interior 锚点从未被评估策略选择
"""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

PASS, FAIL = [], []

def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

def main():
    dev = 'cuda:0'
    from graph_harness import GraphHarness
    from league_envs import harness_seat_bias
    from league_calib import eval_one_seat, act_sample
    from league_envs import load_version_actor, build_masked_actor
    from specialist_common import build_masks
    from rslrl_adapter import AMASS_RF

    masks, n_attack = build_masks()
    nenv, macros = 16, 40
    h = GraphHarness(num_envs=nenv, device=dev, auto_reset=True, lib=AMASS_RF, tracker='supermimic')
    h.reset(); h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats + 3  # +3 锁定特征

    # 合成随机权重 actor(版本文件格式: actor/legal_indices)
    rng = torch.Generator().manual_seed(0)
    dummy_sd = build_masked_actor(num_obs, h.n_anchors, masks[0], dev, None).state_dict()
    actors = {}
    tmp = Path('/tmp/m5_fake_spec'); tmp.mkdir(exist_ok=True)
    for seat in range(n_attack + 1):
        sd = {k: v + 0.05 * torch.randn(v.shape, generator=rng).to(v.device) for k, v in dummy_sd.items()}
        path = tmp / f'seat{seat}.pt'
        torch.save({'actor': sd, 'legal_indices': sorted(masks[seat])}, path)
        actors[seat], _ = load_version_actor(path, num_obs, h.n_anchors, dev)
    check('synthetic version files load', len(actors) == n_attack + 1)

    # --- calib 路径: 攻击席位 vs 防守 ---
    print('eval_one_seat (calib path)...', flush=True)
    res = eval_one_seat(h, actors[0], actors[n_attack], 0, nenv, macros, dev,
                        atk_role=masks[0], def_role=masks[n_attack])
    check('calib eval completes', 'mean_dealt_per_env300' in res,
          f"dealt={res['mean_dealt_per_env300']:.2f} eps={len(res['episodes'])}")

    # --- ref_eval defender 路径 ---
    print('eval_defender_vs_elite_attackers (ref_eval path)...', flush=True)
    from league_ref_eval import eval_defender_vs_elite_attackers
    attackers = [actors[s] for s in range(n_attack)]
    res2 = eval_defender_vs_elite_attackers(
        h, actors[n_attack], attackers, nenv, macros, dev,
        np.random.default_rng(0), def_role=masks[n_attack],
        atk_roles=[masks[s] for s in range(n_attack)])
    check('ref_eval defender path completes', 'mean_taken_per_env300' in res2,
          f"taken={res2['mean_taken_per_env300']:.2f} eps={res2['episode_count']}")

    # --- 掩码不变量抽查: 手工驱动 30 宏步,记录动作合法性 ---
    print('invariant probe...', flush=True)
    h.reset(); h.reset_macro()
    interior = h.atom_tab.a_is_interior
    interior_picked = 0
    lock_violations = 0
    for step in range(30):
        bias = harness_seat_bias(h, 0, masks[0], nenv, dev)
        acts = act_sample(actors[0], torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0), h._lock_obs_features(0)), dim=-1), bias)
        locked, cont = h.lock_state(0)
        if bool(locked.any()):
            ids = locked.nonzero(as_tuple=False).squeeze(-1)
            lock_violations += int((acts[ids] != cont[ids]).sum())
        # interior 仅对 free 行是非法跳转目标;locked 行的 cont 本来就指向 interior(合法续播)
        free_ids = (~locked).nonzero(as_tuple=False).squeeze(-1)
        if len(free_ids):
            interior_picked += int(interior[acts[free_ids]].sum())
        # robot_b 按防守角色动态掩码采样(与真实评估一致),测试脚本自身不泄漏
        bias_b = harness_seat_bias(h, 1, masks[n_attack], nenv, dev)
        act_b = act_sample(actors[n_attack],
                           torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1), h._lock_obs_features(1)), dim=-1), bias_b)
        h.macro_step(acts, act_b)
    check('no interior anchor picked in eval inference', interior_picked == 0, f'count={interior_picked}')
    check('locked rows output cont exactly', lock_violations == 0, f'violations={lock_violations}')

    print(f"\n=== M5 RESULT: {len(PASS)} pass, {len(FAIL)} fail ===", flush=True)
    if FAIL:
        print('FAILED:', FAIL); sys.exit(1)

if __name__ == '__main__':
    main()
