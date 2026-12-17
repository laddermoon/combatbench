"""专员训练(benchmark harness 阶段一):train_specialist.py --agent-id i

编排(21 进程并行,快照同步):
  agent 0..19: 攻击专员(各绑定一个攻击 clip),对手 = 70% 防守 + 30% 其他攻击专员
  agent 20:    防守专员(唯一),对手 = 全部攻击专员均匀
所有策略共享 v2 库 656 锚点动作空间,差异仅为合法动作掩码(训练与对手推理均施加)。

用法:
  python train_specialist.py --agent-id 0 --sync-dir runs/spec_v1/sync \
      --run-dir runs/spec_v1/agent0 --device cuda:0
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
from diversity_sync import write_snapshot, scan_others, load_snapshot_actor  # noqa: E402
from specialist_common import build_masks, role_of, role_desc  # noqa: E402

ROTATE_EVERY = 100
TOTAL_UPDATES = 2000
N_AGENTS = None  # 运行时由 build_masks 推导(main 里赋值)
DEFENDER_SEAT = None
P_DEFENDER_FOR_ATTACKER = 0.7


class SpecialistVecEnv(MacroCombatVecEnv):
    """角色掩码 + 角色加权对手分派的 VecEnv。"""

    def __init__(self, *args, masks=None, agent_id=0, n_attack=20, sync_dir=None, **kwargs):
        self.masks = masks
        self.agent_id = agent_id
        self.n_attack = n_attack
        self.sync_dir = sync_dir
        super().__init__(*args, **kwargs)
        # 座位元数据:opp_roles[k] = ('defender'|'attacker'|'random', aid)
        self.opp_roles = [('random', -1)]
        self.opp_versions = [0]

    # ---------- 掩码 actor 工厂 ----------
    def _make_actor(self, legal_indices=None):
        from rsl_rl.models import MLPModel
        from masked_categorical import MaskedCategoricalDistribution
        from actor_categorical import CategoricalDistribution
        dummy = TensorDict({'policy': torch.zeros(1, self.num_obs, device=self.device)},
                           batch_size=[1])
        if legal_indices is None:
            dist = {'class_name': CategoricalDistribution, 'n_choices': self.n_choices}
        else:
            dist = {'class_name': MaskedCategoricalDistribution, 'n_choices': self.n_choices,
                    'legal_indices': legal_indices}
        return MLPModel(dummy, {'actor': ['policy']}, 'actor', self.num_actions,
                        hidden_dims=(512, 512), distribution_cfg=dist)

    def add_opponent(self, state_dict):
        pass  # 多样性语义:对手全部来自他人快照

    # ---------- 角色加权对手分派 ----------
    def _reassign_opponents(self, did):
        if len(did) == 0:
            return
        seats = list(range(len(self.opp_pool)))
        defender_seats = [k for k in seats if self.opp_roles[k][0] == 'defender']
        attacker_seats = [k for k in seats
                          if self.opp_roles[k][0] in ('attacker', 'random')
                          and self.opp_roles[k][1] != self.agent_id]
        out = torch.zeros(len(did), dtype=torch.long)
        if self.my_role == 'defender':
            pool = attacker_seats or seats
            idx = torch.randint(len(pool), (len(did),))
            out = torch.as_tensor(pool, dtype=torch.long)[idx]
        else:
            use_def = torch.rand(len(did)) < P_DEFENDER_FOR_ATTACKER
            for flag, pool in ((True, defender_seats), (False, attacker_seats)):
                sel = (use_def if flag else ~use_def).nonzero(as_tuple=False).squeeze(-1)
                if len(sel) == 0:
                    continue
                eff = pool or attacker_seats or defender_seats or seats
                idx = torch.randint(len(eff), (len(sel),))
                out[sel] = torch.as_tensor(eff, dtype=torch.long)[idx]
        self.opp_assign[did] = out.to(self.device)

    @property
    def my_role(self):
        return role_of(self.agent_id, self.n_attack)

    # ---------- 快照热加载 ----------
    def refresh_opponents(self):
        if self.sync_dir is None:
            return []
        metas = scan_others(self.sync_dir, self.agent_id, N_AGENTS)
        loaded = []
        for aid, meta in sorted(metas.items()):
            ver = meta['update']
            seat = next((k for k, (r, a) in enumerate(self.opp_roles) if a == aid), None)
            if seat is not None and self.opp_versions[seat] >= ver:
                continue
            legal = self.masks[aid]
            factory = lambda legal=legal: self._make_actor(legal)  # noqa: B023
            actor, u = load_snapshot_actor(self.sync_dir, meta, factory, self.device)
            r = role_of(aid, self.n_attack)
            if seat is None:
                self.opp_pool.append(actor)
                self.opp_roles.append((r, aid))
                self.opp_versions.append(u)
            else:
                self.opp_pool[seat] = actor
                self.opp_roles[seat] = (r, aid)
                self.opp_versions[seat] = u
            loaded.append((aid, u))
        self.opp_assign = self.opp_assign % max(len(self.opp_pool), 1)
        return loaded


def make_cfg(legal_indices, num_steps=8, n_choices=656):
    from rsl_rl.algorithms.ppo import PPO
    from masked_categorical import MaskedCategoricalDistribution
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
            'distribution_cfg': {'class_name': MaskedCategoricalDistribution,
                                 'n_choices': n_choices, 'legal_indices': list(legal_indices)},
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
    p.add_argument('--sync-dir', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--total-updates', type=int, default=TOTAL_UPDATES)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume-from', default=None, help='rsl-rl model_XXX.pt checkpoint for exact optimizer-state resume')
    p.add_argument('--w-dist', type=float, default=None)
    p.add_argument('--d-free', type=float, default=None)
    args = p.parse_args()

    masks, n_attack = build_masks()
    global N_AGENTS, DEFENDER_SEAT
    N_AGENTS = n_attack + 1
    DEFENDER_SEAT = n_attack
    assert 0 <= args.agent_id <= n_attack, f'agent-id ∈ [0,{n_attack}]'
    role = role_desc(args.agent_id, n_attack)
    legal = masks[args.agent_id]

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)

    seed = args.seed + args.agent_id * 101
    # 角色相关奖励:防守专员收紧交战距离(后退避税数学上不成立),攻击专员保持默认
    is_defender = args.agent_id == n_attack
    w_dist = args.w_dist if args.w_dist is not None else (0.2 if is_defender else 0.02)
    d_free = args.d_free if args.d_free is not None else (0.7 if is_defender else 0.7)
    env = SpecialistVecEnv(num_envs=args.num_envs, device=args.device, seed=seed, lib=AMASS_RF,
                           masks=masks, agent_id=args.agent_id, n_attack=n_attack,
                           sync_dir=sync_dir, w_dist=w_dist, d_free=d_free)
    print(f'[spec{args.agent_id}|{role}] env ready: legal={len(legal)} nenv={args.num_envs}',
          flush=True)

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg(legal, n_choices=env.n_choices)
    runner = OnPolicyRunner(env, cfg, log_dir=str(run_dir), device=args.device)
    print(f'[spec{args.agent_id}|{role}] runner ready', flush=True)

    rotate_every = 2 if args.smoke else ROTATE_EVERY
    total = 4 if args.smoke else args.total_updates
    done_updates = 0
    gen = 0
    if args.resume_from:
        runner.load(args.resume_from, map_location=args.device)
        done_updates = int(runner.current_learning_iteration)
        gen = done_updates // rotate_every
        print(f'[spec{args.agent_id}|{role}] resumed {args.resume_from} at u{done_updates}', flush=True)
    else:
        sd0 = {k: v.detach().cpu().clone() for k, v in runner.alg._raw_actor.state_dict().items()}
        write_snapshot(sync_dir, args.agent_id, 0, 0, sd0)

    t0 = time.time()
    while done_updates < total:
        loaded = env.refresh_opponents()
        if loaded:
            print(f'[spec{args.agent_id}|{role}] u{done_updates}: loaded {loaded}', flush=True)
        chunk = min(rotate_every, total - done_updates)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
        done_updates += chunk
        gen += 1
        sd = {k: v.detach().cpu().clone() for k, v in runner.alg._raw_actor.state_dict().items()}
        write_snapshot(sync_dir, args.agent_id, gen, done_updates, sd)
        torch.save({'gen': gen, 'update': done_updates, 'actor': sd, 'role': role},
                   run_dir / f'gen{gen:03d}_u{done_updates}.pt')
        print(f'[spec{args.agent_id}|{role}] gen{gen} shared at u{done_updates} '
              f'({time.time()-t0:.0f}s)', flush=True)
        if args.smoke:
            break
    torch.save({'actor': runner.alg.actor.state_dict(), 'critic': runner.alg.critic.state_dict(),
                'role': role, 'agent_id': args.agent_id, 'legal_indices': legal},
               run_dir / 'final_policy.pt')
    print(f'[spec{args.agent_id}|{role}] DONE in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
