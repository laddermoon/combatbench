"""League Meta 训练:G16 冻结专员执行 + 224 版本 PFSP 对手池。

用法:
  python train_league_meta.py --run-dir runs/league_x/meta \
    --sync-dir runs/league_x/sync --device cuda:0 --final-gen 16

执行侧 skills: sync/gen{final-gen}/seat*.pt(顺序=seat 号)。
对手侧:      gen 1..final-gen 全部真实训练版本(gen0 不入池)。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from league_envs import LeagueCombatVecEnv, load_version_actor  # noqa: E402
from league_sync import save_league_checkpoint  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from train_league_specialist import atomic_torch_save, cpu_state_dict  # noqa: E402


class LeagueMetaVecEnv(LeagueCombatVecEnv):
    """meta 路由:learner 动作=选专员席位,内部翻译成该专员的锚点动作。"""

    skills = None

    def _anchor_bias_for_seat(self, rb: int, seat: int) -> torch.Tensor:
        """robot rb 以 seat 席位角色合成的锚点级动态掩码(skills 执行用)。"""
        locked, cont = self.h.lock_state(rb)
        bias = self.seat_free_bias[seat].unsqueeze(0).expand(self.num_envs, -1).clone()
        self._apply_lock_rows(bias, locked, cont)
        return bias

    def _seat_allows(self):
        """[n_skills, n_anchors] bool:锚点 a 是否在席位 j 角色掩码内(meta 锁定合法集)。"""
        if not hasattr(self, '_seat_allows_cache') or self._seat_allows_cache.shape[0] != len(self.skills):
            rows = []
            for seat in range(len(self.skills)):
                legal = torch.zeros(self.n_choices, dtype=torch.bool, device=self.device)
                legal[torch.as_tensor(list(self.masks[seat]), dtype=torch.long, device=self.device)] = True
                rows.append(legal)
            self._seat_allows_cache = torch.stack(rows)
        return self._seat_allows_cache

    def get_action_mask_bias(self):
        """meta 学习者掩码(规格 §6):
        free → 14 席全合法;locked → { j : cont(cur) ∈ RoleMask_j }。
        攻击/防守原子段锁定 = 唯一拥有者;起身原子段 = 全部席位(C_move ⊂ 所有角色)。
        """
        from dyn_masked_categorical import NEG_INF
        locked, cont = self.h.lock_state(0)
        nskills = len(self.skills) if self.skills is not None else 14
        bias = torch.zeros(self.num_envs, nskills, device=self.device)
        if bool(locked.any()):
            ids = locked.nonzero(as_tuple=False).squeeze(-1)
            cs = cont[ids]
            if bool((cs < 0).any()):
                raise RuntimeError('meta: locked 但 cont=-1——不变量应已在 harness 层拦截')
            allow = self._seat_allows()[:, cs].t()  # [L, nskills] bool
            row = torch.full((len(ids), nskills), float(NEG_INF), device=self.device)
            row[allow] = 0.0
            bias[ids] = row
        free = (~locked).float()
        return bias, free

    def step(self, actions):
        meta = actions.squeeze(-1).long()
        if self.skills is None or len(self.skills) == 0:
            raise RuntimeError('LeagueMetaVecEnv.skills 未装载')
        if bool((meta < 0).any()) or bool((meta >= len(self.skills)).any()):
            raise IndexError(f'meta action 越界: min={int(meta.min())}, max={int(meta.max())}, '
                             f'n_skills={len(self.skills)}')
        obs_a = self._obs_all()
        act_a = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        with torch.no_grad():
            for seat in torch.unique(meta).cpu().tolist():
                sel = (meta == seat).nonzero(as_tuple=False).squeeze(-1)
                # V2:skills 推理必须走动态掩码(规格 §2 三处同一份掩码)
                bias = self._anchor_bias_for_seat(0, seat)
                self.skills[seat].distribution.set_batch_bias(bias[sel])
                td = TensorDict({'policy': obs_a[sel]}, batch_size=[len(sel)])
                act_a[sel] = self.skills[seat](td, stochastic_output=True).squeeze(-1).long()
        return super().step(act_a.unsqueeze(-1).float())


def load_league_skills(sync_dir: str | Path, final_gen: int, n_seats: int,
                       num_obs: int, n_choices: int, device):
    skills = []
    for seat in range(n_seats):
        path = Path(sync_dir) / f'gen{int(final_gen):02d}' / f'seat{seat:02d}.pt'
        if not path.exists():
            raise FileNotFoundError(f'缺少 meta 执行专员: {path}')
        actor, _ = load_version_actor(path, num_obs, n_choices, device)
        skills.append(actor)
    return skills


def make_cfg(n_skills: int, num_steps=16):
    from rslrl_v2.algorithms.ppo import PPO
    from dyn_masked_categorical import DynMaskedCategorical as CategoricalDistribution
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
            'class_name': 'rslrl_v2.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
            'distribution_cfg': {'class_name': CategoricalDistribution, 'n_choices': n_skills},
        },
        'critic': {
            'class_name': 'rslrl_v2.models.mlp_model.MLPModel',
            'hidden_dims': (512, 512),
        },
        'num_steps_per_env': num_steps,
        'save_interval': 100,
        'obs_groups': {'actor': ['policy'], 'critic': ['policy']},
        'multi_gpu': None,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--sync-dir', required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    # meta 奖励权重:V1/V1.1 均为 100/100 对称;留作后续 ablation 旋钮。
    p.add_argument('--meta-w-dealt', type=float, default=100.0)
    p.add_argument('--meta-w-taken', type=float, default=100.0)
    p.add_argument('--total-updates', type=int, default=1000)
    p.add_argument('--final-gen', type=int, default=16)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--trunc-min', type=int, default=150)
    p.add_argument('--trunc-max', type=int, default=300)
    p.add_argument('--theta', type=float, default=0.0287304)
    p.add_argument('--pfsp-p', type=float, default=2.0)
    p.add_argument('--pfsp-eta', type=float, default=0.1)
    p.add_argument('--ledger-decay', type=float, default=0.8)
    p.add_argument('--ledger-n0', type=float, default=4.0)
    p.add_argument('--decay-interval', type=int, default=100)
    return p.parse_args()


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def main():
    args = parse_args()
    masks, n_attack = build_masks()
    n_seats = n_attack + 1
    total = 4 if args.smoke else args.total_updates
    decay_interval = 2 if args.smoke else args.decay_interval

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 显式控制 meta 进程 RNG;PFSP sampler 另用 seed+4111 派生。
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env = LeagueMetaVecEnv(
        num_envs=args.num_envs, device=args.device, seed=args.seed, lib=AMASS_RF,
        masks=masks, agent_id=0, n_attack=n_attack, league_mode='meta',
        theta=args.theta, pfsp_p=args.pfsp_p, pfsp_eta=args.pfsp_eta,
        ledger_n0=args.ledger_n0, meta_final_gen=args.final_gen,
        seed_offset=4111,
        w_dealt=args.meta_w_dealt, w_taken=args.meta_w_taken, w_dist=0.02, d_free=0.7,
        trunc_min=args.trunc_min, trunc_max=args.trunc_max)

    # 执行侧 G(final) 专员与对手侧 224 池独立装载(对象独立,权重同源)。
    env.skills = load_league_skills(args.sync_dir, args.final_gen, n_seats,
                                    env.num_obs, env.n_choices, args.device)
    env.load_gens_through(args.sync_dir, args.final_gen, min_gen=1)
    # 不在此处 hot_swap:训练循环每 decay_interval 边界统一切换;否则会在 0 macro
    # 时立刻关掉首轮空段。首个 hot_swap 发生在 runner.learn 之前,不影响PPO数据一致性。
    print(f'[league-meta] env ready: skills={len(env.skills)} opponent_versions={len(env.version_pool)} '
          f'nenv={args.num_envs} seed={args.seed}', flush=True)

    from rslrl_v2.runners.on_policy_runner import OnPolicyRunner
    runner = OnPolicyRunner(env, make_cfg(len(env.skills)), log_dir=str(run_dir), device=args.device)
    print('[league-meta] runner ready', flush=True)

    tb = SummaryWriter(log_dir=str(run_dir / 'league_tb'), flush_secs=10)
    t0_all = time.time()
    done = 0
    while done < total:
        chunk = min(decay_interval, total - done)
        env.ledger.decay(args.ledger_decay)
        env.hot_swap()
        t0 = time.time()
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
        wall = time.time() - t0
        done += chunk

        ckpt = run_dir / f'u{done:05d}.pt'
        # 100u 边界是本统计窗口段的终点;先关段再取 stats/ledger,避免段统计滞后一个窗口。
        env.close_open_segments()
        infos = {'update': done, 'ledger': env.ledger.state_dict(), 'league_meta': True}
        save_league_checkpoint(runner, ckpt, infos)
        stats = env.pop_stats(wall_time_s=wall, iter_count=chunk)
        stats['update'] = done
        write_json(run_dir / f'u{done:05d}.stats.json', stats)
        tb.add_scalar('league/H_q', stats['H_q_mean'], done)
        tb.add_scalar('league/d_mean', stats['d_mean'], done)
        tb.add_scalar('league/x_hat_mean_def', stats['x_hat_mean_def'], done)
        tb.add_scalar('league/x_hat_mean_att', stats['x_hat_mean_att'], done)
        tb.flush()
        print(f'[league-meta] u{done}/{total}: {wall:.1f}s ({wall / max(chunk, 1):.2f}s/iter) '
              f'Hq={stats["H_q_mean"]:.3f} d={stats["d_mean"]:.3f}', flush=True)

    atomic_torch_save({'actor': runner.alg.actor.state_dict(),
                       'critic': runner.alg.critic.state_dict(),
                       'n_skills': len(env.skills),
                       'league_meta': True,
                       'final_gen': args.final_gen},
                      run_dir / 'final_policy.pt')
    tb.close()
    print(f'[league-meta] DONE in {time.time() - t0_all:.0f}s', flush=True)


if __name__ == '__main__':
    main()
