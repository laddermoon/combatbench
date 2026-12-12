"""元控制器训练(train_meta.py)。

在 4 个冻结风格策略之上训练 4 选 1 元策略:
- 决策步 = COMMIT 个 macro 步(默认 5,即 0.5s 强制连贯窗口)
- 窗口内由被选风格的 actor 出锚点动作;奖励 = 窗口内 combat 奖励之和(v4 方案)
- 对手 = 4 个风格之一,每局随机固定(连贯对手)
- PPO 的 episode 语义:300 macros / COMMIT = 60 个决策步

用法:
  python train_meta.py --div-root runs/div4_v1 --run-dir runs/meta_v1 --device cuda:0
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
from graph_harness import GraphHarness  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402
from diversity_metrics import load_actor_ckpt  # noqa: E402

COMMIT = 5          # 决策窗口(macro 步)
EPISODE_MACROS = 300


class MetaCombatVecEnv:
    """元控制器 VecEnv:动作 ∈ {0..3} 选风格,决策步长 COMMIT macros。"""

    def __init__(self, num_envs=1024, device='cuda:0', seed=0,
                 style_ckpts=None, commit=COMMIT, lib=AMASS_RF,
                 w_hit=100.0, w_face=0.05, w_dist=0.02, w_fall=50.0, w_fall_opp=10.0,
                 theta_free=1.0472, d_free=0.7):
        self.num_envs = num_envs
        self.device = device
        self.commit = commit
        self.num_actions = 1  # 离散标量(4 选 1)
        self.n_choices = 4
        self.h = GraphHarness(num_envs=num_envs, device=device, seed=seed,
                              auto_reset=True, lib=lib)
        self.h.reset()
        self.h.reset_macro()
        n_anchors = self.h.n_anchors

        # 冻结风格 x4(既是被执行体也是对手池)
        obs_dim = self._obs_a().shape[-1]
        self.num_obs = obs_dim
        self.styles = [load_actor_ckpt(p, obs_dim, n_anchors, device) for p in style_ckpts]
        # 每 env 对手风格分派,episode 内固定
        self.opp_assign = torch.randint(4, (num_envs,), device=device)

        self.w_hit, self.w_face, self.w_dist = w_hit, w_face, w_dist
        self.w_fall, self.w_fall_opp = w_fall, w_fall_opp
        self.theta_free, self.d_free = theta_free, d_free
        self.max_episode_length = EPISODE_MACROS // commit  # 60 决策步
        self.episode_length_buf = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.cfg = {}
        self._obs_cache = self._obs_a()

    # ---------- 观测 ----------
    def _obs_a(self):
        return torch.cat((self.h._last_obs['actor_a'], self.h.cat_onehot_macro(0)), dim=-1)

    def _obs_b(self):
        return torch.cat((self.h._last_obs['actor_b'], self.h.cat_onehot_macro(1)), dim=-1)

    def get_observations(self):
        return TensorDict({'policy': self._obs_cache}, batch_size=[self.num_envs])

    # ---------- 风格推理 ----------
    @torch.no_grad()
    def _style_anchors(self, sel, obs):
        """按每 env 选择的风格推理锚点动作(分组批量)。"""
        out = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        for k in range(4):
            mask = (sel == k).nonzero(as_tuple=False).squeeze(-1)
            if len(mask) == 0:
                continue
            actor = self.styles[k]
            logits = actor.mlp(actor.obs_normalizer(obs[mask]))
            out[mask] = torch.distributions.Categorical(logits=logits).sample()
        return out

    def _facing_error(self):
        h = self.h
        xa, ya, _ = h._robot_state('robot_a')
        xb, _, _ = h._robot_state('robot_b')
        dxy = xb - xa
        ang = torch.atan2(dxy[:, 1], dxy[:, 0])
        diff = (ya - ang + torch.pi) % (2 * torch.pi) - torch.pi
        return diff.abs()

    # ---------- 主接口 ----------
    def step(self, actions):
        sel = actions.squeeze(-1).long()  # [nenv] ∈ {0..3},窗口内固定
        dev = self.device
        rew_sum = torch.zeros(self.num_envs, device=dev)
        done_any = torch.zeros(self.num_envs, device=dev)
        dmg_d_sum = torch.zeros(self.num_envs, device=dev)
        dmg_t_sum = torch.zeros(self.num_envs, device=dev)
        timeouts = torch.zeros(self.num_envs, device=dev)

        for _ in range(self.commit):
            obs_a = self._obs_a()
            act_a = self._style_anchors(sel, obs_a)
            act_b = self._style_anchors(self.opp_assign, self._obs_b())
            _, _, done, ex = self.h.macro_step(act_a, act_b)
            self.episode_length_buf += 1  # 注意:按 macro 计,reset 时清零

            dmg_d_sum += ex['dmg_dealt']
            dmg_t_sum += ex['dmg_taken']
            theta = self._facing_error()
            d = self.h.pair_distance()
            p_face = self.w_face * (theta - self.theta_free).clamp(min=0)
            p_dist = self.w_dist * (d - self.d_free).clamp(min=0)
            p_fall = self.w_fall * ex['fell_a'].float() - self.w_fall_opp * ex['fell_b'].float()
            rew_sum += self.w_hit * (ex['dmg_dealt'] - ex['dmg_taken']) - p_face - p_dist - p_fall

            did = done.nonzero(as_tuple=False).squeeze(-1)
            if len(did):
                done_any[did] = 1.0
                timeouts[did] = 1.0  # 无 KO 终止,done 即超时
                self.h.reset_envs_macro(did)
                self.episode_length_buf[did] = 0
                self.opp_assign[did] = torch.randint(4, (len(did),), device=dev)

        self._obs_cache = self._obs_a()
        ex_out = {'time_outs': timeouts,
                  'dmg_dealt': dmg_d_sum, 'dmg_taken': dmg_t_sum}
        return self.get_observations(), rew_sum, done_any, ex_out

    def reset(self):
        self.h.reset()
        self.h.reset_macro()
        self.episode_length_buf.zero_()
        self.opp_assign = torch.randint(4, (self.num_envs,), device=self.device)
        self._obs_cache = self._obs_a()
        return self.get_observations()


def make_cfg(num_steps=8):
    from rsl_rl.algorithms.ppo import PPO
    from actor_categorical import CategoricalDistribution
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
            'distribution_cfg': {'class_name': CategoricalDistribution, 'n_choices': 4},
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
    p.add_argument('--div-root', required=True, help='多样性 run 根目录(含 agent*/final_policy.pt)')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--total-updates', type=int, default=1500)
    p.add_argument('--commit', type=int, default=COMMIT)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()

    div_root = Path(args.div_root)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpts = [str(div_root / f'agent{i}' / 'final_policy.pt') for i in range(4)]

    env = MetaCombatVecEnv(num_envs=args.num_envs, device=args.device, seed=args.seed,
                           style_ckpts=ckpts, commit=args.commit)
    print(f'[meta] env ready: obs_dim={env.num_obs} nenv={args.num_envs} commit={args.commit}', flush=True)

    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    cfg = make_cfg()
    runner = OnPolicyRunner(env, cfg, log_dir=str(run_dir), device=args.device)
    print('[meta] runner ready', flush=True)

    total = 3 if args.smoke else args.total_updates
    t0 = time.time()
    runner.learn(num_learning_iterations=total, init_at_random_ep_len=False)
    torch.save({'actor': runner.alg.actor.state_dict(), 'critic': runner.alg.critic.state_dict(),
                'commit': args.commit, 'div_root': str(div_root)},
               run_dir / 'meta_final.pt')
    print(f'[meta] DONE in {time.time()-t0:.0f}s -> {run_dir}/meta_final.pt', flush=True)


if __name__ == '__main__':
    main()
