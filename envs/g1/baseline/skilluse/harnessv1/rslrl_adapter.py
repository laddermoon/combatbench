"""rsl-rl VecEnv 适配器:macro harness + 奖励方案 v1 + 冻结对手轮换。

奖励(REWARD_SCHEME.md):
  R = w_hit*(dmg_dealt - dmg_taken) - w_face*max(0,θ-30°) - w_dist*max(0,d-0.7)
  shaping 在 macro 结束后评估;打击/被击为 5 个控制步的伤害量累积。

对手:同构 MLPModel(含 categorical 分布),确定性(argmax)推理。
gen0 = 随机初始化冻结;每 300 update 训练循环快照学习者 → set_opponent。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from graph_harness import GraphHarness  # noqa: E402

V4 = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v4'
AMASS_RF = __import__('os').environ.get(
    'SKILL_LIB', '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite')


def rank_geometric_sample(logits, ratio=0.5):
    """排名几何采样:丢弃 softmax 原始值,按概率排名赋几何权重 ratio^k。

    rank1=ratio, rank2=ratio^2, ... 归一化后采样。
    熵为状态无关常数(ratio=0.5 时 ~1.39 nats ~ 4 个有效动作)。
    """
    probs = torch.softmax(logits, dim=-1)
    order = probs.argsort(dim=-1, descending=True)      # [B,K] 排名位置
    k = logits.shape[-1]
    w = ratio ** torch.arange(1, k + 1, dtype=torch.float32, device=logits.device)
    w = w / w.sum()
    ranked = torch.zeros_like(probs)
    ranked.scatter_(1, order, w.expand(probs.shape[0], -1))
    return torch.distributions.Categorical(probs=ranked).sample()


class MacroCombatVecEnv:
    """rsl-rl VecEnv 鸭子接口实现。"""

    def __init__(self, num_envs=512, device='cuda:0', seed=0,
                 w_hit=100.0, w_face=0.05, w_dist=0.02, w_fall=50.0, w_fall_opp=10.0,
                 theta_lo=0.5236, theta_hi=1.5708, d_free=0.7, lib=V4, tracker=None):
        self.num_envs = num_envs
        self.device = device
        self.num_actions = 1  # 离散标量动作(n_choices 选 1)——storage 形状 (steps,nenv,1)
        self.h = GraphHarness(num_envs=num_envs, device=device, seed=seed,
                              auto_reset=True, lib=lib,
                              tracker=tracker or __import__('os').environ.get('SKILL_TRACKER', 'supermimic'))
        self.n_choices = self.h.n_anchors
        self.h.reset()
        self.h.reset_macro()
        # 奖励权重
        self.w_hit, self.w_face, self.w_dist, self.w_fall, self.w_fall_opp = w_hit, w_face, w_dist, w_fall, w_fall_opp
        self.theta_lo, self.theta_hi, self.d_free = theta_lo, theta_hi, d_free
        # rsl-rl 接口需要的属性
        self.max_episode_length = 300  # macro 步 = 30s
        self.episode_length_buf = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.cfg = {}
        # 观测维度
        obs = self._obs_all()
        self.num_obs = obs.shape[-1]
        self._obs_cache = obs
        # FSP 对手池:由子类装载(专员=snapshot池/meta=冻结专员池)。
        # 不再内置无掩码随机 sentinel——它曾被算进攻击席位、绕过 FIFO 永久占位,
        # 属于实现层乱加戏。空池期由子类兜底(专员路径首 refresh 必拿到
        # 自己 gen0 快照,meta 路径构造后立即整体装载)。
        self.opp_pool = []
        self.opp_pool_size = 10
        self.opp_assign = torch.zeros(num_envs, dtype=torch.long, device=device)

    def _make_actor(self):
        from rsl_rl.models import MLPModel
        from actor_categorical import CategoricalDistribution
        dummy = TensorDict({'policy': torch.zeros(1, self.num_obs, device=self.device)},
                           batch_size=[1])
        return MLPModel(dummy, {'actor': ['policy']}, 'actor', self.num_actions,
                        hidden_dims=(512, 512),
                        distribution_cfg={'class_name': CategoricalDistribution,
                                          'n_choices': self.n_choices})

    # ---------- 观测 ----------
    def _obs_all(self):
        h = self.h
        return torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)

    def _obs_b(self):
        h = self.h
        return torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)

    def get_observations(self):
        return TensorDict({'policy': self._obs_cache}, batch_size=[self.num_envs])

    # ---------- 对手 ----------
    def _add_opponent(self, state_dict):
        actor = self._make_actor().to(self.device)
        if state_dict is not None:
            actor.load_state_dict(state_dict)
        for p in actor.parameters():
            p.requires_grad_(False)
        actor.eval()
        self.opp_pool.append(actor)
        if len(self.opp_pool) > self.opp_pool_size:
            self.opp_pool.pop(0)  # FIFO 淘汰最老

    def add_opponent(self, state_dict):
        """训练轮换钩子:学习者快照入池。"""
        self._add_opponent(state_dict)

    @torch.no_grad()
    def _opponent_anchors(self):
        """按每 env 分派的对手推理,经各自分布掩码随机采样。

        必须走 actor(td, stochastic_output=True) 让 MaskedCategorical 生效;
        直接取 mlp logits 的裸采样会让非法锚点残留概率质量被抽中
        (实测最终快照非法质量 12-24%,防守者出拳那种)。
        """
        out = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        obs_b = self._obs_b()
        for idx in range(len(self.opp_pool)):
            mask = (self.opp_assign == idx).nonzero(as_tuple=False).squeeze(-1)
            if len(mask) == 0:
                continue
            td = TensorDict({'policy': obs_b[mask]}, batch_size=[len(mask)])
            act = self.opp_pool[idx](td, stochastic_output=True)
            out[mask] = act.squeeze(-1).long()
        return out

    def _reassign_opponents(self, did):
        """episode 结束时重抽对手。默认均匀;子类可覆盖实现加权/角色编排。"""
        self.opp_assign[did] = torch.randint(len(self.opp_pool), (len(did),), device=self.device)

    # ---------- 奖励状态量 ----------
    def _facing_error(self):
        """对手相对方位角(右侧为正)落在豁免带 [theta_lo, theta_hi] 之外的偏离量。

        抱架统一右手在前,正确面向 = 对手在右前方 30°~90°(正右侧)扇区内。
        yaw CCW 为正 ⇒ rel = wrap(ang - ya) 正值为左侧;b = -rel 正值为右侧。
        """
        h = self.h
        xa, ya, _ = h._robot_state('robot_a')
        xb, _, _ = h._robot_state('robot_b')
        dxy = xb - xa
        ang = torch.atan2(dxy[:, 1], dxy[:, 0])
        rel = (ang - ya + torch.pi) % (2 * torch.pi) - torch.pi
        b = -rel
        return (self.theta_lo - b).clamp(min=0) + (b - self.theta_hi).clamp(min=0)

    # ---------- 主接口 ----------
    def step(self, actions):
        act_a = actions.squeeze(-1).long()
        act_b = self._opponent_anchors()
        _obs, _rew_env, done, extras = self.h.macro_step(act_a, act_b)
        self.episode_length_buf += 1

        # ---- 奖励方案 v1 + 倒地惩罚 ----
        dmg_dealt = extras['dmg_dealt']
        dmg_taken = extras['dmg_taken']
        fell_a = extras['fell_a']
        theta = self._facing_error()
        d = self.h.pair_distance()
        p_face = self.w_face * theta
        p_dist = self.w_dist * (d - self.d_free).clamp(min=0)
        p_fall = self.w_fall * fell_a.float() - self.w_fall_opp * extras['fell_b'].float()
        rew = self.w_hit * (dmg_dealt - dmg_taken) - p_face - p_dist - p_fall

        # ---- done / reset ----
        did = done.nonzero(as_tuple=False).squeeze(-1)
        if len(did):
            self.h.reset_envs_macro(did)
            self.episode_length_buf[did] = 0
            self._reassign_opponents(did)

        self._obs_cache = self._obs_all()
        dones = done.clone().float()
        ex = {'time_outs': torch.zeros_like(dones),
              'dmg_dealt': dmg_dealt, 'dmg_taken': dmg_taken,
              'p_face': p_face, 'p_dist': p_dist, 'p_fall': p_fall,
              'fell_a': fell_a.float(), 'fell_b': extras['fell_b'].float()}
        return self.get_observations(), rew, dones, ex

    def reset(self):
        self.h.reset()
        self.h.reset_macro()
        self.episode_length_buf.zero_()
        self._obs_cache = self._obs_all()
        return self.get_observations()
