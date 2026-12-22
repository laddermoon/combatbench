"""rsl-rl VecEnv 适配器:macro harness + V2.1 打击计分制奖励 + 冻结对手轮换。

V2.1(SPEC_V2_1 §5/§6):
  - 奖励在 league_envs._assemble_reward 装配:r = sign·K + shaping,
    K = 打击命中计分(命中 +1/+3、未命中 -1)+ R_down×防守者倒地;sign 按席位角色 ±1;
  - 防守者倒地 = 真终止(time_outs=0 不 bootstrap);攻击者倒地不终止,仅 w_fs 弱惩罚;
  - V2.2.2 连续回合:倒地不终止,原地站立重置;唯一终止 = 随机截断/timeout,bootstrap 处处一致;
  - KO/HP 制已删除(combat_damage sensor 仍在,仅作物理观察量,不进奖励)。

对手:league 版本池掩码 actor,经 version_pool.infer(mask_bias=...) 推理(三处掩码一致)。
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
                 w_dealt=None, w_taken=None,
                 theta_lo=0.5236, theta_hi=1.5708, d_free=0.7, lib=V4, tracker=None,
                 trunc_min: int | None = None, trunc_max: int | None = None,
                 defender_rb=None):
        self.num_envs = num_envs
        self.device = device
        self.num_actions = 1  # 离散标量动作(n_choices 选 1)——storage 形状 (steps,nenv,1)
        self.h = GraphHarness(num_envs=num_envs, device=device, seed=seed,
                              auto_reset=True, lib=lib,
                              tracker=tracker or __import__('os').environ.get('SKILL_TRACKER', 'supermimic'),
                              defender_rb=defender_rb)
        self.n_choices = self.h.n_anchors
        self.h.reset()
        self.h.reset_macro()
        # 奖励权重。w_dealt/w_taken 缺省时回退到旧版对称 w_hit,保证旧入口默认行为不变。
        self.w_hit = w_hit
        self.w_dealt = w_hit if w_dealt is None else w_dealt
        self.w_taken = w_hit if w_taken is None else w_taken
        self.w_face, self.w_dist, self.w_fall, self.w_fall_opp = w_face, w_dist, w_fall, w_fall_opp
        self.theta_lo, self.theta_hi, self.d_free = theta_lo, theta_hi, d_free
        # rsl-rl 接口需要的属性
        self.max_episode_length = 300  # macro 步 = 30s
        self.episode_length_buf = torch.zeros(num_envs, device=device, dtype=torch.long)
        # 随机截断(仅训练):T ~ U{trunc_min..trunc_max},None 关闭保持旧行为。
        self.trunc_min = trunc_min
        self.trunc_max = self.max_episode_length if trunc_max is None else trunc_max
        if self.trunc_min is not None:
            if not (1 <= int(self.trunc_min) <= int(self.trunc_max) <= self.max_episode_length):
                raise ValueError(f'随机截断范围非法: [{self.trunc_min}, {self.trunc_max}], '
                                 f'max_episode_length={self.max_episode_length}')
        self.trunc_T = torch.zeros(num_envs, device=device, dtype=torch.long)
        if self.trunc_enabled:
            self._draw_trunc(torch.arange(num_envs, device=device))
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

    @property
    def trunc_enabled(self):
        return self.trunc_min is not None

    def _draw_trunc(self, env_ids):
        """为重开回合的 env 重抽随机截断步数(上界包含)。"""
        if not self.trunc_enabled or len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.trunc_T[env_ids] = torch.randint(
            int(self.trunc_min), int(self.trunc_max) + 1, (len(env_ids),),
            device=self.device, dtype=torch.long)

    def _make_actor(self):
        from rslrl_v2.models import MLPModel
        from dyn_masked_categorical import DynMaskedCategorical
        dummy = TensorDict({'policy': torch.zeros(1, self.num_obs, device=self.device)},
                           batch_size=[1])
        return MLPModel(dummy, {'actor': ['policy']}, 'actor', self.num_actions,
                        hidden_dims=(512, 512),
                        distribution_cfg={'class_name': DynMaskedCategorical,
                                          'n_choices': self.n_choices})

    # ---------- 观测 ----------
    def _obs_all(self):
        h = self.h
        return torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0),
                          h._lock_obs_features(0)), dim=-1)  # V2 规格 §3:策略/critic 可见锁定

    def _obs_b(self):
        h = self.h
        return torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1),
                          h._lock_obs_features(1)), dim=-1)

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
        只对当前分派中实际出现的 pool_idx 前向,避免遍历完整版本池。
        """
        out = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if len(self.opp_pool) == 0:
            raise RuntimeError('opponent pool 为空,不能进行对手推理')
        obs_b = self._obs_b()
        for idx in torch.unique(self.opp_assign).cpu().tolist():
            if idx < 0 or idx >= len(self.opp_pool):
                raise IndexError(f'opp_assign 越界: pool_idx={idx}, pool_size={len(self.opp_pool)}')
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

    # ---------- V2: 动态掩码接口 ----------
    def get_action_mask_bias(self):
        """学习者(robot_a)当步动态掩码 + free 标记,rslrl_v2 runner 每步调用。

        返回 (bias [nenv,n_choices] float32, free [nenv] float):
          locked 行: 全 -1e9,cont(cur) 处 0
          free 行  : RoleMask \ J(角色掩码去掉全部 interior 跳转禁区)
        基类无角色概念,league 子类必须覆盖。
        """
        raise NotImplementedError('get_action_mask_bias 需要角色掩码,由 LeagueCombatVecEnv 实现')

    # ---------- V2.1: 奖励装配与角色钩子(league_envs 实现) ----------
    def _assemble_reward(self, extras, theta, d):
        """V2.1(SPEC_V2_1 §6):返回 (rew[n], k_att[n], info dict)。
        k_att = 攻击者视角零和核心(命中计分 + R_down×防守者倒地)。
        基类无角色概念,league 子类必须实现。"""
        raise NotImplementedError('_assemble_reward 需要角色知识,由 LeagueCombatVecEnv 实现')

    def _defender_rb(self):
        """防守者 robot 索引:攻击者席位训练=1(对手 robot_b);防守者席位=0(学习者自己)。"""
        return 1

    # ---------- League 记账钩子(默认关闭;league_envs 覆盖) ----------
    def _on_macro_damage(self, dmg_dealt, dmg_taken, extras=None, distance=None):
        """每个 macro 在 reset/关段前调用,伤害先计入进行中段。"""

    def _close_episode_segments(self, env_ids):
        """回合结束时关闭段(League 子类覆盖)。"""

    def _start_episode_segments(self, env_ids):
        """新回合开段(League 子类覆盖)。"""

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

    def _write_back_reset_obs(self, obs_reset, env_ids):
        """env.reset(env_ids) 返回全量 obs buffer;只把 reset 行写回 harness 缓存。"""
        missing = [k for k in self.h._last_obs if k not in obs_reset]
        if missing:
            raise RuntimeError(f'env.reset 返回 obs 缺少组: {missing}')
        for key, val in obs_reset.items():
            if torch.is_tensor(val):
                self.h._last_obs[key][env_ids] = val[env_ids]
            elif isinstance(val, dict):
                for sub_key, sub_val in val.items():
                    self.h._last_obs[key][sub_key][env_ids] = sub_val[env_ids]
            else:
                raise TypeError(f'未知 obs 组类型: {key}: {type(val)}')

    def _force_reset_physical(self, env_ids):
        """随机截断的物理/环境层重置(auto-reset 不会替我们触发)。"""
        if len(env_ids) == 0:
            return
        obs_reset, _ = self.h.env.reset(env_ids=env_ids)
        self._write_back_reset_obs(obs_reset, env_ids)

    # ---------- 主接口 ----------
    def step(self, actions):
        act_a = actions.squeeze(-1).long()
        act_b = self._opponent_anchors()
        _obs, _rew_env, done, extras = self.h.macro_step(act_a, act_b)
        self.episode_length_buf += 1

        # ---- V2.1 奖励装配(SPEC_V2_1 §6,league_envs 实现) ----
        dmg_dealt = extras['dmg_dealt']
        dmg_taken = extras['dmg_taken']
        fell_a = extras['fell_a']
        theta = self._facing_error()
        d = self.h.pair_distance()
        p_face = self.w_face * theta
        p_dist = self.w_dist * (d - self.d_free).clamp(min=0)
        rew, k_att, rew_info = self._assemble_reward(extras, theta, d)

        # ---- terminal/truncation 分解 + 随机截断(V2.2.2 C2 连续回合) ----
        # 倒地不再终止回合——定价后原地站立重置(下方 reset_fallen_in_place);
        # 唯一终止机制 = 随机截断(+mjlab round_timeout)。bootstrap 处处一致,
        # 激励全部来自显式赏罚:C4 防守者倒地 ±20 零和、攻击者自摔 -0.5 只罚不赏。
        env_terminated = extras['terminated_any'].bool()   # mjlab 层真终止(V2.1 应为全 False)
        timeout_any = extras['timeout_any'].bool()
        fell_def = extras['fell_a'].bool() if self._defender_rb() == 0 else extras['fell_b'].bool()
        env_done = env_terminated | timeout_any            # mjlab auto-reset 覆盖的行
        if not torch.equal(done.bool(), env_done):
            raise RuntimeError('macro_step done 与 mjlab 层 terminated/timeout 分解不一致')
        terminated_all = env_terminated                    # 真终止(不 bootstrap;实际全 False)
        random_trunc = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.trunc_enabled:
            random_trunc = (self.episode_length_buf >= self.trunc_T) & ~env_done
        final_done = env_done | random_trunc
        time_outs = (timeout_any | random_trunc) & ~terminated_all

        # League 段记账:本 macro 计分先计入旧段,然后才因回合结束关段。
        # V2.1:dealt 通道 = 攻击者视角 K(签判定制,SPEC_V2_1 §9)。
        self._on_macro_damage(k_att, dmg_taken, extras=extras, distance=d)

        # ---- done / reset ----
        did = final_done.nonzero(as_tuple=False).squeeze(-1)
        if len(did):
            self._close_episode_segments(did)
            # mjlab auto-reset 只覆盖 env_done 行;倒地终止与随机截断必须显式复位。
            forced_ids = (final_done & ~env_done).nonzero(as_tuple=False).squeeze(-1)
            if len(forced_ids):
                self._force_reset_physical(forced_ids)
            self.h.reset_envs_macro(did)
            self.episode_length_buf[did] = 0
            self._draw_trunc(did)
            self._reassign_opponents(did)
            self._start_episode_segments(did)

        # V2.2.2 C3:倒地原地站立重置(连续回合的核心机制)。
        # 与本步全量 reset 的行互斥——那些行已被 reset_envs_macro 全新开局。
        fell_a_rows = extras['fell_a'].bool() & ~final_done
        fell_b_rows = extras['fell_b'].bool() & ~final_done
        if bool(fell_a_rows.any()) or bool(fell_b_rows.any()):
            self.h.reset_fallen_in_place(
                fell_a_rows.nonzero(as_tuple=False).squeeze(-1),
                fell_b_rows.nonzero(as_tuple=False).squeeze(-1))

        self._obs_cache = self._obs_all()
        dones = final_done.clone().float()
        ex = {'time_outs': time_outs.float(),
              'terminated_any': terminated_all.float(),
              'timeout_any': timeout_any.float(),
              'random_trunc': random_trunc.float(),
              'dmg_dealt': dmg_dealt, 'dmg_taken': dmg_taken,
              'p_face': p_face, 'p_dist': p_dist,
              'fell_a': fell_a.float(), 'fell_b': extras['fell_b'].float(),
              'k_att': k_att, **rew_info}
        return self.get_observations(), rew, dones, ex

    def reset(self):
        self.h.reset()
        self.h.reset_macro()
        self.episode_length_buf.zero_()
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._draw_trunc(all_ids)
        self._obs_cache = self._obs_all()
        return self.get_observations()
