"""League 模式 VecEnv 公共层:版本池 + PFSP 对手分派 + 段记账 + 每代统计。

专员与 meta 共用本模块:
  - specialist: 两级采样(Level1 席位 + Level2 版本),ledger role=attacker/defender
  - meta:       224 key 扁平采样,ledger role=meta

本文件不写 sync 文件、不做 barrier;训练入口负责代际编排。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from league_pool import Ledger, PFSPSampler, SegmentTracker, VersionPool
from rslrl_adapter import MacroCombatVecEnv
from specialist_common import role_of


def harness_seat_bias(h, rb: int, role_legal, nenv: int, device: str) -> torch.Tensor:
    """直接驱动 GraphHarness 的评估回路用的动态掩码(M5)。

    与 LeagueCombatVecEnv.get_action_mask_bias 同一语义,但不依赖 vecenv:
    free → role \ 全部 interior;locked → 单行 singleton cont(cur)。
    role_legal 为该席位角色锚点集合(list/set of int)。
    """
    from dyn_masked_categorical import NEG_INF
    locked, cont = h.lock_state(rb)
    interior = h.atom_tab.a_is_interior
    legal_free = torch.as_tensor(
        [a for a in sorted(role_legal) if not bool(interior[a])],
        dtype=torch.long, device=device)
    bias = torch.full((nenv, h.n_anchors), float(NEG_INF), device=device)
    free_rows = (~locked).nonzero(as_tuple=False).squeeze(-1)
    if len(free_rows):
        bias[free_rows.unsqueeze(-1), legal_free.unsqueeze(0)] = 0.0
    if bool(locked.any()):
        ids = locked.nonzero(as_tuple=False).squeeze(-1)
        if bool((cont[ids] < 0).any()):
            raise RuntimeError('locked 但 cont=-1——不变量应已在 harness 层拦截')
        bias[ids, cont[ids]] = 0.0
    return bias


def build_masked_actor(num_obs: int, n_choices: int, legal_indices, device,
                       state_dict: dict | None = None):
    """按 harness 约定构造动态掩码 actor。

    V2 变化:分布不再烘焙 legal_indices(掩码随锁定状态逐步变化,无法静态化);
    legal_indices 仍作角色身份元数据传入/保存,但正确推理必须由调用方在每次
    forward 前 set_batch_bias(漏设 fail loud——动态掩码是正确性红线)。
    """
    from rslrl_v2.models import MLPModel
    from dyn_masked_categorical import DynMaskedCategorical
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    dist = {'class_name': DynMaskedCategorical, 'n_choices': n_choices}
    actor = MLPModel(dummy, {'actor': ['policy']}, 'actor', 1,
                     hidden_dims=(512, 512), distribution_cfg=dist)
    if state_dict is not None:
        actor.load_state_dict(state_dict)
    actor.to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


def load_version_actor(path: str | Path, num_obs: int, n_choices: int, device):
    """装载一个 league seat 版本文件(final_policy.pt 与 sync/seat 文件同 actor 字段)。"""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if 'actor' not in blob or 'legal_indices' not in blob:
        raise KeyError(f'{path} 缺少 actor/legal_indices,不是合法 league 版本文件')
    actor = build_masked_actor(num_obs, n_choices, blob['legal_indices'], device, blob['actor'])
    return actor, blob



def _attack_clip_ids_for_lib(libdir):
    if (libdir / 'v3_library.json').exists():
        import json
        return [int(json.load(open(libdir / 'v3_library.json'))['attack_clip_id'])]
    from specialist_common import attack_clip_ids
    return attack_clip_ids()

def miss_penalty_for_gen(gen: int) -> float:
    """V2.2.1 挥空罚课表(ramp-in):冷启动期放手试错,后期逐步加压(V2.2 为 0/0.2/0.5)。

    gen 1-4   免罚 0.0  ——探索期不掐死出手意愿(V2.1 的 4 席位灭绝根因);
    gen 5-8   -0.05     ——中间档;
    gen 9+    -0.1      ——终值(挥空罚只罚攻击者,不进零和)。
    """
    if gen < 1:
        raise ValueError(f'训练代从 1 开始: {gen}')
    if gen <= 4:
        return 0.0
    if gen <= 8:
        return 0.05
    return 0.1


class LeagueCombatVecEnv(MacroCombatVecEnv):
    """MacroCombatVecEnv 的 League 扩展。

    代际/采样超参全部由构造参数注入;不提供隐藏默认值切换,正式/冒烟由 CLI 显式控制。
    """

    def __init__(self, *args, masks=None, agent_id=0, n_attack=13,
                 league_mode='specialist', theta=0.0287304, pfsp_p=2.0, pfsp_eta=0.1,
                 ledger_n0=4.0, attack_defender_prob=1.0,
                 meta_final_gen=16, meta_latest_weight=0.2, meta_pfsp_weight=0.7,
                 meta_uniform_weight=0.1, seed_offset=0,
                 r_down=20.0, c_idle=0.02, d_atk=1.0, w_fs=0.5,
                 w_face_def=0.5, w_dist_def=0.2, d_free_def=0.85,
                 active_attack_seats=None, **kwargs):
        if masks is None:
            raise ValueError('LeagueCombatVecEnv 需要 masks')
        if league_mode not in ('specialist', 'meta'):
            raise ValueError(f'未知 league_mode: {league_mode}')
        self.masks = masks
        self.agent_id = int(agent_id)
        self.n_attack = int(n_attack)
        self.n_seats = self.n_attack + 1
        self.league_mode = league_mode
        self.meta_final_gen = int(meta_final_gen)
        seed_offset = int(seed_offset)
        # ---- V2.1 超参(SPEC_V2_1 §11) ----
        self.r_down = float(r_down)
        self.c_idle = float(c_idle)
        self.d_atk = float(d_atk)
        self.w_fs = float(w_fs)
        self._w_face_def = float(w_face_def)
        self._w_dist_def = float(w_dist_def)
        self._d_free_def = float(d_free_def)
        # V2.1 防守者 robot 索引:攻击席位训练时防守者是对手(robot_b=1);
        # 防守席位训练时防守者是学习者自己(robot_a=0)。harness 初始姿态池按角色过滤。
        learner_role_pre = role_of(self.agent_id, self.n_attack)
        kwargs['defender_rb'] = 0 if (league_mode != 'meta' and learner_role_pre == 'defender') else 1
        super().__init__(*args, **kwargs)

        learner_role = role_of(self.agent_id, self.n_attack)
        self.my_role = 'meta' if league_mode == 'meta' else learner_role
        if self.my_role == 'defender':   # V2.2.1:塑形/约束不对称——防守者约束加重,攻击者不变
            self.w_face, self.w_dist = self._w_face_def, self._w_dist_def
            # V2.2.1r2:豁免带改为前方 ±90°(不再要求右侧朝前),免罚距离 0.85m——
            # r1 的 [30°,90°] 右前扇区 + 0.7m 对防守者过苛(只能站桩挨打)
            self.theta_lo, self.theta_hi = -torch.pi / 2, torch.pi / 2
            self.d_free = self._d_free_def
        self.ledger = Ledger(self.my_role, theta=theta, n0=ledger_n0,
                             t_max=self.max_episode_length)
        # C8:参与训练的攻击席位(全局 id);None = 全部。版本装载与对手采样都按此过滤。
        if active_attack_seats is None:
            self.active_attack_seats = list(range(self.n_attack))
        else:
            self.active_attack_seats = sorted({int(s) for s in active_attack_seats})
        rng = np.random.default_rng(int(kwargs.get('seed', 0)) + seed_offset)
        self.sampler = PFSPSampler(
            self.ledger, self.n_attack, p=pfsp_p, eta=pfsp_eta,
            attack_defender_prob=attack_defender_prob,
            meta_latest_weight=meta_latest_weight,
            meta_pfsp_weight=meta_pfsp_weight,
            meta_uniform_weight=meta_uniform_weight,
            rng=rng, active_attack_seats=self.active_attack_seats)
        self.segments = SegmentTracker(self.num_envs, device=self.device)
        self.version_pool = VersionPool(device=self.device)
        # 兼容 MacroCombatVecEnv 的字段语义:opp_pool 就是版本池 actors 列表(同一 list 对象)。
        self.opp_pool = self.version_pool.actors
        self.current_train_gen = 1
        # ---- V2: 动态掩码基础设施(规格 §2) ----
        # seat_free_bias[seat] = 该席位自由态掩码(RoleMask \ 全部 interior 跳转禁区)
        # learner 用自己席位;对手推理按 env 分派席位索引本表——三处同一份掩码。
        from dyn_masked_categorical import NEG_INF
        tab = self.h.atom_tab
        interior = tab.a_is_interior
        rows = []
        for seat in range(self.n_seats):
            legal = torch.zeros(self.n_choices, dtype=torch.bool, device=self.device)
            legal[torch.as_tensor(list(self.masks[seat]), dtype=torch.long, device=self.device)] = True
            free = legal & ~interior
            bias = torch.full((self.n_choices,), float(NEG_INF), device=self.device)
            bias[free] = 0.0
            rows.append(bias)
        self.seat_free_bias = torch.stack(rows)  # [n_seats, n_choices]
        self.free_bias_learner = self.seat_free_bias[self.agent_id].clone()
        # 攻击专员自己的 clip id(奖励门控用);防守/meta 为 -1
        if self.my_role == 'attacker':
            self.own_attack_clip = int(_attack_clip_ids_for_lib(self.h.libdir)[self.agent_id])
        else:
            self.own_attack_clip = -1
        self._pool_seats_cache = None
        # ---- V2.1: 打击计分器(SPEC_V2_1 §4) ----
        from strike_parts import seat_group_matrix
        from strike_scoring import StrikeScorer
        if (self.h.libdir / 'v3_library.json').exists():
            import os
            from skill_spec import load_skill_spec
            from v3_strike import seat_group_matrix_from_skill
            spec_path = os.environ.get('V3_SKILL_SPEC')
            if not spec_path:
                raise RuntimeError('V3 dynamic library 需要环境变量 V3_SKILL_SPEC 指向 Skill Package')
            groups = seat_group_matrix_from_skill(load_skill_spec(spec_path))
        else:
            groups, _windows = seat_group_matrix()
        self.scorer = StrikeScorer(self.num_envs, self.h.atom_tab, _attack_clip_ids_for_lib(self.h.libdir),
                                   torch.as_tensor(groups), self.device)
        # 攻击者配置:攻击席位 = 学习者自己(robot_a,固定席位);
        # 防守席位 = 对手(robot_b),席位随分派变化,由 _sync_scorer_attackers 维护。
        if self.my_role == 'attacker':
            allids = torch.arange(self.num_envs, device=self.device)
            self.scorer.set_attacker(allids, 0, [self.agent_id] * self.num_envs)
        self.scorer.miss_pen_mag = miss_penalty_for_gen(1)
        self._reset_stats()

    # ---------- actor/版本装载 ----------
    def _make_actor(self, legal_indices=None):
        if legal_indices is None:
            # League 对手必须是掩码 actor;无掩码 actor 只允许非 league 旧路径。
            raise ValueError('League actor 需要 legal_indices')
        return build_masked_actor(self.num_obs, self.n_choices, legal_indices, self.device)

    def load_version_file(self, seat: int, gen: int, path: str | Path):
        key = (int(seat), int(gen))
        if key in self.version_pool.index:
            return self.version_pool.index[key]
        actor, _blob = load_version_actor(path, self.num_obs, self.n_choices, self.device)
        return self.version_pool.add_actor(key, actor)

    def load_gen_from_sync(self, sync_dir: str | Path, gen: int) -> list[tuple[int, int]]:
        """装载 sync/gen{gen:02d}/seatXX.pt 的参与席位(C8:active_attack_seats + 防守席)。缺文件直接 fail loud。"""
        sync_dir = Path(sync_dir)
        loaded = []
        seats = sorted(set(self.active_attack_seats) | {self.n_attack})
        for seat in seats:
            path = sync_dir / f'gen{gen:02d}' / f'seat{seat:02d}.pt'
            if not path.exists():
                raise FileNotFoundError(f'缺少版本文件: {path}')
            key = (seat, int(gen))
            if key not in self.version_pool.index:
                self.load_version_file(seat, gen, path)
                loaded.append(key)
        return loaded

    def load_gens_through(self, sync_dir: str | Path, gen: int, min_gen: int = 0) -> None:
        for g in range(int(min_gen), int(gen) + 1):
            self.load_gen_from_sync(sync_dir, g)

    # ---------- V2: 动态掩码合成 ----------
    def _apply_lock_rows(self, bias: torch.Tensor, locked: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        """bias 的 locked 行改写为 singleton cont(锁定期唯一合法动作)。"""
        from dyn_masked_categorical import NEG_INF
        if bool(locked.any()):
            ids = locked.nonzero(as_tuple=False).squeeze(-1)
            bias[ids] = float(NEG_INF)
            bias[ids, cont[ids]] = 0.0
        return bias

    def get_action_mask_bias(self):
        """学习者(robot_a)当步掩码 + free 标记;rslrl_v2 runner 每步调用。"""
        locked, cont = self.h.lock_state(0)
        bias = self.free_bias_learner.unsqueeze(0).expand(self.num_envs, -1).clone()
        self._apply_lock_rows(bias, locked, cont)
        free = (~locked).float()
        return bias, free

    def _seat_bias_per_env(self, rb: int) -> torch.Tensor:
        """按每 env 分派席位(对手=pool key 席位)合成动态掩码 bias。"""
        locked, cont = self.h.lock_state(rb)
        seats = self._pool_seats()[self.opp_assign]
        bias = self.seat_free_bias[seats].clone()
        self._apply_lock_rows(bias, locked, cont)
        return bias

    def _pool_seats(self):
        """pool_idx -> seat 索引表(版本池装载后失效重建)。"""
        n = len(self.version_pool.keys)
        if self._pool_seats_cache is None or self._pool_seats_cache.shape[0] != n:
            self._pool_seats_cache = torch.as_tensor(
                [int(k[0]) for k in self.version_pool.keys], dtype=torch.long, device=self.device)
        return self._pool_seats_cache

    # ---------- 对手分派与推理 ----------
    @torch.no_grad()
    def _opponent_anchors(self):
        bias = self._seat_bias_per_env(1)
        return self.version_pool.infer(self._obs_b(), self.opp_assign, mask_bias=bias)

    def _sample_keys(self, count: int) -> list[tuple[int, int]]:
        if self.league_mode == 'specialist':
            return self.sampler.sample_specialist_keys(self.agent_id, self.current_train_gen, count)
        keys = list(self.version_pool.keys)
        return self.sampler.sample_meta_keys(keys, count, final_gen=self.meta_final_gen)

    def _reassign_opponents(self, did):
        if len(did) == 0:
            return
        keys = self._sample_keys(len(did))
        idx = self.version_pool.indices_for(keys).to(self.device)
        self.opp_assign[did] = idx
        self._sync_scorer_attackers(did)
        for key in keys:
            self._stats['sample_counts'][f'{key[0]}:{key[1]}'] += 1

    # ---------- V2.1: 角色/计分/奖励装配(SPEC_V2_1 §5/§6) ----------
    def _defender_rb(self):
        return 0 if self.my_role == 'defender' else 1

    def _sync_scorer_attackers(self, env_ids):
        """防守席位:按每 env 对手分派同步攻击者席位到计分器。"""
        if self.my_role != 'defender':
            return
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return
        seats = [int(self.version_pool.keys[int(self.opp_assign[i].item())][0]) for i in env_ids.cpu().tolist()]
        self.scorer.set_attacker(env_ids, 1, seats)

    def _assemble_reward(self, extras, theta, d):
        """SPEC_V2_2_1 §3:攻击者 r = K_core + miss_pen + S^A;防守者 r = −K_core + S^D。

        K_core(零和核心)= 命中计分 + R_down×防守者倒地(V2.2.2 C4: R_down=20 零和,按 victim 身份定价不做接触归因;挥空罚不在其内,只罚攻击者);
        S^A 含 idle 罚(距离门控)与攻击者倒地惩罚 w_fs;
        S^D 仅 face/dist(系数在构造时按角色分叉:防守者 0.5/0.2,攻击者 0.05/0.02;
        倒地惩罚即 −R_down 本身)。
        """
        if self.my_role == 'meta':
            raise RuntimeError('V2.1 已移除 meta 阶段(SPEC_V2_1 §1),meta 奖励无定义')
        sc = self.scorer.process_macro(extras)
        fell_def = extras['fell_a'].float() if self._defender_rb() == 0 else extras['fell_b'].float()
        k_core = sc['hit_points'] + self.r_down * fell_def   # 零和核心(V2.2.1:挥空罚移出)
        shaping = -self.w_face * theta - self.w_dist * (d - self.d_free).clamp(min=0)
        if self.my_role == 'attacker':
            free = (~extras['locked_bnd_a']).float()
            idle = self.c_idle * free * (d < self.d_atk).float()
            shaping = shaping - idle - self.w_fs * extras['fell_a'].float()
            rew = k_core + sc['miss_pen'] + shaping   # 挥空罚只罚攻击者
        else:
            idle = torch.zeros_like(d)
            rew = -k_core + shaping                    # 防守者不因对方挥空得分
        k_att = k_core
        info = {'hit_points': sc['hit_points'], 'miss_pen': sc['miss_pen'],
                'exec_starts': sc['exec_starts'], 'exec_ends': sc['exec_ends'],
                'core_hits': sc['core_hits'], 'limb_hits': sc['limb_hits'], 'misses': sc['misses'],
                'tier_hits': sc['tier_hits'],
                'idle_pen': idle}
        self._last_scorer_out = sc
        return rew, k_att, info

    # ---------- 段记账钩子 ----------
    def _close_and_record(self, env_ids, require_active: bool):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return []
        if require_active:
            recs = self.segments.finish(env_ids)
        else:
            active_ids = [i for i in env_ids.cpu().tolist() if bool(self.segments.active[i])]
            recs = self.segments.finish(torch.as_tensor(active_ids, dtype=torch.long, device=self.device)) if active_ids else []
        for rec in recs:
            # 段边界刚开段后即遇代/update 边界时 length=0;它没有产生任何交互,
            # 按定义不进入胜平负账本(也不应触发 θ_L=0 的除零/误判)。
            if rec.length == 0:
                continue
            out = self.ledger.record_segment(rec)
            st = self._stats
            st['seg_count'] += 1
            st['seg_len_sum'] += rec.length
            st['seg_dealt_sum'] += rec.dealt
            st['seg_taken_sum'] += rec.taken
            if out['x'] == 1.0:
                st['seg_results']['win'] += 1
            elif out['x'] == 0.5:
                st['seg_results']['draw'] += 1
            elif out['x'] == 0.0:
                st['seg_results']['loss'] += 1
            else:
                raise AssertionError(f'非法段结果 x={out["x"]}')
        return recs

    def _close_episode_segments(self, env_ids):
        self.scorer.end_episode(env_ids)  # V2.1: 未完结执行不罚 −1(SPEC §4)
        self._close_and_record(env_ids, require_active=True)

    def _start_episode_segments(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self._sync_scorer_attackers(env_ids)
        keys = []
        for env_id in env_ids.cpu().tolist():
            pool_idx = int(self.opp_assign[env_id].item())
            keys.append(self.version_pool.keys[pool_idx])
        self.segments.start(env_ids, keys)

    def _on_macro_damage(self, k_att, dmg_taken, extras=None, distance=None):
        # V2.1:dealt 通道 = 攻击者视角 K(签判定制);dmg_taken 参数保留接口兼容,不再入账。
        self.segments.accumulate(k_att, torch.zeros_like(k_att))
        st = self._stats
        n = float(self.num_envs)
        st['macro_env_count'] += n
        st['k_sum'] += float(k_att.sum().item())
        sc = getattr(self, '_last_scorer_out', None)
        if sc is not None:
            for sk, tk in (('exec_starts', 'v21_exec_starts'), ('exec_ends', 'v21_exec_ends'),
                           ('core_hits', 'v21_core_hits'), ('limb_hits', 'v21_limb_hits'),
                           ('misses', 'v21_misses'), ('hit_points', 'v21_hit_points'),
                           ('miss_pen', 'v21_miss_pen')):
                st[tk] += float(sc[sk].sum().item())
        st['dealt_sum'] += float(dmg_taken.sum().item()) * 0.0  # 口径退役,保持键存在
        st['taken_sum'] += float(dmg_taken.sum().item())
        if distance is not None:
            d = distance.squeeze(-1) if distance.dim() > 1 else distance
            st['dist_sum'] += float(d.sum().item())
            st['dist_gt_1p5_count'] += float((d > 1.5).float().sum().item())
        if extras is not None:
            st['fall_self_count'] += float(extras['fell_a'].float().sum().item())
            st['fall_opp_count'] += float(extras['fell_b'].float().sum().item())
            self._accumulate_v2_stats(extras)

    # ---------- V2: 原子段统计(规格 §8) ----------
    def _accumulate_v2_stats(self, extras):
        """逐 macro 聚合锁定/起手/原子段伤害/摔倒指标。口径:
        locked_frac 按 macro 边界(=PPO step 粒度,有效样本量口径);
        atom_fall_rate 分子按控制步摔倒边沿归因到当步 motion,分母按 clip 聚合起手次数。
        """
        if 'locked_bnd_a' not in extras:
            return
        st = self._stats
        n = float(self.num_envs)
        st['v2_macro_count'] += n
        st['v2_locked_bnd_count'] += float(extras['locked_bnd_a'].float().sum().item())
        st['v2_atom_start_count'] += float(extras['jump_entry_a'].float().sum().item())
        st['v2_post_entry_count'] += float(extras['jump_post_a'].float().sum().item())
        # entry_hist: 跳入 entry 的目标锚点直方图(按锚点)
        jt = extras['jump_target_a']
        sel = jt[extras['jump_entry_a']].cpu().tolist()
        for aidx in sel:
            st['v2_entry_hist'][int(aidx)] += 1
            clip = int(self.h.a_motion[aidx].item())
            st['v2_atom_start_by_clip'][clip] += 1
        # atom_dmg_share: 原子段帧内 dealt / 全部 dealt(任意原子段 clip 口径);
        # V2.1 奖励不使用伤害量,此为行为观察指标(伤害 sensor 仍在,仅作物理度量)
        atom = extras['atom_a_steps'].float()
        dealt_steps = extras['dmg_dealt_steps']
        st['v2_atom_dmg'] += float((dealt_steps * atom).sum().item())
        st['v2_total_dmg'] += float(dealt_steps.sum().item())
        # atom_fall: 锁定播放期间发生摔倒边沿,归因当步 motion
        fa = extras['fall_a_steps'] & extras['locked_a_steps']
        if bool(fa.any()):
            mo = extras['motion_a_steps'][fa]
            for m in mo.unique().cpu().tolist():
                st['v2_atom_fall_by_clip'][int(m)] += int((mo == m).sum().item())

    # ---------- 热切换 ----------
    def close_open_segments(self):
        """在统计边界关闭全部进行中段(不立即开新段)。

        runner.learn 结束后到下一次 hot_swap 前没有 env.step,因此先关段可让
        本代/本 100u 的 stats 与 ledger 包含完整边界段;下一次 hot_swap 只负责
        按新分布重抽并开新段。
        """
        active_ids = torch.nonzero(self.segments.active, as_tuple=False).squeeze(-1)
        if len(active_ids):
            self._close_and_record(active_ids, require_active=True)

    def set_generation(self, gen: int):
        if int(gen) < 1:
            raise ValueError(f'训练代从 1 开始: {gen}')
        self.current_train_gen = int(gen)
        self.scorer.miss_pen_mag = miss_penalty_for_gen(int(gen))

    def hot_swap(self):
        """update 边界热切换:关段→按当前分布重抽→开新段;不碰物理状态/回合计数。"""
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._close_and_record(all_ids, require_active=False)
        self._reassign_opponents(all_ids)
        self._start_episode_segments(all_ids)

    # ---------- 统计 ----------
    def _reset_stats(self):
        self._stats = {
            'macro_env_count': 0.0,
            'dealt_sum': 0.0,
            'taken_sum': 0.0,
            'k_sum': 0.0,
            'v21_exec_starts': 0.0,
            'v21_exec_ends': 0.0,
            'v21_core_hits': 0.0,
            'v21_limb_hits': 0.0,
            'v21_misses': 0.0,
            'v21_hit_points': 0.0,
            'v21_miss_pen': 0.0,
            'dist_sum': 0.0,
            'dist_gt_1p5_count': 0.0,
            'fall_self_count': 0.0,
            'fall_opp_count': 0.0,
            'seg_count': 0,
            'seg_len_sum': 0,
            'seg_dealt_sum': 0.0,
            'seg_taken_sum': 0.0,
            'seg_results': {'win': 0, 'draw': 0, 'loss': 0},
            'sample_counts': defaultdict(int),
            # V2 原子段指标
            'v2_macro_count': 0.0,
            'v2_locked_bnd_count': 0.0,
            'v2_atom_start_count': 0.0,
            'v2_post_entry_count': 0.0,
            'v2_entry_hist': defaultdict(int),
            'v2_atom_start_by_clip': defaultdict(int),
            'v2_atom_dmg': 0.0,
            'v2_total_dmg': 0.0,
            'v2_atom_fall_by_clip': defaultdict(int),
        }

    def _xhat_means(self):
        att, deff = [], []
        for seat, gen in self.version_pool.keys:
            val = self.ledger.xhat((seat, gen))
            (deff if seat == self.n_attack else att).append(val)
        return {
            'x_hat_mean_att': float(np.mean(att)) if att else 0.5,
            'x_hat_mean_def': float(np.mean(deff)) if deff else 0.5,
        }

    def _v2_metrics(self, st):
        mcnt = max(st['v2_macro_count'], 1.0)
        dmg_tot = max(st['v2_total_dmg'], 1e-9)
        # atom_fall_rate[clip] = 锁定期间摔倒边沿数 / 该 clip 起手次数(无起手记 0)
        fall_rate = {}
        for clip, cnt in sorted(st['v2_atom_fall_by_clip'].items()):
            starts = max(st['v2_atom_start_by_clip'].get(clip, 0), 1)
            cname = self.h.libdir and self._clip_name(clip)
            if str(cname).startswith('getup'):
                continue  # P1-2: 起身首帧即倒地姿态,站→倒边沿非 tracker 失败,排除口径污染
            fall_rate[cname] = cnt / starts
        return {
            'locked_frac': st['v2_locked_bnd_count'] / mcnt,
            'atom_start_count': int(st['v2_atom_start_count']),
            'post_entry_count': int(st['v2_post_entry_count']),
            'atom_dmg_share': st['v2_atom_dmg'] / dmg_tot,
            'entry_hist': {str(k): v for k, v in sorted(st['v2_entry_hist'].items())},
            'atom_fall_rate': fall_rate,
        }

    def _clip_name(self, clip):
        import json as _json
        if not hasattr(self, '_clips_meta_names'):
            self._clips_meta_names = [m['name'] for m in _json.load(open(self.h.libdir / 'clips_meta.json'))]
        return self._clips_meta_names[int(clip)]

    def stats_snapshot(self, wall_time_s=None, iter_count=None) -> dict:
        st = self._stats
        mcnt = max(st['macro_env_count'], 1.0)
        scnt = max(st['seg_count'], 1)
        if self.league_mode == 'specialist':
            h_q = self.sampler.specialist_level2_entropies(self.current_train_gen)
            h_q_mean = float(np.mean(list(h_q.values())))
        else:
            h_q = {'flat224': self.sampler.meta_entropy(self.version_pool.keys,
                                                        final_gen=self.meta_final_gen)}
            h_q_mean = h_q['flat224']
        execs = max(st['v21_exec_ends'], 1e-9)
        hits = st['v21_core_hits'] + st['v21_limb_hits']
        out = {
            'agent_id': self.agent_id,
            'role': self.my_role,
            'gen': self.current_train_gen,
            'miss_penalty': float(self.scorer.miss_pen_mag),
            'mean_k_per_macro': st['k_sum'] / mcnt,
            'exec_per_macro': st['v21_exec_starts'] / mcnt,
            'exec_hit_rate': hits / execs,                  # 命中执行/完结执行(训练口径,区别于 eval 非挥空 hit_rate)
            'core_share': st['v21_core_hits'] / max(hits, 1e-9),
            'miss_rate': st['v21_misses'] / execs,
            'mean_dealt_per_macro': st['dealt_sum'] / mcnt,
            'mean_taken_per_macro': st['taken_sum'] / mcnt,
            'mean_dealt_per_segment': st['seg_dealt_sum'] / scnt,
            'mean_taken_per_segment': st['seg_taken_sum'] / scnt,
            'mean_segment_len': st['seg_len_sum'] / scnt,
            'segment_count': st['seg_count'],
            'segment_results': dict(st['seg_results']),
            'd_mean': st['dist_sum'] / mcnt,
            'frac_d_gt_1.5': st['dist_gt_1p5_count'] / mcnt,
            'fall_rate_self': st['fall_self_count'] / mcnt,
            'fall_rate_opp': st['fall_opp_count'] / mcnt,
            'level2_entropy': h_q,
            'H_q_mean': h_q_mean,
            'ledger': self.ledger.snapshot(self.version_pool.keys),
            **self._xhat_means(),
            'current_w_dist': float(self.w_dist),
            'sample_counts': dict(sorted(st['sample_counts'].items())),
            **self._v2_metrics(st),
        }
        if wall_time_s is not None:
            out['wall_time_s'] = float(wall_time_s)
        if iter_count is not None:
            out['iter_count'] = int(iter_count)
            if wall_time_s is not None and iter_count:
                out['sec_per_iter'] = float(wall_time_s) / float(iter_count)
        return out

    def pop_stats(self, wall_time_s=None, iter_count=None) -> dict:
        out = self.stats_snapshot(wall_time_s=wall_time_s, iter_count=iter_count)
        self._reset_stats()
        return out

    def write_stats_json(self, path: str | Path, wall_time_s=None, iter_count=None) -> dict:
        stats = self.pop_stats(wall_time_s=wall_time_s, iter_count=iter_count)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(stats, f, indent=1, sort_keys=True)
        return stats

    def reset(self):
        out = super().reset()
        # 显式全量 reset 也是全部段结束;训练主循环通常不走这里,但保证语义完整。
        if len(self.version_pool) and bool(self.segments.active.any()):
            all_ids = torch.arange(self.num_envs, device=self.device)
            self._close_and_record(all_ids, require_active=False)
            self._reassign_opponents(all_ids)
            self._start_episode_segments(all_ids)
        return out
