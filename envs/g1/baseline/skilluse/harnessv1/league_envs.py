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


def build_masked_actor(num_obs: int, n_choices: int, legal_indices, device,
                       state_dict: dict | None = None):
    """按 harness 约定构造带掩码 actor;legal_indices 是角色定义的一部分。"""
    from rsl_rl.models import MLPModel
    from masked_categorical import MaskedCategoricalDistribution
    dummy = TensorDict({'policy': torch.zeros(1, num_obs, device=device)}, batch_size=[1])
    dist = {'class_name': MaskedCategoricalDistribution, 'n_choices': n_choices,
            'legal_indices': list(legal_indices)}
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


class LeagueCombatVecEnv(MacroCombatVecEnv):
    """MacroCombatVecEnv 的 League 扩展。

    代际/采样超参全部由构造参数注入;不提供隐藏默认值切换,正式/冒烟由 CLI 显式控制。
    """

    def __init__(self, *args, masks=None, agent_id=0, n_attack=13,
                 league_mode='specialist', theta=0.0287304, pfsp_p=2.0, pfsp_eta=0.1,
                 ledger_n0=4.0, attack_defender_prob=0.7,
                 meta_final_gen=16, meta_latest_weight=0.2, meta_pfsp_weight=0.7,
                 meta_uniform_weight=0.1, seed_offset=0, **kwargs):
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
        super().__init__(*args, **kwargs)

        learner_role = role_of(self.agent_id, self.n_attack)
        self.my_role = 'meta' if league_mode == 'meta' else learner_role
        self.ledger = Ledger(self.my_role, theta=theta, n0=ledger_n0,
                             t_max=self.max_episode_length)
        rng = np.random.default_rng(int(kwargs.get('seed', 0)) + seed_offset)
        self.sampler = PFSPSampler(
            self.ledger, self.n_attack, p=pfsp_p, eta=pfsp_eta,
            attack_defender_prob=attack_defender_prob,
            meta_latest_weight=meta_latest_weight,
            meta_pfsp_weight=meta_pfsp_weight,
            meta_uniform_weight=meta_uniform_weight,
            rng=rng)
        self.segments = SegmentTracker(self.num_envs, device=self.device)
        self.version_pool = VersionPool(device=self.device)
        # 兼容 MacroCombatVecEnv 的字段语义:opp_pool 就是版本池 actors 列表(同一 list 对象)。
        self.opp_pool = self.version_pool.actors
        self.current_train_gen = 1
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
        """装载 sync/gen{gen:02d}/seatXX.pt 的全部席位。缺文件直接 fail loud。"""
        sync_dir = Path(sync_dir)
        loaded = []
        for seat in range(self.n_seats):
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

    # ---------- 对手分派与推理 ----------
    @torch.no_grad()
    def _opponent_anchors(self):
        return self.version_pool.infer(self._obs_b(), self.opp_assign)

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
        for key in keys:
            self._stats['sample_counts'][f'{key[0]}:{key[1]}'] += 1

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
        self._close_and_record(env_ids, require_active=True)

    def _start_episode_segments(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        keys = []
        for env_id in env_ids.cpu().tolist():
            pool_idx = int(self.opp_assign[env_id].item())
            keys.append(self.version_pool.keys[pool_idx])
        self.segments.start(env_ids, keys)

    def _on_macro_damage(self, dmg_dealt, dmg_taken, extras=None, distance=None):
        self.segments.accumulate(dmg_dealt, dmg_taken)
        st = self._stats
        n = float(self.num_envs)
        st['macro_env_count'] += n
        st['dealt_sum'] += float(dmg_dealt.sum().item())
        st['taken_sum'] += float(dmg_taken.sum().item())
        if distance is not None:
            d = distance.squeeze(-1) if distance.dim() > 1 else distance
            st['dist_sum'] += float(d.sum().item())
            st['dist_gt_1p5_count'] += float((d > 1.5).float().sum().item())
        if extras is not None:
            st['fall_self_count'] += float(extras['fell_a'].float().sum().item())
            st['fall_opp_count'] += float(extras['fell_b'].float().sum().item())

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
        out = {
            'agent_id': self.agent_id,
            'role': self.my_role,
            'gen': self.current_train_gen,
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
