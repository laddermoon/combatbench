"""League 对手版本池、段记账、Ledger 与 PFSP 采样。

本模块刻意不依赖 mjlab/harness:除 VersionPool 推理使用 torch actor 外,
段记账/账本/采样均可在 CPU 上单测。数学定义以 TRAINING_PLAN_LEAGUE_V1.md §5 为准。

key 一律为 (seat, gen):
  gen=0  初始化快照;
  gen>=1 第 g 代训练结束快照。
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from tensordict import TensorDict

Key = tuple[int, int]


# ---------------------------------------------------------------------------
# VersionPool
# ---------------------------------------------------------------------------

class VersionPool:
    """冻结带掩码 actor 的版本池。

    actor 的构造/掩码注入由外部 factory 完成;入池时统一 eval+冻结。
    opp_assign 的存储仍可由 VecEnv 持有并传入,本类只要求它逐元素为本池 index。
    """

    def __init__(self, device='cpu'):
        self.device = device
        self.actors: list[torch.nn.Module] = []
        self.keys: list[Key] = []
        self.index: dict[Key, int] = {}

    def __len__(self):
        return len(self.actors)

    def add_actor(self, key: Key, actor: torch.nn.Module) -> int:
        key = (int(key[0]), int(key[1]))
        if key in self.index:
            raise KeyError(f'duplicate version key: {key}')
        actor = actor.to(self.device)
        actor.eval()
        for p in actor.parameters():
            p.requires_grad_(False)
        idx = len(self.actors)
        self.actors.append(actor)
        self.keys.append(key)
        self.index[key] = idx
        return idx

    def require_index(self, key: Key) -> int:
        key = (int(key[0]), int(key[1]))
        if key not in self.index:
            raise KeyError(f'version key 未装载: {key}')
        return self.index[key]

    def indices_for(self, keys: Sequence[Key]) -> torch.Tensor:
        return torch.as_tensor([self.require_index(k) for k in keys], dtype=torch.long)

    @torch.no_grad()
    def infer(self, obs: torch.Tensor, opp_assign: torch.Tensor,
              mask_bias: torch.Tensor | None = None) -> torch.Tensor:
        """只对 opp_assign 中实际出现的版本做 masked stochastic forward。

        V2: mask_bias [nenv, n_choices] 必传——动态掩码是正确性红线(规格 §2
        三处同一份掩码);按 env 子集注入分布后一次性消费,漏设 fail loud。
        """
        if len(self.actors) == 0:
            raise RuntimeError('VersionPool 为空,不能推理')
        if mask_bias is None:
            raise RuntimeError('VersionPool.infer 缺少 mask_bias——V2 拒绝无动态掩码推理')
        out = torch.zeros(obs.shape[0], dtype=torch.long, device=obs.device)
        for pool_idx in torch.unique(opp_assign).cpu().tolist():
            if pool_idx < 0 or pool_idx >= len(self.actors):
                raise IndexError(f'opp_assign 越界: pool_idx={pool_idx}, pool_size={len(self.actors)}')
            env_ids = (opp_assign == pool_idx).nonzero(as_tuple=False).squeeze(-1)
            if len(env_ids) == 0:
                continue
            actor = self.actors[pool_idx]
            actor.distribution.set_batch_bias(mask_bias[env_ids])
            td = TensorDict({'policy': obs[env_ids]}, batch_size=[len(env_ids)])
            act = actor(td, stochastic_output=True)
            out[env_ids] = act.squeeze(-1).long()
        return out


# ---------------------------------------------------------------------------
# SegmentTracker
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SegmentRecord:
    env_id: int
    key: Key
    length: int
    dealt: float
    taken: float


class SegmentTracker:
    """每 env 一条进行中的段;段结束于回合结束或热切换。"""

    def __init__(self, num_envs: int, device='cpu'):
        self.num_envs = int(num_envs)
        self.device = device
        self.seg_key: list[Key | None] = [None] * self.num_envs
        self.active = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.seg_len = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.seg_dealt = torch.zeros(self.num_envs, dtype=torch.float32, device=device)
        self.seg_taken = torch.zeros(self.num_envs, dtype=torch.float32, device=device)

    def start(self, env_ids: torch.Tensor, keys: Sequence[Key]) -> None:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) != len(keys):
            raise ValueError(f'env_ids 数 {len(env_ids)} 与 keys 数 {len(keys)} 不一致')
        for pos, env_id in enumerate(env_ids.cpu().tolist()):
            if self.active[env_id]:
                raise RuntimeError(f'env {env_id} 已有进行中段,必须先 finish')
            key = (int(keys[pos][0]), int(keys[pos][1]))
            self.seg_key[env_id] = key
            self.active[env_id] = True
            self.seg_len[env_id] = 0
            self.seg_dealt[env_id] = 0.0
            self.seg_taken[env_id] = 0.0

    def accumulate(self, dealt: torch.Tensor, taken: torch.Tensor) -> None:
        """每个 macro 调用一次;必须先 accumulate,再 finish。"""
        if dealt.shape[0] != self.num_envs or taken.shape[0] != self.num_envs:
            raise ValueError('dealt/taken 形状必须与 num_envs 一致')
        active = self.active
        self.seg_len[active] += 1
        self.seg_dealt[active] += dealt[active]
        self.seg_taken[active] += taken[active]

    def finish(self, env_ids: torch.Tensor) -> list[SegmentRecord]:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        records: list[SegmentRecord] = []
        for env_id in env_ids.cpu().tolist():
            if not self.active[env_id]:
                raise RuntimeError(f'env {env_id} 没有进行中段,不能 finish')
            key = self.seg_key[env_id]
            if key is None:
                raise RuntimeError(f'env {env_id} active 但 key 为空')
            records.append(SegmentRecord(
                env_id=env_id,
                key=key,
                length=int(self.seg_len[env_id].item()),
                dealt=float(self.seg_dealt[env_id].item()),
                taken=float(self.seg_taken[env_id].item()),
            ))
            self.active[env_id] = False
            self.seg_key[env_id] = None
            self.seg_len[env_id] = 0
            self.seg_dealt[env_id] = 0.0
            self.seg_taken[env_id] = 0.0
        return records

    def active_keys(self) -> list[Key | None]:
        return list(self.seg_key)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

class Ledger:
    """段胜平负账本:计数统计 + 衰减 + 层级收缩先验。"""

    ROLES = ('attacker', 'defender', 'meta')

    def __init__(self, role: str, theta: float = 0.02, n0: float = 4.0, t_max: int = 300):
        if role not in self.ROLES:
            raise ValueError(f'未知 ledger role: {role}')
        self.role = role
        self.theta = float(theta)
        self.n0 = float(n0)
        self.t_max = int(t_max)
        self.n: defaultdict[Key, float] = defaultdict(float)
        self.S: defaultdict[Key, float] = defaultdict(float)

    def margin(self, dealt: float, taken: float) -> float:
        """V2.1 签判定制(SPEC_V2_1 §9):dealt 通道 = 攻击者视角段落 K 和 Z;
        攻击者 ledger margin=Z,防守者 ledger margin=−Z(零和一致),taken 弃用。"""
        del taken
        if self.role == 'attacker':
            return dealt
        if self.role == 'defender':
            return -dealt
        return dealt

    def outcome(self, margin: float, length: int) -> float:
        """V2.1:纯符号判定,θ 退役——Z>0 攻击方胜,Z<0 防守方胜,Z=0 平。"""
        if length <= 0:
            raise ValueError(f'段长必须为正: {length}')
        if margin > 0.0:
            return 1.0
        if margin < 0.0:
            return 0.0
        return 0.5

    def record(self, key: Key, length: int, dealt: float, taken: float) -> dict:
        key = (int(key[0]), int(key[1]))
        m = self.margin(float(dealt), float(taken))
        x = self.outcome(m, int(length))
        w = float(length) / float(self.t_max)
        self.n[key] += w
        self.S[key] += w * x
        return {'key': key, 'margin': m, 'x': x, 'weight': w,
                'theta_L': self.theta * float(length) / float(self.t_max)}

    def record_segment(self, rec: SegmentRecord) -> dict:
        return self.record(rec.key, rec.length, rec.dealt, rec.taken)

    def decay(self, lam: float) -> None:
        if not (0.0 < lam <= 1.0):
            raise ValueError(f'decay λ 必须在 (0,1]: {lam}')
        for key in list(self.n):
            self.n[key] *= lam
            self.S[key] *= lam

    def seat_totals(self, seat: int) -> tuple[float, float]:
        n_sum = sum(n for (s, _), n in self.n.items() if s == seat)
        s_sum = sum(v for (s, _), v in self.S.items() if s == seat)
        return n_sum, s_sum

    def seat_mean(self, seat: int) -> float:
        n_sum, s_sum = self.seat_totals(int(seat))
        if n_sum == 0.0:
            return 0.5
        return s_sum / n_sum

    def xhat(self, key: Key) -> float:
        key = (int(key[0]), int(key[1]))
        xbar = self.seat_mean(key[0])
        return (self.S[key] + self.n0 * xbar) / (self.n[key] + self.n0)

    def snapshot(self, keys: Iterable[Key] | None = None) -> dict[str, list[float]]:
        if keys is None:
            keys = sorted(self.n)
        out = {}
        for key in keys:
            key = (int(key[0]), int(key[1]))
            out[f'{key[0]}:{key[1]}'] = [self.n[key], self.S[key], self.xhat(key)]
        return out

    def state_dict(self) -> dict:
        entries = []
        for key in sorted(self.n):
            entries.append((int(key[0]), int(key[1]), float(self.n[key]), float(self.S[key])))
        return {'role': self.role, 'theta': self.theta, 'n0': self.n0,
                't_max': self.t_max, 'entries': entries}

    def load_state_dict(self, state: dict) -> None:
        if state['role'] != self.role:
            raise ValueError(f'ledger role 不匹配: ckpt={state["role"]}, current={self.role}')
        if float(state['theta']) != self.theta or float(state['n0']) != self.n0 or int(state['t_max']) != self.t_max:
            raise ValueError('ledger 超参与 checkpoint 不一致,拒绝静默混用')
        self.n.clear()
        self.S.clear()
        for seat, gen, n_val, s_val in state['entries']:
            key = (int(seat), int(gen))
            self.n[key] = float(n_val)
            self.S[key] = float(s_val)


# ---------------------------------------------------------------------------
# PFSPSampler
# ---------------------------------------------------------------------------

def entropy_of_probs(probs: Iterable[float]) -> float:
    vals = np.asarray(list(probs), dtype=np.float64)
    vals = vals[vals > 0.0]
    return float(-(vals * np.log(vals)).sum())


class PFSPSampler:
    """专员两级采样与 meta 扁平采样。"""

    def __init__(self, ledger: Ledger, n_attack: int, p: float = 2.0, eta: float = 0.1,
                 attack_defender_prob: float = 0.7,
                 meta_latest_weight: float = 0.2, meta_pfsp_weight: float = 0.7,
                 meta_uniform_weight: float = 0.1,
                 rng: np.random.Generator | None = None,
                 active_attack_seats: list | tuple | None = None):
        if n_attack <= 0:
            raise ValueError('n_attack 必须为正')
        self.ledger = ledger
        self.n_attack = int(n_attack)
        # C8:参与训练的攻击席位子集(全局 id,不重编号);None = 全部。
        if active_attack_seats is None:
            self.active_attack_seats = list(range(self.n_attack))
        else:
            seats = sorted({int(s) for s in active_attack_seats})
            if not seats or any(s < 0 or s >= self.n_attack for s in seats):
                raise ValueError(f'active_attack_seats 越界或为空: {seats}(n_attack={self.n_attack})')
            self.active_attack_seats = seats
        self.defender_seat = int(n_attack)
        self.n_seats = int(n_attack) + 1
        self.p = float(p)
        self.eta = float(eta)
        self.attack_defender_prob = float(attack_defender_prob)
        mw = np.asarray([meta_latest_weight, meta_pfsp_weight, meta_uniform_weight], dtype=np.float64)
        if np.any(mw < 0) or not np.isclose(mw.sum(), 1.0):
            raise ValueError(f'meta 混合比例非法: {mw}')
        self.meta_weights = mw
        self.rng = rng if rng is not None else np.random.default_rng()

    # ---------- 专员 Level1: 席位 ----------
    def specialist_seat_probs(self, my_seat: int) -> np.ndarray:
        probs = np.zeros(self.n_seats, dtype=np.float64)
        n_act = len(self.active_attack_seats)
        if int(my_seat) == self.defender_seat:
            for s in self.active_attack_seats:
                probs[s] = 1.0 / n_act   # C8:只在参与训练的攻击席位上均匀
        else:
            probs[self.defender_seat] = self.attack_defender_prob
            for s in self.active_attack_seats:
                probs[s] = (1.0 - self.attack_defender_prob) / n_act
        if not np.isclose(probs.sum(), 1.0):
            raise AssertionError('席位分布未归一')
        return probs

    # ---------- 专员 Level2: 版本 ----------
    def specialist_version_probs(self, seat: int, train_gen: int) -> dict[int, float]:
        if train_gen < 1:
            raise ValueError(f'train_gen 从 1 开始: {train_gen}')
        if train_gen == 1:
            return {0: 1.0}
        versions = list(range(1, train_gen))  # 1..g-1;gen0 在 g>=2 后退出采样
        f = np.asarray([(1.0 - self.ledger.xhat((int(seat), v))) ** self.p for v in versions],
                       dtype=np.float64)
        f_sum = float(f.sum())
        if f_sum <= 0.0:
            raise RuntimeError(f'PFSP f 和为 0: seat={seat}, gen={train_gen}, xhat 全为 1?')
        pfsp = (1.0 - self.eta) * f / f_sum + self.eta / float(train_gen - 1)
        q = 0.5 * pfsp
        q[-1] += 0.5  # versions 末尾即最新 g-1
        if not np.isclose(q.sum(), 1.0):
            raise AssertionError(f'版本分布未归一: {q.sum()}')
        return {v: float(q[i]) for i, v in enumerate(versions)}

    def sample_specialist_keys(self, my_seat: int, train_gen: int, count: int) -> list[Key]:
        seat_probs = self.specialist_seat_probs(my_seat)
        seats = self.rng.choice(self.n_seats, size=int(count), p=seat_probs)
        keyed: list[Key | None] = [None] * int(count)
        # 按席位分组批量采版本,避免每个 env 都构造一次分布;positions 保证返回顺序仍逐 env 对齐。
        for seat in sorted(set(int(s) for s in seats)):
            positions = np.nonzero(seats == seat)[0]
            vp = self.specialist_version_probs(seat, train_gen)
            versions = sorted(vp)
            probs = np.asarray([vp[v] for v in versions], dtype=np.float64)
            chosen = self.rng.choice(len(versions), size=len(positions), p=probs)
            for pos, ci in zip(positions, chosen):
                keyed[int(pos)] = (seat, versions[int(ci)])
        if any(k is None for k in keyed):
            raise AssertionError('对手 key 采样重排失败')
        return [k for k in keyed if k is not None]

    # ---------- Meta: 224 扁平 arm ----------
    def meta_probs(self, keys: Sequence[Key], final_gen: int = 16) -> dict[Key, float]:
        if not keys:
            raise ValueError('meta key 集合为空')
        keys = [(int(s), int(g)) for s, g in keys]
        if any(g < 1 or g > final_gen for _, g in keys):
            raise ValueError('meta 池只允许真实训练版本 gen 1..final_gen')
        xhat = np.asarray([self.ledger.xhat(k) for k in keys], dtype=np.float64)
        f = (1.0 - xhat) ** self.p
        f_sum = float(f.sum())
        if f_sum <= 0.0:
            raise RuntimeError('meta PFSP f 和为 0:xhat 全为 1,分布无定义')
        n_keys = len(keys)
        pfsp = f / f_sum
        latest = np.asarray([1.0 if g == final_gen else 0.0 for _, g in keys], dtype=np.float64)
        latest = latest / latest.sum()
        uniform = np.full(n_keys, 1.0 / n_keys, dtype=np.float64)
        q = (self.meta_weights[0] * latest + self.meta_weights[1] * pfsp +
             self.meta_weights[2] * uniform)
        if not np.isclose(q.sum(), 1.0):
            raise AssertionError(f'meta 分布未归一: {q.sum()}')
        return {k: float(q[i]) for i, k in enumerate(keys)}

    def sample_meta_keys(self, keys: Sequence[Key], count: int, final_gen: int = 16) -> list[Key]:
        probs_dict = self.meta_probs(keys, final_gen=final_gen)
        ordered = sorted(probs_dict)
        probs = np.asarray([probs_dict[k] for k in ordered], dtype=np.float64)
        idx = self.rng.choice(len(ordered), size=int(count), p=probs)
        return [ordered[int(i)] for i in idx]

    # ---------- 监控 ----------
    def specialist_level2_entropy(self, seat: int, train_gen: int) -> float:
        return entropy_of_probs(self.specialist_version_probs(seat, train_gen).values())

    def specialist_level2_entropies(self, train_gen: int) -> dict[str, float]:
        return {str(seat): self.specialist_level2_entropy(seat, train_gen)
                for seat in range(self.n_seats)}

    def meta_entropy(self, keys: Sequence[Key], final_gen: int = 16) -> float:
        return entropy_of_probs(self.meta_probs(keys, final_gen=final_gen).values())
