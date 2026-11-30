"""Episodic replay buffer for DynaBPTT — obs-mode.

Each stored entry is ONE agent trajectory (already sliced to its
boundary by ``build_trajectories``):

    obs  (T+1, S)   — traj.obs ++ last_obs, the full ego-view obs
                      (opponent dims are latent-driven, modeled by WM);
                      s_0..s_T gives T transitions
    act  (T, A)     — traj.actions
    rew  (T, C)     — per-channel rewards from ChannelData
    done (T, C)     — True only at the last frame where the channel's
                      is_terminated says the episode really ended
    aw   (T, C)     — per-channel actor_weight (scalar broadcast)

Sampling:
  * windows(batch, L) — WM training: L consecutive transitions
  * starts(batch)     — imagine seeds: any visited state + prev action
  * episodes(n)       — whole trajectories for real-MC critic grounding
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor


def make_mask(done_any: Tensor) -> Tensor:
    """(B,L) bool — False past the first done (defensive; stored
    trajectories never extend past their end anyway)."""
    before = torch.cat(
        (torch.zeros_like(done_any[:, :1]), done_any[:, :-1]), 1)
    return ~before.cumsum(1).bool()


class TrajBuffer:
    def __init__(self, device: str, capacity: int = 150_000):
        self.device = device
        self.capacity = int(capacity)
        self.eps: List[Dict[str, Tensor]] = []
        self.transitions = 0
        self._dirty = True
        self._win_idx: List[tuple] = []
        self._start_idx: List[tuple] = []

    # --- ingest -------------------------------------------------------------

    def add(self, obs: np.ndarray, actions: np.ndarray,
            last_obs: np.ndarray,
            channels: Sequence) -> int:
        """Append one trajectory.

        ``channels``: sequence in ``reward_channels()`` order of either
        ``(reward(T,), is_terminated(bool), actor_weight(T,))`` or
        ``None`` — a channel absent from the trajectory contributes no
        labels (its heads/critic are not trained on this entry).
        Returns kept transitions; 0 = dropped entirely.
        """
        S = torch.as_tensor(np.concatenate(
            (obs, last_obs[None]), 0), dtype=torch.float32,
            device=self.device)
        A = torch.as_tensor(actions, dtype=torch.float32,
                            device=self.device)
        T = int(A.shape[0])
        C = len(channels)
        rew = torch.zeros(T, C, dtype=torch.float32, device=self.device)
        done = torch.zeros(T, C, dtype=torch.bool, device=self.device)
        aw = torch.zeros(T, C, dtype=torch.float32, device=self.device)
        present = torch.zeros(C, dtype=torch.bool, device=self.device)
        for i, ch in enumerate(channels):
            if ch is None:
                continue
            r, term, w = ch
            present[i] = True
            rew[:, i] = torch.as_tensor(
                np.asarray(r, dtype=np.float32), device=self.device)
            done[T - 1, i] = bool(term)
            aw[:, i] = torch.as_tensor(
                np.broadcast_to(
                    np.asarray(w, dtype=np.float32), (T,)).copy(),
                device=self.device)

        bad_s = (~torch.isfinite(S)).any(-1)
        bad_a = (~torch.isfinite(A)).any(-1)
        bad_r = (~torch.isfinite(rew)).any(-1)
        if bad_s.any() or bad_a.any() or bad_r.any():
            n = min(
                int(torch.nonzero(bad_s).min()) - 1
                if bad_s.any() else 10 ** 9,
                int(torch.nonzero(bad_a).min())
                if bad_a.any() else 10 ** 9,
                int(torch.nonzero(bad_r).min())
                if bad_r.any() else 10 ** 9)
            if n < 1:
                return 0
            S, A = S[:n + 1], A[:n]
            rew, done, aw = rew[:n], done[:n], aw[:n]
            done[-1] = True
            T = n
        self.eps.append({"obs": S, "act": A, "rew": rew,
                         "done": done, "aw": aw, "present": present})
        self.transitions += T
        while self.transitions > self.capacity and self.eps:
            self.transitions -= int(self.eps[0]["act"].shape[0])
            self.eps.pop(0)
        self._dirty = True
        return T

    # --- index --------------------------------------------------------------

    def _rebuild_index(self, window: int = 8) -> None:
        self._win_idx, self._start_idx = [], []
        for i, e in enumerate(self.eps):
            T = int(e["act"].shape[0])
            self._win_idx += [(i, t) for t in range(T - window + 1)]
            # any visited state is a legal imagination seed
            self._start_idx += [(i, t) for t in range(T + 1)]
        self._dirty = False

    def _ensure_index(self) -> None:
        if self._dirty:
            self._rebuild_index()

    # --- WM training ---------------------------------------------------------

    def sample_windows(self, batch: int, length: int,
                       gen: torch.Generator) -> Optional[Dict[str, Tensor]]:
        self._ensure_index()
        if not self._win_idx:
            return None
        idx = torch.randint(len(self._win_idx), (batch,),
                            generator=gen, device=self.device)
        sel = [self._win_idx[int(i)] for i in idx]
        return {
            "state": torch.stack([self.eps[e]["obs"][t:t + length]
                                  for e, t in sel]),
            "action": torch.stack([self.eps[e]["act"][t:t + length]
                                   for e, t in sel]),
            "next_state": torch.stack(
                [self.eps[e]["obs"][t + 1:t + length + 1]
                 for e, t in sel]),
            "done": torch.stack([self.eps[e]["done"][t:t + length]
                                 for e, t in sel]),
            "rew": torch.stack([self.eps[e]["rew"][t:t + length]
                                for e, t in sel]),
            "aw": torch.stack([self.eps[e]["aw"][t:t + length]
                               for e, t in sel]),
            "present": torch.stack([self.eps[e]["present"]
                                    for e, t in sel]),
            "mask": make_mask(torch.stack(
                [self.eps[e]["done"][t:t + length].any(-1)
                 for e, t in sel])),
        }

    def sample_episodes(self, n: int, gen: torch.Generator) -> list:
        if not self.eps:
            return []
        idx = torch.randint(len(self.eps), (n,), generator=gen,
                            device=self.device)
        return [self.eps[int(i)] for i in idx]

    # --- imagine starts -------------------------------------------------------

    def sample_starts(self, batch: int,
                      gen: torch.Generator) -> Optional[Dict[str, Tensor]]:
        self._ensure_index()
        if not self._start_idx:
            return None
        idx = torch.randint(len(self._start_idx), (batch,),
                            generator=gen, device=self.device)
        sel = [self._start_idx[int(i)] for i in idx]
        obs0, prev_a = [], []
        for e, t in sel:
            ep = self.eps[e]
            obs0.append(ep["obs"][t])
            prev_a.append(ep["act"][t - 1] if t > 0
                          else torch.zeros_like(ep["act"][0]))
        return {"obs": torch.stack(obs0),
                "prev_act": torch.stack(prev_a)}
