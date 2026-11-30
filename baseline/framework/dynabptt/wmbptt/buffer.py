"""Episodic replay buffer — slides by whole episodes.

Stores per-episode GPU tensors:
    cs   (T+1, 55)   core states incl. initial
    feet (T+1, 2)    feet-force channels (env obs[52:54]) incl. initial
    act  (T, 21)     executed (clipped, noisy) actions
    term (T,)        bool: transition t -> t+1 terminated the episode

Two sampling modes:
  * windows(batch, L) — WM training: L consecutive transitions
  * starts(batch, H)  — imagine seeds: any visited point + rebuilt
    obs history of the last HISTORY steps (front-padded with the
    episode's first obs), plus the previous action for the
    smoothness term.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import Tensor

from ..hybrid_ppo import gencoord as gc
from ..smbptt.task import compose_obs

HISTORY = 10


def obs_of(cs: Tensor, feet: Tensor) -> Tensor:
    """(…,55)+(…,2) -> composed 57-dim obs (exact vs env, verified)."""
    return compose_obs(gc.represent(cs), cs[..., :7], feet)


def make_mask(terminated: Tensor) -> Tensor:
    done_before = torch.cat(
        (torch.zeros_like(terminated[:, :1]), terminated[:, :-1]), 1)
    return ~done_before.cumsum(1).bool()


class ReplayBuffer:
    def __init__(self, device: str, capacity: int = 65536):
        self.device = device
        self.capacity = capacity
        self.eps: List[Dict[str, Tensor]] = []
        self.transitions = 0
        self._dirty = True
        self._win_idx: List[tuple] = []
        self._start_idx: List[tuple] = []

    def add(self, ep: Dict[str, Tensor]) -> int:
        """Append an episode; truncate at first non-finite element.

        A single NaN/inf in cs/feet/act would poison every downstream
        loss (grad-clip cannot fix NaN grads — it multiplies them by a
        NaN scale). Returns kept transitions; 0 means the episode was
        dropped entirely. Caller should log nonzero drop counts."""
        bad_s = (~torch.isfinite(ep["cs"])).any(-1) | \
                (~torch.isfinite(ep["feet"])).any(-1)     # (T+1,)
        bad_a = (~torch.isfinite(ep["act"])).any(-1)      # (T,)
        if bad_s.any() or bad_a.any():
            # cs[k] non-finite -> transition k-1 already poisoned;
            # act[k] non-finite -> transition k poisoned.
            n = min(int(torch.nonzero(bad_s).min()) - 1
                    if bad_s.any() else 10**9,
                    int(torch.nonzero(bad_a).min())
                    if bad_a.any() else 10**9)
            if n < 1:
                return 0
            ep = {"cs": ep["cs"][:n + 1], "feet": ep["feet"][:n + 1],
                  "act": ep["act"][:n], "term": ep["term"][:n]}
            ep["term"][-1] = True
        self.eps.append(ep)
        self.transitions += int(ep["act"].shape[0])
        while self.transitions > self.capacity and self.eps:
            self.transitions -= int(self.eps[0]["act"].shape[0])
            self.eps.pop(0)
        self._dirty = True
        return int(ep["act"].shape[0])

    def _rebuild_index(self, window: int = 8) -> None:
        self._win_idx, self._start_idx = [], []
        for i, e in enumerate(self.eps):
            T = int(e["act"].shape[0])
            self._win_idx += [(i, t) for t in range(T - window + 1)]
            self._start_idx += [(i, t) for t in range(T)]
        self._dirty = False

    def _ensure_index(self) -> None:
        if self._dirty:
            self._rebuild_index()

    # --- WM training ------------------------------------------------------

    def sample_windows(self, batch: int, length: int,
                       gen: torch.Generator) -> Optional[Dict[str, Tensor]]:
        self._ensure_index()
        if not self._win_idx:
            return None
        idx = torch.randint(len(self._win_idx), (batch,),
                            generator=gen, device=self.device)
        sel = [self._win_idx[int(i)] for i in idx]
        out = {
            "state": torch.stack([self.eps[e]["cs"][t:t + length]
                                  for e, t in sel]),
            "feet": torch.stack([self.eps[e]["feet"][t:t + length]
                                 for e, t in sel]),
            "action": torch.stack([self.eps[e]["act"][t:t + length]
                                   for e, t in sel]),
            "next_state": torch.stack(
                [torch.cat((self.eps[e]["cs"][t + 1:t + length + 1],
                            self.eps[e]["feet"][t + 1:t + length + 1]),
                           dim=-1) for e, t in sel]),
            "terminated": torch.stack(
                [self.eps[e]["term"][t:t + length] for e, t in sel]),
        }
        out["state57"] = torch.cat(
            (out["state"], out["feet"]), dim=-1)
        return out

    def sample_episodes(self, n: int, gen: torch.Generator) -> list:
        """Uniform episodes (whole trajectories, for real-data critic fit)."""
        if not self.eps:
            return []
        idx = torch.randint(len(self.eps), (n,), generator=gen,
                            device=self.device)
        return [self.eps[int(i)] for i in idx]

    # --- imagine starts ---------------------------------------------------

    def sample_starts(self, batch: int,
                      gen: torch.Generator) -> Optional[Dict[str, Tensor]]:
        """Any visited point. History = obs of last HISTORY steps."""
        self._ensure_index()
        if not self._start_idx:
            return None
        idx = torch.randint(len(self._start_idx), (batch,),
                            generator=gen, device=self.device)
        sel = [self._start_idx[int(i)] for i in idx]
        cs0, feet0, hist, prev_a = [], [], [], []
        for e, t in sel:
            ep = self.eps[e]
            lo = max(0, t - HISTORY + 1)
            cs_w = ep["cs"][lo:t + 1]              # (K,55), K<=HISTORY
            ft_w = ep["feet"][lo:t + 1]
            pad = HISTORY - cs_w.shape[0]
            if pad:
                cs_w = torch.cat((cs_w[:1].expand(pad, -1), cs_w), 0)
                ft_w = torch.cat((ft_w[:1].expand(pad, -1), ft_w), 0)
            cs0.append(ep["cs"][t])
            feet0.append(ep["feet"][t])
            hist.append(obs_of(cs_w, ft_w))
            prev_a.append(ep["act"][t - 1] if t > 0
                          else torch.zeros_like(ep["act"][0]))
        return {
            "state57": torch.cat(
                (torch.stack(cs0), torch.stack(feet0)), dim=-1),
            "history": torch.stack(hist),          # (B,10,57)
            "prev_act": torch.stack(prev_a),       # (B,21)
        }
