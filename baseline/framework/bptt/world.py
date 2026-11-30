"""World model for DynaBPTT — generic obs-space delta model + heads.

State = the experiment's (possibly sliced) observation space — the same
vector the actor consumes, so the imagined chain feeds the actor
directly with no decoder.  The dynamics is a normalized-input,
zero-init delta MLP: ``s' = s + dynamics(norm(s, a)) * scale``.

Per channel two learned heads, both supervised ONLY on real
``build_trajectories`` labels (they are frozen inside imagination —
gradients flow through them to the actor but never update there):

  * reward head  r̂_c(s, a, s')  — channels declared ``"head"`` in
    ``reward_heads``.  Channels declared ``"analytic"`` skip this head;
    the imagination calls the spec-provided function instead.
  * weight head  ŵ_c(s, a, s')  — channels listed in ``weight_heads``;
    trained on the real ``actor_weight`` labels so gating semantics
    that are not analytically computable on obs (state machines,
    curriculum schedules) still apply inside imagination.  In
    imagination its output is DETACHED — the weight is a constant
    multiplier of the objective, never a gradient channel.
  * termination head P̂_term,c — one BCE head per channel, input is
    ``failure_terms(s')`` when the experiment supplies it, else the raw
    next state.

The joint ``wm_loss`` for a window batch is::

    grouped-state-error + Σ_c term_BCE_c + Σ_c reward_MSE_c
                        + Σ_c weight_MSE_c
"""
from __future__ import annotations

from itertools import pairwise
from typing import Callable, Dict, Mapping, Optional

import torch
from torch import Tensor, nn


def _mlp(in_dim: int, out_dim: int, hidden=(64, 64)) -> nn.Sequential:
    widths = (in_dim, *hidden, out_dim)
    layers = []
    for i, (a, b) in enumerate(pairwise(widths)):
        layers.append(nn.Linear(a, b))
        if i < len(widths) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """Delta-dynamics MLP over obs-space + per-channel heads.

    Args:
        state_dim:  obs/wm-state dimension S.
        act_dim:    action dimension A.
        channels:   channel names needing a learned reward head.
        weight_channels: channel names needing a learned weight head.
        term_channels: channel names needing a termination head.
        feat_fn:    optional ``state -> (…, F)`` termination-feature map
                    (experiment spec).  ``None`` → term head reads the raw
                    next state.
    """

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        reward_channels: tuple = (),
        weight_channels: tuple = (),
        term_channels: tuple = (),
        feat_fn: Optional[Callable[[Tensor], Tensor]] = None,
        feat_dim: Optional[int] = None,
        hidden=(1024, 1024, 1024),
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.feat_fn = feat_fn
        in_dim = self.state_dim + self.act_dim
        widths = (in_dim, *hidden, self.state_dim)
        layers = []
        for i, (a, b) in enumerate(pairwise(widths)):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.append(nn.ELU())
        self.dynamics = nn.Sequential(*layers)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

        fd = int(feat_dim) if feat_dim is not None else self.state_dim
        self.term_heads = nn.ModuleDict(
            {c: _mlp(fd, 1) for c in term_channels})
        self.reward_heads = nn.ModuleDict(
            {c: _mlp(2 * self.state_dim + self.act_dim, 1,
                     hidden=(128, 128)) for c in reward_channels})
        self.weight_heads = nn.ModuleDict(
            {c: _mlp(2 * self.state_dim + self.act_dim, 1,
                     hidden=(64, 64)) for c in weight_channels})

        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))
        self.register_buffer("correction_scale", torch.ones(self.state_dim))

    # --- normalization -----------------------------------------------------

    @torch.no_grad()
    def fit_normalization(self, state, action, next_state,
                          scale_floor: float = 1e-3) -> None:
        f = torch.cat((state, action), dim=-1)
        self.input_mean.copy_(f.mean(0))
        self.input_std.copy_(f.std(0, unbiased=False).clamp_min(1e-3))
        t = next_state - state
        self.correction_scale.copy_(
            t.std(0, unbiased=False).clamp_min(scale_floor))

    # --- dynamics -----------------------------------------------------------

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        f = (torch.cat((state, action), dim=-1)
             - self.input_mean) / self.input_std
        delta = self.dynamics(f) * self.correction_scale
        return state + delta

    # --- heads --------------------------------------------------------------

    def term_features(self, next_state: Tensor) -> Tensor:
        return self.feat_fn(next_state) if self.feat_fn else next_state

    def termination(self, next_state: Tensor) -> Dict[str, Tensor]:
        """{channel: (…,) probability} over the declared term channels."""
        feats = self.term_features(next_state)
        return {c: self.term_heads[c](feats).squeeze(-1).sigmoid()
                for c in self.term_heads}

    def term_logits(self, next_state: Tensor) -> Dict[str, Tensor]:
        feats = self.term_features(next_state)
        return {c: self.term_heads[c](feats).squeeze(-1)
                for c in self.term_heads}

    def reward(self, channel: str, state: Tensor, action: Tensor,
               next_state: Tensor) -> Tensor:
        """Learned reward head — (…,S),(…,A),(…,S) -> (…,)."""
        x = torch.cat((state, action, next_state), dim=-1)
        return self.reward_heads[channel](x).squeeze(-1)

    def weight(self, channel: str, state: Tensor, action: Tensor,
               next_state: Tensor) -> Tensor:
        """Learned weight head — (…,S),(…,A),(…,S) -> (…,)."""
        x = torch.cat((state, action, next_state), dim=-1)
        return self.weight_heads[channel](x).squeeze(-1)


def rollout_states(model: WorldModel, state: Tensor, actions: Tensor,
                   mask: Tensor) -> Tensor:
    """Open-loop autoregressive rollout; frozen past episode end (mask)."""
    states = []
    for t in range(actions.shape[1]):
        predicted = model(state, actions[:, t])
        state = torch.where(mask[:, t, None], predicted, state)
        states.append(state)
    return torch.stack(states, 1)


def wm_loss(model: WorldModel, pred_next: Tensor, batch: Dict[str, Tensor],
            ch_index: Mapping[str, int], reward_channels: tuple,
            term_channels: tuple, weight_channels: tuple = ()):
    """Window-batch loss: state MSE + per-channel term BCE + reward MSE
    + weight MSE.

    ``batch`` keys: ``next_state`` (B,L,S), ``state`` (B,L,S),
    ``action`` (B,L,A), ``done`` (B,L,C), ``rew`` (B,L,C),
    ``aw`` (B,L,C), ``present`` (B,C) — channel-presence flags (a
    channel absent from a trajectory contributes no labels),
    ``mask`` (B,L).  ``ch_index`` maps channel name -> column in the
    (…, C) label tensors.
    """
    bs = batch["mask"].shape[0]
    mask = batch["mask"]
    present = batch.get("present")
    target = torch.where(mask[..., None], batch["next_state"],
                         pred_next.detach())
    state_err = (((pred_next - target) /
                  model.correction_scale.clamp_min(1e-6))
                 .square().mean(-1) * mask).sum() / bs
    term_errs, rew_errs, w_errs = {}, {}, {}
    if term_channels:
        logits = model.term_logits(pred_next)
        for c in term_channels:
            idx = ch_index[c]
            m = mask if present is None else (
                mask & present[:, None, idx])
            term_errs[c] = torch.nn.functional \
                .binary_cross_entropy_with_logits(
                    logits[c], batch["done"][..., idx].float(),
                    reduction="none").mul(m).sum() / bs
    if reward_channels:
        for c in reward_channels:
            idx = ch_index[c]
            m = mask if present is None else (
                mask & present[:, None, idx])
            # Supervised on the REAL next state — the (s,a,s') -> r label
            # semantics live on real transitions; the head must absorb the
            # pred/real domain gap inside imagination.
            r_pred = model.reward(
                c, batch["state"].reshape(-1, batch["state"].shape[-1]),
                batch["action"].reshape(-1, batch["action"].shape[-1]),
                batch["next_state"].reshape(
                    -1, batch["next_state"].shape[-1]),
            ).reshape(mask.shape)
            rew_errs[c] = (((r_pred - batch["rew"][..., idx])
                            .square()) * m).sum() / bs
    if weight_channels:
        for c in weight_channels:
            idx = ch_index[c]
            m = mask if present is None else (
                mask & present[:, None, idx])
            w_pred = model.weight(
                c, batch["state"].reshape(-1, batch["state"].shape[-1]),
                batch["action"].reshape(-1, batch["action"].shape[-1]),
                batch["next_state"].reshape(
                    -1, batch["next_state"].shape[-1]),
            ).reshape(mask.shape)
            w_errs[c] = (((w_pred - batch["aw"][..., idx])
                          .square()) * m).sum() / bs
    total = (state_err + sum(term_errs.values())
             + sum(rew_errs.values()) + sum(w_errs.values()))
    parts = {"state": state_err,
             **{f"term_{c}": v for c, v in term_errs.items()},
             **{f"rew_{c}": v for c, v in rew_errs.items()},
             **{f"w_{c}": v for c, v in w_errs.items()}}
    return total, parts
