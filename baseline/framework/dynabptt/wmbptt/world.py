"""World model for the balance BPTT loop — wmbench recipe + feet channel.

WMState = cs(55) + feet(2) = 57. The two extra dims carry the feet-force
channels of the env observation (obs[52:54]) so that `compose_obs` stays
identical to real-env obs inside imagination — the dynamics MLP predicts
their step delta alongside the 54-dim cs delta.

Everything else mirrors wmbench.wm (official recipe): normalized input,
zero-init delta MLP, per-dim correction scale, termination head on the
reference-free failure features.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from itertools import pairwise

from ..wmbench import wm as _w

CS_DIM = _w.CS_DIM          # 55
FEET_DIM = 2
STATE_DIM = CS_DIM + FEET_DIM            # 57
FEET = slice(CS_DIM, STATE_DIM)          # [55:57]
ACT_DIM = _w.ACT_DIM
DELTA_DIM = _w.DELTA_DIM + FEET_DIM      # 56
FEAT_DIM = _w.FEAT_DIM + FEET_DIM        # 54  (encode_state + feet)

STEP_DT = _w.STEP_DT

encode_state = _w.encode_state
normalized_state_error = _w.normalized_state_error


def failure_terms(state: Tensor) -> Tensor:
    """Enriched fall features on WMState(57) — leading indicators, not
    just cliff-edge ones. (|z-stand|, |tilt|, |v_b|, |w_b|, 1-phi,
    |feet_L - feet_R|). The phi/velocity/asymmetry terms flag slow
    degradation steps before height/tilt blow up."""
    cs = state[..., :CS_DIM]
    q = _w.quat_normalize(cs[..., _w.QUAT])
    down = cs.new_tensor([0.0, 0.0, -1.0]).expand(*cs.shape[:-1], 3)
    g_b = _w.quat_inverse_apply(q, down)
    z = cs[..., 2]
    height = (z - _w.STANDING_HEIGHT).abs() / 0.25
    tilt = (g_b[..., 2] + 1.0).abs() / 0.8
    speed = cs[..., _w.V].norm(dim=-1) / 2.0
    spin = cs[..., _w.W].norm(dim=-1) / 3.0
    phi_deficit = (1.0 - (-g_b[..., 2]) * z / _w.STANDING_HEIGHT
                   ).clamp(0.0, 2.0)
    asym = (state[..., 55] - state[..., 56]).abs()
    return torch.stack(
        (height, tilt, speed, spin, phi_deficit, asym), dim=-1)


def state_delta_targets(state: Tensor, next_state: Tensor) -> Tensor:
    """(…,57) -> (…,56): cs delta + raw feet delta."""
    return torch.cat((
        _w.state_delta_targets(state[..., :CS_DIM], next_state[..., :CS_DIM]),
        next_state[..., FEET] - state[..., FEET],
    ), dim=-1)


def apply_state_delta(state: Tensor, delta: Tensor) -> Tensor:
    cs = _w.apply_state_delta(state[..., :CS_DIM], delta[..., :_w.DELTA_DIM])
    feet = state[..., FEET] + delta[..., _w.DELTA_DIM:]
    return torch.cat((cs, feet), dim=-1)


def state_errors_57(prediction: Tensor, target: Tensor) -> Tensor:
    """Grouped normalized error: 6 official cs groups + feet (scale .5)."""
    base = torch.stack(
        [(e / s).square().mean(-1)
         for e, s in zip(
             _w.state_errors(prediction[..., :CS_DIM],
                             target[..., :CS_DIM]),
             _w.STATE_SCALES)],
        dim=-1)
    feet_err = ((prediction[..., FEET] - target[..., FEET]) / 0.5
                ).square().mean(-1)
    return torch.cat((base, feet_err[..., None]), dim=-1).mean(-1)


class WorldModel(nn.Module):
    """Delta MLP on WMState(57) + termination head on cs failure terms."""

    def __init__(self, hidden=(1024, 1024, 1024)):
        super().__init__()
        in_dim = FEAT_DIM + ACT_DIM                       # 75
        widths = (in_dim, *hidden, DELTA_DIM)
        layers = []
        for i, (a, b) in enumerate(pairwise(widths)):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.append(nn.ELU())
        self.dynamics = nn.Sequential(*layers)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)
        self.termination_head = nn.Sequential(
            nn.Linear(6, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, 1))
        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))
        self.register_buffer("correction_scale", torch.ones(DELTA_DIM))

    def features(self, state: Tensor, action: Tensor) -> Tensor:
        return torch.cat((encode_state(state[..., :CS_DIM]),
                          state[..., FEET], action), dim=-1)

    @torch.no_grad()
    def fit_normalization(self, state, action, next_state) -> None:
        f = self.features(state, action)
        self.input_mean.copy_(f.mean(0))
        self.input_std.copy_(f.std(0, unbiased=False).clamp_min(1e-3))
        t = state_delta_targets(state, next_state)
        floor = t.new_tensor(
            [1e-3] * (6 + _w.N_JOINTS)      # pose-like cs dims
            + [1e-2] * (6 + _w.N_JOINTS)    # velocity-like cs dims
            + [1e-3] * FEET_DIM)            # feet forces
        self.correction_scale.copy_(
            t.std(0, unbiased=False).maximum(floor))

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        f = (self.features(state, action) - self.input_mean) / self.input_std
        delta = self.dynamics(f) * self.correction_scale
        return apply_state_delta(state, delta)

    def termination(self, next_state: Tensor) -> dict:
        logits = self.termination_head(
            failure_terms(next_state)).squeeze(-1)
        return {"termination_logit": logits,
                "termination_probability": logits.sigmoid()}


def rollout_states(model: WorldModel, state: Tensor, actions: Tensor,
                   mask: Tensor) -> Tensor:
    states = []
    for t in range(actions.shape[1]):
        predicted = model(state, actions[:, t])
        state = torch.where(mask[:, t, None], predicted, state)
        states.append(state)
    return torch.stack(states, 1)


def world_model_loss(prediction: Tensor, logits: Tensor,
                     next_state: Tensor, terminated: Tensor,
                     mask: Tensor):
    bs = mask.shape[0]
    target = torch.where(mask[..., None], next_state, prediction.detach())
    state = (state_errors_57(prediction, target) * mask).sum() / bs
    term = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, terminated.float(), reduction="none").mul(mask).sum() / bs
    return state + term, {"state": state, "termination": term}
