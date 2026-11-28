"""SuperMimic-faithful world model for the humanoid21 env — Path 2 port.

WMState = raw 55-dim core state:
    [root_pos(3), root_quat wxyz(4), root_vel_local(3),
     root_ang_vel_local(3), joint_pos_norm(21), joint_vel_norm(21)]

Note ours stores *body-frame* velocities already (official stores world
frame and rotates in encode_state); the port keeps body frame
consistently — the math below is the body-frame equivalent of the
official world-frame formulas:

    official dv = q^-1 (v'_w - v_w)   =>   v'_b = (q'^-1 q)(v_b + dv)

Layout of the predicted delta (54 dims):
    dp(3) rotvec dr(3) dqj(21) dv(3) dw(3) dqd(21)
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from itertools import pairwise

CS_DIM = 55
N_JOINTS = 21
ACT_DIM = 21
DELTA_DIM = 3 + 3 + N_JOINTS + 3 + 3 + N_JOINTS   # 54
FEAT_DIM = 1 + 3 + 3 + 3 + N_JOINTS + N_JOINTS    # 52  (= encode_state out)

# cs slices
POS = slice(0, 3)
QUAT = slice(3, 7)
V = slice(7, 10)
W = slice(10, 13)
QJ = slice(13, 13 + N_JOINTS)
QD = slice(13 + N_JOINTS, 55)

# official STATE_SCALES ordering: pos, ori, joints, linvel, angvel, jvel
GROUPS = (3, 3, N_JOINTS, 3, 3, N_JOINTS)
STATE_SCALES = (0.3, 0.4, 0.3, 1.0, 3.14, 5.0)

STEP_DT = 0.05          # our control dt (25 substeps x 2ms)
STANDING_HEIGHT = 1.28  # reference for the failure feature

# delta slices
D_DP = slice(0, 3)
D_DR = slice(3, 6)
D_DQJ = slice(6, 6 + N_JOINTS)
D_DV = slice(6 + N_JOINTS, 9 + N_JOINTS)
D_DW = slice(9 + N_JOINTS, 12 + N_JOINTS)
D_DQD = slice(12 + N_JOINTS, 12 + 2 * N_JOINTS)


# --- quaternion helpers (wxyz) -------------------------------------------

def quat_normalize(q: Tensor) -> Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), dim=-1)


def quat_conjugate(q: Tensor) -> Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_apply(q: Tensor, v: Tensor) -> Tensor:
    qw, qx, qy, qz = quat_normalize(q).unbind(-1)
    vx, vy, vz = v.unbind(-1)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return torch.stack((
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ), dim=-1)


def quat_inverse_apply(q: Tensor, v: Tensor) -> Tensor:
    return quat_apply(quat_conjugate(q), v)


def rotvec_to_quat(rv: Tensor) -> Tensor:
    angle = rv.norm(dim=-1, keepdim=True)
    axis = rv / angle.clamp_min(1e-8)
    half = 0.5 * angle
    return torch.cat((torch.cos(half), axis * torch.sin(half)), dim=-1)


def quat_to_rotvec(q: Tensor) -> Tensor:
    q = quat_normalize(q)
    w = q[..., :1].clamp(-1.0, 1.0)
    vec = q[..., 1:]
    angle = 2.0 * torch.acos(w)
    s = torch.sin(0.5 * angle).clamp_min(1e-8)
    # shortest rotation: fold angle > pi back via vec sign
    sign = torch.where(angle > torch.pi, -1.0, 1.0)
    angle = torch.where(angle > torch.pi, 2 * torch.pi - angle, angle)
    return sign * vec / s * angle


def quat_integrate(q: Tensor, w_world: Tensor, dt: float) -> Tensor:
    omega = torch.cat((torch.zeros_like(w_world[..., :1]), w_world), dim=-1)
    return quat_normalize(q + 0.5 * dt * quat_mul(omega, q))


# --- official ports --------------------------------------------------------

def encode_state(state: Tensor) -> Tensor:
    """cs(55) -> SE(2)-invariant features: z, g_b, v_b, w_b, qj, qd."""
    q = quat_normalize(state[..., QUAT])
    down = state.new_tensor([0.0, 0.0, -1.0]).expand(*state.shape[:-1], 3)
    return torch.cat((
        state[..., 2:3],
        quat_inverse_apply(q, down),
        state[..., V],
        state[..., W],
        state[..., QJ],
        state[..., QD],
    ), dim=-1)


def state_delta_targets(state: Tensor, next_state: Tensor) -> Tensor:
    """One-step deltas expressed in the CURRENT root frame."""
    q = quat_normalize(state[..., QUAT])
    qp = quat_normalize(next_state[..., QUAT])
    dq_rel = quat_mul(quat_conjugate(q), qp)          # q^-1 q'
    return torch.cat((
        quat_inverse_apply(q, next_state[..., POS] - state[..., POS]),
        quat_to_rotvec(dq_rel),
        next_state[..., QJ] - state[..., QJ],
        quat_apply(dq_rel, next_state[..., V]) - state[..., V],
        quat_apply(dq_rel, next_state[..., W]) - state[..., W],
        next_state[..., QD] - state[..., QD],
    ), dim=-1)


def apply_state_delta(state: Tensor, delta: Tensor) -> Tensor:
    q = quat_normalize(state[..., QUAT])
    qp = quat_normalize(quat_mul(q, rotvec_to_quat(delta[..., D_DR])))
    dq_rel = quat_mul(quat_conjugate(qp), q)          # q'^-1 q
    return torch.cat((
        state[..., POS] + quat_apply(q, delta[..., D_DP]),
        qp,
        quat_apply(dq_rel, state[..., V] + delta[..., D_DV]),
        quat_apply(dq_rel, state[..., W] + delta[..., D_DW]),
        state[..., QJ] + delta[..., D_DQJ],
        state[..., QD] + delta[..., D_DQD],
    ), dim=-1)


def integrate(state: Tensor) -> Tensor:
    """Constant-velocity baseline: hold world-frame twist and joint vel."""
    q = quat_normalize(state[..., QUAT])
    v_w = quat_apply(q, state[..., V])
    w_w = quat_apply(q, state[..., W])
    pos = state[..., POS] + v_w * STEP_DT
    qp = quat_integrate(q, w_w, STEP_DT)
    qcp = quat_conjugate(qp)
    return torch.cat((
        pos,
        qp,
        quat_apply(qcp, v_w),                          # same v_w in new frame
        quat_apply(qcp, w_w),
        state[..., QJ] + state[..., QD] * STEP_DT,
        state[..., QD],
    ), dim=-1)


def state_errors(prediction: Tensor, target: Tensor):
    return (
        prediction[..., POS] - target[..., POS],
        quat_to_rotvec(
            quat_mul(quat_conjugate(target[..., QUAT]),
                     quat_normalize(prediction[..., QUAT]))),
        prediction[..., QJ] - target[..., QJ],
        prediction[..., V] - target[..., V],
        prediction[..., W] - target[..., W],
        prediction[..., QD] - target[..., QD],
    )


def normalized_state_error(prediction: Tensor, target: Tensor) -> Tensor:
    return torch.stack(
        [(err / scale).square().mean(-1)
         for err, scale in zip(state_errors(prediction, target), STATE_SCALES)],
        dim=-1).mean(-1)


def failure_terms(state: Tensor) -> Tensor:
    """Reference-free fall features: |z - stand| and |g_b_z + 1|."""
    q = quat_normalize(state[..., QUAT])
    down = state.new_tensor([0.0, 0.0, -1.0]).expand(*state.shape[:-1], 3)
    g_b = quat_inverse_apply(q, down)
    height = (state[..., 2] - STANDING_HEIGHT).abs()
    tilt = (g_b[..., 2] + 1.0).abs()
    return torch.stack((height / 0.25, tilt / 0.8), dim=-1)


class WorldModel(nn.Module):
    """Official port: normalized input -> delta MLP (zero-init) -> scale."""

    def __init__(self, hidden=(2048, 2048, 2048)):
        super().__init__()
        in_dim = FEAT_DIM + ACT_DIM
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
            nn.Linear(2, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, 1))
        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))
        self.register_buffer("correction_scale", torch.ones(DELTA_DIM))

    def features(self, state: Tensor, action: Tensor) -> Tensor:
        return torch.cat((encode_state(state), action), dim=-1)

    @torch.no_grad()
    def fit_normalization(self, state, action, next_state) -> None:
        f = self.features(state, action)
        self.input_mean.copy_(f.mean(0))
        self.input_std.copy_(f.std(0, unbiased=False).clamp_min(1e-3))
        t = state_delta_targets(state, next_state)
        # official floors: 1e-3 for pose-like dims, 1e-2 for velocity-like
        floor = t.new_tensor(
            [1e-3] * (6 + N_JOINTS) + [1e-2] * (6 + N_JOINTS))
        self.correction_scale.copy_(
            t.std(0, unbiased=False).maximum(floor))

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        f = (self.features(state, action) - self.input_mean) / self.input_std
        delta = self.dynamics(f) * self.correction_scale
        return apply_state_delta(state, delta)

    def termination(self, next_state: Tensor) -> dict:
        logits = self.termination_head(failure_terms(next_state)).squeeze(-1)
        return {"termination_logit": logits,
                "termination_probability": logits.sigmoid()}


def rollout_states(model: WorldModel, state: Tensor, actions: Tensor,
                   mask: Tensor) -> Tensor:
    """Autoregressive open-loop rollout; frozen past episode end (mask)."""
    states = []
    for t in range(actions.shape[1]):
        predicted = model(state, actions[:, t])
        state = torch.where(mask[:, t, None], predicted, state)
        states.append(state)
    return torch.stack(states, 1)


def rollout_baseline(state: Tensor, length: int, mask: Tensor) -> Tensor:
    """Constant-velocity integration for comparison (no learning)."""
    states = []
    for t in range(length):
        predicted = integrate(state)
        state = torch.where(mask[:, t, None], predicted, state)
        states.append(state)
    return torch.stack(states, 1)


def world_model_loss(prediction: Tensor, logits: Tensor,
                     next_state: Tensor, terminated: Tensor,
                     mask: Tensor):
    """Grouped normalized multi-step state MSE + termination BCE."""
    bs = mask.shape[0]
    target = torch.where(mask[..., None], next_state, prediction.detach())
    state = (normalized_state_error(prediction, target) * mask).sum() / bs
    term = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, terminated.float(), reduction="none").mul(mask).sum() / bs
    return state + term, {"state": state, "termination": term}
