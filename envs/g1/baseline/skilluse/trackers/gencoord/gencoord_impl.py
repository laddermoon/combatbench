"""Pure-torch GenCoord SuperMimic inference adapter for the combat graph harness.

This intentionally does not import mjlab_research/supermimic: the two mjlab
generations cannot coexist in one Python process.  The implementation below is
a bit-for-bit inference-port of the tensor construction documented in
trackers/supermimic/TASKSPEC.md and validated against the reproduction env.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

GENCOORD_CKPT = Path('/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt')
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
NUM_JOINTS = 29
REP_STATE_DIM = 68
ACTOR_GOAL_DIM = 640
GOAL_OBS_LEAD_FRAMES = 0  # post-update observations index the current motion frame


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., 1:]
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (q[..., :1] * uv + uuv)


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_inv(q), v)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ), dim=-1)


def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack((
        1 - two_s * (j*j + k*k), two_s * (i*j - k*r), two_s * (i*k + j*r),
        two_s * (i*j + k*r), 1 - two_s * (i*i + k*k), two_s * (j*k - i*r),
        two_s * (i*k - j*r), two_s * (j*k + i*r), 1 - two_s * (i*i + j*j),
    ), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def quat_to_rot6d_upstream(q: torch.Tensor) -> torch.Tensor:
    """Upstream's exact rot6 layout (matrix rows 0:2 flattened; do not 'fix')."""
    return matrix_from_quat(q)[..., :2].flatten(-2, -1)


def gencoord_rep_state(root_pos: torch.Tensor, root_quat: torch.Tensor,
                       joint_pos: torch.Tensor, root_lin_vel: torch.Tensor,
                       root_ang_vel: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
    """[z,g_b,v_b,w_b,qj,vj], total 68 dims for G1-29DoF."""
    world_down = torch.zeros_like(root_lin_vel)
    world_down[..., 2] = -1.0
    return torch.cat((
        root_pos[..., 2:3],
        quat_apply_inverse(root_quat, world_down),
        quat_apply_inverse(root_quat, root_lin_vel),
        quat_apply_inverse(root_quat, root_ang_vel),
        joint_pos,
        joint_vel,
    ), dim=-1)


def actor_goal_from_reference(root_quat: torch.Tensor, ref: dict[str, torch.Tensor]) -> torch.Tensor:
    """Build the 640d actor goal: 10 frames × [qj29,vj29] + rel-anchor-rot6.

    ``ref`` must already contain the 10-frame stride-5 anchored window.  Only
    orientation uses the current root; translation is world-model-only and is
    deliberately absent from the actor input.
    """
    jp = ref['joint_pos']   # [B,10,29]
    jv = ref['joint_vel']   # [B,10,29]
    if jp.shape[-1] != NUM_JOINTS or jv.shape != jp.shape:
        raise ValueError(f'bad reference joint shapes: {jp.shape=} {jv.shape=}')
    content = torch.cat((jp, jv), dim=-1).reshape(jp.shape[0], -1)  # per frame [qj,vj]
    target_q = ref['body_quat_w'][..., 0, :]  # pelvis anchor, [B,10,4]
    b, n = target_q.shape[:2]
    root_q = root_quat[:, None, :].expand(b, n, 4).reshape(-1, 4)
    rel_q = quat_mul(quat_inv(root_q), target_q.reshape(-1, 4))
    rel_ori = quat_to_rot6d_upstream(rel_q).reshape(b, -1)
    goal = torch.cat((content, rel_ori), dim=-1)
    if goal.shape[-1] != ACTOR_GOAL_DIM:
        raise ValueError(f'actor goal dim {goal.shape[-1]} != {ACTOR_GOAL_DIM}')
    return goal


class FrozenEmpiricalNormalization(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eps = 1e-2
        self.register_buffer('_mean', torch.zeros(1, dim))
        self.register_buffer('_var', torch.ones(1, dim))
        self.register_buffer('_std', torch.ones(1, dim))
        self.register_buffer('count', torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


def build_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(cur, h), nn.LayerNorm(h), nn.GELU()]
        cur = h
    layers.append(nn.Linear(cur, output_dim))
    return nn.Sequential(*layers)


class GenCoordActor(nn.Module):
    """State-dict-compatible minimal copy of supermimic.models.MultiEncoderAE."""

    def __init__(self):
        super().__init__()
        hidden = (2048, 1024, 512, 256)
        self.obs_normalizer = FrozenEmpiricalNormalization(REP_STATE_DIM)
        self.goal_normalizers = nn.ModuleDict({
            'motion': FrozenEmpiricalNormalization(ACTOR_GOAL_DIM),
            'velocity': FrozenEmpiricalNormalization(3),
        })
        self.encoders = nn.ModuleDict({
            'motion': build_mlp(ACTOR_GOAL_DIM, hidden, 32),
            'velocity': build_mlp(3, hidden, 32),
        })
        self.decoder = build_mlp(32 + REP_STATE_DIM, hidden, NUM_JOINTS)

    def forward_motion(self, rep_state: torch.Tensor, goal_motion: torch.Tensor) -> torch.Tensor:
        goal_n = self.goal_normalizers['motion'](goal_motion)
        z = torch.tanh(self.encoders['motion'](goal_n))
        hist_n = self.obs_normalizer(rep_state.unsqueeze(1))
        return self.decoder(torch.cat((z, hist_n.flatten(start_dim=1)), dim=-1))


class GenCoordTracker:
    """Loaded reproduction checkpoint plus input assembly helpers."""

    def __init__(self, checkpoint: str | Path | None = None, device: str = 'cuda:0'):
        self.device = device
        self.checkpoint = Path(checkpoint) if checkpoint is not None else GENCOORD_CKPT
        self.actor = GenCoordActor().to(device)
        sd = torch.load(self.checkpoint, map_location=device)
        self.actor.load_state_dict(sd, strict=True)
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)

    def rep_state(self, entity) -> torch.Tensor:
        data = entity.data
        return gencoord_rep_state(
            data.root_link_pos_w,
            data.root_link_quat_w,
            data.joint_pos,
            data.root_link_lin_vel_w,
            data.root_link_ang_vel_w,
            data.joint_vel,
        )

    @torch.no_grad()
    def act(self, entity, ref: dict[str, torch.Tensor]) -> torch.Tensor:
        rep = self.rep_state(entity)
        goal = actor_goal_from_reference(entity.data.root_link_quat_w, ref)
        return self.actor.forward_motion(rep, goal)


# ---- validation-side tracking reward (Appendix-F-style / xmlswap metric) ----

def rotation_error_magnitude(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Quaternion angular distance in radians."""
    dot = (q1 * q2).sum(dim=-1).abs().clamp(max=1.0 - 1e-7)
    return 2.0 * torch.acos(dot)


def yaw_quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(*yaw.shape, 4, device=yaw.device, dtype=yaw.dtype)
    half = yaw * 0.5
    out[..., 0] = torch.cos(half)
    out[..., 3] = torch.sin(half)
    return out


def yaw_of_quat(q: torch.Tensor) -> torch.Tensor:
    return torch.atan2(2.0 * (q[..., 0]*q[..., 3] + q[..., 1]*q[..., 2]),
                       1.0 - 2.0 * (q[..., 2]**2 + q[..., 3]**2))


def tracking_reward_gencoord(entity, ref_now: dict[str, torch.Tensor], action: torch.Tensor,
                             last_action: torch.Tensor, soft_limits: torch.Tensor,
                             dt: float = 0.02) -> torch.Tensor:
    """Reconstruct the 8-term xmlswap reward for one control step.

    Positive terms sum to 5.0, so cfg-normalized return divides accumulated reward
    by ``0.1 * steps`` at 50Hz. ``ref_now`` is the anchored reference at the current
    frame for the 14 tracked bodies.  This is for validation only, not training.
    """
    data = entity.data
    body_ids = [entity.body_names.index(n) for n in (
        'pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
        'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link', 'torso_link',
        'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
        'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link')]
    idx = torch.as_tensor(body_ids, dtype=torch.long, device=data.root_link_pos_w.device)
    pred_pos = data.body_link_pos_w[:, idx]
    pred_quat = data.body_link_quat_w[:, idx]
    pred_lv = data.body_link_lin_vel_w[:, idx]
    pred_av = data.body_link_ang_vel_w[:, idx]
    tgt_pos = ref_now['body_pos_w'][:, 0]
    tgt_quat = ref_now['body_quat_w'][:, 0]
    tgt_lv = ref_now['body_lin_vel_w'][:, 0]
    tgt_av = ref_now['body_ang_vel_w'][:, 0]

    # Re-anchor relative targets to current root xy + yaw, exactly as MotionCommand.
    root_pos = pred_pos[:, 0]
    root_quat = pred_quat[:, 0]
    yaw = yaw_quat_from_yaw(yaw_of_quat(quat_mul(root_quat, quat_inv(tgt_quat[:, 0]))))
    yaw_exp = yaw[:, None, :].expand(-1, tgt_pos.shape[1], -1)
    delta_pos = torch.cat((root_pos[:, :2], tgt_pos[:, 0, 2:3]), dim=-1)
    rel_pos = delta_pos[:, None, :] + quat_apply(yaw_exp, tgt_pos - tgt_pos[:, 0:1, :])
    rel_quat = quat_mul(yaw_exp, tgt_quat)
    rel_lv = quat_apply(yaw_exp, tgt_lv)
    rel_av = quat_apply(yaw_exp, tgt_av)

    reward = (
        0.5 * torch.exp(-((pred_pos[:, 0] - tgt_pos[:, 0]) ** 2).sum(-1) / 0.3**2)
        + 0.5 * torch.exp(-(rotation_error_magnitude(pred_quat[:, 0], tgt_quat[:, 0]) ** 2) / 0.4**2)
        + torch.exp(-(((pred_pos - rel_pos) ** 2).sum(-1).mean(-1)) / 0.3**2)
        + torch.exp(-((rotation_error_magnitude(pred_quat, rel_quat) ** 2).mean(-1)) / 0.4**2)
        + torch.exp(-(((pred_lv - rel_lv) ** 2).sum(-1).mean(-1)) / 1.0**2)
        + torch.exp(-(((pred_av - rel_av) ** 2).sum(-1).mean(-1)) / 3.14**2)
    )
    action_rate = ((action - last_action) ** 2).sum(-1)
    qj = data.joint_pos
    lo, hi = soft_limits.unbind(-1)
    if lo.dim() == 3:
        lo, hi = lo[0], hi[0]
    joint_limit = ((lo - qj).clamp(min=0) + (qj - hi).clamp(min=0)).sum(-1)
    return dt * (reward - 0.1 * action_rate - 10.0 * joint_limit)
