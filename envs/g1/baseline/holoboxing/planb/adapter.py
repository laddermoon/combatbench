"""WIP skeleton (not yet validated) — Vectorized obs152 -> obs1097 reconstruction.

STATUS: initial draft written 2026-12-08, NOT yet run/tested. Missing pieces:
keypoint velocity reconstruction (subtree_com detail), 10-frame history
management + reframe_c batch integration, reference decode torch port,
lower obs vectorization. See PLAN_B.md milestones. Do not use as-is.

Original docstring:
Vectorized obs152 -> obs1097 reconstruction for Plan B training.

Batch-native torch implementation of the same math as the deployment-time
per-row chain (submission/chain_core.py), with one structural shortcut:
instead of mujoco FK, ground-truth link poses from the mjlab env are
transformed into the reconstructed internal frame via rigid-body identities:

    p_internal = p_root_est + R_est R_true^T (p_true - p_root_true)
    q_internal = q_root_est * inv(q_root_true) * q_true

which is exactly what deployment-time FK would produce (rigid chain), at GPU
batch throughput. Train-input distribution therefore matches deploy-input
distribution, including the opponent collision-offset keypoint approximation
(taken from obs152 itself).
"""

import sys

import torch

HOLOMOTION_ROOT = "/data1/mono/things/combatbench-research/learn/HoloMotion"
if HOLOMOTION_ROOT not in sys.path:
    sys.path.insert(0, HOLOMOTION_ROOT)

from holoboxing.evaluation.runtime import representation as hb_repr  # noqa: E402

DT = 0.02
HISTORY = 10

# obs152 layout constants
OPP_KP_POS_BASE = {"torso": 113, "left_hand": 119, "right_hand": 122,
                   "left_foot": 125, "right_foot": 128}
# input link order: pelvis, left_wrist, right_wrist, left_ankle, right_ankle
OPP_ORDER = ("torso", "left_hand", "right_hand", "left_foot", "right_foot")

MJLAB_DEFAULT_SCENE = torch.tensor([
    -0.312, 0, 0, 0.669, -0.363, 0,
    -0.312, 0, 0, 0.669, -0.363, 0,
    0, 0, 0,
    0.2, 0.2, 0, 0.6, 0, 0, 0,
    0.2, -0.2, 0, 0.6, 0, 0, 0,
], dtype=torch.float32)


def quat_mul_wxyz(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    v = (a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:]
         + torch.cross(a[..., 1:], b[..., 1:], dim=-1))
    return torch.cat((w, v), -1)


def quat_inv_wxyz(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def quat_apply_wxyz(q, v):
    qv = torch.cat((torch.zeros_like(v[..., :1]), v), -1)
    return quat_mul_wxyz(quat_mul_wxyz(q, qv), quat_inv_wxyz(q))[..., 1:]


def matrix_from_quat_wxyz(q):
    return hb_repr.matrix(q)


def orientation_from_gravity_yaw_torch(grav_b, yaw):
    """(B,3,3) R_wb from gravity (B,3) and yaw (B,). Mirrors numpy version."""
    z_b = -grav_b
    z_b = z_b / z_b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x_tmp = torch.where(
        (z_b[:, 0].abs() < 0.9)[:, None],
        torch.tensor([1.0, 0.0, 0.0], device=z_b.device).expand_as(z_b),
        torch.tensor([0.0, 1.0, 0.0], device=z_b.device).expand_as(z_b),
    )
    y_b = torch.cross(z_b, x_tmp, dim=-1)
    y_b = y_b / y_b.norm(dim=-1, keepdim=True)
    x_b = torch.cross(y_b, z_b, dim=-1)
    r_bw_zero = torch.stack((x_b, y_b, z_b), dim=-1)  # columns = world axes in body
    c, s = torch.cos(yaw), torch.sin(yaw)
    zeros, ones = torch.zeros_like(c), torch.ones_like(c)
    rz = torch.stack(
        (c, -s, zeros, s, c, zeros, zeros, zeros, ones), dim=-1
    ).reshape(-1, 3, 3)
    return rz @ r_bw_zero.transpose(-1, -2)


def quat_from_matrix_wxyz_torch(m):
    """Batched wxyz quaternion from (B,3,3) rotation matrix."""
    B = m.shape[0]
    t = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    q = torch.zeros((B, 4), device=m.device, dtype=m.dtype)
    # numerical stable path per-row via trace branch
    pos = t > 0
    s_pos = torch.sqrt(t[pos] + 1.0) * 2
    q[pos, 0] = 0.25 * s_pos
    q[pos, 1] = (m[pos, 2, 1] - m[pos, 1, 2]) / s_pos
    q[pos, 2] = (m[pos, 0, 2] - m[pos, 2, 0]) / s_pos
    q[pos, 3] = (m[pos, 1, 0] - m[pos, 0, 1]) / s_pos
    for i in range(3):
        mask = (~pos) & (m.diagonal(dim1=-2, dim2=-1).argmax(-1) == i)
        if not mask.any():
            continue
        mm = m[mask]
        if i == 0:
            s = torch.sqrt(1.0 + mm[:, 0, 0] - mm[:, 1, 1] - mm[:, 2, 2]) * 2
            vals = torch.stack(((mm[:, 2, 1] - mm[:, 1, 2]) / s, 0.25 * s,
                                (mm[:, 0, 1] + mm[:, 1, 0]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s), -1)
        elif i == 1:
            s = torch.sqrt(1.0 + mm[:, 1, 1] - mm[:, 0, 0] - mm[:, 2, 2]) * 2
            vals = torch.stack(((mm[:, 0, 2] - mm[:, 2, 0]) / s, (mm[:, 0, 1] + mm[:, 1, 0]) / s,
                                0.25 * s, (mm[:, 1, 2] + mm[:, 2, 1]) / s), -1)
        else:
            s = torch.sqrt(1.0 + mm[:, 2, 2] - mm[:, 0, 0] - mm[:, 1, 1]) * 2
            vals = torch.stack(((mm[:, 1, 0] - mm[:, 0, 1]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s,
                                (mm[:, 1, 2] + mm[:, 2, 1]) / s, 0.25 * s), -1)
        q[mask] = vals
    return q


class VectorizedReconstructor:
    """Per-env stateful reconstruction of upper-policy inputs from obs152.

    One instance per fighter side; both sides share the same class.
    State: yaw, pos_xy, history ring buffer, prev keypoint poses.
    """

    def __init__(self, num_envs, device):
        self.n = num_envs
        self.device = device
        self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))

    def reset(self, mask):
        """mask: (B,) bool — reset those rows."""
        m = mask.to(self.device)
        self.yaw = torch.where(m, torch.zeros_like(self.yaw), self.yaw)
        self.pos_xy = torch.where(m[:, None], torch.zeros_like(self.pos_xy), self.pos_xy)
        # history invalidation: mark rows; next step re-expands
        self.history_valid = self.history_valid & (~m)

    def step(self, obs152, link_pos_true, link_quat_true, root_pos_true, root_quat_true):
        """Reconstruct one frame.

        obs152: (B,152) torch float32 (on device)
        link_pos_true/quat_true: (B, nlinks, 3/4) true world poses of the 5
            keypoint bodies in INPUT_LINK_NAMES order (wxyz quats)
        root_pos_true/quat_true: (B,3)/(B,4) true pelvis world pose
        Returns dict with internal-frame keypoint kinematics + opponent
        keypoints (pelvis body frame, from obs152) + match state scalars.
        """
        obs = obs152
        B = obs.shape[0]
        grav_b = obs[:, 6:9]
        ang_vel_b = obs[:, 3:6]
        lin_vel_b = obs[:, 0:3]

        yaw_rate = (-grav_b * ang_vel_b).sum(-1)
        self.yaw = self.yaw + yaw_rate * DT
        r_est = orientation_from_gravity_yaw_torch(grav_b, self.yaw)  # (B,3,3)
        lin_vel_w = torch.bmm(r_est, lin_vel_b.unsqueeze(-1)).squeeze(-1)
        self.pos_xy = self.pos_xy + lin_vel_w[:, :2] * DT
        root_pos_est = torch.cat((self.pos_xy, obs[:, 96:97].double()), -1).float()

        # internal-frame transform: p_int = p_est + R_est R_true^T (p_true - p_root_true)
        r_true = hb_repr.matrix(root_quat_true)  # wxyz -> (B,3,3)
        rel_rot = torch.bmm(r_est, r_true.transpose(-1, -2))  # (B,3,3)
        delta = link_pos_true - root_pos_true.unsqueeze(1)  # (B,5,3)
        rotated = torch.einsum("bij,bkj->bki", rel_rot, delta)
        kp_pos_int = root_pos_est.unsqueeze(1) + rotated

        q_root_est = quat_from_matrix_wxyz_torch(r_est)
        q_rel = quat_mul_wxyz(q_root_est, quat_inv_wxyz(root_quat_true))
        kp_quat_int = quat_mul_wxyz(
            q_rel.unsqueeze(1).expand(-1, link_quat_true.shape[1], -1), link_quat_true
        )

        # opponent keypoints straight from obs152, in INPUT_LINK_NAMES order
        opp = torch.stack(
            [obs[:, OPP_KP_POS_BASE[k]:OPP_KP_POS_BASE[k] + 3] for k in OPP_ORDER], dim=1
        )  # (B,5,3)

        return {
            "kp_pos": kp_pos_int,
            "kp_quat": kp_quat_int,
            "root_pos_est": root_pos_est,
            "root_quat_est": q_root_est,
            "rel_rot": rel_rot,
            "ang_vel_b": ang_vel_b,
            "lin_vel_w": lin_vel_w,
            "opp_pos": opp,
            "remaining_s": (obs[:, 151].clamp(min=0.0) * 30.0),
            "hp_diff": (obs[:, 149] - obs[:, 150]) * 10.0,
        }

    # initialize attributes in first reset call
    def __init_state(self):
        pass


def _init_reconstructor(cls):
    """patch reset-dependent attribute creation into __init__"""

    orig_init = cls.__init__

    def __init__(self, num_envs, device):
        self.n = num_envs
        self.device = device
        self.yaw = torch.zeros(num_envs, device=device)
        self.pos_xy = torch.zeros((num_envs, 2), device=device)
        self.history_valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.raw_history = None  # (B,10,108) once first frame seen
        self.prev_pos = None
        self.prev_quat = None

    cls.__init__ = __init__
    return cls


_init_reconstructor(VectorizedReconstructor)
