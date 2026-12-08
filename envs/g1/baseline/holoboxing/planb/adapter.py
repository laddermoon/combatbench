"""Vectorized obs152 -> obs1097 reconstruction for Plan B training.

Batch-native torch implementation of the same math as the deployment-time
per-row chain (submission/chain_core.py). Structural shortcut: instead of
mujoco FK, ground-truth link kinematics from the mjlab env (cvel/subtree_com
exposed by mjlab warp data) are transformed into the reconstructed internal
frame via rigid-body identities, which is exactly what deployment-time FK
produces. Train-input distribution matches deploy-input distribution,
including the opponent collision-offset keypoint approximation from obs152.
"""

import sys

import torch

HOLOMOTION_ROOT = "/data1/mono/things/combatbench-research/learn/HoloMotion"
if HOLOMOTION_ROOT not in sys.path:
    sys.path.insert(0, HOLOMOTION_ROOT)

from holoboxing.evaluation.runtime import representation as hb_repr  # noqa: E402

DT = 0.02
HISTORY = 10

# keypoint body order must match INPUT_LINK_NAMES:
# pelvis, left_wrist_yaw_link, right_wrist_yaw_link, left_ankle_roll_link, right_ankle_roll_link
KEYPOINT_BODIES = (
    "pelvis",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

# obs152 opponent keypoint slices mapped onto the five input links
OPP_POS_SLICES = (113, 119, 122, 125, 128)  # torso, left_hand, right_hand, left_foot, right_foot


def quat_mul_wxyz(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    v = (a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:]
         + torch.cross(a[..., 1:], b[..., 1:], dim=-1))
    return torch.cat((w, v), -1)


def quat_inv_wxyz(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def orientation_from_gravity_yaw_torch(grav_b, yaw):
    """(B,3,3) R_wb with exact tilt from gravity and integrated yaw."""
    z_b = -grav_b
    z_b = z_b / z_b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x_tmp = torch.where(
        (z_b[:, 0].abs() < 0.9)[:, None],
        torch.tensor([1.0, 0.0, 0.0], device=z_b.device, dtype=z_b.dtype).expand_as(z_b),
        torch.tensor([0.0, 1.0, 0.0], device=z_b.device, dtype=z_b.dtype).expand_as(z_b),
    )
    y_b = torch.cross(z_b, x_tmp, dim=-1)
    y_b = y_b / y_b.norm(dim=-1, keepdim=True)
    x_b = torch.cross(y_b, z_b, dim=-1)
    r_bw_zero = torch.stack((x_b, y_b, z_b), dim=-1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    zeros, ones = torch.zeros_like(c), torch.ones_like(c)
    rz = torch.stack((c, -s, zeros, s, c, zeros, zeros, zeros, ones), dim=-1).reshape(-1, 3, 3)
    return rz @ r_bw_zero.transpose(-1, -2)


def quat_from_matrix_wxyz_torch(m):
    """Batched wxyz quaternion from (B,3,3) rotation matrices (shepperd-free)."""
    B = m.shape[0]
    q = torch.zeros((B, 4), device=m.device, dtype=m.dtype)
    t = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    pos = t > 0
    if pos.any():
        s = torch.sqrt(t[pos] + 1.0) * 2
        mm = m[pos]
        q[pos] = torch.stack((
            0.25 * s,
            (mm[:, 2, 1] - mm[:, 1, 2]) / s,
            (mm[:, 0, 2] - mm[:, 2, 0]) / s,
            (mm[:, 1, 0] - mm[:, 0, 1]) / s,
        ), -1)
    for i in range(3):
        mask = (~pos) & (m.diagonal(dim1=-2, dim2=-1).argmax(-1) == i)
        if not mask.any():
            continue
        mm = m[mask]
        if i == 0:
            s = torch.sqrt((1.0 + mm[:, 0, 0] - mm[:, 1, 1] - mm[:, 2, 2]).clamp_min(1e-12)) * 2
            vals = torch.stack(((mm[:, 2, 1] - mm[:, 1, 2]) / s, 0.25 * s,
                                (mm[:, 0, 1] + mm[:, 1, 0]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s), -1)
        elif i == 1:
            s = torch.sqrt((1.0 + mm[:, 1, 1] - mm[:, 0, 0] - mm[:, 2, 2]).clamp_min(1e-12)) * 2
            vals = torch.stack(((mm[:, 0, 2] - mm[:, 2, 0]) / s, (mm[:, 0, 1] + mm[:, 1, 0]) / s,
                                0.25 * s, (mm[:, 1, 2] + mm[:, 2, 1]) / s), -1)
        else:
            s = torch.sqrt((1.0 + mm[:, 2, 2] - mm[:, 0, 0] - mm[:, 1, 1]).clamp_min(1e-12)) * 2
            vals = torch.stack(((mm[:, 1, 0] - mm[:, 0, 1]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s,
                                (mm[:, 1, 2] + mm[:, 2, 1]) / s, 0.25 * s), -1)
        q[mask] = vals
    return q


class ReconstructionInput:
    """Ground-truth kinematics for one fighter, in the true world frame."""

    def __init__(self, kp_pos, kp_quat, kp_cvel, subtree_com_root, root_pos, root_quat,
                 root_lin_vel):
        self.kp_pos = kp_pos          # (B,5,3) xpos of keypoint bodies
        self.kp_quat = kp_quat        # (B,5,4) wxyz
        self.kp_cvel = kp_cvel        # (B,5,6) cvel (ang,lin) per keypoint body
        self.com = subtree_com_root   # (B,3) whole-robot com (subtree_com of root)
        self.root_pos = root_pos      # (B,3) true pelvis pos
        self.root_quat = root_quat    # (B,4) true pelvis quat wxyz
        self.root_lin_vel = root_lin_vel  # (B,3) true pelvis-origin linear velocity


class VectorizedReconstructor:
    """Per-side stateful reconstruction of upper-policy inputs from obs152."""

    def __init__(self, num_envs, device):
        self.n = num_envs
        self.device = device
        self.yaw = torch.zeros(num_envs, device=device)
        self.pos_xy = torch.zeros((num_envs, 2), device=device)
        self.raw_history = torch.zeros((num_envs, HISTORY, 108), device=device)
        self.has_history = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.prev_pos = torch.zeros((num_envs, 5, 3), device=device)
        self.prev_quat = torch.zeros((num_envs, 5, 4), device=device)
        self.prev_quat[..., 0] = 1.0

    def reset(self, mask):
        m = mask.to(self.device)
        self.yaw = torch.where(m, torch.zeros_like(self.yaw), self.yaw)
        self.pos_xy = torch.where(m[:, None], torch.zeros_like(self.pos_xy), self.pos_xy)
        self.has_history = self.has_history & (~m)

    def step(self, obs152, truth: ReconstructionInput):
        """One frame. Returns upper obs (B,1097) float32."""
        obs = obs152
        B = obs.shape[0]
        grav_b = obs[:, 6:9]
        ang_vel_b = obs[:, 3:6]
        lin_vel_b = obs[:, 0:3]

        yaw_rate = (-grav_b * ang_vel_b).sum(-1)
        self.yaw = self.yaw + yaw_rate * DT
        r_est = orientation_from_gravity_yaw_torch(grav_b, self.yaw)
        lin_vel_w_est = torch.bmm(r_est, lin_vel_b.unsqueeze(-1)).squeeze(-1)
        self.pos_xy = self.pos_xy + lin_vel_w_est[:, :2] * DT
        root_pos_est = torch.cat((self.pos_xy, obs[:, 96:97]), -1)

        # internal-frame rigid transform of ground-truth kinematics
        r_true = hb_repr.matrix(truth.root_quat)
        rel_rot = torch.bmm(r_est, r_true.transpose(-1, -2))           # (B,3,3)
        delta = truth.kp_pos - truth.root_pos.unsqueeze(1)             # (B,5,3)
        kp_pos = root_pos_est.unsqueeze(1) + torch.einsum("bij,bkj->bki", rel_rot, delta)

        q_root_est = quat_from_matrix_wxyz_torch(r_est)
        q_rel = quat_mul_wxyz(q_root_est, quat_inv_wxyz(truth.root_quat))
        kp_quat = quat_mul_wxyz(q_rel.unsqueeze(1).expand(-1, 5, -1), truth.kp_quat)

        # keypoint velocities exactly as deployment:
        # v = cvel[3:] + w x (pos - subtree_com[root]), in world, then rotate
        omega_w = truth.kp_cvel[..., :3]
        vlin_w = truth.kp_cvel[..., 3:]
        vel_true = vlin_w + torch.cross(
            omega_w, truth.kp_pos - truth.com.unsqueeze(1), dim=-1
        )
        kp_vel = torch.einsum("bij,bkj->bki", rel_rot, vel_true)
        # Deployment-time FK is driven by the obs152 IMU-site velocity, not the
        # true root velocity (imu_in_pelvis is offset ~9.5cm from the pelvis
        # origin). The root-velocity error propagates uniformly onto every
        # keypoint linear velocity in the FK output. Replicate exactly:
        v_root_err = lin_vel_w_est - torch.einsum(
            "bij,bj->bi", rel_rot, truth.root_lin_vel
        )
        kp_vel = kp_vel + v_root_err.unsqueeze(1)

        # raw_self + history + reframe_c (all batched torch already)
        positions = kp_pos
        quaternions = kp_quat
        omega = ang_vel_b
        use_prev = self.has_history
        prev_p = torch.where(use_prev[:, None, None], self.prev_pos, positions)
        prev_q = torch.where(use_prev[:, None, None], self.prev_quat, quaternions)
        raw = hb_repr.raw_self(positions, quaternions, kp_vel, omega, prev_p, prev_q)
        # history: expand first frame x10 where no valid history
        self.raw_history = torch.cat((self.raw_history[:, 1:], raw[:, None]), 1)
        history = torch.where(
            use_prev[:, None, None],
            self.raw_history,
            raw[:, None].expand(-1, HISTORY, -1),
        )
        self.raw_history = history.clone()
        self.has_history[:] = True
        self.prev_pos = positions.clone()
        self.prev_quat = quaternions.clone()

        state = hb_repr.reframe_c(history, positions, quaternions, positions)
        opp = torch.stack([obs[:, s:s + 3] for s in OPP_POS_SLICES], dim=1).flatten(1)
        remaining = (obs[:, 151].clamp(min=0.0) * 30.0)[:, None]
        hp_diff = ((obs[:, 149] - obs[:, 150]) * 10.0)[:, None]
        upper_obs = torch.cat((state["history"], opp, remaining, hp_diff), -1)
        if upper_obs.shape != (B, 1097):
            raise ValueError(f"upper obs shape {upper_obs.shape}")
        return upper_obs, {
            "root_pos_est": root_pos_est,
            "q_root_est": q_root_est,
            "rel_rot": rel_rot,
        }
