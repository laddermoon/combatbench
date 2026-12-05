"""SMP/AMP-style discriminator motion features.

The implementation mirrors MimicKit's `compute_disc_obs` semantics, but keeps
everything batched and independent of MimicKit's engine runtime.
"""

from __future__ import annotations

import torch

from .kinematics import (
    axis_angle_to_quat,
    calc_heading_quat_inv,
    quat_mul,
    quat_rotate,
    quat_to_tan_norm,
)

KEY_BODY_NAMES = (
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
NUM_JOINTS = 29
NUM_KEY_BODIES = len(KEY_BODY_NAMES)
FRAME_FEATURE_DIM = 3 + 6 + NUM_JOINTS * 6 + NUM_KEY_BODIES * 3 + 3 + 3
assert FRAME_FEATURE_DIM == 204


def joint_pos_to_rot(joint_pos: torch.Tensor, joint_axes: torch.Tensor) -> torch.Tensor:
    """Convert hinge joint angles [...,J] to local joint rotations [...,J,4]."""
    axes = joint_axes.to(device=joint_pos.device, dtype=joint_pos.dtype)
    while axes.dim() < joint_pos.dim() + 1:
        axes = axes.unsqueeze(0)
    axes = axes.expand(joint_pos.shape + (3,))
    return axis_angle_to_quat(axes, joint_pos)


def compute_disc_features(
    root_pos: torch.Tensor,       # [B,H,3]
    root_rot: torch.Tensor,       # [B,H,4] xyzw
    root_vel: torch.Tensor,       # [B,H,3] world
    root_ang_vel: torch.Tensor,   # [B,H,3] world
    joint_rot: torch.Tensor,      # [B,H,J,4] local xyzw
    key_pos: torch.Tensor,        # [B,H,K,3] world
    global_obs: bool = False,
    root_height_obs: bool = True,
) -> torch.Tensor:
    """Return flattened discriminator history [B,H*FRAME_FEATURE_DIM].

    This follows MimicKit AMP/SMP exactly for the enabled feature set:
    root position is relative to the latest root, key positions are relative to
    their same-frame root, and non-global observations are expressed in the
    latest root heading frame.
    """
    assert root_pos.dim() == 3 and root_rot.dim() == 3
    B, H, _ = root_pos.shape
    ref_root_pos = root_pos[:, -1]
    ref_root_rot = root_rot[:, -1]

    root_pos_obs = root_pos - ref_root_pos.unsqueeze(1)
    key_pos_obs = key_pos - root_pos.unsqueeze(-2)

    if not global_obs:
        heading_inv = calc_heading_quat_inv(ref_root_rot)  # [B,4]
        heading_h = heading_inv.unsqueeze(1).expand(B, H, 4)
        root_pos_obs = quat_rotate(heading_h, root_pos_obs)
        root_rot = quat_mul(heading_h, root_rot)
        key_pos_obs = quat_rotate(heading_h.unsqueeze(2), key_pos_obs)
        root_vel = quat_rotate(heading_h, root_vel)
        root_ang_vel = quat_rotate(heading_h, root_ang_vel)

    if root_height_obs:
        root_pos_obs = torch.cat([root_pos_obs[..., :2], root_pos[..., 2:3]], dim=-1)
    else:
        root_pos_obs = root_pos_obs[..., :2]

    root_rot_obs = quat_to_tan_norm(root_rot.reshape(B * H, 4)).reshape(B, H, 6)
    joint_flat = joint_rot.reshape(B * H * joint_rot.shape[2], 4)
    joint_obs = quat_to_tan_norm(joint_flat).reshape(B, H, joint_rot.shape[2] * 6)
    key_obs = key_pos_obs.reshape(B, H, key_pos.shape[2] * 3)

    frame_obs = torch.cat(
        [root_pos_obs, root_rot_obs, joint_obs, key_obs, root_vel, root_ang_vel],
        dim=-1,
    )
    assert frame_obs.shape[-1] == FRAME_FEATURE_DIM
    return frame_obs.reshape(B, H * FRAME_FEATURE_DIM)


def compute_single_frame_parts(
    root_pos: torch.Tensor,
    root_rot: torch.Tensor,
    root_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    key_pos: torch.Tensor,
    joint_axes: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Small convenience wrapper used by runtime code before history assembly."""
    joint_rot = joint_pos_to_rot(joint_pos, joint_axes)
    return root_pos, root_rot, root_vel, root_ang_vel, joint_rot, key_pos
