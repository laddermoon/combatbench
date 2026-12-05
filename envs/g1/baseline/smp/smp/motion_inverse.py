"""Inverse mapping from SMP feature windows to canonical kinematic frames."""

from __future__ import annotations

import torch

from .features import FRAME_FEATURE_DIM, NUM_JOINTS
from .kinematics import quat_to_axis_angle, quat_to_exp_map, tan_norm_to_quat


def hinge_rot_to_dof(joint_rot: torch.Tensor, joint_axes: torch.Tensor) -> torch.Tensor:
    """Project local joint rotations [...,J,4] onto hinge axes [J,3]."""
    axis, angle = quat_to_axis_angle(joint_rot)
    axes = joint_axes.to(device=joint_rot.device, dtype=joint_rot.dtype)
    while axes.dim() < axis.dim():
        axes = axes.unsqueeze(0)
    axes = axes.expand(axis.shape)
    return (axis * axes).sum(dim=-1) * angle


def smp_obs_to_motion_frames(sample: torch.Tensor, joint_axes: torch.Tensor) -> torch.Tensor:
    """Convert unnormalized [H,204] or [...,H,204] SMP features to [...,H,35].

    As in MimicKit, this produces canonical heading-local frames rather than
    recovering a global trajectory: root x/y are relative to the final window
    frame and root z remains absolute.
    """
    if sample.shape[-1] != FRAME_FEATURE_DIM:
        raise ValueError(f"expected last dim {FRAME_FEATURE_DIM}, got {sample.shape[-1]}")
    root_pos = sample[..., 0:3]
    root_rot = tan_norm_to_quat(sample[..., 3:9])
    root_expmap = quat_to_exp_map(root_rot)
    joint_tan = sample[..., 9:9 + NUM_JOINTS * 6]
    joint_rot = tan_norm_to_quat(joint_tan.reshape(joint_tan.shape[:-1] + (NUM_JOINTS, 6)))
    joint_pos = hinge_rot_to_dof(joint_rot, joint_axes)
    return torch.cat([root_pos, root_expmap, joint_pos], dim=-1)
