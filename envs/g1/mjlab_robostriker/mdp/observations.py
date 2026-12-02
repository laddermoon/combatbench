"""RoboStriker future-frame observations."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms

from .commands import RoboStrikerMotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _command(env: "ManagerBasedRlEnv", command_name: str) -> RoboStrikerMotionCommand:
  return cast(RoboStrikerMotionCommand, env.command_manager.get_term(command_name))


def motion_anchor_pos_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Reference anchor positions for current + future frames in the current robot anchor frame."""
  cmd = _command(env, command_name)
  positions, _ = cmd.anchor_pos_w_multi
  quats, _ = cmd.anchor_quat_w_multi
  frames = positions.shape[1]
  out = torch.zeros(env.num_envs, frames, 3, device=env.device)
  for frame in range(frames):
    pos, _ = subtract_frame_transforms(
      cmd.robot_anchor_pos_w,
      cmd.robot_anchor_quat_w,
      positions[:, frame],
      quats[:, frame],
    )
    out[:, frame] = pos
  return out.reshape(env.num_envs, -1)


def motion_anchor_ori_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Reference anchor orientations for current + future frames in the current robot anchor frame.

  Each frame contributes the first two columns of its rotation matrix (6 values).
  """
  cmd = _command(env, command_name)
  positions, _ = cmd.anchor_pos_w_multi
  quats, _ = cmd.anchor_quat_w_multi
  frames = quats.shape[1]
  out = torch.zeros(env.num_envs, frames, 6, device=env.device)
  for frame in range(frames):
    _, ori = subtract_frame_transforms(
      cmd.robot_anchor_pos_w,
      cmd.robot_anchor_quat_w,
      positions[:, frame],
      quats[:, frame],
    )
    mat = matrix_from_quat(ori)
    out[:, frame] = mat[..., :2].reshape(env.num_envs, 6)
  return out.reshape(env.num_envs, -1)


# Privileged robot-state helpers are inherited semantically from MJLab's tracking task.
from mjlab.tasks.tracking.mdp.observations import robot_body_ori_b, robot_body_pos_b  # noqa: E402,F401
