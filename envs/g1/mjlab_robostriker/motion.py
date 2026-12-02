"""RoboStriker motion loading and Isaac-to-MJCF reordering."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import torch

# Extracted from the upstream Isaac/PhysX G1 articulation. npz arrays use this order.
ISAAC_JOINT_NAMES = [
  "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
  "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
  "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
  "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
  "right_shoulder_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
  "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
  "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
  "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint",
  "right_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_pitch_joint",
  "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]

ISAAC_BODY_NAMES = [
  "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
  "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
  "left_hip_yaw_link", "right_hip_yaw_link", "torso_link", "left_knee_link",
  "right_knee_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
  "left_ankle_pitch_link", "right_ankle_pitch_link", "left_shoulder_roll_link",
  "right_shoulder_roll_link", "left_ankle_roll_link", "right_ankle_roll_link",
  "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link",
  "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link",
  "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link",
  "right_wrist_yaw_link",
]

MJCF_JOINT_NAMES = [
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
  "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
  "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

MJCF_BODY_NAMES = [
  "pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
  "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
  "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
  "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
  "waist_yaw_link", "waist_roll_link", "torso_link", "left_shoulder_pitch_link",
  "left_shoulder_roll_link", "left_shoulder_yaw_link", "left_elbow_link",
  "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
  "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
  "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link",
  "right_wrist_yaw_link",
]

MJCF_TO_ISAAC_JOINT = [ISAAC_JOINT_NAMES.index(n) for n in MJCF_JOINT_NAMES]
MJCF_TO_ISAAC_BODY = [ISAAC_BODY_NAMES.index(n) for n in MJCF_BODY_NAMES]


@dataclass
class SingleMotion:
  path: str
  fps: float
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  body_pos_w: torch.Tensor
  body_quat_w: torch.Tensor
  body_lin_vel_w: torch.Tensor
  body_ang_vel_w: torch.Tensor

  @property
  def time_step_total(self) -> int:
    return int(self.joint_pos.shape[0])


class RoboStrikerMotionSet:
  """Load RoboStriker npz files, reorder them to MJCF order, and batch gather frames.

  Positions/quaternions in the npz are link-frame quantities. Linear/angular
  velocities are center-of-mass velocities, matching Isaac `body_lin_vel_w` and
  `body_ang_vel_w` semantics.
  """

  def __init__(
    self,
    motion_path: str,
    body_names: tuple[str, ...] | list[str],
    sim_dt: float,
    decimation: int,
    adaptive_kernel_size: int,
    adaptive_lambda: float,
    device: str,
  ) -> None:
    self.device = device
    self.body_names = tuple(body_names)
    if os.path.isdir(motion_path):
      files = sorted(glob.glob(os.path.join(motion_path, "*.npz")))
    else:
      files = [motion_path]
    if not files:
      raise ValueError(f"No npz motions found at {motion_path}")

    body_indices_all = torch.tensor(
      [MJCF_BODY_NAMES.index(n) for n in self.body_names], dtype=torch.long, device=device
    )
    self.motions: list[SingleMotion] = []
    for path in files:
      data = np.load(path)
      fps = float(np.asarray(data["fps"]).reshape(-1)[0])
      joint_pos = torch.as_tensor(data["joint_pos"], dtype=torch.float32, device=device)[:, MJCF_TO_ISAAC_JOINT]
      joint_vel = torch.as_tensor(data["joint_vel"], dtype=torch.float32, device=device)[:, MJCF_TO_ISAAC_JOINT]
      body_pos = torch.as_tensor(data["body_pos_w"], dtype=torch.float32, device=device)[:, MJCF_TO_ISAAC_BODY]
      body_quat = torch.as_tensor(data["body_quat_w"], dtype=torch.float32, device=device)[:, MJCF_TO_ISAAC_BODY]
      body_lin_vel = torch.as_tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)[:, MJCF_TO_ISAAC_BODY]
      body_ang_vel = torch.as_tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)[:, MJCF_TO_ISAAC_BODY]
      self.motions.append(
        SingleMotion(
          path=path,
          fps=fps,
          joint_pos=joint_pos,
          joint_vel=joint_vel,
          body_pos_w=body_pos[:, body_indices_all],
          body_quat_w=body_quat[:, body_indices_all],
          body_lin_vel_w=body_lin_vel[:, body_indices_all],
          body_ang_vel_w=body_ang_vel[:, body_indices_all],
        )
      )

    base_fps = self.motions[0].fps
    for motion in self.motions:
      if abs(motion.fps - base_fps) > 1e-6:
        raise ValueError(f"FPS mismatch: {motion.path} has {motion.fps}, expected {base_fps}")
    self.fps = base_fps
    self.traj_count = len(self.motions)
    self.traj_lengths = torch.tensor([m.time_step_total for m in self.motions], dtype=torch.long, device=device)
    self.max_T = int(self.traj_lengths.max().item())

    control_dt = sim_dt * decimation
    seconds_to_bins = 1.0 / control_dt
    self.bin_counts = [int(m.time_step_total // seconds_to_bins) + 1 for m in self.motions]
    self.bin_failed_count = [torch.zeros(bc, dtype=torch.float32, device=device) for bc in self.bin_counts]
    self.current_bin_failed = [torch.zeros(bc, dtype=torch.float32, device=device) for bc in self.bin_counts]
    kernel = torch.tensor([adaptive_lambda**i for i in range(adaptive_kernel_size)], device=device)
    self.kernel = kernel / kernel.sum()

    self._stacked: dict[str, torch.Tensor] = {}
    for field in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
      padded = []
      for motion in self.motions:
        value = getattr(motion, field)
        pad_len = self.max_T - value.shape[0]
        if pad_len:
          value = torch.cat([value, value[-1:].expand(pad_len, *value.shape[1:])], dim=0)
        padded.append(value.unsqueeze(0))
      self._stacked[field] = torch.cat(padded, dim=0).contiguous()

  def gather(self, traj_ids: torch.Tensor, time_steps: torch.Tensor, field: str) -> torch.Tensor:
    return self._stacked[field][traj_ids, time_steps]

  def gather_multi_frames(
    self, traj_ids: torch.Tensor, time_steps: torch.Tensor, field: str, num_future_frames: int
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather current+future frames with final-frame padding.

    Returns ``(values, valid_frame_mask)``. Values beyond the true trajectory end use
    the final-frame padding present in the stacked tensor; the mask tells callers
    which frames were inside the true trajectory.
    """
    total_frames = num_future_frames + 1
    offsets = torch.arange(total_frames, device=self.device).unsqueeze(0)
    indices = time_steps.unsqueeze(1) + offsets
    lengths = self.traj_lengths[traj_ids].unsqueeze(1)
    valid_mask = indices < lengths
    gather_indices = indices.clamp(max=self.max_T - 1)
    traj_expand = traj_ids.unsqueeze(1).expand(-1, total_frames)
    return self._stacked[field][traj_expand, gather_indices], valid_mask

  def sample_time_steps_for_envs(
    self,
    env_ids: torch.Tensor,
    traj_ids: torch.Tensor,
    adaptive_uniform_ratio: float,
    adaptive_kernel_size: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    out_time_steps = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
    out_bins = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
    for traj in torch.unique(traj_ids):
      mask = traj_ids == traj
      idxs = env_ids[mask]
      t = int(traj.item())
      bc = self.bin_counts[t]
      probs = self.bin_failed_count[t] + adaptive_uniform_ratio / float(bc)
      probs = torch.nn.functional.pad(
        probs.unsqueeze(0).unsqueeze(0), (0, adaptive_kernel_size - 1), mode="replicate"
      )
      probs = torch.nn.functional.conv1d(probs, self.kernel.view(1, 1, -1)).view(-1)
      probs = probs / probs.sum()
      bins = torch.multinomial(probs, idxs.numel(), replacement=True)
      T = self.motions[t].time_step_total
      jitter = torch.rand(idxs.numel(), device=self.device)
      time_steps = ((bins.float() + jitter) / bc * (T - 1)).long().clamp(max=T - 1)
      out_time_steps[mask] = time_steps
      out_bins[mask] = bins
    return out_time_steps, out_bins
