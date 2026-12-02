"""Multi-motion RoboStriker command term for MJLab."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

from mjlab_robostriker.motion import RoboStrikerMotionSet

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class RoboStrikerMotionCommand(MotionCommand):
  """RoboStriker multi-trajectory motion command with future-frame command output."""

  cfg: "RoboStrikerMotionCommandCfg"

  def __init__(self, cfg: "RoboStrikerMotionCommandCfg", env: "ManagerBasedRlEnv"):
    CommandTerm.__init__(self, cfg, env)
    self.robot = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
    self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
    )
    self.motion_set = RoboStrikerMotionSet(
      cfg.motion_file,
      cfg.body_names,
      sim_dt=env.cfg.sim.mujoco.timestep,
      decimation=env.cfg.decimation,
      adaptive_kernel_size=cfg.adaptive_kernel_size,
      adaptive_lambda=cfg.adaptive_lambda,
      device=self.device,
    )
    self.traj_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
    self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
    self.body_quat_relative_w[:, :, 0] = 1.0
    self.traj_failed_ema = torch.zeros(self.motion_set.traj_count, dtype=torch.float32, device=self.device)
    self.traj_current_failed = torch.zeros_like(self.traj_failed_ema)
    self.kernel = self.motion_set.kernel
    self._pending_forward = False

    for key in (
      "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
      "error_body_pos", "error_body_rot", "error_body_lin_vel", "error_body_ang_vel",
      "error_joint_pos", "error_joint_vel", "sampling_entropy", "sampling_top1_prob",
      "sampling_top1_bin", "sampling_traj_top1_prob", "sampling_traj_top1_id",
      "sampling_traj_top2_id", "sampling_traj_top3_id", "sampling_traj_top4_id", "sampling_traj_top5_id",
    ):
      self.metrics[key] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    total_frames = self.cfg.num_future_frames + 1
    jp, _ = self.motion_set.gather_multi_frames(
      self.traj_ids, self.time_steps, "joint_pos", self.cfg.num_future_frames
    )
    jv, valid = self.motion_set.gather_multi_frames(
      self.traj_ids, self.time_steps, "joint_vel", self.cfg.num_future_frames
    )
    # Match upstream's end-of-clip semantics exactly: if any requested future
    # frame is unavailable, positions repeat the current frame and velocities
    # are zeroed for *all* frames in that env's command.
    sufficient = (self.time_steps + self.cfg.num_future_frames) < self.motion_set.traj_lengths[self.traj_ids]
    insufficient = ~sufficient
    if torch.any(insufficient):
      jp[insufficient] = self.joint_pos[insufficient].unsqueeze(1).repeat(1, total_frames, 1)
      jv[insufficient] = 0.0
    return torch.cat(
      [jp.reshape(self.num_envs, total_frames * 29), jv.reshape(self.num_envs, total_frames * 29)], dim=1
    )

  @property
  def joint_pos(self) -> torch.Tensor:
    return self.motion_set.gather(self.traj_ids, self.time_steps, "joint_pos")

  @property
  def joint_vel(self) -> torch.Tensor:
    return self.motion_set.gather(self.traj_ids, self.time_steps, "joint_vel")

  @property
  def body_pos_w(self) -> torch.Tensor:
    return self.motion_set.gather(self.traj_ids, self.time_steps, "body_pos_w") + self._env.scene.env_origins[:, None, :]

  @property
  def body_quat_w(self) -> torch.Tensor:
    return self.motion_set.gather(self.traj_ids, self.time_steps, "body_quat_w")

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return self.motion_set.gather(self.traj_ids, self.time_steps, "body_lin_vel_w")

  @property
  def body_ang_vel_w(self) -> torch.Tensor:
    return self.motion_set.gather(self.traj_ids, self.time_steps, "body_ang_vel_w")

  def _multi(self, field: str) -> tuple[torch.Tensor, torch.Tensor]:
    values, valid = self.motion_set.gather_multi_frames(
      self.traj_ids, self.time_steps, field, self.cfg.num_future_frames
    )
    if field == "body_pos_w":
      values = values + self._env.scene.env_origins[:, None, None, :]
    return values, valid

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return self.body_pos_w[:, self.motion_anchor_body_index]

  @property
  def anchor_quat_w(self) -> torch.Tensor:
    return self.body_quat_w[:, self.motion_anchor_body_index]

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return self.body_lin_vel_w[:, self.motion_anchor_body_index]

  @property
  def anchor_ang_vel_w(self) -> torch.Tensor:
    return self.body_ang_vel_w[:, self.motion_anchor_body_index]

  @property
  def body_pos_w_multi(self) -> tuple[torch.Tensor, torch.Tensor]:
    return self._multi("body_pos_w")

  @property
  def body_quat_w_multi(self) -> tuple[torch.Tensor, torch.Tensor]:
    return self._multi("body_quat_w")

  @property
  def anchor_pos_w_multi(self) -> tuple[torch.Tensor, torch.Tensor]:
    values, valid = self.body_pos_w_multi
    return values[:, :, self.motion_anchor_body_index], valid

  @property
  def anchor_quat_w_multi(self) -> tuple[torch.Tensor, torch.Tensor]:
    values, valid = self.body_quat_w_multi
    return values[:, :, self.motion_anchor_body_index], valid

  @property
  def robot_body_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_com_lin_vel_w[:, self.body_indexes]

  @property
  def robot_body_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_com_ang_vel_w[:, self.body_indexes]

  @property
  def robot_anchor_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_com_lin_vel_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_com_ang_vel_w[:, self.robot_anchor_body_index]

  def _get_T_for_envs(self, traj_ids: torch.Tensor) -> torch.Tensor:
    return self.motion_set.traj_lengths[traj_ids]

  def _adaptive_sampling(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return

    episode_failed = self._env.termination_manager.terminated[env_ids]
    if torch.any(episode_failed):
      failed_envs = env_ids[episode_failed]
      for traj in torch.unique(self.traj_ids[failed_envs]):
        t = int(traj.item())
        envs_t = failed_envs[self.traj_ids[failed_envs] == traj]
        bc = self.motion_set.bin_counts[t]
        T = self.motion_set.motions[t].time_step_total
        bins = torch.clamp((self.time_steps[envs_t] * bc) // max(T, 1), 0, bc - 1)
        self.motion_set.current_bin_failed[t] += torch.bincount(bins, minlength=bc).to(self.device)
        self.traj_current_failed[t] += float(envs_t.numel())

    traj_probs = self.traj_failed_ema + self.cfg.adaptive_traj_uniform_ratio / float(self.motion_set.traj_count)
    if float(traj_probs.sum().item()) <= 0:
      traj_probs = torch.ones_like(traj_probs) / traj_probs.numel()
    else:
      traj_probs = traj_probs / traj_probs.sum()
    traj_probs = torch.clamp(traj_probs, max=self.cfg.adaptive_traj_prob_cap)
    traj_probs = traj_probs / traj_probs.sum()

    topk_p, topk_idx = torch.topk(traj_probs, k=min(5, traj_probs.numel()))
    self.metrics["sampling_traj_top1_prob"][:] = topk_p[0]
    self.metrics["sampling_traj_top1_id"][:] = float(topk_idx[0].item())
    for i in range(2, 6):
      self.metrics[f"sampling_traj_top{i}_id"][:] = float(topk_idx[i - 1].item()) if i <= len(topk_idx) else 0.0

    new_traj_ids = torch.multinomial(traj_probs, len(env_ids), replacement=True)
    self.traj_ids[env_ids] = new_traj_ids
    new_time_steps, _ = self.motion_set.sample_time_steps_for_envs(
      env_ids, new_traj_ids, self.cfg.adaptive_uniform_ratio, self.cfg.adaptive_kernel_size
    )
    self.time_steps[env_ids] = new_time_steps

    t0 = int(new_traj_ids[0].item())
    bc = self.motion_set.bin_counts[t0]
    probs = self.motion_set.bin_failed_count[t0] + self.cfg.adaptive_uniform_ratio / float(bc)
    probs = torch.nn.functional.pad(
      probs.unsqueeze(0).unsqueeze(0), (0, self.cfg.adaptive_kernel_size - 1), mode="replicate"
    )
    probs = torch.nn.functional.conv1d(probs, self.kernel.view(1, 1, -1)).view(-1)
    probs = probs / probs.sum()
    entropy = -(probs * (probs + 1e-12).log()).sum()
    self.metrics["sampling_entropy"][:] = entropy / math.log(float(bc))
    self.metrics["sampling_top1_prob"][:] = probs.max()
    self.metrics["sampling_top1_bin"][:] = probs.argmax().float() / float(bc)

    alpha = self.cfg.adaptive_alpha
    for t in range(self.motion_set.traj_count):
      self.motion_set.bin_failed_count[t] = (
        alpha * self.motion_set.current_bin_failed[t] + (1 - alpha) * self.motion_set.bin_failed_count[t]
      )
      self.motion_set.current_bin_failed[t].zero_()
      self.traj_failed_ema[t] = alpha * self.traj_current_failed[t] + (1 - alpha) * self.traj_failed_ema[t]
      self.traj_current_failed[t] = 0.0

  def _uniform_sampling(self, env_ids: torch.Tensor) -> None:
    traj_ids = torch.randint(0, self.motion_set.traj_count, (len(env_ids),), device=self.device)
    self.traj_ids[env_ids] = traj_ids
    lengths = self.motion_set.traj_lengths[traj_ids]
    self.time_steps[env_ids] = (torch.rand(len(env_ids), device=self.device) * lengths.float()).long()
    self.metrics["sampling_entropy"][:] = 1.0
    self.metrics["sampling_top1_prob"][:] = 1.0 / float(self.motion_set.traj_count)
    self.metrics["sampling_top1_bin"][:] = 0.5

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    env_ids = env_ids.to(device=self.device, dtype=torch.long)
    if self.cfg.sampling_mode == "start":
      self.traj_ids[env_ids] = 0
      self.time_steps[env_ids] = 0
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    else:
      self._adaptive_sampling(env_ids)

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    ranges = torch.tensor(
      [self.cfg.pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
      device=self.device,
    )
    pose_rand = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
    root_pos += pose_rand[:, :3]
    root_ori = quat_mul(quat_from_euler_xyz(pose_rand[:, 3], pose_rand[:, 4], pose_rand[:, 5]), root_ori)

    ranges = torch.tensor(
      [self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
      device=self.device,
    )
    vel_rand = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
    root_lin_vel += vel_rand[:, :3]
    root_ang_vel += vel_rand[:, 3:]

    joint_pos = self.joint_pos[env_ids].clone()
    joint_vel = self.joint_vel[env_ids].clone()
    joint_pos += sample_uniform(
      self.cfg.joint_position_range[0], self.cfg.joint_position_range[1], joint_pos.shape, device=self.device
    )
    self._write_reference_state_to_sim(
      env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    )
    self._pending_forward = True

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
      self.time_steps += 1
    else:
      self.time_steps[env_ids] += 1
    lengths = self._get_T_for_envs(self.traj_ids)
    wrap_ids = torch.where(self.time_steps >= lengths)[0]
    if wrap_ids.numel() > 0:
      self._resample_command(wrap_ids)
    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()


@dataclass(kw_only=True)
class RoboStrikerMotionCommandCfg(CommandTermCfg):
  motion_file: str
  anchor_body_name: str
  body_names: tuple[str, ...]
  entity_name: str
  pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  joint_position_range: tuple[float, float] = (-0.52, 0.52)
  adaptive_kernel_size: int = 3
  adaptive_lambda: float = 0.8
  adaptive_uniform_ratio: float = 0.1
  adaptive_traj_uniform_ratio: float = 0.1
  adaptive_alpha: float = 0.001
  adaptive_traj_prob_cap: float = 0.25
  num_future_frames: int = 4
  sampling_mode: Literal["adaptive", "uniform", "start"] = "adaptive"

  @dataclass
  class VizCfg:
    mode: Literal["ghost", "frames"] = "ghost"
    ghost_color: tuple[float, float, float, float] = (0.5, 0.7, 0.5, 0.5)

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: "ManagerBasedRlEnv") -> RoboStrikerMotionCommand:
    return RoboStrikerMotionCommand(self, env)
