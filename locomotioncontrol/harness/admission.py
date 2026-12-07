"""Controller admission tracking evaluation inside the fixed combat env."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .combat_runner import capture_controller_state, make_env
from .motion import ReferenceClip
from .quaternion import quat_inverse_apply


@dataclass
class TrackingClipResult:
  controller: str
  clip: str
  seed: int
  frames_total: int
  frames_executed: int
  completion: float
  success: bool
  failure_reason: str | None
  failure_step: int | None
  mean_joint_error_rad: float
  max_joint_error_rad: float
  mean_root_position_error_m: float
  max_root_position_error_m: float
  wall_time_s: float

  def write_json(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n")


class FixedReferenceTracker:
  """Fixed clip reference stream with the same re-anchoring rule as tactics."""

  def __init__(self, clip: ReferenceClip):
    self.source = clip
    self.active: ReferenceClip | None = None
    self.frame = 0

  def reset(self, self_state, opponent_state) -> None:
    delta = opponent_state.root_pos_w[0, :2] - self_state.root_pos_w[0, :2]
    yaw = torch.atan2(delta[1], delta[0]).item()
    self.active = self.source.reanchored(self_state.root_pos_w[0, :2], yaw)
    self.frame = 0

  def future(self, horizon: int = 10) -> dict[str, torch.Tensor]:
    if self.active is None:
      raise RuntimeError("tracker must be reset first")
    return self.active.future(self.frame, horizon)

  def current(self) -> dict[str, torch.Tensor]:
    return self.future(1)

  def tick(self) -> None:
    if self.active is None:
      raise RuntimeError("tracker must be reset first")
    self.frame = min(self.frame + 1, self.active.frames - 1)


def freeze_opponent_state(env, opponent_name: str = "robot_b"):
  ent = env.scene[opponent_name]
  return {
    "root_pose": ent.data.root_link_pose_w.clone(),
    "root_vel": ent.data.root_link_vel_w.clone(),
    "joint_pos": ent.data.joint_pos.clone(),
    "joint_vel": ent.data.joint_vel.clone(),
  }


def apply_frozen_opponent_state(env, frozen, opponent_name: str = "robot_b") -> None:
  ent = env.scene[opponent_name]
  ent.write_root_link_pose_to_sim(frozen["root_pose"])
  ent.write_root_link_velocity_to_sim(frozen["root_vel"])
  ent.write_joint_state_to_sim(frozen["joint_pos"], frozen["joint_vel"])
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()


def tracking_failure(state, reference_frame) -> tuple[str | None, dict[str, float]]:
  """SuperMimic/BeyondMimic-style height/tilt failure test."""
  gravity = torch.tensor([0.0, 0.0, -1.0], device=state.root_quat_w.device)
  ref_pos = reference_frame["body_pos_w"][0, 0].to(state.root_pos_w.device)
  ref_quat = reference_frame["body_quat_w"][0, 0].to(state.root_quat_w.device)
  height_error = abs(float(state.root_pos_w[0, 2].item() - ref_pos[2].item()))
  robot_g = quat_inverse_apply(state.root_quat_w[0], gravity)
  ref_g = quat_inverse_apply(ref_quat, gravity)
  tilt_error = abs(float(robot_g[2].item() - ref_g[2].item()))
  metrics = {"height_error": height_error, "tilt_error": tilt_error}
  if height_error > 0.25:
    return "height_failure", metrics
  if tilt_error > 0.8:
    return "tilt_failure", metrics
  return None, metrics


def evaluate_tracking_clip(
  controller,
  clip: ReferenceClip,
  *,
  seed: int,
  device: str,
  controlled: str = "robot_a",
  video_path: str | Path | None = None,
  env=None,
) -> TrackingClipResult:
  if controlled != "robot_a":
    raise NotImplementedError("admission currently controls robot_a and freezes robot_b")
  owns_env = env is None
  if env is None:
    env = make_env(seed, device, video=video_path is not None)
  obs, _ = env.reset()
  frozen = freeze_opponent_state(env, "robot_b")
  apply_frozen_opponent_state(env, frozen, "robot_b")
  obs = env.get_observations()
  state = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
  opponent = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
  tracker = FixedReferenceTracker(clip)
  tracker.reset(state, opponent)
  controller.reset()

  writer = None
  if video_path is not None:
    import imageio.v2 as imageio

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(video_path, fps=int(round(1 / env.step_dt)), codec="libx264", quality=8)
    frame = env.render()
    if frame is not None:
      writer.append_data(frame)

  started = time.time()
  failure_reason = None
  failure_step = None
  joint_errors = []
  root_errors = []
  frames_executed = 0
  try:
    for step in range(clip.frames):
      state = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
      future = tracker.future(10)
      current = tracker.current()
      action_a = controller.act(state, future)
      zero_b = torch.zeros_like(action_a)
      action = torch.cat((action_a, zero_b), dim=-1).to(env.device)
      obs, reward, terminated, time_out, extras = env.step(action)
      apply_frozen_opponent_state(env, frozen, "robot_b")
      obs = env.get_observations()
      frames_executed = step + 1
      tracker.tick()
      post_state = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
      ref_now = tracker.current()
      joint_errors.append(float((post_state.joint_pos[0] - ref_now["joint_pos"][0].to(env.device)).abs().mean().item()))
      root_errors.append(float((post_state.root_pos_w[0] - ref_now["body_pos_w"][0, 0].to(env.device)).norm().item()))
      reason, _metrics = tracking_failure(post_state, ref_now)
      if writer is not None:
        frame = env.render()
        if frame is not None:
          writer.append_data(frame)
      if reason is not None:
        failure_reason = reason
        failure_step = step + 1
        break
      if bool(terminated[0].item()) or bool(time_out[0].item()):
        failure_reason = "combat_env_terminated"
        failure_step = step + 1
        break
      if tracker.frame >= clip.frames - 1:
        break
  finally:
    if writer is not None:
      writer.close()

  je = torch.tensor(joint_errors if joint_errors else [float("inf")])
  re = torch.tensor(root_errors if root_errors else [float("inf")])
  completion = frames_executed / clip.frames
  result = TrackingClipResult(
    controller=controller.name,
    clip=clip.name,
    seed=seed,
    frames_total=clip.frames,
    frames_executed=frames_executed,
    completion=completion,
    success=failure_reason is None and frames_executed >= clip.frames - 1,
    failure_reason=failure_reason,
    failure_step=failure_step,
    mean_joint_error_rad=float(je.mean().item()),
    max_joint_error_rad=float(je.max().item()),
    mean_root_position_error_m=float(re.mean().item()),
    max_root_position_error_m=float(re.max().item()),
    wall_time_s=time.time() - started,
  )
  if owns_env:
    env.close()
  return result
