"""Single-round evaluation adapter for external CombatBench-style policies."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from mjlab_combat.env import make_g1_combat_env
from mjlab_combat.terminations import (
  FINISH_KO,
  FINISH_TIMEOUT,
  WINNER_DRAW,
  WINNER_ROBOT_A,
  WINNER_ROBOT_B,
)

FINISH_LABELS = {0: "none", FINISH_KO: "ko", FINISH_TIMEOUT: "timeout"}
WINNER_LABELS = {
  -1: "ongoing",
  WINNER_DRAW: "draw",
  WINNER_ROBOT_A: "robot_a",
  WINNER_ROBOT_B: "robot_b",
}


@dataclass
class RoundResult:
  steps: int
  sim_time_s: float
  terminated: bool
  time_out: bool
  finish_reason: str
  finish_reason_code: int
  winner: str
  winner_code: int
  hp_a: float
  hp_b: float
  damage_taken_a: float
  damage_taken_b: float
  hit_count_taken_a: float
  hit_count_taken_b: float
  reward_sum_a_centric: float
  all_obs_finite: bool
  video_path: str | None
  wall_time_s: float
  env_steps_per_s: float
  trace: dict[str, list[float]] | None = None

  def to_json_dict(self) -> dict[str, Any]:
    return asdict(self)

  def write_json(self, path: str | Path) -> None:
    Path(path).write_text(json.dumps(self.to_json_dict(), indent=2, ensure_ascii=False) + "\n")


def _policy_reset(policy: Any, seed: int) -> None:
  reset = getattr(policy, "reset", None)
  if callable(reset):
    reset(seed)


def _policy_act(policy: Any, observation: Any) -> Any:
  if hasattr(policy, "act"):
    output = policy.act(observation)
  elif callable(policy):
    output = policy(observation)
  else:
    raise TypeError(f"Policy must be callable or implement act(): {type(policy)!r}")
  if isinstance(output, tuple) and len(output) == 2:
    return output[0]
  return output


def _to_policy_observation(obs: torch.Tensor, fmt: str) -> Any:
  single = obs[0]
  if fmt == "torch":
    return single
  if fmt == "numpy":
    return single.detach().cpu().numpy().astype(np.float32, copy=True)
  raise ValueError(f"observation_format must be 'numpy' or 'torch', got {fmt!r}")


def _to_action_tensor(action: Any, device: str, action_clip: float | None) -> torch.Tensor:
  if isinstance(action, torch.Tensor):
    arr = action.detach().to(device=device, dtype=torch.float32).reshape(-1)
  else:
    arr = torch.as_tensor(np.asarray(action), device=device, dtype=torch.float32).reshape(-1)
  if arr.shape != (29,):
    raise ValueError(f"Each robot action must have shape (29,), got {tuple(arr.shape)}")
  if not bool(torch.isfinite(arr).all().item()):
    raise ValueError("Policy returned non-finite action")
  if action_clip is not None:
    arr = torch.clamp(arr, -action_clip, action_clip)
  return arr


def run_g1_combat_round(
  policy_a: Any,
  policy_b: Any,
  *,
  seed: int = 0,
  device: str = "cuda:0",
  env=None,
  video_path: str | Path | None = None,
  width: int = 960,
  height: int = 540,
  frame_skip: int = 1,
  max_steps: int = 1500,
  action_clip: float | None = None,
  observation_format: str = "numpy",
  record_trace: bool = True,
  post_reset_hook: Callable[[Any], None] | None = None,
) -> RoundResult:
  """Run one single-environment round with two external policies.

  Policies receive shape-(152,) observations and return shape-(29,) actions. The
  adapter owns concatenation into the environment's A-first 58-dim action. When
  an existing env is supplied it must have ``num_envs=1`` and ``auto_reset=False``.
  ``post_reset_hook`` is intended only for controlled validation fixtures, not for
  standard competition rounds.
  """
  owns_env = env is None
  if env is None:
    env = make_g1_combat_env(
      num_envs=1,
      device=device,
      seed=seed,
      render_mode="rgb_array" if video_path is not None else None,
      auto_reset=False,
      viewer_width=width,
      viewer_height=height,
    )
  if env.num_envs != 1:
    raise ValueError("run_g1_combat_round currently expects num_envs=1")
  if env.cfg.auto_reset:
    raise ValueError("Evaluation requires auto_reset=False")

  _policy_reset(policy_a, seed)
  _policy_reset(policy_b, seed + 1)
  obs, _ = env.reset()
  if post_reset_hook is not None:
    post_reset_hook(env)
    obs = env.get_observations()

  writer = None
  frames_written = 0
  if video_path is not None:
    import imageio.v2 as imageio

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round((1.0 / env.step_dt) / frame_skip))
    writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)
    frame = env.render()
    if frame is not None:
      writer.append_data(frame)
      frames_written += 1

  trace = {
    "time_s": [],
    "hp_a": [],
    "hp_b": [],
    "damage_taken_a_step": [],
    "damage_taken_b_step": [],
    "reward_a_centric": [],
  } if record_trace else None

  terminal = False
  truncated = False
  combat = {}
  reward_sum = 0.0
  steps = 0
  all_obs_finite = True
  start = time.time()

  try:
    for step in range(max_steps):
      obs_a = _to_policy_observation(obs["actor_a"], observation_format)
      obs_b = _to_policy_observation(obs["actor_b"], observation_format)
      action_a = _to_action_tensor(_policy_act(policy_a, obs_a), env.device, action_clip)
      action_b = _to_action_tensor(_policy_act(policy_b, obs_b), env.device, action_clip)
      action = torch.cat([action_a, action_b], dim=0).unsqueeze(0)

      obs, reward, terminated, time_out, extras = env.step(action)
      steps += 1
      reward_sum += float(reward[0].item())
      combat = extras.get("combat", combat)
      all_obs_finite &= all(bool(torch.isfinite(v).all().item()) for v in obs.values())

      damage = env.scene["combat_damage"]
      if trace is not None:
        trace["time_s"].append(steps * env.step_dt)
        trace["hp_a"].append(float(damage.hp_a[0].item()))
        trace["hp_b"].append(float(damage.hp_b[0].item()))
        trace["damage_taken_a_step"].append(float(damage.damage_taken_a_step[0].item()))
        trace["damage_taken_b_step"].append(float(damage.damage_taken_b_step[0].item()))
        trace["reward_a_centric"].append(float(reward[0].item()))

      if writer is not None and (step + 1) % frame_skip == 0:
        frame = env.render()
        if frame is not None:
          writer.append_data(frame)
          frames_written += 1

      terminal = bool(terminated[0].item())
      truncated = bool(time_out[0].item())
      if terminal or truncated:
        break
  finally:
    if writer is not None:
      writer.close()

  elapsed = time.time() - start
  damage = env.scene["combat_damage"]
  finish_code = int(combat.get("finish_reason_code", torch.zeros(1, dtype=torch.int64))[0].item())
  winner_code = int(combat.get("winner_code", torch.full((1,), -1, dtype=torch.int64))[0].item())
  result = RoundResult(
    steps=steps,
    sim_time_s=steps * env.step_dt,
    terminated=terminal,
    time_out=truncated,
    finish_reason=FINISH_LABELS.get(finish_code, str(finish_code)),
    finish_reason_code=finish_code,
    winner=WINNER_LABELS.get(winner_code, str(winner_code)),
    winner_code=winner_code,
    hp_a=float(damage.hp_a[0].item()),
    hp_b=float(damage.hp_b[0].item()),
    damage_taken_a=float(damage.damage_taken_a_total[0].item()),
    damage_taken_b=float(damage.damage_taken_b_total[0].item()),
    hit_count_taken_a=float(damage.hit_count_taken_a_total[0].item()),
    hit_count_taken_b=float(damage.hit_count_taken_b_total[0].item()),
    reward_sum_a_centric=reward_sum,
    all_obs_finite=all_obs_finite,
    video_path=str(video_path) if video_path is not None else None,
    wall_time_s=elapsed,
    env_steps_per_s=steps / elapsed if elapsed > 0 else 0.0,
    trace=trace,
  )
  if owns_env:
    env.close()
  return result


def place_robots_face_to_face(env, separation: float) -> None:
  """Controlled-test helper: preserve spawn poses but move roots to +/-separation/2."""
  robot_a = env.scene["robot_a"]
  robot_b = env.scene["robot_b"]
  pose_a = robot_a.data.root_link_pose_w.clone()
  pose_b = robot_b.data.root_link_pose_w.clone()
  pose_a[:, 0] = -separation / 2.0
  pose_b[:, 0] = separation / 2.0
  robot_a.write_root_link_pose_to_sim(pose_a)
  robot_b.write_root_link_pose_to_sim(pose_b)
  zero_vel = torch.zeros((env.num_envs, 6), device=env.device)
  robot_a.write_root_link_velocity_to_sim(zero_vel)
  robot_b.write_root_link_velocity_to_sim(zero_vel)
  env.sim.forward()
  env.sim.sense()
