"""Combat round execution for reference-tracking controller pairs."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .controllers.base import ControllerState
from .paths import ensure_g1_importable
from .scripted import ScriptedReferenceTactic

ensure_g1_importable()

from mjlab_combat.env import make_g1_combat_env  # noqa: E402
from mjlab_combat.evaluation import FINISH_LABELS, WINNER_LABELS  # noqa: E402
from mjlab_combat.replay import G1CombatReplayWriter  # noqa: E402


@dataclass
class HarnessRoundResult:
  controller_a: str
  controller_b: str
  seed: int
  steps: int
  sim_time_s: float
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
  wall_time_s: float
  video_path: str | None
  replay_path: str | None
  transitions_a: list[dict[str, Any]]
  transitions_b: list[dict[str, Any]]

  def write_json(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n")


def capture_controller_state(env, entity_name: str, action_name: str, proprio97: torch.Tensor) -> ControllerState:
  ent = env.scene[entity_name]
  term = env.action_manager.get_term(action_name)
  return ControllerState(
    root_pos_w=ent.data.root_link_pos_w.clone(),
    root_quat_w=ent.data.root_link_quat_w.clone(),
    root_lin_vel_w=ent.data.root_link_lin_vel_w.clone(),
    root_ang_vel_w=ent.data.root_link_ang_vel_w.clone(),
    joint_pos=ent.data.joint_pos.clone(),
    joint_vel=ent.data.joint_vel.clone(),
    body_pos_w=ent.data.body_link_pos_w.clone(),
    body_quat_w=ent.data.body_link_quat_w.clone(),
    proprio97=proprio97.clone(),
    raw_action=term.raw_action.clone(),
    joint_names=tuple(ent.joint_names),
    body_names=tuple(ent.body_names),
  )


def make_env(seed: int, device: str, video: bool = False, width: int = 960, height: int = 540):
  return make_g1_combat_env(
    num_envs=1,
    device=device,
    seed=seed,
    render_mode="rgb_array" if video else None,
    auto_reset=False,
    viewer_width=width,
    viewer_height=height,
  )


def run_controller_round(
  controller_a,
  controller_b,
  tactic_a: ScriptedReferenceTactic,
  tactic_b: ScriptedReferenceTactic,
  *,
  seed: int,
  device: str,
  max_steps: int = 1500,
  video_path: str | Path | None = None,
  replay_path: str | Path | None = None,
  env=None,
) -> HarnessRoundResult:
  owns_env = env is None
  if env is None:
    env = make_env(seed, device, video=video_path is not None)
  if env.num_envs != 1 or env.cfg.auto_reset:
    raise ValueError("harness rounds require num_envs=1 and auto_reset=False")

  started = time.time()
  writer = None
  replay = None
  obs, _ = env.reset()
  controller_a.reset()
  controller_b.reset()

  state_a = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
  state_b = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
  tactic_a.reset(state_a, state_b)
  tactic_b.reset(state_b, state_a)

  if video_path is not None:
    import imageio.v2 as imageio

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(video_path, fps=int(round(1.0 / env.step_dt)), codec="libx264", quality=8)
    frame = env.render()
    if frame is not None:
      writer.append_data(frame)
  if replay_path is not None:
    replay = G1CombatReplayWriter(
      env,
      meta={
        "seed": seed,
        "controller_a": controller_a.name,
        "controller_b": controller_b.name,
        "harness": "controller-under-combat-poc",
      },
    )
    replay.capture_state()

  steps = 0
  terminal = truncated = False
  combat = {}
  try:
    for _ in range(max_steps):
      state_a = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
      state_b = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
      ref_a = tactic_a.update_and_future(state_a, state_b, horizon=10)
      ref_b = tactic_b.update_and_future(state_b, state_a, horizon=10)
      action_a = controller_a.act(state_a, ref_a)
      action_b = controller_b.act(state_b, ref_b)
      if action_a.shape != (1, 29) or action_b.shape != (1, 29):
        raise RuntimeError(f"bad controller action shapes: {action_a.shape}, {action_b.shape}")
      action = torch.cat((action_a, action_b), dim=-1).to(env.device)
      if not torch.isfinite(action).all():
        raise FloatingPointError("non-finite concatenated combat action")
      obs, reward, terminated, time_out, extras = env.step(action)
      steps += 1
      combat = extras.get("combat", combat)
      tactic_a.tick()
      tactic_b.tick()
      if writer is not None:
        frame = env.render()
        if frame is not None:
          writer.append_data(frame)
      if replay is not None:
        replay.append_step(action.detach().cpu().numpy(), bool(terminated[0].item()), bool(time_out[0].item()))
      terminal = bool(terminated[0].item())
      truncated = bool(time_out[0].item())
      if terminal or truncated:
        break
  finally:
    if writer is not None:
      writer.close()

  damage = env.scene["combat_damage"]
  finish_code = int(combat.get("finish_reason_code", torch.zeros(1, dtype=torch.int64))[0].item())
  winner_code = int(combat.get("winner_code", torch.full((1,), -1, dtype=torch.int64))[0].item())
  if replay is not None:
    replay.save(
      replay_path,
      extra_meta={
        "finish_reason_code": finish_code,
        "winner_code": winner_code,
        "hp_a": float(damage.hp_a[0].item()),
        "hp_b": float(damage.hp_b[0].item()),
      },
    )
  result = HarnessRoundResult(
    controller_a=controller_a.name,
    controller_b=controller_b.name,
    seed=seed,
    steps=steps,
    sim_time_s=steps * env.step_dt,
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
    wall_time_s=time.time() - started,
    video_path=str(video_path) if video_path is not None else None,
    replay_path=str(replay_path) if replay_path is not None else None,
    transitions_a=tactic_a.transition_log.copy(),
    transitions_b=tactic_b.transition_log.copy(),
  )
  if owns_env:
    env.close()
  return result
