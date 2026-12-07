"""T1-T4 controller robustness cards using fixed perturbation/reference clocks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .admission import apply_frozen_opponent_state, freeze_opponent_state
from .combat_runner import capture_controller_state, make_env
from .factory import make_controller, make_tactics
from .motion import load_primitive_specs, PrimitiveLibrary
from .paths import LOCOMOTION_ROOT, ROBOSTRIKER_MOTIONS

CONTROL_PERIOD = 0.02
TORSO_BODY = 15
RIGHT_WRIST = "right_wrist_yaw_link"


def yaw_quat(yaw: float) -> torch.Tensor:
  return torch.tensor([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=torch.float32)


def place_robots(env, separation: float) -> None:
  """Deterministically place A left/facing +x and B right/facing -x."""
  for name, x, yaw in (("robot_a", -separation / 2, 0.0), ("robot_b", separation / 2, np.pi)):
    ent = env.scene[name]
    z = float(ent.data.root_link_pos_w[0, 2].item())
    pose = torch.tensor([[x, 0.0, z, *yaw_quat(float(yaw)).tolist()]], device=env.device)
    ent.write_root_link_pose_to_sim(pose)
    ent.write_root_link_velocity_to_sim(torch.zeros((1, 6), device=env.device))
    ent.write_joint_state_to_sim(ent.data.default_joint_pos.clone(), torch.zeros_like(ent.data.joint_vel))
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()


def load_prims(device):
  specs = load_primitive_specs(LOCOMOTION_ROOT / "configs" / "primitives.yaml")
  return PrimitiveLibrary(ROBOSTRIKER_MOTIONS, specs, device).primitives


def load_robustness_config(path: str | Path | None = None) -> dict:
  import yaml

  path = Path(path) if path is not None else LOCOMOTION_ROOT / "configs" / "robustness.yaml"
  return yaml.safe_load(path.read_text())


def anchored_future(clip, frame: int, state, facing_yaw: float = 0.0, horizon: int = 10):
  # Robustness cards have no moving opponent. Keep the original clip heading,
  # but re-anchor planar translation to the current root just as combat tactics do.
  return clip.reanchored(state.root_pos_w[0, :2], facing_yaw).future(frame, horizon)


def run_card_rollout(env, controller, ref_fn, *, steps: int, opponent_mode: str, frozen=None, perturb=None, seed: int = 0, video_path=None):
  obs = env.get_observations()
  if frozen is not None:
    apply_frozen_opponent_state(env, frozen, "robot_b")
    obs = env.get_observations()
  controller.reset()
  puncher = None
  if opponent_mode == "scripted_punch":
    from mjlab_combat.policies import ScriptedPunchPolicy
    puncher = ScriptedPunchPolicy()
  rows = []
  frames = []
  finish_reason = "timeout"
  for step in range(steps):
    state = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
    ref = ref_fn(step, state)
    action_a = controller.act(state, ref)
    if puncher is None:
      action_b = torch.zeros_like(action_a)
    else:
      raw, _ = puncher.act(None)
      action_b = torch.as_tensor(raw, dtype=torch.float32, device=env.device).reshape(1, 29)
    if perturb is not None:
      perturb.before_step(step, env, env.scene["robot_a"])
    action = torch.cat((action_a, action_b), dim=-1).to(env.device)
    obs, _, terminated, time_out, extras = env.step(action)
    if perturb is not None:
      perturb.after_step(env, env.scene["robot_a"])
    if frozen is not None:
      apply_frozen_opponent_state(env, frozen, "robot_b")
      obs = env.get_observations()
    post = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
    rows.append({
      "height": float(post.root_pos_w[0, 2].item()),
      "root": post.root_pos_w[0].cpu().numpy().copy(),
      "gravity": None,
      "bodies": post.body_pos_w[0].cpu().numpy().copy(),
    })
    if video_path is not None:
      frame = env.render()
      if frame is not None:
        frames.append(frame)
    if bool(terminated[0].item()) or bool(time_out[0].item()):
      finish_reason = str(extras.get("combat", {}).get("finish_reason", "terminated"))
      break
  if video_path is not None and frames:
    import imageio.v2 as imageio
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(video_path, frames, fps=int(round(1 / CONTROL_PERIOD)))
  damage = env.scene["combat_damage"]
  totals = {
    "damage_taken_a": float(damage.damage_taken_a_total[0].item()),
    "damage_taken_b": float(damage.damage_taken_b_total[0].item()),
    "hit_count_taken_a": float(damage.hit_count_taken_a_total[0].item()),
    "hit_count_taken_b": float(damage.hit_count_taken_b_total[0].item()),
  }
  return rows, finish_reason, totals


def run_t2_standard_attacker(env, controller, attacker, tactic_attack, guard, *, steps: int, seed: int = 0):
  """Controlled robot holds guard while a fixed C0 attacker runs the league script."""
  obs = env.get_observations()
  controller.reset()
  attacker.reset()
  state_a = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
  state_b = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
  tactic_attack.reset(state_b, state_a)
  rows = []
  frames = []
  finish_reason = "timeout"
  for step in range(steps):
    state_a = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
    state_b = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
    delta = state_b.root_pos_w[0, :2] - state_a.root_pos_w[0, :2]
    yaw = float(torch.atan2(delta[1], delta[0]).item())
    ref_a = guard.reanchored(state_a.root_pos_w[0, :2], yaw).future(step % guard.frames, 10)
    ref_b = tactic_attack.update_and_future(state_b, state_a, horizon=10)
    action_a = controller.act(state_a, ref_a)
    action_b = attacker.act(state_b, ref_b)
    obs, _, terminated, time_out, extras = env.step(torch.cat((action_a, action_b), dim=-1).to(env.device))
    tactic_attack.tick()
    post = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
    rows.append({"height": float(post.root_pos_w[0, 2].item())})
    if bool(terminated[0].item()) or bool(time_out[0].item()):
      finish_reason = "terminated"
      break
  damage = env.scene["combat_damage"]
  return rows, finish_reason, {
    "damage_taken_a": float(damage.damage_taken_a_total[0].item()),
    "hit_count_taken_a": float(damage.hit_count_taken_a_total[0].item()),
    "attack_transitions": tactic_attack.transition_log.copy(),
  }


def run_t4_scripted_target(env, controller, tactic, *, steps: int, seed: int = 0):
  """Controlled robot runs the normal league script against a passive zero-action target."""
  obs = env.get_observations()
  controller.reset()
  state_a = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
  state_b = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
  tactic.reset(state_a, state_b)
  finish_reason = "timeout"
  damage = env.scene["combat_damage"]
  hit_before = float(damage.hit_count_taken_b_total[0].item())
  first_hit_speed = None
  prev_bodies = None
  wrist_names = ("left_wrist_yaw_link", "right_wrist_yaw_link")
  wrist_indices = [state_a.body_names.index(x) for x in wrist_names]
  for step in range(steps):
    state_a = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
    state_b = capture_controller_state(env, "robot_b", "robot_b_joint_pos", obs["actor_b"][:, :97])
    ref_a = tactic.update_and_future(state_a, state_b, horizon=10)
    action_a = controller.act(state_a, ref_a)
    action_b = torch.zeros_like(action_a)
    obs, _, terminated, time_out, extras = env.step(torch.cat((action_a, action_b), dim=-1).to(env.device))
    tactic.tick()
    post = capture_controller_state(env, "robot_a", "robot_a_joint_pos", obs["actor_a"][:, :97])
    hit_now = float(damage.hit_count_taken_b_total[0].item())
    if first_hit_speed is None and hit_now > hit_before and prev_bodies is not None:
      speeds = []
      for wi in wrist_indices:
        speeds.append(float(np.linalg.norm(post.body_pos_w[0, wi].cpu().numpy() - prev_bodies[wi]) / CONTROL_PERIOD))
      first_hit_speed = max(speeds)
    hit_before = hit_now
    prev_bodies = post.body_pos_w[0].cpu().numpy().copy()
    if bool(terminated[0].item()) or bool(time_out[0].item()):
      finish_reason = "terminated"
      break
  return finish_reason, {
    "damage_taken_b": float(damage.damage_taken_b_total[0].item()),
    "hit_count_taken_b": float(damage.hit_count_taken_b_total[0].item()),
    "first_hit_wrist_speed_m_s": first_hit_speed,
  }


class StepImpulse:
  def __init__(self, step: int, impulse_xyz: np.ndarray):
    self.step = step
    self.impulse = torch.as_tensor(impulse_xyz, dtype=torch.float32)
    self.pending = False

  def before_step(self, step, env, robot):
    if step != self.step:
      return
    forces = torch.zeros((1, robot.num_bodies, 3), device=env.device)
    torques = torch.zeros_like(forces)
    forces[0, TORSO_BODY] = self.impulse.to(env.device) / CONTROL_PERIOD
    robot.write_external_wrench_to_sim(forces, torques)
    self.pending = True

  def after_step(self, env, robot):
    if self.pending:
      zero = torch.zeros((1, robot.num_bodies, 3), device=env.device)
      robot.write_external_wrench_to_sim(zero, zero)
      self.pending = False


def t1_push_test(kind: str, out: Path, device: str, seed: int = 0, magnitudes=(5.0, 10.0, 20.0, 30.0), trials: int = 2, directions=None, impulse_step: int = 50, steps: int = 150, survival_final_height_m: float = 0.60, survival_min_height_after_m: float = 0.35):
  prims = load_prims(device)
  guard, jab = prims["guard"], prims["jab"]
  cycle_len = guard.frames + jab.frames
  env = make_env(seed, device, video=True)
  controller = make_controller(kind, env, device, seed=seed)
  rows = []
  try:
    for magnitude in magnitudes:
      direction_map = directions or {"forward": [1, 0, 0], "backward": [-1, 0, 0], "left": [0, 1, 0]}
      for direction, vec in direction_map.items():
        for trial in range(trials):
          env.reset()
          place_robots(env, 3.0)
          frozen = freeze_opponent_state(env, "robot_b")
          impulse = np.asarray(vec, dtype=np.float32) * magnitude
          perturb = StepImpulse(int(impulse_step), impulse)
          def ref_fn(step, state):
            phase = step % cycle_len
            if phase < guard.frames:
              return anchored_future(guard, phase, state)
            return anchored_future(jab, phase - guard.frames, state)
          video = out / "videos" / f"t1_push_{direction}_{magnitude:g}_trial{trial}.mp4" if magnitude == 20.0 and direction == "forward" and trial == 0 else None
          traces, finish, _ = run_card_rollout(env, controller, ref_fn, steps=int(steps), opponent_mode="frozen", frozen=frozen, perturb=perturb, seed=seed + trial, video_path=video)
          h = np.array([r["height"] for r in traces])
          post = h[int(impulse_step):] if len(h) > int(impulse_step) else h
          survived = bool(len(h) == int(steps) and h[-1] > float(survival_final_height_m) and post.min() > float(survival_min_height_after_m))
          rows.append({"magnitude_ns": magnitude, "direction": direction, "trial": trial, "survived": survived, "min_height_after_m": float(post.min()), "final_height_m": float(h[-1]), "finish": finish})
  finally:
    env.close()
  max_reliable = 0.0
  for mag in magnitudes:
    vals = [r["survived"] for r in rows if r["magnitude_ns"] == mag]
    if vals and np.mean(vals) >= 0.5:
      max_reliable = float(mag)
  result = {"test": "T1_thrust", "controller": kind, "rows": rows, "max_reliable_impulse_ns": max_reliable, "survival_rate": float(np.mean([r["survived"] for r in rows]))}
  (out / "t1.json").write_text(json.dumps(result, indent=2) + "\n")
  return result


def t2_receive_test(kind: str, out: Path, device: str, seed: int = 0, rounds: int = 5, steps: int = 600, separation_m: float = 2.0):
  prims = load_prims(device)
  guard = prims["advance"]  # advancing receiver: exposes head/torso instead of perfect guard blocking
  env = make_env(seed, device, video=False)
  controller = make_controller(kind, env, device, seed=seed)
  attacker = make_controller("c0", env, device, seed=seed + 1000)
  rows = []
  try:
    for trial in range(rounds):
      env.reset()
      place_robots(env, float(separation_m))
      def ref_fn(step, state):
        return anchored_future(guard, step % guard.frames, state)
      tactic_a, tactic_b = make_tactics(LOCOMOTION_ROOT / "configs" / "primitives.yaml", device)
      traces, finish, totals = run_t2_standard_attacker(env, controller, attacker, tactic_b, guard, steps=steps, seed=seed + trial)
      h = np.array([r["height"] for r in traces])
      falls = int(np.sum((h[1:] < 0.45) & (h[:-1] >= 0.45))) if len(h) > 1 else 0
      rows.append({"trial": trial, "damage_taken": totals["damage_taken_a"], "hits_taken": totals["hit_count_taken_a"], "falls": falls, "finish": finish})
  finally:
    env.close()
  result = {"test": "T2_receive", "controller": kind, "rows": rows, "mean_damage": float(np.mean([r["damage_taken"] for r in rows])), "mean_hits": float(np.mean([r["hits_taken"] for r in rows])), "total_falls": int(sum(r["falls"] for r in rows))}
  (out / "t2.json").write_text(json.dumps(result, indent=2) + "\n")
  return result


def t3_switch_test(kind: str, out: Path, device: str, seed: int = 0, trials: int = 5, steps: int = 160, switch_step: int = 35, return_threshold_m: float = 0.20, sustain_steps: int = 10):
  prims = load_prims(device)
  guard, jab = prims["guard"], prims["jab"]
  wrist_idx = guard.body_names.index(RIGHT_WRIST)
  env = make_env(seed, device, video=False)
  controller = make_controller(kind, env, device, seed=seed)
  rows = []
  try:
    for trial in range(trials):
      env.reset()
      place_robots(env, 1.0)
      def ref_fn(step, state):
        if step < switch_step:
          return anchored_future(jab, min(step, jab.frames - 1), state)
        return anchored_future(guard, (step - switch_step) % guard.frames, state)
      traces, finish, _ = run_card_rollout(env, controller, ref_fn, steps=int(steps), opponent_mode="none", seed=seed + trial)
      errs = []
      for row in traces[switch_step:]:
        frame = (len(errs)) % guard.frames
        target_clip = guard.reanchored(torch.as_tensor(row["root"][:2], dtype=torch.float32), 0.0)
        target = target_clip.body_pos_w[frame, wrist_idx].cpu().numpy()
        errs.append(float(np.linalg.norm(row["bodies"][wrist_idx] - target)))
      return_step = None
      for i in range(max(0, len(errs) - int(sustain_steps) + 1)):
        if all(e < float(return_threshold_m) for e in errs[i : i + int(sustain_steps)]):
          return_step = i
          break
      rows.append({"trial": trial, "return_time_s": None if return_step is None else return_step * CONTROL_PERIOD, "final_wrist_error_m": errs[-1] if errs else float("nan"), "finish": finish})
  finally:
    env.close()
  vals = [r["return_time_s"] for r in rows if r["return_time_s"] is not None]
  result = {"test": "T3_switch", "controller": kind, "rows": rows, "mean_return_time_s": None if not vals else float(np.mean(vals)), "success_rate": float(len(vals) / len(rows))}
  (out / "t3.json").write_text(json.dumps(result, indent=2) + "\n")
  return result


def t4_target_test(kind: str, out: Path, device: str, seed: int = 0, trials: int = 5, steps: int = 600, separation_m: float = 0.80):
  prims = load_prims(device)
  jab = prims["jab"]
  env = make_env(seed, device, video=False)
  controller = make_controller(kind, env, device, seed=seed)
  rows = []
  try:
    for trial in range(trials):
      env.reset()
      place_robots(env, float(separation_m))
      tactic_a, tactic_b = make_tactics(LOCOMOTION_ROOT / "configs" / "primitives.yaml", device)
      finish, totals = run_t4_scripted_target(env, controller, tactic_a, steps=steps, seed=seed + trial)
      rows.append({"trial": trial, "damage_inflicted": totals["damage_taken_b"], "hits": totals["hit_count_taken_b"], "hit": totals["hit_count_taken_b"] > 0, "first_hit_wrist_speed_m_s": totals["first_hit_wrist_speed_m_s"], "finish": finish})
  finally:
    env.close()
  result = {"test": "T4_target", "controller": kind, "rows": rows, "hit_rate": float(np.mean([r["hit"] for r in rows])), "mean_damage": float(np.mean([r["damage_inflicted"] for r in rows])), "mean_hits": float(np.mean([r["hits"] for r in rows])), "mean_first_hit_wrist_speed_m_s": float(np.mean([r["first_hit_wrist_speed_m_s"] for r in rows if r["first_hit_wrist_speed_m_s"] is not None])) if any(r["first_hit_wrist_speed_m_s"] is not None for r in rows) else None}
  (out / "t4.json").write_text(json.dumps(result, indent=2) + "\n")
  return result


def run_robustness(kind: str, out: str | Path, device: str, seed: int = 0, quick: bool = False) -> dict:
  out = Path(out)
  out.mkdir(parents=True, exist_ok=True)
  started = time.monotonic()
  cfg = load_robustness_config()
  t1cfg = cfg.get("t1", {})
  t2cfg = cfg.get("t2", {})
  t3cfg = cfg.get("t3", {})
  t4cfg = cfg.get("t4", {})
  survival_cfg = t1cfg.get("survival", {})
  results = {
    "T1": t1_push_test(
      kind,
      out,
      device,
      seed,
      magnitudes=tuple(float(x) for x in t1cfg.get("magnitudes_ns", [5.0, 10.0, 20.0, 30.0])),
      trials=1 if quick else int(t1cfg.get("trials", 2)),
      directions=t1cfg.get("directions"),
      impulse_step=int(t1cfg.get("impulse_step", 50)),
      steps=int(t1cfg.get("steps", 150)),
      survival_final_height_m=float(survival_cfg.get("final_height_m", 0.60)),
      survival_min_height_after_m=float(survival_cfg.get("min_height_after_m", 0.35)),
    ),
    "T2": t2_receive_test(
      kind,
      out,
      device,
      seed,
      rounds=1 if quick else int(t2cfg.get("rounds", 5)),
      steps=int(t2cfg.get("steps", 600)),
      separation_m=float(t2cfg.get("separation_m", 2.0)),
    ),
    "T3": t3_switch_test(
      kind,
      out,
      device,
      seed,
      trials=1 if quick else int(t3cfg.get("trials", 5)),
      steps=int(t3cfg.get("steps", 160)),
      switch_step=int(t3cfg.get("switch_step", 35)),
      return_threshold_m=float(t3cfg.get("return_threshold_m", 0.20)),
      sustain_steps=int(t3cfg.get("sustain_steps", 10)),
    ),
    "T4": t4_target_test(
      kind,
      out,
      device,
      seed,
      trials=1 if quick else int(t4cfg.get("trials", 5)),
      steps=int(t4cfg.get("steps", 600)),
      separation_m=float(t4cfg.get("separation_m", 0.80)),
    ),
  }
  summary = {"controller": kind, "wall_time_s": time.monotonic() - started, "results": results}
  (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  return summary
