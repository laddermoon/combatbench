"""G1-native single-round runner for batch submission policies."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mjlab_combat.env import make_g1_combat_env
from mjlab_combat.replay import G1CombatReplayWriter
from mjlab_combat.seeding import derive_round_seeds, resolve_seed
from mjlab_combat.submission import infer_validated
from mjlab_combat.terminations import FINISH_KO, FINISH_TIMEOUT, WINNER_DRAW, WINNER_ROBOT_A, WINNER_ROBOT_B

FINISH_LABELS = {0: "none", FINISH_KO: "ko", FINISH_TIMEOUT: "timeout"}
WINNER_LABELS = {
  -1: "ongoing",
  WINNER_DRAW: "draw",
  WINNER_ROBOT_A: "robot_a",
  WINNER_ROBOT_B: "robot_b",
}
FINISH_POLICY_INVALID = -2


@dataclass
class G1RoundResult:
  seed: int
  env_seed: int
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
  policy_fault_a: str | None
  policy_fault_b: str | None
  all_obs_finite: bool
  video_path: str | None
  replay_path: str | None
  frames_written: int
  wall_time_s: float
  env_steps_per_s: float
  infer_time_ms_a: float
  infer_time_ms_b: float
  trace: dict[str, list[float]] | None = None

  def to_json_dict(self) -> dict[str, Any]:
    return asdict(self)

  def write_json(self, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(self.to_json_dict(), indent=2, ensure_ascii=False) + "\n")


class G1RoundRunner:
  """Run one combat round with two contract-compliant batch policies.

  The runner owns one reusable MJLab environment. Even for a single round it
  calls policies through the frozen batch protocol with B=1; policy authors see
  exactly the same interface as future parallel evaluation.
  """

  def __init__(
    self,
    *,
    device: str = "cuda:0",
    viewer_width: int = 960,
    viewer_height: int = 540,
  ) -> None:
    self.device = device
    self.env = make_g1_combat_env(
      num_envs=1,
      device=device,
      seed=0,
      render_mode="rgb_array",
      auto_reset=False,
      viewer_width=viewer_width,
      viewer_height=viewer_height,
    )

  def close(self) -> None:
    if self.env is not None:
      self.env.close()
      self.env = None

  def __enter__(self) -> "G1RoundRunner":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
    self.close()
    return False

  def _set_initial_hp(self, hp_a: float, hp_b: float) -> None:
    damage = self.env.scene["combat_damage"]
    damage.hp_a[:] = float(hp_a)
    damage.hp_b[:] = float(hp_b)

  def run(
    self,
    policy_a: Any,
    policy_b: Any,
    *,
    seed: int | None = None,
    initial_hp_a: float = 100.0,
    initial_hp_b: float = 100.0,
    max_steps: int = 1500,
    video_path: str | Path | None = None,
    replay_path: str | Path | None = None,
    frame_skip: int = 1,
    record_trace: bool = True,
    seed_policies: bool = True,
    meta_policy_seed_a: int | None = None,
    meta_policy_seed_b: int | None = None,
  ) -> G1RoundResult:
    base_seed = resolve_seed(seed)
    child_seeds = derive_round_seeds(base_seed)

    obs, _ = self.env.reset(seed=child_seeds["env"])
    self._set_initial_hp(initial_hp_a, initial_hp_b)
    obs = self.env.get_observations()

    if seed_policies:
      policy_a.reset_seed(child_seeds["policy_a"])
      policy_b.reset_seed(child_seeds["policy_b"])

    video_writer = None
    frames_written = 0
    if video_path is not None:
      import imageio.v2 as imageio

      video_path = Path(video_path)
      video_path.parent.mkdir(parents=True, exist_ok=True)
      fps = int(round((1.0 / self.env.step_dt) / frame_skip))
      video_writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)
      frame = self.env.render()
      if frame is not None:
        video_writer.append_data(frame)
        frames_written += 1

    replay_writer = None
    if replay_path is not None:
      replay_path = Path(replay_path)
      replay_writer = G1CombatReplayWriter(self.env, meta={
        "seed": base_seed,
        "env_seed": child_seeds["env"],
        "policy_seed_a": meta_policy_seed_a if meta_policy_seed_a is not None else (child_seeds["policy_a"] if seed_policies else None),
        "policy_seed_b": meta_policy_seed_b if meta_policy_seed_b is not None else (child_seeds["policy_b"] if seed_policies else None),
        "initial_hp_a": float(initial_hp_a),
        "initial_hp_b": float(initial_hp_b),
        "max_steps": int(max_steps),
      })
      replay_writer.capture_state()

    trace = {
      "time_s": [],
      "hp_a": [],
      "hp_b": [],
      "damage_taken_a_step": [],
      "damage_taken_b_step": [],
      "reward_a_centric": [],
    } if record_trace else None

    reset_flags = np.array([True], dtype=np.bool_)
    terminal = False
    truncated = False
    combat: dict[str, torch.Tensor] = {}
    reward_sum = 0.0
    steps = 0
    all_obs_finite = True
    infer_time_a = 0.0
    infer_time_b = 0.0
    fault_a: str | None = None
    fault_b: str | None = None
    invalid_finish = False
    start = time.time()

    try:
      for step in range(max_steps):
        obs_a = obs["actor_a"].detach().cpu().numpy().astype(np.float32, copy=True)
        obs_b = obs["actor_b"].detach().cpu().numpy().astype(np.float32, copy=True)

        action_a = None
        action_b = None
        try:
          t0 = time.perf_counter()
          action_a = infer_validated(policy_a, obs_a, reset_flags.copy(), side="robot_a")
          infer_time_a += time.perf_counter() - t0
        except Exception as exc:
          fault_a = f"{type(exc).__name__}: {exc}"
        try:
          t0 = time.perf_counter()
          action_b = infer_validated(policy_b, obs_b, reset_flags.copy(), side="robot_b")
          infer_time_b += time.perf_counter() - t0
        except Exception as exc:
          fault_b = f"{type(exc).__name__}: {exc}"

        reset_flags[:] = False
        if fault_a is not None or fault_b is not None:
          invalid_finish = True
          break

        assert action_a is not None and action_b is not None
        action_np = np.concatenate([action_a, action_b], axis=1)
        action = torch.as_tensor(action_np, device=self.env.device, dtype=torch.float32)
        obs, reward, terminated, time_out, extras = self.env.step(action)
        steps += 1
        reward_sum += float(reward[0].item())
        combat = extras.get("combat", combat)
        all_obs_finite &= all(bool(torch.isfinite(v).all().item()) for v in obs.values())

        damage = self.env.scene["combat_damage"]
        if trace is not None:
          trace["time_s"].append(steps * self.env.step_dt)
          trace["hp_a"].append(float(damage.hp_a[0].item()))
          trace["hp_b"].append(float(damage.hp_b[0].item()))
          trace["damage_taken_a_step"].append(float(damage.damage_taken_a_step[0].item()))
          trace["damage_taken_b_step"].append(float(damage.damage_taken_b_step[0].item()))
          trace["reward_a_centric"].append(float(reward[0].item()))

        if replay_writer is not None:
          replay_writer.append_step(
            action_np,
            bool(terminated[0].item()),
            bool(time_out[0].item()),
          )

        if video_writer is not None and (step + 1) % frame_skip == 0:
          frame = self.env.render()
          if frame is not None:
            video_writer.append_data(frame)
            frames_written += 1

        terminal = bool(terminated[0].item())
        truncated = bool(time_out[0].item())
        if terminal or truncated:
          break
    finally:
      if video_writer is not None:
        video_writer.close()

    elapsed = time.time() - start
    damage = self.env.scene["combat_damage"]
    finish_code = int(combat.get("finish_reason_code", torch.zeros(1, dtype=torch.int64))[0].item())
    winner_code = int(combat.get("winner_code", torch.full((1,), -1, dtype=torch.int64))[0].item())

    if invalid_finish:
      finish_code = FINISH_POLICY_INVALID
      if fault_a is not None and fault_b is not None:
        finish_reason = "both_policy_invalid"
        winner_code = WINNER_DRAW
      elif fault_a is not None:
        finish_reason = "policy_invalid_a"
        winner_code = WINNER_ROBOT_B
      else:
        finish_reason = "policy_invalid_b"
        winner_code = WINNER_ROBOT_A
    else:
      finish_reason = FINISH_LABELS.get(finish_code, str(finish_code))

    result = G1RoundResult(
      seed=base_seed,
      env_seed=child_seeds["env"],
      steps=steps,
      sim_time_s=steps * self.env.step_dt,
      terminated=terminal,
      time_out=truncated,
      finish_reason=finish_reason,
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
      policy_fault_a=fault_a,
      policy_fault_b=fault_b,
      all_obs_finite=all_obs_finite,
      video_path=str(video_path) if video_path is not None else None,
      replay_path=str(replay_path) if replay_path is not None else None,
      frames_written=frames_written,
      wall_time_s=elapsed,
      env_steps_per_s=steps / elapsed if elapsed > 0 else 0.0,
      infer_time_ms_a=infer_time_a * 1000.0,
      infer_time_ms_b=infer_time_b * 1000.0,
      trace=trace,
    )
    if replay_writer is not None:
      replay_writer.save(replay_path, extra_meta={
        "steps": result.steps,
        "finish_reason": result.finish_reason,
        "finish_reason_code": result.finish_reason_code,
        "winner": result.winner,
        "winner_code": result.winner_code,
        "final_hp_a": result.hp_a,
        "final_hp_b": result.hp_b,
      })
    return result
