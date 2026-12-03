"""Versioned replay recording/loading for G1 combat rounds.

The replay format is deliberately kinematic and renderer-agnostic: it stores
root poses and joint positions, not raw MJLab qpos layouts or rendered pixels.
A downstream renderer can reconstruct the visual state without re-simulating
physics. This separates match data generation from debug or broadcast video
production.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = "g1-combat-replay-v1"
ROOT_POSE_CONVENTION = "x,y,z,qw,qx,qy,qz"


def _row_np(x: Any) -> np.ndarray:
  return x[0].detach().cpu().numpy().astype(np.float32, copy=True)


def _scalar_np(x: Any) -> float:
  return float(x[0].detach().cpu().item())


class G1CombatReplayWriter:
  """Accumulate one single-env combat round in memory before writing npz."""

  def __init__(self, env, *, meta: dict[str, Any]) -> None:
    if env.num_envs != 1:
      raise ValueError("G1CombatReplayWriter currently supports num_envs=1")
    self.env = env
    self.meta = dict(meta)
    self.meta.update({
      "format_version": FORMAT_VERSION,
      "env_name": "g1-combat-mjlab",
      "control_dt": float(env.step_dt),
      "physics_dt": float(env.physics_dt),
      "root_pose_convention": ROOT_POSE_CONVENTION,
      "joint_names_a": list(env.scene["robot_a"].joint_names),
      "joint_names_b": list(env.scene["robot_b"].joint_names),
    })
    self.states: list[dict[str, np.ndarray]] = []
    self.actions_a: list[np.ndarray] = []
    self.actions_b: list[np.ndarray] = []
    self.terminated: list[bool] = []
    self.time_out: list[bool] = []

  def capture_state(self) -> None:
    damage = self.env.scene["combat_damage"]
    self.states.append({
      "root_pose_a": _row_np(self.env.scene["robot_a"].data.root_link_pose_w),
      "root_pose_b": _row_np(self.env.scene["robot_b"].data.root_link_pose_w),
      "joint_pos_a": _row_np(self.env.scene["robot_a"].data.joint_pos),
      "joint_pos_b": _row_np(self.env.scene["robot_b"].data.joint_pos),
      "hp_a": np.float32(_scalar_np(damage.hp_a)),
      "hp_b": np.float32(_scalar_np(damage.hp_b)),
      "damage_taken_a": np.float32(_scalar_np(damage.damage_taken_a_total)),
      "damage_taken_b": np.float32(_scalar_np(damage.damage_taken_b_total)),
    })

  def append_step(self, action: np.ndarray, terminated: bool, time_out: bool) -> None:
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (1, 58):
      raise ValueError(f"replay action must have shape (1,58), got {action.shape}")
    self.actions_a.append(action[0, :29].copy())
    self.actions_b.append(action[0, 29:].copy())
    self.terminated.append(bool(terminated))
    self.time_out.append(bool(time_out))
    self.capture_state()

  def arrays(self) -> dict[str, np.ndarray]:
    if len(self.states) != len(self.actions_a) + 1:
      raise RuntimeError(
        f"replay state/action length mismatch: states={len(self.states)} actions={len(self.actions_a)}"
      )
    out = {
      "root_pose_a": np.stack([s["root_pose_a"] for s in self.states]).astype(np.float32),
      "root_pose_b": np.stack([s["root_pose_b"] for s in self.states]).astype(np.float32),
      "joint_pos_a": np.stack([s["joint_pos_a"] for s in self.states]).astype(np.float32),
      "joint_pos_b": np.stack([s["joint_pos_b"] for s in self.states]).astype(np.float32),
      "hp_a": np.asarray([s["hp_a"] for s in self.states], dtype=np.float32),
      "hp_b": np.asarray([s["hp_b"] for s in self.states], dtype=np.float32),
      "damage_taken_a": np.asarray([s["damage_taken_a"] for s in self.states], dtype=np.float32),
      "damage_taken_b": np.asarray([s["damage_taken_b"] for s in self.states], dtype=np.float32),
      "terminated": np.asarray(self.terminated, dtype=np.bool_),
      "time_out": np.asarray(self.time_out, dtype=np.bool_),
    }
    if self.actions_a:
      out["action_a"] = np.stack(self.actions_a).astype(np.float32)
      out["action_b"] = np.stack(self.actions_b).astype(np.float32)
    else:
      out["action_a"] = np.zeros((0, 29), dtype=np.float32)
      out["action_b"] = np.zeros((0, 29), dtype=np.float32)
    return out

  def save(self, path: str | Path, *, extra_meta: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(self.meta)
    if extra_meta:
      meta.update(extra_meta)
    arrays = self.arrays()
    arrays["meta_json"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(path, **arrays)


def load_replay(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Load and minimally validate a ``g1-combat-replay-v1`` npz."""
  path = Path(path)
  with np.load(path, allow_pickle=False) as data:
    arrays = {k: data[k].copy() for k in data.files}
  if "meta_json" not in arrays:
    raise ValueError(f"replay missing meta_json: {path}")
  meta = json.loads(str(arrays.pop("meta_json")))
  if meta.get("format_version") != FORMAT_VERSION:
    raise ValueError(f"unsupported replay format {meta.get('format_version')!r}")
  steps = int(arrays["action_a"].shape[0])
  expected_states = steps + 1
  for key in (
    "root_pose_a", "root_pose_b", "joint_pos_a", "joint_pos_b",
    "hp_a", "hp_b", "damage_taken_a", "damage_taken_b",
  ):
    if arrays[key].shape[0] != expected_states:
      raise ValueError(f"{key} has {arrays[key].shape[0]} states, expected {expected_states}")
  for key in ("root_pose_a", "root_pose_b"):
    if arrays[key].shape != (expected_states, 7):
      raise ValueError(f"{key} bad shape {arrays[key].shape}")
  for key in ("joint_pos_a", "joint_pos_b"):
    if arrays[key].shape != (expected_states, 29):
      raise ValueError(f"{key} bad shape {arrays[key].shape}")
  for key in ("action_a", "action_b"):
    if arrays[key].shape != (steps, 29):
      raise ValueError(f"{key} bad shape {arrays[key].shape}")
  for key in ("terminated", "time_out"):
    if arrays[key].shape != (steps,):
      raise ValueError(f"{key} bad shape {arrays[key].shape}")
  return arrays, meta


def write_replay_state_to_env(env, arrays: dict[str, np.ndarray], frame_index: int) -> None:
  """Write one replay frame into a single-env MJLab combat env for rendering."""
  if env.num_envs != 1:
    raise ValueError("replay rendering currently supports num_envs=1")
  import torch

  device = env.device
  zeros6 = torch.zeros((1, 6), device=device, dtype=torch.float32)
  for robot_key, prefix in (("robot_a", "a"), ("robot_b", "b")):
    ent = env.scene[robot_key]
    pose = torch.as_tensor(arrays[f"root_pose_{prefix}"][frame_index][None, :], device=device, dtype=torch.float32)
    joints = torch.as_tensor(arrays[f"joint_pos_{prefix}"][frame_index][None, :], device=device, dtype=torch.float32)
    ent.data.write_root_pose(pose)
    ent.data.write_root_velocity(zeros6)
    ent.data.write_joint_position(joints)
    ent.data.write_joint_velocity(torch.zeros_like(joints))
  env.sim.forward()
