"""Observation implementations for the frozen actor v1 contract and a v0 critic."""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from mjlab_combat.damage import INITIAL_HP

ROUND_DURATION_S = 30.0
ACTOR_OBS_DIM = 152

# Fixed order from G1_OBSERVATION_V1.md. Left/right are anatomical opponent left/right.
KEYPOINTS = (
  ("head", "torso_link", (0.00, 0.00, 0.43)),
  ("torso", "torso_link", (0.01, 0.00, 0.14)),
  ("left_hand", "left_wrist_yaw_link", (0.11, -0.01, 0.00)),
  ("right_hand", "right_wrist_yaw_link", (0.11, 0.01, 0.00)),
  ("left_foot", "left_ankle_roll_link", (0.04, 0.00, -0.037)),
  ("right_foot", "right_ankle_roll_link", (0.04, 0.00, -0.037)),
)

_body_index_cache: dict[tuple[int, str], int] = {}
_keypoint_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _body_index(entity: Entity, body_name: str) -> int:
  key = (id(entity), body_name)
  if key not in _body_index_cache:
    ids, names = entity.find_bodies(body_name, preserve_order=True)
    if len(ids) != 1:
      raise RuntimeError(f"Expected exactly one body {body_name!r}, got {names}")
    _body_index_cache[key] = ids[0]
  return _body_index_cache[key]


def _keypoint_ids_offsets(entity: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  key = id(entity)
  if key not in _keypoint_cache:
    ids = [_body_index(entity, body_name) for _, body_name, _ in KEYPOINTS]
    offsets = torch.tensor(
      [offset for _, _, offset in KEYPOINTS],
      dtype=torch.float32,
      device=entity.data.device,
    )
    _keypoint_cache[key] = (
      torch.tensor(ids, dtype=torch.long, device=entity.data.device),
      offsets,
    )
  return _keypoint_cache[key]


def _keypoint_pos_vel_w(entity: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  """World-frame positions and velocities of the six keypoint material points."""
  ids, offsets = _keypoint_ids_offsets(entity)
  pose = entity.data.body_link_pose_w[:, ids, :]
  vel = entity.data.body_link_vel_w[:, ids, :]
  body_pos = pose[..., 0:3]
  body_quat = pose[..., 3:7]
  offset_w = quat_apply(body_quat, offsets.unsqueeze(0).expand_as(body_pos))
  point_pos = body_pos + offset_w
  body_lin_vel = vel[..., 0:3]
  body_ang_vel = vel[..., 3:6]
  point_vel = body_lin_vel + torch.cross(body_ang_vel, offset_w, dim=-1)
  return point_pos, point_vel


def _remaining_time_norm(env) -> torch.Tensor:
  elapsed = env.episode_length_buf.to(torch.float32) * env.step_dt
  remaining = torch.clamp(ROUND_DURATION_S - elapsed, min=0.0)
  return remaining / ROUND_DURATION_S


def actor_observation(env, self_entity: str, opponent_entity: str, action_name: str) -> torch.Tensor:
  """Compute the frozen 152-dim single-frame actor observation."""
  self_ent: Entity = env.scene[self_entity]
  opp_ent: Entity = env.scene[opponent_entity]
  damage = env.scene["combat_damage"]

  self_data = self_ent.data
  opp_data = opp_ent.data

  self_root_pos = self_data.root_link_pos_w
  self_root_quat = self_data.root_link_quat_w
  self_root_lin_vel = self_data.root_link_lin_vel_w

  # Proprioception, 97 dims. This follows MJLab's velocity-actor ordering and
  # appends base_height as dimension 96.
  base_lin_vel = env.scene[f"{self_entity}/imu_lin_vel"].data
  base_ang_vel = env.scene[f"{self_entity}/imu_ang_vel"].data
  projected_gravity = self_data.projected_gravity_b
  joint_pos_rel = self_data.joint_pos - self_data.default_joint_pos
  joint_vel_rel = self_data.joint_vel - self_data.default_joint_vel
  last_action = env.action_manager.get_term(action_name).raw_action
  base_height = self_root_pos[:, 2:3]

  # Arena awareness, 4 dims.
  center_at_root_height = torch.cat(
    [torch.zeros_like(self_root_pos[:, 0:2]), self_root_pos[:, 2:3]], dim=-1
  )
  arena_delta_w = center_at_root_height - self_root_pos
  arena_dist = torch.linalg.norm(arena_delta_w, dim=-1, keepdim=True)
  arena_delta_b = quat_apply_inverse(self_root_quat, arena_delta_w)
  arena_dir = torch.where(
    arena_dist > 1e-6,
    arena_delta_b / torch.clamp(arena_dist, min=1e-12),
    torch.zeros_like(arena_delta_b),
  )

  # Opponent root and orientation, 12 dims.
  opp_root_pos = opp_data.root_link_pos_w
  opp_root_lin_vel = opp_data.root_link_lin_vel_w
  opponent_root_rel_pos = quat_apply_inverse(self_root_quat, opp_root_pos - self_root_pos)
  opponent_root_rel_vel = quat_apply_inverse(
    self_root_quat, opp_root_lin_vel - self_root_lin_vel
  )

  torso_idx = _body_index(opp_ent, "torso_link")
  torso_pose = opp_data.body_link_pose_w[:, torso_idx, :]
  torso_quat = torso_pose[:, 3:7]
  unit_x = torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, 3)
  unit_z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3)
  opp_forward_w = quat_apply(torso_quat, unit_x)
  opp_up_w = quat_apply(torso_quat, unit_z)
  opponent_forward_vec = quat_apply_inverse(self_root_quat, opp_forward_w)
  opponent_up_vec = quat_apply_inverse(self_root_quat, opp_up_w)

  # Opponent keypoints, 36 dims.
  keypoint_pos_w, keypoint_vel_w = _keypoint_pos_vel_w(opp_ent)
  keypoint_pos_rel = quat_apply_inverse(
    self_root_quat.unsqueeze(1).expand(-1, 6, -1),
    keypoint_pos_w - self_root_pos.unsqueeze(1),
  )
  keypoint_vel_rel = quat_apply_inverse(
    self_root_quat.unsqueeze(1).expand(-1, 6, -1),
    keypoint_vel_w - self_root_lin_vel.unsqueeze(1),
  )

  # Match state, 3 dims.
  if self_entity == "robot_a":
    self_hp = damage.hp_a
    opp_hp = damage.hp_b
  else:
    self_hp = damage.hp_b
    opp_hp = damage.hp_a
  self_hp_norm = torch.clamp(self_hp / INITIAL_HP, 0.0, 1.0).unsqueeze(-1)
  opp_hp_norm = torch.clamp(opp_hp / INITIAL_HP, 0.0, 1.0).unsqueeze(-1)
  time_norm = _remaining_time_norm(env).unsqueeze(-1)

  obs = torch.cat(
    [
      base_lin_vel,
      base_ang_vel,
      projected_gravity,
      joint_pos_rel,
      joint_vel_rel,
      last_action,
      base_height,
      arena_dist,
      arena_dir,
      opponent_root_rel_pos,
      opponent_root_rel_vel,
      opponent_forward_vec,
      opponent_up_vec,
      keypoint_pos_rel.reshape(env.num_envs, -1),
      keypoint_vel_rel.reshape(env.num_envs, -1),
      self_hp_norm,
      opp_hp_norm,
      time_norm,
    ],
    dim=-1,
  )
  if obs.shape[-1] != ACTOR_OBS_DIM:
    raise RuntimeError(f"actor observation dim {obs.shape[-1]} != {ACTOR_OBS_DIM}")
  return obs


def actor_a_observation(env) -> torch.Tensor:
  return actor_observation(env, "robot_a", "robot_b", "robot_a_joint_pos")


def actor_b_observation(env) -> torch.Tensor:
  return actor_observation(env, "robot_b", "robot_a", "robot_b_joint_pos")


def critic_observation(env) -> torch.Tensor:
  """Unfrozen v0 privileged critic observation.

  This is intentionally not part of the frozen online actor contract. It concatenates
  both actor views with global root state and combat bookkeeping for initial training
  experiments; its schema may change without actor-v1 version migration.
  """
  a = actor_a_observation(env)
  b = actor_b_observation(env)
  robot_a: Entity = env.scene["robot_a"]
  robot_b: Entity = env.scene["robot_b"]
  damage = env.scene["combat_damage"]

  privileged = torch.cat(
    [
      robot_a.data.root_link_pose_w,
      robot_a.data.root_link_vel_w,
      robot_b.data.root_link_pose_w,
      robot_b.data.root_link_vel_w,
      (damage.hp_a / INITIAL_HP).unsqueeze(-1),
      (damage.hp_b / INITIAL_HP).unsqueeze(-1),
      damage.damage_taken_a_total.unsqueeze(-1),
      damage.damage_taken_b_total.unsqueeze(-1),
      damage.damage_taken_a_step.unsqueeze(-1),
      damage.damage_taken_b_step.unsqueeze(-1),
      damage.hit_count_taken_a_step.unsqueeze(-1),
      damage.hit_count_taken_b_step.unsqueeze(-1),
      _remaining_time_norm(env).unsqueeze(-1),
    ],
    dim=-1,
  )
  return torch.cat([a, b, privileged], dim=-1)
