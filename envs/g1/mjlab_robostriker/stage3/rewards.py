"""Configurable Stage3a training reward shaping outside the frozen combat reward."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.utils.lab_api.math import quat_apply

from mjlab_combat.terminations import WINNER_ROBOT_A, WINNER_ROBOT_B


@dataclass
class Stage3RewardCfg:
  """Initial warmup reward weights.

  These are training-only shaping terms. The frozen evaluation outcome remains
  HP/KO/timeout based; this class does not alter the combat env contract.
  """

  damage_weight: float = 1.0
  punch_proximity_weight: float = 0.6
  punch_proximity_scale: float = 10.0
  glove_distance_weight: float = 0.5
  glove_distance_std: float = 0.8
  face_opponent_weight: float = 0.1
  face_temperature: float = 3.0
  velocity_towards_weight: float = 0.1
  balance_weight: float = 0.01
  upright_threshold: float = 0.7
  latent_l2_weight: float = 0.0
  terminal_win_bonus: float = 5.0
  terminal_loss_penalty: float = 5.0


class Stage3RewardShaper:
  """Compute vectorized per-ego warmup reward components from simulator state."""

  def __init__(self, env, train_side: str, cfg: Stage3RewardCfg | None = None) -> None:
    if train_side not in {"robot_a", "robot_b"}:
      raise ValueError(f"train_side must be robot_a/robot_b, got {train_side!r}")
    self.env = env
    self.train_side = train_side
    self.opponent_side = "robot_b" if train_side == "robot_a" else "robot_a"
    self.cfg = cfg or Stage3RewardCfg()
    self._body_index_cache: dict[tuple[int, str], int] = {}

  def _body_index(self, entity, body_name: str) -> int:
    key = (id(entity), body_name)
    if key not in self._body_index_cache:
      ids, names = entity.find_bodies(body_name, preserve_order=True)
      if len(ids) != 1:
        raise RuntimeError(f"Expected exactly one body {body_name!r}, got {names}")
      self._body_index_cache[key] = int(ids[0])
    return self._body_index_cache[key]

  def _link_pos(self, entity, body_name: str) -> torch.Tensor:
    return entity.data.body_link_pose_w[:, self._body_index(entity, body_name), 0:3]

  def _link_quat(self, entity, body_name: str) -> torch.Tensor:
    return entity.data.body_link_pose_w[:, self._body_index(entity, body_name), 3:7]

  def _link_vel(self, entity, body_name: str) -> torch.Tensor:
    return entity.data.body_link_vel_w[:, self._body_index(entity, body_name), 0:3]

  def compute(
    self,
    env_reward_a_centric: torch.Tensor,
    extras: dict,
    terminated: torch.Tensor,
    time_out: torch.Tensor,
    latent_residual: torch.Tensor,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cfg = self.cfg
    device = env_reward_a_centric.device
    ego = self.env.scene[self.train_side]
    opp = self.env.scene[self.opponent_side]
    sign = 1.0 if self.train_side == "robot_a" else -1.0

    damage = sign * env_reward_a_centric.to(device)

    ego_left = self._link_pos(ego, "left_wrist_yaw_link")
    ego_right = self._link_pos(ego, "right_wrist_yaw_link")
    ego_torso = self._link_pos(ego, "torso_link")
    opp_torso = self._link_pos(opp, "torso_link")

    # Upstream-style punch proximity: exp(-scale * min hand-to-torso squared distance).
    weapon_pos = torch.stack([ego_left, ego_right], dim=1)
    dist_sq = torch.sum(torch.square(weapon_pos - opp_torso.unsqueeze(1)), dim=-1)
    hand_rewards = torch.exp(-cfg.punch_proximity_scale * dist_sq)
    punch_proximity = hand_rewards.mean(dim=-1)

    # Upstream-style glove distance in the XY plane.
    left_xy_err = torch.sum(torch.square(ego_left[:, 0:2] - opp_torso[:, 0:2]), dim=-1)
    right_xy_err = torch.sum(torch.square(ego_right[:, 0:2] - opp_torso[:, 0:2]), dim=-1)
    xy_dist = torch.sqrt(torch.clamp(torch.minimum(left_xy_err, right_xy_err), min=0.0))
    glove_distance = torch.exp(-xy_dist / max(cfg.glove_distance_std**2, 1e-8))

    # Facing reward: ego torso +x direction projected onto XY direction to opponent.
    ego_torso_quat = self._link_quat(ego, "torso_link")
    unit_x = torch.tensor([1.0, 0.0, 0.0], device=device).expand(ego_torso.shape[0], 3)
    ego_forward = quat_apply(ego_torso_quat, unit_x)
    target_vec = opp_torso - ego_torso
    ego_forward_xy = ego_forward.clone()
    ego_forward_xy[:, 2] = 0.0
    target_xy = target_vec.clone()
    target_xy[:, 2] = 0.0
    ego_forward_xy = ego_forward_xy / torch.clamp(torch.linalg.norm(ego_forward_xy, dim=-1, keepdim=True), min=1e-6)
    target_xy = target_xy / torch.clamp(torch.linalg.norm(target_xy, dim=-1, keepdim=True), min=1e-6)
    facing_dot = torch.sum(ego_forward_xy * target_xy, dim=-1)
    face_opponent = torch.clamp(facing_dot, min=0.0) ** cfg.face_temperature

    # Reward XY velocity projected toward the opponent root/torso center.
    ego_vel = ego.data.root_link_lin_vel_w.clone()
    ego_vel[:, 2] = 0.0
    velocity_towards = torch.sum(ego_vel * target_xy, dim=-1)

    # Upright torso reward, following upstream's thresholded z-axis alignment.
    unit_z = torch.tensor([0.0, 0.0, 1.0], device=device).expand(ego_torso.shape[0], 3)
    torso_up = quat_apply(ego_torso_quat, unit_z)
    uprightness = torso_up[:, 2]
    balance = torch.where(uprightness > cfg.upright_threshold, uprightness, torch.zeros_like(uprightness))

    latent_l2 = torch.sum(torch.square(latent_residual.to(device)), dim=-1)

    done = (terminated | time_out).to(torch.float32)
    terminal = torch.zeros_like(done)
    combat = extras.get("combat", {}) if isinstance(extras, dict) else {}
    winner = combat.get("winner_code")
    if winner is not None:
      winner = winner.to(device)
      win_code = WINNER_ROBOT_A if self.train_side == "robot_a" else WINNER_ROBOT_B
      loss_code = WINNER_ROBOT_B if self.train_side == "robot_a" else WINNER_ROBOT_A
      terminal = terminal + cfg.terminal_win_bonus * done * (winner == win_code).to(torch.float32)
      terminal = terminal - cfg.terminal_loss_penalty * done * (winner == loss_code).to(torch.float32)

    components = {
      "damage": damage,
      "punch_proximity": punch_proximity,
      "glove_distance": glove_distance,
      "face_opponent": face_opponent,
      "velocity_towards": velocity_towards,
      "balance": balance,
      "latent_l2": latent_l2,
      "terminal": terminal,
    }
    total = (
      cfg.damage_weight * damage
      + cfg.punch_proximity_weight * punch_proximity
      + cfg.glove_distance_weight * glove_distance
      + cfg.face_opponent_weight * face_opponent
      + cfg.velocity_towards_weight * velocity_towards
      + cfg.balance_weight * balance
      - cfg.latent_l2_weight * latent_l2
      + terminal
    )
    if not bool(torch.isfinite(total).all().item()):
      raise RuntimeError("Stage3 reward shaper produced non-finite reward")
    return total, components
