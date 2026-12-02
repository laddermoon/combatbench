"""Shared Unitree G1 robot construction helpers."""

from __future__ import annotations

import copy
import math

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
  """MuJoCo wxyz quaternion for a positive z-axis yaw rotation."""
  return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def make_g1_robot_cfg(
  pos: tuple[float, float, float],
  yaw: float,
) -> EntityCfg:
  """Create one independently mutable G1 config with a chosen root spawn."""
  cfg = copy.deepcopy(get_g1_robot_cfg())
  cfg.init_state.pos = pos
  cfg.init_state.rot = yaw_quat(yaw)
  cfg.init_state.lin_vel = (0.0, 0.0, 0.0)
  cfg.init_state.ang_vel = (0.0, 0.0, 0.0)
  return cfg
