"""Robot entity configuration helpers."""

from __future__ import annotations

import copy
import math

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
  """MuJoCo wxyz quaternion for a positive z-axis yaw rotation."""
  return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def make_g1_combat_robot_cfg(which: str) -> EntityCfg:
  """Create one independently mutable G1 config for robot_a or robot_b.

  The combat spawn convention is fixed: A at x=-1 facing +x, B at x=+1 facing
  -x. Both use MJLab's knees-bent G1 keyframe and full self-collision setup.
  """
  if which not in {"robot_a", "robot_b"}:
    raise ValueError(f"which must be 'robot_a' or 'robot_b', got {which!r}")

  cfg = copy.deepcopy(get_g1_robot_cfg())
  if which == "robot_a":
    cfg.init_state.pos = (-1.0, 0.0, 0.76)
    cfg.init_state.rot = _yaw_quat(0.0)
  else:
    cfg.init_state.pos = (1.0, 0.0, 0.76)
    cfg.init_state.rot = _yaw_quat(math.pi)
  cfg.init_state.lin_vel = (0.0, 0.0, 0.0)
  cfg.init_state.ang_vel = (0.0, 0.0, 0.0)
  return cfg
