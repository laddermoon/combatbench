"""Robot entity configuration helpers."""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg

from mjlab_common.robots import make_g1_robot_cfg


def make_g1_combat_robot_cfg(which: str) -> EntityCfg:
  """Create one independently mutable G1 config for robot_a or robot_b.

  The combat spawn convention is fixed: A at x=-1 facing +x, B at x=+1 facing
  -x. Both use MJLab's knees-bent G1 keyframe and full self-collision setup.
  """
  if which == "robot_a":
    return make_g1_robot_cfg(pos=(-1.0, 0.0, 0.76), yaw=0.0)
  if which == "robot_b":
    return make_g1_robot_cfg(pos=(1.0, 0.0, 0.76), yaw=math.pi)
  raise ValueError(f"which must be 'robot_a' or 'robot_b', got {which!r}")
