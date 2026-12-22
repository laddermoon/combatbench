"""Robot entity configuration helpers."""

from __future__ import annotations

import math
from typing import Callable

import mujoco

from mjlab.entity import EntityCfg

from mjlab_common.robots import capsule_hand_visuals, head_sphere_visuals, make_g1_robot_cfg

ROBOT_A_TORSO_RGBA = (0.72, 0.24, 0.16, 1.0)
ROBOT_B_TORSO_RGBA = (0.18, 0.36, 0.78, 1.0)


def _with_torso_tint(cfg: EntityCfg, material_name: str, rgba: tuple[float, float, float, float]) -> EntityCfg:
  """Tint only the G1 torso shell in one independently loaded robot spec.

  The torso mesh geom is unnamed in the upstream XML, but it is uniquely
  identifiable by ``meshname == "torso_link"``. Collision geoms, masses,
  actuators, and all other visual parts are left untouched.
  """
  base_spec_fn: Callable[[], mujoco.MjSpec] = cfg.spec_fn

  def spec_fn() -> mujoco.MjSpec:
    spec = base_spec_fn()
    spec.add_material(name=material_name, rgba=rgba)
    matches = 0
    for geom in spec.geoms:
      if geom.meshname == "torso_link":
        geom.material = material_name
        matches += 1
    if matches != 1:
      raise RuntimeError(f"Expected exactly one torso_link visual geom, got {matches}")
    return spec

  cfg.spec_fn = spec_fn
  return cfg


def make_g1_combat_robot_cfg(which: str) -> EntityCfg:
  """Create one independently mutable G1 config for robot_a or robot_b.

  The combat spawn convention is fixed: A at x=-1 facing +x, B at x=+1 facing
  -x. Both use MJLab's knees-bent G1 keyframe and full self-collision setup.
  """
  if which == "robot_a":
    cfg = make_g1_robot_cfg(pos=(-1.0, 0.0, 0.76), yaw=0.0)
    cfg = _with_torso_tint(cfg, "torso_a_tint", ROBOT_A_TORSO_RGBA)
    cfg = capsule_hand_visuals(cfg, "torso_a_tint")
    return head_sphere_visuals(cfg, "head_vis_a", (*ROBOT_A_TORSO_RGBA[:3], 0.5))
  if which == "robot_b":
    cfg = make_g1_robot_cfg(pos=(1.0, 0.0, 0.76), yaw=math.pi)
    cfg = _with_torso_tint(cfg, "torso_b_tint", ROBOT_B_TORSO_RGBA)
    cfg = capsule_hand_visuals(cfg, "torso_b_tint")
    return head_sphere_visuals(cfg, "head_vis_b", (*ROBOT_B_TORSO_RGBA[:3], 0.5))
  raise ValueError(f"which must be 'robot_a' or 'robot_b', got {which!r}")
