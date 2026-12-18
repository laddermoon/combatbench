"""Robot entity configuration helpers."""

from __future__ import annotations

import math
from typing import Callable

import mujoco

from mjlab.entity import EntityCfg

from mjlab_common.robots import make_g1_robot_cfg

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


def _with_capsule_hand_visuals(cfg: EntityCfg, material_name: str) -> EntityCfg:
  """Replace the rubber-hand mesh visuals with capsules matching the collision geoms.

  The upstream visual is an open-palm rubber hand mesh, while the actual
  collision geometry is already a fist-like capsule. This wrapper makes the
  visual exactly the collision capsule: videos then show contacts honestly
  (a visible touch is a physical touch). The replacement geom is massless and
  non-colliding (``contype=0, conaffinity=0, density=0``) with fromto/size
  copied element-wise from the collision geom, so physics is bit-identical.

  The capsule uses the same material as the torso tint, so the fist color
  matches each robot's torso color. ``material_name`` must already exist in
  the spec, i.e. this wrapper must be chained after ``_with_torso_tint``.
  """
  base_spec_fn: Callable[[], mujoco.MjSpec] = cfg.spec_fn

  def spec_fn() -> mujoco.MjSpec:
    spec = base_spec_fn()
    if material_name not in [m.name for m in spec.materials]:
      raise RuntimeError(
        f"capsule hand visual material {material_name!r} not in spec; "
        "chain _with_capsule_hand_visuals after _with_torso_tint"
      )
    for side in ("left", "right"):
      coll = None
      mesh_visuals = []
      for geom in spec.geoms:
        if geom.name == f"{side}_hand_collision":
          coll = geom
        if geom.meshname == f"{side}_rubber_hand":
          mesh_visuals.append(geom)
      if coll is None:
        raise RuntimeError(f"Expected {side}_hand_collision geom, not found")
      if len(mesh_visuals) != 1:
        raise RuntimeError(
          f"Expected exactly one {side}_rubber_hand visual geom, got {len(mesh_visuals)}"
        )
      fromto = [float(v) for v in coll.fromto]
      radius = float(coll.size[0])
      if coll.type != mujoco.mjtGeom.mjGEOM_CAPSULE:
        raise RuntimeError(f"{side}_hand_collision is not a capsule: {coll.type}")
      spec.delete(mesh_visuals[0])
      body = spec.body(f"{side}_wrist_yaw_link")
      body.add_geom(
        name=f"{side}_hand_visual_capsule",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=fromto,
        size=[radius, 0.0, 0.0],
        contype=0,
        conaffinity=0,
        density=0.0,
        material=material_name,
        group=2,
      )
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
    return _with_capsule_hand_visuals(cfg, "torso_a_tint")
  if which == "robot_b":
    cfg = make_g1_robot_cfg(pos=(1.0, 0.0, 0.76), yaw=math.pi)
    cfg = _with_torso_tint(cfg, "torso_b_tint", ROBOT_B_TORSO_RGBA)
    return _with_capsule_hand_visuals(cfg, "torso_b_tint")
  raise ValueError(f"which must be 'robot_a' or 'robot_b', got {which!r}")
