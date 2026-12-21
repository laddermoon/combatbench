"""Shared Unitree G1 robot construction helpers."""

from __future__ import annotations

import copy
import math
import os
from typing import Callable

import mujoco

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg

FOOT_FRICTION_KEY = r"^(left|right)_foot[1-7]_collision$"
HAND_CONDIM_KEY = r"^(left|right)_hand_collision$"


def hand_condim() -> int:
  """Hand collision condim, override via G1_HAND_CONDIM for A/B runs.

  Default is 3 (CH-002): hand-vs-body contacts then solve a tangential friction
  cone at the geom's default friction 1.0. Set ``G1_HAND_CONDIM=1`` to restore
  the upstream frictionless hand-vs-body behavior.
  """
  return int(os.environ.get("G1_HAND_CONDIM", "3"))


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
  """MuJoCo wxyz quaternion for a positive z-axis yaw rotation."""
  return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def foot_slide_friction() -> float:
  """Effective foot-ground slide friction, override via G1_FOOT_MU for A/B runs.

  Default is 1.0 (CH-001). The upstream mjlab default of 0.6 can be restored
  with ``G1_FOOT_MU=0.6``. Only the sliding component is set; condim stays 3.
  """
  return float(os.environ.get("G1_FOOT_MU", "1.0"))


def make_g1_robot_cfg(
  pos: tuple[float, float, float],
  yaw: float,
  foot_friction: float | None = None,
) -> EntityCfg:
  """Create one independently mutable G1 config with a chosen root spawn.

  The deepcopy isolates the returned config from mjlab's module-level
  singletons, so the foot-friction override below never leaks into other
  consumers of ``get_g1_robot_cfg``. Foot geom ``priority=1`` wins the contact
  merge against the ground, so this value is the effective foot-ground slide
  friction regardless of what the arena XML declares.
  """
  cfg = copy.deepcopy(get_g1_robot_cfg())
  cfg.init_state.pos = pos
  cfg.init_state.rot = yaw_quat(yaw)
  cfg.init_state.lin_vel = (0.0, 0.0, 0.0)
  cfg.init_state.ang_vel = (0.0, 0.0, 0.0)
  mu = foot_friction if foot_friction is not None else foot_slide_friction()
  hand_cd = hand_condim()
  for coll in cfg.collisions:
    if isinstance(coll.friction, dict):
      if FOOT_FRICTION_KEY in coll.friction:
        coll.friction[FOOT_FRICTION_KEY] = (mu,)
    elif coll.friction is not None:
      coll.friction = (mu,)
    # Dict-form condim uses first-match-wins; the hand regex must precede the
    # catch-all ".*_collision" entry or it would never take effect.
    if isinstance(coll.condim, dict) and HAND_CONDIM_KEY not in coll.condim:
      coll.condim = {HAND_CONDIM_KEY: hand_cd, **coll.condim}
  return cfg


def capsule_hand_visuals(cfg: EntityCfg, material_name: str | None = None) -> EntityCfg:
  """Replace the rubber-hand mesh visuals with capsules matching the collision geoms.

  The upstream visual is an open-palm rubber hand mesh, while the actual
  collision geometry is already a fist-like capsule. This wrapper makes the
  visual exactly the collision capsule: videos then show contacts honestly
  (a visible touch is a physical touch). The replacement geom is massless and
  non-colliding (``contype=0, conaffinity=0, density=0``) with fromto/size
  copied element-wise from the collision geom, so physics is bit-identical.

  ``material_name`` selects the capsule material; when given it must already
  exist in the spec (e.g. chain after a torso-tint wrapper so the fist color
  matches the torso). When ``None`` the capsule carries no material and
  inherits the visual-class default appearance -- which is also what the
  untinted torso mesh uses, so the fist still matches the torso.
  """
  base_spec_fn: Callable[[], mujoco.MjSpec] = cfg.spec_fn

  def spec_fn() -> mujoco.MjSpec:
    spec = base_spec_fn()
    if material_name is not None and material_name not in [m.name for m in spec.materials]:
      raise RuntimeError(
        f"capsule hand visual material {material_name!r} not in spec; "
        "chain capsule_hand_visuals after the torso-tint wrapper"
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
      kwargs = dict(
        name=f"{side}_hand_visual_capsule",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=fromto,
        size=[radius, 0.0, 0.0],
        contype=0,
        conaffinity=0,
        density=0.0,
        group=2,
      )
      if material_name is not None:
        kwargs["material"] = material_name
      body.add_geom(**kwargs)
    return spec

  cfg.spec_fn = spec_fn
  return cfg
