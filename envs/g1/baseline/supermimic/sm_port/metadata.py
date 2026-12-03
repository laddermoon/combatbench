"""FK metadata for the mjlab asset-zoo G1 used by the CombatBench env.

Same contract as upstream ``src.tasks.supermimic.models.kinematics
.robot_metadata``, but built from ``mjlab.asset_zoo.robots.get_g1_robot_cfg``
instead of the vendored RoboJuDo-Plus G1 XML. All array fields come from the
compiled model, so the world model's differentiable kinematics reflects the
CombatBench robot exactly.
"""

from __future__ import annotations

import hashlib
import json

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity
from torch import Tensor

from src.tasks.supermimic.config.morphology import robot_layout


def robot_metadata(robot: str = "g1_29dof") -> dict:
  if robot != "g1_29dof":
    raise ValueError(f"CombatBench G1 port supports only g1_29dof, got {robot!r}")
  cfg = get_g1_robot_cfg()
  layout = robot_layout(robot)
  robot_entity = Entity(cfg)
  model = robot_entity.spec.compile()
  if (
    model.nq != 7 + layout.num_joints
    or model.nv != 6 + layout.num_joints
    or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
  ):
    raise ValueError("Expected floating-base G1 matching the selected variant")
  joint_ids = [model.joint(name).id for name in robot_entity.joint_names]
  body_ids = [model.body(name).id for name in robot_entity.body_names]
  if body_ids[0] != int(model.jnt_bodyid[0]) or body_ids != list(
    range(1, model.nbody)
  ):
    raise ValueError("Expected pelvis-first, topologically ordered G1 body tree")
  joint_map = {joint: index for index, joint in enumerate(joint_ids)}
  joints = []
  for body in body_ids:
    count, start = int(model.body_jntnum[body]), int(model.body_jntadr[body])
    if body == body_ids[0] or count == 0:
      joints.append(-1)
    elif count == 1 and model.jnt_type[start] == mujoco.mjtJoint.mjJNT_HINGE:
      joints.append(joint_map[start])
    else:
      raise ValueError(
        "Only fixed bodies or one hinge per non-root body are supported"
      )
  ranges = model.jnt_range[joint_ids]
  center, half = ranges.mean(-1), (ranges[:, 1] - ranges[:, 0]) / 2
  factor = cfg.articulation.soft_joint_pos_limit_factor
  limits = np.stack((center - factor * half, center + factor * half), axis=-1)
  qadr = model.jnt_qposadr[joint_ids]
  default_q = (
    model.key_qpos[0, qadr] if model.nkey else model.qpos0[qadr]
  )
  metadata = {
    "joint_names": list(robot_entity.joint_names),
    "body_names": list(robot_entity.body_names),
    "parents": [int(model.body_parentid[b]) - 1 for b in body_ids],
    "body_joints": joints,
    "body_pos": torch.from_numpy(model.body_pos[body_ids].copy()),
    "body_quat": torch.from_numpy(model.body_quat[body_ids].copy()),
    "joint_axis": torch.from_numpy(model.jnt_axis[joint_ids].copy()),
    "joint_anchor": torch.from_numpy(model.jnt_pos[joint_ids].copy()),
    "joint_reference": torch.from_numpy(model.qpos0[qadr].copy()),
    "default_q": torch.from_numpy(default_q.copy()),
    "joint_limits": torch.from_numpy(limits.copy()),
  }
  digest = hashlib.sha256()
  for name in (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "dof_armature",
    "dof_damping",
    "dof_frictionloss",
    "actuator_trntype",
    "actuator_trnid",
    "actuator_gear",
    "actuator_gaintype",
    "actuator_gainprm",
    "actuator_biastype",
    "actuator_biasprm",
    "actuator_ctrllimited",
    "actuator_ctrlrange",
    "actuator_forcelimited",
    "actuator_forcerange",
    "geom_type",
    "geom_dataid",
    "geom_bodyid",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_friction",
    "geom_contype",
    "geom_conaffinity",
    "geom_condim",
    "geom_priority",
    "mesh_vertadr",
    "mesh_vertnum",
    "mesh_vert",
    "mesh_faceadr",
    "mesh_facenum",
    "mesh_face",
  ):
    digest.update(name.encode())
    digest.update(getattr(model, name).tobytes())
  for key, value in sorted(metadata.items()):
    digest.update(key.encode())
    digest.update(
      value.numpy().tobytes()
      if isinstance(value, Tensor)
      else json.dumps(value).encode()
    )
  metadata["signature"] = digest.hexdigest()
  return metadata
