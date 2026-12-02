"""Shared 97-dim G1 proprioception observation.

This module is the single source of truth for the proprioception prefix of the
combat actor observation and for the skill environment actor observation.
"""

from __future__ import annotations

import torch

from mjlab.entity import Entity

PROPRIO_OBS_DIM = 97


def proprio_observation(env, entity_name: str, action_name: str) -> torch.Tensor:
  """Compute the frozen 97-dim G1 proprioception observation.

  The layout is exactly ``G1_OBSERVATION_V1.md`` indices [0:97]:

  base_lin_vel(3), base_ang_vel(3), projected_gravity(3), joint_pos_rel(29),
  joint_vel(29), last_applied_action(29), base_height(1).
  """
  ent: Entity = env.scene[entity_name]
  data = ent.data
  obs = torch.cat(
    [
      env.scene[f"{entity_name}/imu_lin_vel"].data,
      env.scene[f"{entity_name}/imu_ang_vel"].data,
      data.projected_gravity_b,
      data.joint_pos - data.default_joint_pos,
      data.joint_vel - data.default_joint_vel,
      env.action_manager.get_term(action_name).raw_action,
      data.root_link_pos_w[:, 2:3],
    ],
    dim=-1,
  )
  if obs.shape[-1] != PROPRIO_OBS_DIM:
    raise RuntimeError(f"proprioception dim {obs.shape[-1]} != {PROPRIO_OBS_DIM}")
  return obs
