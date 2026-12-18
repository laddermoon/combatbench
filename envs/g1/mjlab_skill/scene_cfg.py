"""Scene composition for flat ground plus one G1 robot."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.entity import EntityCfg
from mjlab.scene.scene import SceneCfg

from mjlab_common.robots import capsule_hand_visuals, make_g1_robot_cfg

GROUND_XML = Path(__file__).resolve().parent.parent / "ground_flat.xml"


def ground_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(GROUND_XML))


def make_g1_skill_scene_cfg(num_envs: int = 1, env_spacing: float = 8.0) -> SceneCfg:
  robot = capsule_hand_visuals(make_g1_robot_cfg(pos=(0.0, 0.0, 0.76), yaw=0.0))
  return SceneCfg(
    num_envs=num_envs,
    env_spacing=env_spacing,
    entities={
      "ground": EntityCfg(spec_fn=ground_spec),
      "robot": robot,
    },
  )
