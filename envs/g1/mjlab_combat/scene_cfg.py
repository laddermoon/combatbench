"""Scene composition for circular arena plus two G1 robots."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.entity import EntityCfg
from mjlab.scene.scene import SceneCfg

from mjlab_combat.damage import CombatDamageSensorCfg
from mjlab_combat.robots import make_g1_combat_robot_cfg

ARENA_XML = Path(__file__).resolve().parent.parent / "arena_circular.xml"


def arena_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ARENA_XML))


def make_g1_combat_scene_cfg(num_envs: int = 1, env_spacing: float = 8.0) -> SceneCfg:
  return SceneCfg(
    num_envs=num_envs,
    env_spacing=env_spacing,
    entities={
      "arena": EntityCfg(spec_fn=arena_spec),
      "robot_a": make_g1_combat_robot_cfg("robot_a"),
      "robot_b": make_g1_combat_robot_cfg("robot_b"),
    },
    sensors=(CombatDamageSensorCfg(decimation=4),),
  )
