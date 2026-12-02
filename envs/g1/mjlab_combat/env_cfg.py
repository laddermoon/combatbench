"""Factory for the MJLab G1 combat environment configuration."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import SimulationCfg
from mjlab.viewer.viewer_config import ViewerConfig

from mjlab_combat import observations, rewards, terminations
from mjlab_combat.scene_cfg import make_g1_combat_scene_cfg


def make_g1_combat_env_cfg(
  num_envs: int = 1,
  seed: int | None = None,
  auto_reset: bool = True,
  viewer_width: int = 1280,
  viewer_height: int = 720,
) -> ManagerBasedRlEnvCfg:
  """Create the v1 dual-G1 combat environment config.

  Action layout is frozen as A-first concatenation: indices [0:29] control
  robot_a and [29:58] control robot_b.
  """
  cfg = ManagerBasedRlEnvCfg(
    decimation=4,
    episode_length_s=30.0,
    scene=make_g1_combat_scene_cfg(num_envs=num_envs),
    sim=SimulationCfg(),
    seed=seed,
    auto_reset=auto_reset,
    scale_rewards_by_dt=False,
    is_finite_horizon=True,
  )
  cfg.sim.mujoco.timestep = 0.005
  # Humanoid21 used impratio=10. MJLab's G1 tasks use the MuJoCo default, but
  # combat contacts are friction-heavy; preserve the documented v1 benchmark
  # choice explicitly rather than relying on defaults.
  cfg.sim.mujoco.impratio = 10.0
  cfg.sim.nconmax = 320
  cfg.sim.njmax = 800
  cfg.sim.nccdmax = 320

  cfg.actions = {
    "robot_a_joint_pos": JointPositionActionCfg(
      entity_name="robot_a",
      actuator_names=(".*_joint",),
      scale=G1_ACTION_SCALE,
      use_default_offset=True,
    ),
    "robot_b_joint_pos": JointPositionActionCfg(
      entity_name="robot_b",
      actuator_names=(".*_joint",),
      scale=G1_ACTION_SCALE,
      use_default_offset=True,
    ),
  }

  cfg.observations = {
    "actor_a": ObservationGroupCfg(
      terms={"actor_obs_v1": ObservationTermCfg(func=observations.actor_a_observation)},
      enable_corruption=False,
      nan_policy="error",
    ),
    "actor_b": ObservationGroupCfg(
      terms={"actor_obs_v1": ObservationTermCfg(func=observations.actor_b_observation)},
      enable_corruption=False,
      nan_policy="error",
    ),
    "critic": ObservationGroupCfg(
      terms={"critic_obs_v0": ObservationTermCfg(func=observations.critic_observation)},
      enable_corruption=False,
      nan_policy="error",
    ),
  }

  cfg.terminations = {
    "ko": TerminationTermCfg(func=terminations.ko, time_out=False),
    "round_timeout": TerminationTermCfg(func=terminations.round_timeout, time_out=True),
  }
  cfg.rewards = {
    "zero_sum_damage_a": RewardTermCfg(func=rewards.zero_sum_damage_reward_a, weight=1.0),
  }

  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(0.0, 0.0, 0.9),
    distance=5.2,
    elevation=-22.0,
    azimuth=135.0,
    height=viewer_height,
    width=viewer_width,
    max_extra_envs=0,
  )
  return cfg
