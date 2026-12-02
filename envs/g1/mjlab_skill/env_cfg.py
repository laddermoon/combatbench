"""Factory for the single-robot G1 skill-training environment configuration."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp import terminations as mdp_terminations
from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import SimulationCfg
from mjlab.viewer.viewer_config import ViewerConfig

from mjlab_skill import observations, rewards
from mjlab_skill.scene_cfg import make_g1_skill_scene_cfg


def make_g1_skill_env_cfg(
  num_envs: int = 1,
  seed: int | None = None,
  auto_reset: bool = True,
  viewer_width: int = 1280,
  viewer_height: int = 720,
) -> ManagerBasedRlEnvCfg:
  """Create the v1 single-robot skill environment config.

  Robot dynamics and action semantics intentionally mirror the combat env. The
  base task has timeout-only termination and a zero reward placeholder; skill
  shaping belongs in task-level configs.
  """
  cfg = ManagerBasedRlEnvCfg(
    decimation=4,
    episode_length_s=30.0,
    scene=make_g1_skill_scene_cfg(num_envs=num_envs),
    sim=SimulationCfg(),
    seed=seed,
    auto_reset=auto_reset,
    scale_rewards_by_dt=False,
    is_finite_horizon=True,
  )
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.impratio = 10.0
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 400
  cfg.sim.nccdmax = 160

  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*_joint",),
      scale=G1_ACTION_SCALE,
      use_default_offset=True,
    ),
  }

  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms={"proprio_obs_v1": ObservationTermCfg(func=observations.actor_observation)},
      enable_corruption=False,
      nan_policy="error",
    ),
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp_terminations.time_out, time_out=True),
  }
  cfg.rewards = {
    "zero_reward": RewardTermCfg(func=rewards.zero_reward, weight=1.0),
  }

  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(0.0, 0.0, 0.9),
    distance=4.5,
    elevation=-20.0,
    azimuth=135.0,
    height=viewer_height,
    width=viewer_width,
    max_extra_envs=0,
  )
  return cfg
