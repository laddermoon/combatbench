"""RoboStriker Stage2 latent-distillation environment configuration."""

from __future__ import annotations

from mjlab.envs.mdp import builtin_sensor, joint_pos_rel, joint_vel_rel, last_action
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_robostriker.env_cfg import robostriker_stage1_tracking_env_cfg
from mjlab_robostriker.mdp import motion_anchor_ori_b, motion_anchor_pos_b


def _term(func, params=None, noise=None):
  return ObservationTermCfg(func=func, params=params or {}, noise=noise)


def robostriker_stage2_latent_env_cfg(play: bool = False):
  """Create the Stage2 latent distillation env.

  Observation groups follow upstream ``ObservationsStage2LatentCfg``:
  - teacher: Stage1 reference-command observations (428)
  - policy/student: deployable proprioception (90)
  - encoder: privileged single-frame observations with history length 2 (2,554)
  - prior: deployable proprioception with history length 10 (10,90)
  """
  cfg = robostriker_stage1_tracking_env_cfg(play=play)

  teacher_terms = {
    "command": _term(tracking_mdp.generated_commands, {"command_name": "motion"}),
    "motion_anchor_pos_b": _term(motion_anchor_pos_b, {"command_name": "motion"}, Unoise(n_min=-0.25, n_max=0.25)),
    "motion_anchor_ori_b": _term(motion_anchor_ori_b, {"command_name": "motion"}, Unoise(n_min=-0.05, n_max=0.05)),
    "base_lin_vel": _term(builtin_sensor, {"sensor_name": "robot/imu_lin_vel"}, Unoise(n_min=-0.5, n_max=0.5)),
    "base_ang_vel": _term(builtin_sensor, {"sensor_name": "robot/imu_ang_vel"}, Unoise(n_min=-0.2, n_max=0.2)),
    "joint_pos": _term(joint_pos_rel, {"biased": True}, Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": _term(joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)),
    "actions": _term(last_action),
  }
  student_terms = {
    "base_ang_vel": _term(builtin_sensor, {"sensor_name": "robot/imu_ang_vel"}, Unoise(n_min=-0.2, n_max=0.2)),
    "joint_pos": _term(joint_pos_rel, {"biased": True}, Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": _term(joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)),
    "actions": _term(last_action),
  }
  encoder_terms = {
    "command": _term(tracking_mdp.generated_commands, {"command_name": "motion"}),
    "motion_anchor_pos_b": _term(motion_anchor_pos_b, {"command_name": "motion"}),
    "motion_anchor_ori_b": _term(motion_anchor_ori_b, {"command_name": "motion"}),
    "body_pos": _term(tracking_mdp.robot_body_pos_b, {"command_name": "motion"}),
    "body_ori": _term(tracking_mdp.robot_body_ori_b, {"command_name": "motion"}),
    "base_lin_vel": _term(builtin_sensor, {"sensor_name": "robot/imu_lin_vel"}),
    "base_ang_vel": _term(builtin_sensor, {"sensor_name": "robot/imu_ang_vel"}),
    "joint_pos": _term(joint_pos_rel),
    "joint_vel": _term(joint_vel_rel),
    "actions": _term(last_action),
  }

  cfg.observations = {
    "teacher": ObservationGroupCfg(
      terms=teacher_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "policy": ObservationGroupCfg(
      terms=dict(student_terms),
      concatenate_terms=True,
      enable_corruption=True,
    ),
    "encoder": ObservationGroupCfg(
      terms=encoder_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=2,
      flatten_history_dim=False,
    ),
    "prior": ObservationGroupCfg(
      terms=dict(student_terms),
      concatenate_terms=True,
      enable_corruption=True,
      history_length=10,
      flatten_history_dim=False,
    ),
  }
  return cfg
