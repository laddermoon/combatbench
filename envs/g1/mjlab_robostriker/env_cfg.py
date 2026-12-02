"""RoboStriker Stage1 motion-tracking environment configuration."""

from __future__ import annotations

from mjlab.managers import ObservationTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1 import unitree_g1_flat_tracking_env_cfg
from mjlab_robostriker.mdp import RoboStrikerMotionCommandCfg, motion_anchor_ori_b, motion_anchor_pos_b, undesired_contacts
ROBOSTRIKER_MOTION_DIR = "/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226"

ROBOSTRIKER_TRACKED_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)


def robostriker_stage1_tracking_env_cfg(play: bool = False):
  """Create RoboStriker Stage1 tracking env.

  This intentionally reuses MJLab's upstream-aligned tracking randomization,
  rewards, terminations, and G1 actuation, while replacing the single-motion
  command with RoboStriker's multi-motion adaptive sampler and future-frame
  command.
  """
  cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=True, play=play)

  # RoboStriker upstream penalizes undesired contacts on all robot bodies
  # except the two feet and two hands, rather than MJLab's much harsher
  # self-collision cost. Track per-body net contact force against the terrain.
  undesired_contact_cfg = ContactSensorCfg(
    name="undesired_contact",
    primary=ContactMatch(
      mode="body",
      pattern=".*",
      entity="robot",
      exclude=(
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
      ),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = (undesired_contact_cfg,)
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["undesired_contacts"] = RewardTermCfg(
    func=undesired_contacts,
    weight=-0.1,
    params={"sensor_name": "undesired_contact", "threshold": 1.0},
  )

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, RoboStrikerMotionCommandCfg) is False
  pose_range = dict(motion_cmd.pose_range)
  velocity_range = dict(motion_cmd.velocity_range)
  joint_position_range = motion_cmd.joint_position_range
  sampling_mode = "start" if play else "adaptive"
  if play:
    pose_range = {}
    velocity_range = {}

  cfg.commands["motion"] = RoboStrikerMotionCommandCfg(
    entity_name="robot",
    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=not play,
    pose_range=pose_range,
    velocity_range=velocity_range,
    joint_position_range=joint_position_range,
    motion_file=ROBOSTRIKER_MOTION_DIR,
    anchor_body_name="torso_link",
    body_names=ROBOSTRIKER_TRACKED_BODIES,
    adaptive_kernel_size=3,
    adaptive_lambda=0.8,
    adaptive_uniform_ratio=0.1,
    adaptive_traj_uniform_ratio=0.1,
    adaptive_alpha=0.001,
    adaptive_traj_prob_cap=0.25,
    num_future_frames=4,
    sampling_mode=sampling_mode,
  )

  for group_name in ("actor", "critic"):
    group = cfg.observations[group_name]
    pos_noise = group.terms["motion_anchor_pos_b"].noise
    ori_noise = group.terms["motion_anchor_ori_b"].noise
    group.terms["motion_anchor_pos_b"] = ObservationTermCfg(
      func=motion_anchor_pos_b,
      params={"command_name": "motion"},
      noise=pos_noise,
    )
    group.terms["motion_anchor_ori_b"] = ObservationTermCfg(
      func=motion_anchor_ori_b,
      params={"command_name": "motion"},
      noise=ori_noise,
    )
  # RoboStriker upstream Stage1 trains on 10 s tracking slices. MJLab's
  # non-finite-horizon default treats timeout as truncation for bootstrapping.
  cfg.episode_length_s = 10.0
  cfg.is_finite_horizon = False

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.episode_length_s = int(1e9)

  return cfg
