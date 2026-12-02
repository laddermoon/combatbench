"""Extract Isaac/PhysX joint and body ordering for upstream RoboStriker G1.

Run with the Isaac Lab Python environment, not the MJLab venv:

  /data1/dev/robostriker/envs/isaaclab-py310/bin/python \
    envs/g1/baseline/robostriker/scripts/extract_isaac_ordering.py \
    --headless --output envs/g1/baseline/robostriker/artifacts/phase0/isaac_g1_ordering.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Extract G1 articulation ordering from Isaac Lab.")
parser.add_argument("--output", type=str, required=True, help="Output JSON path.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG


MJCF_JOINT_NAMES = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]

MJCF_BODY_NAMES = [
  "pelvis",
  "left_hip_pitch_link",
  "left_hip_roll_link",
  "left_hip_yaw_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "left_ankle_roll_link",
  "right_hip_pitch_link",
  "right_hip_roll_link",
  "right_hip_yaw_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "right_ankle_roll_link",
  "waist_yaw_link",
  "waist_roll_link",
  "torso_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "left_wrist_roll_link",
  "left_wrist_pitch_link",
  "left_wrist_yaw_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "right_wrist_roll_link",
  "right_wrist_pitch_link",
  "right_wrist_yaw_link",
]

TRACKED_BODY_NAMES = [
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
]


@configclass
class OrderingSceneCfg(InteractiveSceneCfg):
  ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
  robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def _first_row(tensor):
  return tensor[0].detach().cpu().reshape(-1).tolist()


def main() -> None:
  sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
  scene = InteractiveScene(OrderingSceneCfg(num_envs=1, env_spacing=2.0))
  sim.reset()
  scene.update(sim.get_physics_dt())

  robot = scene["robot"]
  mjcf_to_isaac_joint = robot.find_joints(MJCF_JOINT_NAMES, preserve_order=True)[0]
  mjcf_to_isaac_body = robot.find_bodies(MJCF_BODY_NAMES, preserve_order=True)[0]

  payload = {
    "num_joints": len(robot.joint_names),
    "num_bodies": len(robot.body_names),
    "isaac_joint_names": list(robot.joint_names),
    "isaac_body_names": list(robot.body_names),
    "mjcf_joint_names": MJCF_JOINT_NAMES,
    "mjcf_body_names": MJCF_BODY_NAMES,
    "mjcf_to_isaac_joint_indices": [int(v) for v in mjcf_to_isaac_joint],
    "mjcf_to_isaac_body_indices": [int(v) for v in mjcf_to_isaac_body],
    "tracked_body_names": TRACKED_BODY_NAMES,
    "tracked_body_isaac_indices": [int(robot.body_names.index(n)) for n in TRACKED_BODY_NAMES],
    "tracked_body_mjcf_indices": [int(MJCF_BODY_NAMES.index(n)) for n in TRACKED_BODY_NAMES],
    "default_joint_pos": _first_row(robot.data.default_joint_pos),
    "default_joint_vel": _first_row(robot.data.default_joint_vel),
    "default_root_state": _first_row(robot.data.default_root_state),
    "initial_body_pos_w": robot.data.body_pos_w[0].detach().cpu().tolist(),
    "initial_body_quat_w": robot.data.body_quat_w[0].detach().cpu().tolist(),
    "notes": {
      "joint_array_semantics": "npz joint_pos/joint_vel are dumped in isaac_joint_names order",
      "body_array_semantics": "npz body_* arrays are dumped in isaac_body_names order",
      "quaternion_semantics": "Isaac Lab body/root quaternions are wxyz",
    },
  }

  output = Path(args_cli.output).expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(payload, indent=2) + "\n")
  print(f"[SAVED] {output}")
  print("[INFO] Isaac joint names:")
  for i, name in enumerate(payload["isaac_joint_names"]):
    print(f"  {i:02d}: {name}")
  print("[INFO] Isaac body names:")
  for i, name in enumerate(payload["isaac_body_names"]):
    print(f"  {i:02d}: {name}")

  simulation_app.close()


if __name__ == "__main__":
  main()
