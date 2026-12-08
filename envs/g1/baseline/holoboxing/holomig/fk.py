"""MuJoCo-based forward kinematics for the migration chain.

Uses the mjlab G1 XML: joint names/order match the holoboxing scene exactly
(verified: FK keypoint error <= 0.5 cm at wrists, 0.0 cm at ankles).
"""

import mujoco
import numpy as np

G1_XML = "/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"

KEYPOINT_BODIES = (
    "pelvis",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

COMMAND_LINK_NAMES = (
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


class G1FK:
    """Stateful-per-use FK evaluator; one MjData per fighter."""

    def __init__(self, n_instances=2):
        self.model = mujoco.MjModel.from_xml_path(G1_XML)
        self.data = [mujoco.MjData(self.model) for _ in range(n_instances)]
        self.kp_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in KEYPOINT_BODIES
        ])
        self.link_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in COMMAND_LINK_NAMES
        ])
        self.root_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.root_id = int(self.model.body_rootid[self.kp_ids[0]])

    def evaluate(self, instance, root_pos, root_quat_wxyz, joint_pos,
                 root_lin_vel_w, root_ang_vel_b, joint_vel):
        """Run FK. Returns dict with world-frame keypoint/link kinematics."""
        d = self.data[instance]
        d.qpos[:] = 0.0
        d.qpos[0:3] = root_pos
        d.qpos[3:7] = root_quat_wxyz
        d.qpos[7:36] = joint_pos
        d.qvel[:] = 0.0
        d.qvel[0:3] = root_lin_vel_w
        d.qvel[3:6] = root_ang_vel_b  # mujoco free joint angular velocity is body-local
        d.qvel[6:35] = joint_vel
        mujoco.mj_forward(self.model, d)

        kp = self.kp_ids
        xpos = d.xpos[kp].copy()
        xquat = d.xquat[kp].copy()
        cvel = d.cvel[kp].copy()
        com = d.subtree_com[self.root_id].copy()
        # replicate deployment exactly: v = cvel_lin + w x (pos - subtree_com[root])
        velocity = cvel[:, 3:] + np.cross(cvel[:, :3], xpos - com[None, :])

        lk = self.link_ids
        out = {
            "kp_pos": xpos,                 # (5,3) world
            "kp_quat": xquat,               # (5,4) wxyz world
            "kp_vel": velocity,             # (5,3) world linear velocity
            "link_pos": d.xpos[lk].copy(),  # (14,3) world
            "link_quat": d.xquat[lk].copy(),  # (14,4) wxyz
        }
        return out
