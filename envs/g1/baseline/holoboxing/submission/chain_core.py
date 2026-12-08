"""HoloBoxing upper+lower ONNX chain, vendored for submission.

See PRODUCTION.md for provenance. All holoboxing-side arithmetic is reused
verbatim from the original runtime modules (vendored under vendor/) so the
deployment math is bit-identical to the training host.
"""

import numpy as np
import onnxruntime as ort
import torch
import mujoco

from vendor import hb_reference, hb_sanitize, representation as hb_repr
from vendor.link_actor_packing import pack_link_actor_observation
from vendor.link_observation import (
    LinkObservationInput,
    build_link_observation,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
)

DT = 0.02
HISTORY = 10
MAX_CONTEXT = 32

KEYPOINT_BODIES = (
    "pelvis",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

COMMAND_LINK_NAMES = tuple(hb_reference.COMMAND_LINK_NAMES)

SCENE_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

MJLAB_DEFAULT_SCENE = np.array([
    -0.312, 0, 0, 0.669, -0.363, 0,
    -0.312, 0, 0, 0.669, -0.363, 0,
    0, 0, 0,
    0.2, 0.2, 0, 0.6, 0, 0, 0,
    0.2, -0.2, 0, 0.6, 0, 0, 0,
], dtype=np.float64)

# mjlab G1_ACTION_SCALE resolved per joint in scene order (constants from
# mjlab.asset_zoo.robots.G1_ACTION_SCALE regex map).
MJLAB_SCALE_SCENE = np.array([
    0.5475464629911068, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434, 0.43857731392336724, 0.43857731392336724,
    0.5475464629911068, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434, 0.43857731392336724, 0.43857731392336724,
    0.5475464629911068, 0.43857731392336724, 0.43857731392336724,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.07450087032950714, 0.07450087032950714,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.07450087032950714, 0.07450087032950714,
])

OPP_POS_SLICES = {
    "pelvis": (113, 116),  # torso keypoint approximates pelvis slot
    "left_wrist_yaw_link": (119, 122),
    "right_wrist_yaw_link": (122, 125),
    "left_ankle_roll_link": (125, 128),
    "right_ankle_roll_link": (128, 131),
}

_FRAME_OFFSETS = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])


def rot_matrix_wxyz(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_matrix_wxyz(m):
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                         (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                         (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                         0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                     (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def orientation_from_gravity_yaw(grav_b, yaw):
    """R_wb with exact tilt from gravity and integrated yaw."""
    z_b = -np.asarray(grav_b, dtype=np.float64)
    z_b /= max(np.linalg.norm(z_b), 1e-12)
    x_tmp = np.array([1.0, 0.0, 0.0]) if abs(z_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    y_b = np.cross(z_b, x_tmp)
    y_b /= np.linalg.norm(y_b)
    x_b = np.cross(y_b, z_b)
    r_bw_zero = np.stack([x_b, y_b, z_b], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rz @ r_bw_zero.T


class G1FK:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.kp_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in KEYPOINT_BODIES
        ])
        self.link_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in COMMAND_LINK_NAMES
        ])
        self.root_id = int(self.model.body_rootid[self.kp_ids[0]])

    def evaluate(self, root_pos, root_quat_wxyz, joint_pos,
                 root_lin_vel_w, root_ang_vel_b, joint_vel):
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[0:3] = root_pos
        d.qpos[3:7] = root_quat_wxyz
        d.qpos[7:36] = joint_pos
        d.qvel[:] = 0.0
        d.qvel[0:3] = root_lin_vel_w
        d.qvel[3:6] = root_ang_vel_b
        d.qvel[6:35] = joint_vel
        mujoco.mj_forward(self.model, d)
        kp = self.kp_ids
        xpos = d.xpos[kp].copy()
        cvel = d.cvel[kp].copy()
        com = d.subtree_com[self.root_id].copy()
        velocity = cvel[:, 3:] + np.cross(cvel[:, :3], xpos - com[None, :])
        return {
            "kp_pos": xpos,
            "kp_quat": d.xquat[kp].copy(),
            "kp_vel": velocity,
            "link_pos": d.xpos[self.link_ids].copy(),
            "link_quat": d.xquat[self.link_ids].copy(),
        }


class RowChain:
    """Stateful single-row chain (one fighter slot)."""

    def __init__(self, shared):
        self.shared = shared
        self.reset()

    _probe = None

    def reset(self):
        self.yaw = 0.0
        self.pos_xy = np.zeros(2)
        self.raw_history = None
        self.prev_pos = None
        self.prev_quat = None
        self.cache = np.zeros((1, 2, 1, 32, 4, 64), dtype=np.float32)
        self.step_index = 0
        self.last_action = np.zeros(29, dtype=np.float32)

    def step(self, obs152):
        s = self.shared
        obs = np.asarray(obs152, dtype=np.float64)
        lin_vel_b = obs[0:3]
        ang_vel_b = obs[3:6]
        grav_b = obs[6:9]
        jpos_rel = obs[9:38]
        jvel = obs[38:67]
        base_height = obs[96]
        opp_pos = torch.stack([
            torch.tensor(obs[a:b], dtype=torch.float32)
            for _, (a, b) in sorted(
                ((k, v) for k, v in OPP_POS_SLICES.items()),
                key=lambda kv: KEYPOINT_BODIES.index(kv[0]),
            )
        ], 0)

        yaw_rate = float(np.dot(-grav_b, ang_vel_b))
        self.yaw += yaw_rate * DT
        r_wb = orientation_from_gravity_yaw(grav_b, self.yaw)
        lin_vel_w = r_wb @ lin_vel_b
        self.pos_xy += lin_vel_w[:2] * DT
        root_pos = np.array([self.pos_xy[0], self.pos_xy[1], base_height])
        root_quat = quat_from_matrix_wxyz(r_wb)
        jpos_abs = jpos_rel + MJLAB_DEFAULT_SCENE

        kin = s.fk.evaluate(root_pos, root_quat, jpos_abs, lin_vel_w, ang_vel_b, jvel)

        positions = torch.tensor(kin["kp_pos"], dtype=torch.float32)[None]
        quaternions = torch.tensor(kin["kp_quat"], dtype=torch.float32)[None]
        velocity = torch.tensor(kin["kp_vel"], dtype=torch.float32)[None]
        omega = torch.tensor(ang_vel_b, dtype=torch.float32)[None]

        previous_p = positions if self.prev_pos is None else self.prev_pos
        previous_q = quaternions if self.prev_quat is None else self.prev_quat
        raw = hb_repr.raw_self(positions, quaternions, velocity, omega, previous_p, previous_q)
        if self.raw_history is None:
            self.raw_history = raw[:, None].expand(-1, HISTORY, -1).clone()
        else:
            self.raw_history = torch.cat((self.raw_history[:, 1:], raw[:, None]), 1)
        self.prev_pos = positions.clone()
        self.prev_quat = quaternions.clone()

        state = hb_repr.reframe_c(self.raw_history, positions, quaternions, positions)
        other = opp_pos.flatten(0)[None]
        remaining = torch.tensor([[max(0.0, float(obs[151])) * 30.0]])
        hp_diff = torch.tensor([[(float(obs[149]) - float(obs[150])) * 10.0]])
        upper_obs = torch.cat((state["history"], other, remaining, hp_diff), -1).numpy().astype(np.float32)
        if self._probe is not None:
            self._probe("upper_obs", upper_obs.copy())

        output = s.upper.run(["target_pose"], {"obs": upper_obs})[0]
        output, _stats = hb_sanitize.sanitize_target_pose(output)
        points = torch.from_numpy(np.asarray(output[0].reshape(5, 5, 9).copy()))

        schema = s.schema
        ref_value = torch.zeros_like(schema.template)
        ref_value.copy_(schema.template)
        task = ref_value[: schema.task_dim].reshape(5, schema.width)
        task[:, : schema.num_links * 3].reshape(5, schema.num_links, 3)[:, schema.active] = points[..., :3]
        task[:, schema.num_links * 3 : -1].reshape(5, schema.num_links, 6)[:, schema.active] = points[..., 3:]
        ref_value[schema.task_dim] = float(root_pos[2])
        targets = schema.to_targets(
            ref_value.numpy(), root_pos.astype(np.float64), root_quat.astype(np.float64)
        )

        root_q = torch.tensor(root_quat, dtype=torch.float32)[None]
        inverse = quat_conjugate_wxyz(root_q)
        actual_position = torch.tensor(kin["link_pos"], dtype=torch.float32)[None]
        actual_quaternion = torch.tensor(kin["link_quat"], dtype=torch.float32)[None]
        local_position = quat_apply_wxyz(
            inverse[:, None],
            actual_position - torch.tensor(root_pos, dtype=torch.float32)[None, None],
        )
        local_quaternion = quat_multiply_wxyz(inverse[:, None], actual_quaternion)

        frames, links = 5, 14
        future_position = actual_position[:, None].expand(1, frames, links, 3).clone()
        future_quaternion = actual_quaternion[:, None].expand(1, frames, links, 4).clone()
        future_position[0][:, schema.active] = torch.tensor(targets.future_positions, dtype=torch.float32)
        future_quaternion[0][:, schema.active] = torch.tensor(targets.future_rotations_wxyz, dtype=torch.float32)
        root_pos_t = torch.tensor(targets.current_root_position, dtype=torch.float32)[None]
        command = build_link_observation(
            LinkObservationInput(
                reference_link_pos=future_position,
                reference_link_quat_wxyz=future_quaternion,
                reference_root_pos=root_pos_t,
                reference_root_height=root_pos_t[:, 2:3],
                robot_root_quat_wxyz=root_q,
                robot_link_pos_local=local_position,
                robot_link_quat_local_wxyz=local_quaternion,
                frame_offsets=_FRAME_OFFSETS,
                link_mask=s.five_point_mask,
            ),
            root_link_index=0,
            include_error_terms=True,
        )
        a2m = s.lower_meta["articulation_to_model"]
        proprioception = torch.cat(
            (
                torch.tensor(grav_b, dtype=torch.float32)[None],
                torch.tensor(ang_vel_b, dtype=torch.float32)[None],
                torch.tensor(jpos_abs[a2m] - s.lower_meta["default_joint_position"], dtype=torch.float32)[None],
                torch.tensor(jvel[a2m], dtype=torch.float32)[None],
                torch.tensor(self.last_action)[None],
            ),
            dim=-1,
        )
        lower_obs = pack_link_actor_observation(proprioception, command, include_error_terms=True).numpy()

        values = s.lower.run(
            ["actions", "present_key_values"],
            {
                "obs": lower_obs,
                "past_key_values": self.cache,
                "step_idx": np.asarray([self.step_index], dtype=np.int64),
            },
        )
        action = np.asarray(values[0], dtype=np.float32).reshape(29)
        self.cache = np.asarray(values[1]).copy()
        self.step_index += 1
        if self.step_index >= MAX_CONTEXT:
            self.step_index = 0
            self.cache.fill(0.0)
        self.last_action = action.copy()

        target_model = s.lower_meta["default_joint_position"] + s.lower_meta["action_scale"] * action
        target_scene = target_model[s.lower_meta["model_to_articulation"]]
        return ((target_scene - MJLAB_DEFAULT_SCENE) / MJLAB_SCALE_SCENE).astype(np.float32)


class SharedBackbone:
    """ONNX sessions + schema shared across rows."""

    def __init__(self, upper_path, lower_path, xml_path, device="cuda"):
        self.fk = G1FK(xml_path)
        self.schema = hb_reference.ReferenceSchema()
        self.five_point_mask = torch.tensor(
            [name in KEYPOINT_BODIES for name in COMMAND_LINK_NAMES]
        )
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.upper = ort.InferenceSession(str(upper_path), providers=providers)
        self.lower = ort.InferenceSession(str(lower_path), providers=providers)
        metadata = self.lower.get_modelmeta().custom_metadata_map
        joints = tuple(metadata["joint_names"].split(","))
        lookup = {n: i for i, n in enumerate(SCENE_JOINTS)}
        mlookup = {n: i for i, n in enumerate(joints)}
        self.lower_meta = {
            "joint_names": joints,
            "default_joint_position": np.asarray(
                [float(x) for x in metadata["default_joint_pos"].split(",")], dtype=np.float32
            ),
            "action_scale": np.asarray(
                [float(x) for x in metadata["action_scale"].split(",")], dtype=np.float32
            ),
            "articulation_to_model": np.asarray([lookup[n] for n in joints], dtype=np.int64),
            "model_to_articulation": np.asarray([mlookup[n] for n in SCENE_JOINTS], dtype=np.int64),
        }
