"""HoloBoxing upper+lower ONNX chain adapted to the MJLab obs152 contract.

Design notes (see TRANSFER_G1_MJLAB_EVAL.md):
- The upper policy consumes 10-frame history of self 5-point keypoint states
  reframed into the current pelvis heading frame. Since yaw is unobservable in
  obs152, we integrate it; a constant world-frame rotation error cancels out
  of every relative quantity, and drift of the integration itself is harmless
  because re-framing is always done against the current estimate.
- Opponent keypoints are taken directly from obs152 (already in the pelvis
  body frame), mapping torso->pelvis, hand->wrist, foot->ankle. This carries
  the documented ~11cm collision-offset approximation on hands.
- Everything holoboxing-side is reused from the original runtime modules
  (representation, reference schema, sanitization, link packing) so the
  deployment arithmetic is bit-identical to the training host.
"""

import re
import sys

import numpy as np
import onnxruntime as ort
import torch

HOLOMOTION_ROOT = "/data1/mono/things/combatbench-research/learn/HoloMotion"
if HOLOMOTION_ROOT not in sys.path:
    sys.path.insert(0, HOLOMOTION_ROOT)

from holoboxing.evaluation.runtime import reference as hb_reference  # noqa: E402
from holoboxing.evaluation.runtime import representation as hb_repr  # noqa: E402
from holoboxing.evaluation.runtime.policy_output import (  # noqa: E402
    sanitize_target_pose,
)

from holomotion.src.motion_tracking.link_actor_packing import (  # noqa: E402
    pack_link_actor_observation,
)
from holomotion.src.motion_tracking.link_observation import (  # noqa: E402
    LinkObservationInput,
    build_link_observation,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
)

from .fk import G1FK, KEYPOINT_BODIES  # noqa: E402

UPPER_ONNX = "/data1/mono/things/combatbench-research/learn/reproduce/holoboxing/runs/paper/boxing-long.onnx"
LOWER_ONNX = "/data1/mono/things/combatbench-research/learn/HoloMotion/models/holomotion-v2/exported/model_10500.onnx"
LOWER_CONFIG = "/data1/mono/things/combatbench-research/learn/HoloMotion/models/holomotion-v2/config.yaml"

DT = 0.02
HISTORY = 10
MAX_CONTEXT = 32

# mjlab scene joint order (left-grouped), matches obs152 joint slices.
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

# opponent keypoint slices in obs152, mapped onto the five input links:
# torso -> pelvis, hands -> wrists, feet -> ankles (positions only used)
OPP_POS_SLICES = {
    "pelvis": (113, 116),            # torso approximates pelvis keypoint slot
    "left_wrist_yaw_link": (119, 122),
    "right_wrist_yaw_link": (122, 125),
    "left_ankle_roll_link": (125, 128),
    "right_ankle_roll_link": (128, 131),
}

_FRAME_OFFSETS = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])


def mjlab_action_scale():
    """Resolve mjlab regex action-scale map into scene order."""
    from mjlab.asset_zoo.robots import G1_ACTION_SCALE

    out = np.zeros(29)
    for i, name in enumerate(SCENE_JOINTS):
        for pattern, value in G1_ACTION_SCALE.items():
            if re.fullmatch(pattern, name):
                out[i] = value
                break
        else:
            raise KeyError(f"no action scale for {name}")
    return out


def rot_matrix_wxyz(q):
    """(3,3) rotation matrix from wxyz quaternion (numpy)."""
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
    """R_wb with exact tilt from gravity and integrated yaw.

    grav_b = R_wb^T [0,0,-1]; the world z-axis in body coords is -grav_b.
    Build a zero-yaw reference frame from it, then apply yaw about world z.
    """
    z_b = -np.asarray(grav_b, dtype=np.float64)
    z_b /= max(np.linalg.norm(z_b), 1e-12)
    x_tmp = np.array([1.0, 0.0, 0.0]) if abs(z_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    y_b = np.cross(z_b, x_tmp)
    y_b /= np.linalg.norm(y_b)
    x_b = np.cross(y_b, z_b)
    # columns are world axes in body coords -> this is R_bw for zero yaw
    r_bw_zero = np.stack([x_b, y_b, z_b], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    r_wb = rz @ r_bw_zero.T
    return r_wb


def rotation_from_xz_np(values):
    values = np.asarray(values, dtype=np.float64)
    x = values[..., :3]
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    z = values[..., 3:] - (values[..., 3:] * x).sum(-1, keepdims=True) * x
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    return np.stack((x, np.cross(z, x), z), axis=-1)


class FighterChain:
    """Stateful per-fighter replication of the holoboxing deployment chain."""

    def __init__(self, upper, lower, fk, fk_instance):
        self.upper = upper          # shared onnx session
        self.lower = lower          # shared onnx session
        self.lower_meta = lower_meta(upper=None, lower=lower)
        self.fk = fk
        self.fk_instance = fk_instance
        self.schema = hb_reference.ReferenceSchema()
        self.scale_scene = mjlab_action_scale()
        self.reset()

    def reset(self):
        self.yaw = 0.0
        self.pos_xy = np.zeros(2)
        self.raw_history = None     # torch (1,10,108)
        self.prev_pos = None
        self.prev_quat = None
        self.cache = np.zeros((1, 2, 1, 32, 4, 64), dtype=np.float32)
        self.step_index = 0
        self.last_action = np.zeros(29, dtype=np.float32)  # model order

    # ------------------------------------------------------------------
    def step(self, obs152, hp_scale=10.0):
        """One control step. Returns 29-dim mjlab raw action (scene order)."""
        obs = np.asarray(obs152, dtype=np.float64)
        lin_vel_b = obs[0:3]
        ang_vel_b = obs[3:6]
        grav_b = obs[6:9]
        jpos_rel = obs[9:38]
        jvel = obs[38:67]
        base_height = obs[96]
        opp = {k: torch.tensor(obs[a:b], dtype=torch.float32)
               for k, (a, b) in OPP_POS_SLICES.items()}
        opp_pos = torch.stack([opp[n] for n in KEYPOINT_BODIES], 0)  # (5,3)

        # --- state estimation ------------------------------------------
        yaw_rate = float(np.dot(-grav_b, ang_vel_b))  # world-z yaw rate (yaw-invariant)
        self.yaw += yaw_rate * DT
        r_wb = orientation_from_gravity_yaw(grav_b, self.yaw)
        lin_vel_w = r_wb @ lin_vel_b
        self.pos_xy += lin_vel_w[:2] * DT
        root_pos = np.array([self.pos_xy[0], self.pos_xy[1], base_height])
        root_quat = quat_from_matrix_wxyz(r_wb)

        jpos_abs = jpos_rel + MJLAB_DEFAULT_SCENE

        # --- FK ---------------------------------------------------------
        kin = self.fk.evaluate(
            self.fk_instance, root_pos, root_quat, jpos_abs,
            lin_vel_w, ang_vel_b, jvel,
        )
        positions = torch.tensor(kin["kp_pos"], dtype=torch.float32)[None]     # (1,5,3)
        quaternions = torch.tensor(kin["kp_quat"], dtype=torch.float32)[None]  # (1,5,4)
        velocity = torch.tensor(kin["kp_vel"], dtype=torch.float32)[None]
        omega = torch.tensor(ang_vel_b, dtype=torch.float32)[None]             # (1,3)

        # --- upper observation ------------------------------------------
        previous_p = positions if self.prev_pos is None else self.prev_pos
        previous_q = quaternions if self.prev_quat is None else self.prev_quat
        raw = hb_repr.raw_self(positions, quaternions, velocity, omega,
                               previous_p, previous_q)
        if self.raw_history is None:
            self.raw_history = raw[:, None].expand(-1, HISTORY, -1).clone()
        else:
            self.raw_history = torch.cat((self.raw_history[:, 1:], raw[:, None]), 1)
        self.prev_pos = positions.clone()
        self.prev_quat = quaternions.clone()

        state = hb_repr.reframe_c(self.raw_history, positions, quaternions, positions)
        # `other` must come from obs152 directly (already in pelvis body frame)
        other = opp_pos.flatten(0)[None]  # (1,15)
        remaining = torch.tensor([[max(0.0, obs[151]) * 30.0]])
        hp_diff = torch.tensor([[(obs[149] - obs[150]) * hp_scale]])
        upper_obs = torch.cat(
            (state["history"], other, remaining, hp_diff), -1
        ).numpy().astype(np.float32)
        if upper_obs.shape != (1, 1097):
            raise ValueError(f"upper obs shape {upper_obs.shape}")

        # --- upper inference --------------------------------------------
        output = self.upper.run(["target_pose"], {"obs": upper_obs})[0]
        output, _stats = sanitize_target_pose(output)
        points = torch.from_numpy(output[0].reshape(5, 5, 9).copy())

        # --- reference decode -------------------------------------------
        ref_value = torch.zeros_like(self.schema.template)
        ref_value.copy_(self.schema.template)
        task = ref_value[: self.schema.task_dim].reshape(5, self.schema.width)
        task[:, : self.schema.num_links * 3].reshape(5, self.schema.num_links, 3)[
            :, self.schema.active
        ] = points[..., :3]
        task[:, self.schema.num_links * 3 : -1].reshape(5, self.schema.num_links, 6)[
            :, self.schema.active
        ] = points[..., 3:]
        ref_value[self.schema.task_dim] = float(root_pos[2])
        targets = self.schema.to_targets(
            ref_value.numpy(),
            root_pos.astype(np.float64),
            root_quat.astype(np.float64),
        )

        # --- lower observation ------------------------------------------
        root_q = torch.tensor(root_quat, dtype=torch.float32)[None]
        inverse = quat_conjugate_wxyz(root_q)
        actual_position = torch.tensor(kin["link_pos"], dtype=torch.float32)[None]
        actual_quaternion = torch.tensor(kin["link_quat"], dtype=torch.float32)[None]
        local_position = quat_apply_wxyz(inverse[:, None], actual_position - torch.tensor(root_pos, dtype=torch.float32)[None, None])
        local_quaternion = quat_multiply_wxyz(inverse[:, None], actual_quaternion)

        frames, links = 5, 14
        future_position = actual_position[:, None].expand(1, frames, links, 3).clone()
        future_quaternion = actual_quaternion[:, None].expand(1, frames, links, 4).clone()
        future_position[0][:, self.schema.active] = torch.tensor(
            targets.future_positions, dtype=torch.float32
        )
        future_quaternion[0][:, self.schema.active] = torch.tensor(
            targets.future_rotations_wxyz, dtype=torch.float32
        )
        mask = torch.tensor(
            [name in KEYPOINT_BODIES or name in (
                "pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
                "left_ankle_roll_link", "right_ankle_roll_link")
             for name in hb_reference.COMMAND_LINK_NAMES]
        )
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
                link_mask=mask,
            ),
            root_link_index=0,
            include_error_terms=True,
        )
        a2m = self.lower_meta["articulation_to_model"]
        jpos_model = torch.tensor(
            jpos_abs[a2m] - self.lower_meta["default_joint_position"], dtype=torch.float32
        )[None]
        jvel_model = torch.tensor(jvel[a2m], dtype=torch.float32)[None]
        proprioception = torch.cat(
            (
                torch.tensor(grav_b, dtype=torch.float32)[None],
                torch.tensor(ang_vel_b, dtype=torch.float32)[None],
                jpos_model,
                jvel_model,
                torch.tensor(self.last_action)[None],
            ),
            dim=-1,
        )
        lower_obs = pack_link_actor_observation(
            proprioception, command, include_error_terms=True
        ).numpy()
        if lower_obs.shape != (1, 1378) or not np.isfinite(lower_obs).all():
            raise ValueError("invalid lower obs")

        # --- lower inference --------------------------------------------
        feed = {
            "obs": lower_obs,
            "past_key_values": self.cache,
            "step_idx": np.asarray([self.step_index], dtype=np.int64),
        }
        values = self.lower.run(["actions", "present_key_values"], feed)
        action = np.asarray(values[0], dtype=np.float32).reshape(29)
        self.cache = np.asarray(values[1]).copy()
        self.step_index += 1
        if self.step_index >= MAX_CONTEXT:
            self.step_index = 0
            self.cache.fill(0.0)
        self.last_action = action.copy()

        # --- action conversion ------------------------------------------
        target_model = self.lower_meta["default_joint_position"] + self.lower_meta["action_scale"] * action
        target_scene = target_model[self.lower_meta["model_to_articulation"]]
        raw_mjlab = (target_scene - MJLAB_DEFAULT_SCENE) / self.scale_scene
        return raw_mjlab.astype(np.float32)


def lower_meta(upper, lower):
    metadata = lower.get_modelmeta().custom_metadata_map
    joints = tuple(metadata["joint_names"].split(","))
    lookup = {n: i for i, n in enumerate(SCENE_JOINTS)}
    mlookup = {n: i for i, n in enumerate(joints)}
    return {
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


def make_sessions(device_id=0):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    upper = ort.InferenceSession(UPPER_ONNX, providers=providers)
    lower = ort.InferenceSession(LOWER_ONNX, providers=providers)
    return upper, lower


class HoloBoxingChainPair:
    """Two fighter chains sharing ONNX sessions; drives one mjlab match."""

    def __init__(self, device_id=0):
        upper, lower = make_sessions(device_id)
        fk = G1FK(n_instances=2)
        self.fighters = [
            FighterChain(upper, lower, fk, 0),
            FighterChain(upper, lower, fk, 1),
        ]

    def reset(self):
        for f in self.fighters:
            f.reset()

    def act(self, obs_a, obs_b):
        return self.fighters[0].step(obs_a), self.fighters[1].step(obs_b)
