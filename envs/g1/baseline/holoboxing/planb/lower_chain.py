"""Vectorized lower-controller chain for Plan B rollouts.

Batched torch port of the deployment reference decode + lower obs build +
action inversion. ONNX inference itself is serial per-row (fixed batch-1
graph, measured 0.39ms/row on 4090).
"""

import sys

import numpy as np
import onnxruntime as ort
import torch

HOLOMOTION_ROOT = "/data1/mono/things/combatbench-research/learn/HoloMotion"
if HOLOMOTION_ROOT not in sys.path:
    sys.path.insert(0, HOLOMOTION_ROOT)

from holoboxing.evaluation.runtime import reference as hb_reference  # noqa: E402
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

from .adapter import quat_mul_wxyz, quat_inv_wxyz  # noqa: E402

LOWER_ONNX = "/data1/mono/things/combatbench-research/learn/HoloMotion/models/holomotion-v2/exported/model_10500.onnx"

MAX_CONTEXT = 32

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

MJLAB_SCALE_SCENE = np.array([
    0.5475464629911068, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434, 0.43857731392336724, 0.43857731392336724,
    0.5475464629911068, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434, 0.43857731392336724, 0.43857731392336724,
    0.5475464629911068, 0.43857731392336724, 0.43857731392336724,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.07450087032950714, 0.07450087032950714,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.07450087032950714, 0.07450087032950714,
])

COMMAND_LINK_NAMES = tuple(hb_reference.COMMAND_LINK_NAMES)
KEYPOINT_BODIES = (
    "pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
)

_FRAME_OFFSETS = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])


def rotation_from_xz_torch(values):
    """(B,5,5,6) axes -> (B,5,5,3,3) rotation matrices. Mirrors reference.py."""
    x = values[..., :3]
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    z = values[..., 3:] - (values[..., 3:] * x).sum(-1, keepdim=True) * x
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.stack((x, torch.cross(z, x, dim=-1), z), dim=-1)


def quat_from_rotmat_batch(m):
    """(…,3,3) -> (…,4) wxyz, torch batched. Shepperd's method per element."""
    orig = m.shape[:-2]
    flat = m.reshape(-1, 3, 3)
    n = flat.shape[0]
    q = torch.zeros((n, 4), device=m.device, dtype=m.dtype)
    t = flat.diagonal(dim1=-2, dim2=-1).sum(-1)
    pos = t > 0
    if pos.any():
        s = torch.sqrt(t[pos] + 1.0) * 2
        mm = flat[pos]
        q[pos] = torch.stack((0.25 * s, (mm[:, 2, 1] - mm[:, 1, 2]) / s,
                              (mm[:, 0, 2] - mm[:, 2, 0]) / s, (mm[:, 1, 0] - mm[:, 0, 1]) / s), -1)
    for i in range(3):
        mask = (~pos) & (flat.diagonal(dim1=-2, dim2=-1).argmax(-1) == i)
        if not mask.any():
            continue
        mm = flat[mask]
        if i == 0:
            s = torch.sqrt((1.0 + mm[:, 0, 0] - mm[:, 1, 1] - mm[:, 2, 2]).clamp_min(1e-12)) * 2
            vals = torch.stack(((mm[:, 2, 1] - mm[:, 1, 2]) / s, 0.25 * s,
                                (mm[:, 0, 1] + mm[:, 1, 0]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s), -1)
        elif i == 1:
            s = torch.sqrt((1.0 + mm[:, 1, 1] - mm[:, 0, 0] - mm[:, 2, 2]).clamp_min(1e-12)) * 2
            vals = torch.stack(((mm[:, 0, 2] - mm[:, 2, 0]) / s, (mm[:, 0, 1] + mm[:, 1, 0]) / s,
                                0.25 * s, (mm[:, 1, 2] + mm[:, 2, 1]) / s), -1)
        else:
            s = torch.sqrt((1.0 + mm[:, 2, 2] - mm[:, 0, 0] - mm[:, 1, 1]).clamp_min(1e-12)) * 2
            vals = torch.stack(((mm[:, 1, 0] - mm[:, 0, 1]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s,
                                (mm[:, 1, 2] + mm[:, 2, 1]) / s, 0.25 * s), -1)
        q[mask] = vals
    return q.reshape(*orig, 4)


class VectorizedLowerChain:
    """Batched lower chain state for one fighter side across B envs."""

    def __init__(self, num_envs, device, lower_session=None, onnx_device="cuda"):
        self.n = num_envs
        self.device = device
        self.schema = hb_reference.ReferenceSchema()
        self.template = self.schema.template.to(device)
        self.mask = torch.tensor(
            [name in KEYPOINT_BODIES for name in COMMAND_LINK_NAMES], device=device
        )
        self.active = torch.tensor(self.schema.active, device=device, dtype=torch.long)
        if lower_session is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if onnx_device == "cuda" else ["CPUExecutionProvider"]
            lower_session = ort.InferenceSession(LOWER_ONNX, providers=providers)
        self.session = lower_session
        metadata = self.session.get_modelmeta().custom_metadata_map
        joints = tuple(metadata["joint_names"].split(","))
        lookup = {n: i for i, n in enumerate(SCENE_JOINTS)}
        mlookup = {n: i for i, n in enumerate(joints)}
        self.a2m = torch.tensor([lookup[n] for n in joints], dtype=torch.long)
        self.m2a = torch.tensor([mlookup[n] for n in SCENE_JOINTS], dtype=torch.long)
        self.default_model = torch.tensor(
            [float(x) for x in metadata["default_joint_pos"].split(",")], dtype=torch.float32
        )
        self.scale_model = torch.tensor(
            [float(x) for x in metadata["action_scale"].split(",")], dtype=torch.float32
        )
        self.default_scene_t = torch.tensor(MJLAB_DEFAULT_SCENE, dtype=torch.float32, device=device)
        self.scale_scene_t = torch.tensor(MJLAB_SCALE_SCENE, dtype=torch.float32, device=device)
        self.default_model_t = self.default_model.to(device)
        self.scale_model_t = self.scale_model.to(device)
        self.a2m_t = self.a2m.to(device)
        self.m2a_t = self.m2a.to(device)
        self.cache = torch.zeros((num_envs, 2, 1, 32, 4, 64), dtype=torch.float32)
        self.step_index = torch.zeros(num_envs, dtype=torch.long)
        self._pool = None
        self.last_action = torch.zeros((num_envs, 29), dtype=torch.float32)

    def reset(self, mask):
        m = mask.bool() if not mask.dtype == torch.bool else mask
        self.cache[m] = 0.0
        self.step_index[m] = 0
        self.last_action[m] = 0.0

    def decode_reference(self, target_pose225, root_pos_est, q_root_est):
        """target_pose225 (B,225) -> future world positions/quats at active links.

        Mirrors reference(): fill template slots with pelvis-frame positions/axes,
        convert to internal-world using estimated root pose; root z = base height.
        """
        B = target_pose225.shape[0]
        points = target_pose225.reshape(B, 5, 5, 9)
        # positions/axes at active point slots in pelvis frame
        pos_pelvis = points[..., :3]   # (B,5frames,5pts,3)
        axes = points[..., 3:]         # (B,5,5,6)

        r_root = torch.stack([
            torch.stack([
                1 - 2 * (q_root_est[:, 2] ** 2 + q_root_est[:, 3] ** 2),
                2 * (q_root_est[:, 1] * q_root_est[:, 2] - q_root_est[:, 0] * q_root_est[:, 3]),
                2 * (q_root_est[:, 1] * q_root_est[:, 3] + q_root_est[:, 0] * q_root_est[:, 2]),
            ], -1),
            torch.stack([
                2 * (q_root_est[:, 1] * q_root_est[:, 2] + q_root_est[:, 0] * q_root_est[:, 3]),
                1 - 2 * (q_root_est[:, 1] ** 2 + q_root_est[:, 3] ** 2),
                2 * (q_root_est[:, 2] * q_root_est[:, 3] - q_root_est[:, 0] * q_root_est[:, 1]),
            ], -1),
            torch.stack([
                2 * (q_root_est[:, 1] * q_root_est[:, 3] - q_root_est[:, 0] * q_root_est[:, 2]),
                2 * (q_root_est[:, 2] * q_root_est[:, 3] + q_root_est[:, 0] * q_root_est[:, 1]),
                1 - 2 * (q_root_est[:, 1] ** 2 + q_root_est[:, 2] ** 2),
            ], -1),
        ], -2)  # (B,3,3) from wxyz

        world_pos = torch.einsum("bij,bfpj->bfpi", r_root, pos_pelvis) + root_pos_est[:, None, None, :]
        rot_axes = rotation_from_xz_torch(axes)  # (B,5,5,3,3) matrices as columns x,y,z
        # reference.py: columns are (x, z cross x, z) stacked along last dim -> R = [x y z] columns
        # world rotation matrix = r_root @ rot_axes
        world_rotmat = torch.einsum("bij,bfpjk->bfpik", r_root, rot_axes)
        world_quat = quat_from_rotmat_batch(world_rotmat)  # (B,5,5,4) wxyz
        return world_pos, world_quat

    def step(self, target_pose225, truth14, root_pos_est, q_root_est, obs152):
        """One control step for all envs.

        target_pose225: (B,225) torch on device (upper output, already decoded)
        truth14: dict with link_pos/link_quat (B,14,3/4) INTERNAL-frame poses of
                 the 14 command links, grav_b/angvel (B,3), jpos_abs (B,29) scene order,
                 jvel (B,29)
        Returns raw mjlab actions (B,29) torch, scene order.
        """
        B = target_pose225.shape[0]
        dev = self.device
        world_pos, world_quat = self.decode_reference(target_pose225, root_pos_est, q_root_est)

        root_q = q_root_est
        inverse = quat_conjugate_wxyz(root_q)
        actual_position = truth14["link_pos"]
        actual_quaternion = truth14["link_quat"]
        local_position = quat_apply_wxyz(
            inverse.unsqueeze(1), actual_position - root_pos_est.unsqueeze(1)
        )
        local_quaternion = quat_multiply_wxyz(inverse.unsqueeze(1), actual_quaternion)

        frames, links = 5, 14
        future_position = actual_position.unsqueeze(1).expand(B, frames, links, 3).clone()
        future_quaternion = actual_quaternion.unsqueeze(1).expand(B, frames, links, 4).clone()
        future_position[:, :, self.active] = world_pos
        future_quaternion[:, :, self.active] = world_quat

        command = build_link_observation(
            LinkObservationInput(
                reference_link_pos=future_position,
                reference_link_quat_wxyz=future_quaternion,
                reference_root_pos=root_pos_est,
                reference_root_height=root_pos_est[:, 2:3],
                robot_root_quat_wxyz=root_q,
                robot_link_pos_local=local_position,
                robot_link_quat_local_wxyz=local_quaternion,
                frame_offsets=_FRAME_OFFSETS.to(dev),
                link_mask=self.mask,
            ),
            root_link_index=0,
            include_error_terms=True,
        )
        jpos_model = truth14["jpos_abs"][:, self.a2m_t] - self.default_model_t
        jvel_model = truth14["jvel"][:, self.a2m_t]
        proprio = torch.cat(
            (
                truth14["grav_b"],
                truth14["ang_vel_b"],
                jpos_model,
                jvel_model,
                self.last_action.to(dev),
            ),
            dim=-1,
        )
        lower_obs = pack_link_actor_observation(proprio, command, include_error_terms=True)

        # threaded per-row ONNX inference (onnxruntime sessions are
        # thread-safe and release the GIL during CUDA execution)
        obs_np = lower_obs.detach().cpu().numpy().astype(np.float32)
        cache_np = self.cache.numpy()
        step_np = self.step_index.numpy()
        actions = np.empty((B, 29), dtype=np.float32)
        newcache = np.empty_like(cache_np)

        def infer_row(i):
            return i, self.session.run(
                ["actions", "present_key_values"],
                {
                    "obs": obs_np[i:i + 1],
                    "past_key_values": cache_np[i:i + 1],
                    "step_idx": step_np[i:i + 1].astype(np.int64),
                },
            )

        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(8)
        for i, out in self._pool.map(infer_row, range(B)):
            actions[i] = out[0].reshape(29)
            newcache[i] = out[1][0]
        self.cache = torch.from_numpy(newcache)
        self.step_index += 1
        wrap = self.step_index >= MAX_CONTEXT
        if wrap.any():
            self.step_index[wrap] = 0
            self.cache[wrap] = 0.0
        act_t = torch.from_numpy(actions).to(dev)
        self.last_action = act_t.clone()

        target_model = self.default_model_t + self.scale_model_t * act_t
        target_scene = target_model[:, self.m2a_t]
        raw = (target_scene - self.default_scene_t) / self.scale_scene_t
        return raw
