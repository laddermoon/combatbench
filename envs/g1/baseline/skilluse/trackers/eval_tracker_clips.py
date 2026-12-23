"""批量评测 tracker 对 mjlab_motion_npz_v2 clips 的物理跟踪质量。

输入是一个包含 ``*.npz`` 的 clip 目录。每个 npz 应符合
``mjlab_motion_npz_v2``(50Hz、wxyz、MJCF 关节/刚体命名;线速度为 COM 语义),
例如 ``data/atom_skill/pipeline/out_elite/npz``。

流程:
  1. 在 ``mjlab_skill.make_g1_skill_env`` 单机器人环境中,把机器人精确初始化到
     clip 第 0 帧;
  2. 每个 50Hz 控制步给 tracker 构造标准 ``RawRefWindow``(世界系、无锚定变换),
     用 ``tracker.act(..., rb=0)`` 输出 canonical action 并驱动物理环境;
  3. 记录实际轨迹为渲染器兼容 npz,并计算 joint/root/body 跟踪误差和摔倒统计;
  4. 复用 ``render_reference_clips.py`` 输出与参考视频完全同款的 640x360
     tracking-camera mp4。

示例:
  cd /data1/mono/things/combatbench/envs/g1
  PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
    baseline/skilluse/trackers/eval_tracker_clips.py \
    --clip-dir baseline/skilluse/data/atom_skill/pipeline/out_elite/npz \
    --out-dir /tmp/tracker_eval_supermimic \
    --tracker supermimic

说明:本脚本只支持标准窄契约 adapter;``cordev`` 这类依赖 GraphHarness 宽契约的
adapter 会明确报错,不做静默降级。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z
import torch

HERE = Path(__file__).resolve().parent
G1_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(G1_ROOT) not in sys.path:
    sys.path.insert(0, str(G1_ROOT))

from motion_npz_contract import (  # noqa: E402
    PROVENANCE_GENERATED_V2,
    SCHEMA_V2,
    validate_mjlab_motion_npz,
)
from tracker_base import (  # noqa: E402
    TRACKERS,
    HarnessActionSpec,
    RawRefWindow,
    make_tracker,
    scan_tracker_adapters,
    validate_body_requirements,
)

TRACKED_BODIES = (
    'pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
    'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link',
    'torso_link', 'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
    'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link',
)
RENDERER = G1_ROOT / 'baseline/data/amass/scripts/render_reference_clips.py'
METRICS_SCHEMA_VERSION = 'clip_eval_metrics_v1'
REQUIRED_KEYS = (
    'fps', 'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
    'body_lin_vel_w', 'body_ang_vel_w', 'joint_names', 'body_names',
)


@dataclass
class ReferenceClip:
    path: Path
    name: str
    sha256: str
    velocity_provenance: str
    fps: float
    joint_pos: np.ndarray       # (T,29), canonical/entity joint order
    joint_vel: np.ndarray       # (T,29), canonical/entity joint order
    body_pos: np.ndarray        # (T,NB,3), pelvis first
    body_quat: np.ndarray       # (T,NB,4), pelvis first, wxyz
    body_lin_vel: np.ndarray    # (T,NB,3), COM semantics
    body_ang_vel: np.ndarray    # (T,NB,3), COM semantics
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    tracked_body_ids: tuple[int, ...]

    @property
    def frames(self) -> int:
        return int(self.joint_pos.shape[0])

    def tracked(self, key: str) -> np.ndarray:
        arr = getattr(self, key)
        return arr[:, list(self.tracked_body_ids)]


def _np_scalar_str(value, default: str = '') -> str:
    try:
        arr = np.asarray(value)
        if arr.shape == ():
            return str(arr.item())
        if arr.size == 1:
            return str(arr.reshape(-1)[0])
    except Exception:
        pass
    return default


def _as_names(arr) -> tuple[str, ...]:
    return tuple(str(x) for x in np.asarray(arr).tolist())


def load_reference_clip(path: Path, entity_joint_names: tuple[str, ...]) -> ReferenceClip:
    """Load and canonicalize one mjlab_motion_npz_v2 clip.

    Canonicalization is deliberately explicit:
      * joints are reordered by name into entity/action order;
      * bodies are reordered so pelvis is index 0 (renderer contract);
      * velocities must use the schema's COM semantics because they initialize physics.
    """
    z = _load_npz_validated(path, allow_pickle=False)
    validate_mjlab_motion_npz(z, str(path))
    clip_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    velocity_provenance = _np_scalar_str(z['velocity_provenance'])
    missing = [k for k in REQUIRED_KEYS if k not in z]
    if missing:
        raise ValueError(f'{path.name}: missing keys {missing}')

    quat_conv = _np_scalar_str(z['quaternion_convention']) if 'quaternion_convention' in z else 'wxyz'
    if quat_conv != 'wxyz':
        raise ValueError(f'{path.name}: unsupported quaternion_convention {quat_conv!r}')
    lin_sem = _np_scalar_str(z['linear_velocity_semantics']) if 'linear_velocity_semantics' in z else ''
    if lin_sem and lin_sem != 'body_com_lin_vel_w':
        raise ValueError(f'{path.name}: unsupported linear velocity semantics {lin_sem!r}')

    fps = float(np.asarray(z['fps']).reshape(-1)[0])
    if abs(fps - 50.0) > 1e-6:
        raise ValueError(f'{path.name}: fps must be 50 for the 50Hz skill env, got {fps}')

    joint_names = _as_names(z['joint_names'])
    body_names0 = _as_names(z['body_names'])
    if len(joint_names) != len(set(joint_names)):
        raise ValueError(f'{path.name}: duplicate joint names')
    if len(body_names0) != len(set(body_names0)):
        raise ValueError(f'{path.name}: duplicate body names')
    if set(joint_names) != set(entity_joint_names):
        missing_j = sorted(set(entity_joint_names) - set(joint_names))
        extra_j = sorted(set(joint_names) - set(entity_joint_names))
        raise ValueError(f'{path.name}: joint set mismatch; missing={missing_j}, extra={extra_j}')
    if 'pelvis' not in body_names0:
        raise ValueError(f'{path.name}: body_names lacks pelvis')
    missing_b = sorted(set(TRACKED_BODIES) - set(body_names0))
    if missing_b:
        raise ValueError(f'{path.name}: body_names lacks tracked bodies {missing_b}')

    joint_pos0 = np.asarray(z['joint_pos'], dtype=np.float32)
    joint_vel0 = np.asarray(z['joint_vel'], dtype=np.float32)
    body_pos0 = np.asarray(z['body_pos_w'], dtype=np.float32)
    body_quat0 = np.asarray(z['body_quat_w'], dtype=np.float32)
    body_lin0 = np.asarray(z['body_lin_vel_w'], dtype=np.float32)
    body_ang0 = np.asarray(z['body_ang_vel_w'], dtype=np.float32)

    if joint_pos0.ndim != 2 or joint_pos0.shape[1] != len(joint_names):
        raise ValueError(f'{path.name}: bad joint_pos shape {joint_pos0.shape}')
    frames = joint_pos0.shape[0]
    expected_body = (frames, len(body_names0), 3)
    if joint_vel0.shape != joint_pos0.shape:
        raise ValueError(f'{path.name}: joint_vel shape {joint_vel0.shape} != {joint_pos0.shape}')
    if body_pos0.shape != expected_body:
        raise ValueError(f'{path.name}: bad body_pos_w shape {body_pos0.shape}, expected {expected_body}')
    if body_quat0.shape != (frames, len(body_names0), 4):
        raise ValueError(f'{path.name}: bad body_quat_w shape {body_quat0.shape}')
    if body_lin0.shape != expected_body or body_ang0.shape != expected_body:
        raise ValueError(f'{path.name}: bad body velocity shapes {body_lin0.shape}/{body_ang0.shape}')

    jperm = [joint_names.index(n) for n in entity_joint_names]
    pelvis_idx = body_names0.index('pelvis')
    border = [pelvis_idx] + [i for i in range(len(body_names0)) if i != pelvis_idx]
    body_names = tuple(body_names0[i] for i in border)
    tracked_ids = tuple(body_names.index(n) for n in TRACKED_BODIES)

    return ReferenceClip(
        path=path,
        name=path.stem,
        sha256=clip_sha256,
        velocity_provenance=velocity_provenance,
        fps=fps,
        joint_pos=joint_pos0[:, jperm].copy(),
        joint_vel=joint_vel0[:, jperm].copy(),
        body_pos=body_pos0[:, border].copy(),
        body_quat=body_quat0[:, border].copy(),
        body_lin_vel=body_lin0[:, border].copy(),
        body_ang_vel=body_ang0[:, border].copy(),
        joint_names=entity_joint_names,
        body_names=body_names,
        tracked_body_ids=tracked_ids,
    )


def write_reference_npz(clip: ReferenceClip, dst: Path) -> None:
    """Write canonical reference copy in renderer/mjlab schema format."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        fps=np.asarray([clip.fps], dtype=np.float32),
        joint_pos=clip.joint_pos.astype(np.float32),
        joint_vel=clip.joint_vel.astype(np.float32),
        body_pos_w=clip.body_pos.astype(np.float32),
        body_quat_w=clip.body_quat.astype(np.float32),
        body_lin_vel_w=clip.body_lin_vel.astype(np.float32),
        body_ang_vel_w=clip.body_ang_vel.astype(np.float32),
        joint_names=np.asarray(clip.joint_names),
        body_names=np.asarray(clip.body_names),
        ordering_convention=np.asarray('mjcf'),
        quaternion_convention=np.asarray('wxyz'),
        linear_velocity_semantics=np.asarray('body_com_lin_vel_w'),
        angular_velocity_semantics=np.asarray('body_com_ang_vel_w'),
        schema_version=np.asarray(SCHEMA_V2),
        velocity_provenance=np.asarray(clip.velocity_provenance),
        source_file=np.asarray(str(clip.path)),
    )


def clip_tensors(clip: ReferenceClip, device: str) -> dict[str, torch.Tensor]:
    ids = list(clip.tracked_body_ids)
    return {
        'joint_pos': torch.as_tensor(clip.joint_pos, dtype=torch.float32, device=device),
        'joint_vel': torch.as_tensor(clip.joint_vel, dtype=torch.float32, device=device),
        'body_pos_w': torch.as_tensor(clip.body_pos[:, ids], dtype=torch.float32, device=device),
        'body_quat_w': torch.as_tensor(clip.body_quat[:, ids], dtype=torch.float32, device=device),
        'body_lin_vel_w': torch.as_tensor(clip.body_lin_vel[:, ids], dtype=torch.float32, device=device),
        'body_ang_vel_w': torch.as_tensor(clip.body_ang_vel[:, ids], dtype=torch.float32, device=device),
    }


def build_ref_window(ct: dict[str, torch.Tensor], frame_idx: int, ref_spec, device: str) -> RawRefWindow:
    """Build the standard adapter window at the current absolute clip frame.

    Tracking evaluation uses the raw world trajectory: yaw/xy anchoring is identity.
    Offsets outside the clip are clamped to endpoints, matching GraphHarness semantics.
    """
    frames_n = int(ct['joint_pos'].shape[0])
    offsets = torch.as_tensor(tuple(ref_spec.offsets), dtype=torch.long, device=device)
    idx = (offsets + int(frame_idx)).clamp(min=0, max=frames_n - 1)
    frames = {
        'joint_pos': ct['joint_pos'][idx].unsqueeze(0),
        'joint_vel': ct['joint_vel'][idx].unsqueeze(0),
        'body_pos_w': ct['body_pos_w'][idx].unsqueeze(0),
        'body_quat_w': ct['body_quat_w'][idx].unsqueeze(0),
        'body_lin_vel_w': ct['body_lin_vel_w'][idx].unsqueeze(0),
        'body_ang_vel_w': ct['body_ang_vel_w'][idx].unsqueeze(0),
    }
    return RawRefWindow(
        frames=frames,
        anchor_yaw=torch.zeros(1, dtype=torch.float32, device=device),
        anchor_xy=torch.zeros(1, 2, dtype=torch.float32, device=device),
        body_names=TRACKED_BODIES,
    )


def action_spec_from_skill_env(env, clip_joint_names: tuple[str, ...], device: str) -> HarnessActionSpec:
    """Extract canonical action metadata from the single-robot skill env."""
    ent = env.scene['robot']
    term = env.action_manager.get_term('joint_pos')
    target = tuple(str(x) for x in term.target_names)
    sc = term.scale
    if torch.is_tensor(sc):
        scale = sc.detach().to(device).float().reshape(-1)
        if scale.numel() == 1:
            scale = scale.repeat(len(target))
    else:
        scale = torch.full((len(target),), float(sc), device=device)
    if scale.numel() != len(target):
        raise ValueError(f'action scale shape mismatch: {tuple(scale.shape)} vs {len(target)} joints')
    if tuple(str(x) for x in ent.joint_names) != target:
        raise ValueError('skill env entity joint order != action target order')
    djp = ent.data.default_joint_pos[0].detach().to(device).float()
    ent_idx = [list(ent.joint_names).index(j) for j in target]
    djp = djp[torch.as_tensor(ent_idx, device=device)]
    if set(clip_joint_names) != set(target):
        raise ValueError('clip joint names do not match skill env action joint names')
    return HarnessActionSpec(
        joint_names_entity=target,
        joint_names_library=target,
        default_joint_pos=djp,
        action_scale=scale,
    )


def _cpu(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().copy()


def capture_state(ent) -> dict[str, np.ndarray]:
    """Capture renderer-compatible full-body kinematics and velocities."""
    return {
        'root_pos': _cpu(ent.data.root_link_pos_w[0]),
        'root_quat': _cpu(ent.data.root_link_quat_w[0]),
        'joint_pos': _cpu(ent.data.joint_pos[0]),
        'joint_vel': _cpu(ent.data.joint_vel[0]),
        'body_pos': _cpu(ent.data.body_link_pos_w[0]),
        'body_quat': _cpu(ent.data.body_link_quat_w[0]),
        'body_lin_vel': _cpu(ent.data.body_com_lin_vel_w[0]),
        'body_ang_vel': _cpu(ent.data.body_com_ang_vel_w[0]),
    }


def write_tracked_npz(records: list[dict[str, np.ndarray]], dst: Path,
                      joint_names: tuple[str, ...], body_names: tuple[str, ...], fps: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        fps=np.asarray([fps], dtype=np.float32),
        joint_pos=np.stack([r['joint_pos'] for r in records]).astype(np.float32),
        joint_vel=np.stack([r['joint_vel'] for r in records]).astype(np.float32),
        body_pos_w=np.stack([r['body_pos'] for r in records]).astype(np.float32),
        body_quat_w=np.stack([r['body_quat'] for r in records]).astype(np.float32),
        body_lin_vel_w=np.stack([r['body_lin_vel'] for r in records]).astype(np.float32),
        body_ang_vel_w=np.stack([r['body_ang_vel'] for r in records]).astype(np.float32),
        joint_names=np.asarray(joint_names),
        body_names=np.asarray(body_names),
        ordering_convention=np.asarray('mjcf'),
        quaternion_convention=np.asarray('wxyz'),
        linear_velocity_semantics=np.asarray('body_com_lin_vel_w'),
        angular_velocity_semantics=np.asarray('body_com_ang_vel_w'),
        schema_version=np.asarray(SCHEMA_V2),
        velocity_provenance=np.asarray(PROVENANCE_GENERATED_V2),
    )


def quat_angle_error_deg(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Geodesic quaternion angle error in degrees, sign-invariant, wxyz inputs."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-9)
    r = r / np.linalg.norm(r, axis=-1, keepdims=True).clip(min=1e-9)
    dot = np.abs(np.sum(q * r, axis=-1)).clip(max=1.0)
    return 2.0 * np.degrees(np.arccos(dot))


def _finite_stat(x: np.ndarray, fn) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return float(fn(x))


def compute_metrics(clip: ReferenceClip,
                    records: list[dict[str, np.ndarray]],
                    ent_tracked_ids: list[int],
                    fall_height: float,
                    terminated_early: bool,
                    timed_out: bool,
                    stopped_on_fall: bool) -> tuple[dict, dict[str, np.ndarray]]:
    """Compute frame-aligned errors. Frame 0 is initialization, so errors start at frame 1."""
    nrec = len(records)
    nsteps = max(0, nrec - 1)
    act_joint = np.stack([r['joint_pos'] for r in records])
    act_joint_vel = np.stack([r['joint_vel'] for r in records])
    act_root_pos = np.stack([r['root_pos'] for r in records])
    act_root_quat = np.stack([r['root_quat'] for r in records])
    act_root_lin_vel = np.stack([r['body_lin_vel'] for r in records])[:, 0, :]
    act_root_ang_vel = np.stack([r['body_ang_vel'] for r in records])[:, 0, :]
    act_body = np.stack([r['body_pos'] for r in records])[:, ent_tracked_ids, :]
    act_body_quat = np.stack([r['body_quat'] for r in records])[:, ent_tracked_ids, :]

    ref_joint = clip.joint_pos[:nrec]
    ref_joint_vel = clip.joint_vel[:nrec]
    ref_root_pos = clip.body_pos[:nrec, 0]
    ref_root_quat = clip.body_quat[:nrec, 0]
    ref_root_lin_vel = clip.body_lin_vel[:nrec, 0]
    ref_root_ang_vel = clip.body_ang_vel[:nrec, 0]
    ref_body = clip.tracked('body_pos')[:nrec]
    ref_body_quat = clip.tracked('body_quat')[:nrec]

    sl = slice(1, nrec)
    frame_index = np.arange(1, nrec, dtype=np.int32)
    joint_err = act_joint[sl] - ref_joint[sl]
    joint_abs = np.abs(joint_err)
    joint_frame_rmse = np.sqrt(np.mean(joint_err ** 2, axis=1)) if nsteps else np.empty(0)
    joint_frame_mae = np.mean(joint_abs, axis=1) if nsteps else np.empty(0)
    joint_vel_err = act_joint_vel[sl] - ref_joint_vel[sl]
    joint_vel_abs = np.abs(joint_vel_err)
    joint_vel_frame_rmse = np.sqrt(np.mean(joint_vel_err ** 2, axis=1)) if nsteps else np.empty(0)
    joint_vel_frame_mae = np.mean(joint_vel_abs, axis=1) if nsteps else np.empty(0)

    root_err_vec = act_root_pos[sl] - ref_root_pos[sl]
    root_err = np.linalg.norm(root_err_vec, axis=1) if nsteps else np.empty(0)
    root_xy_err = np.linalg.norm(root_err_vec[:, :2], axis=1) if nsteps else np.empty(0)
    root_z_err = np.abs(root_err_vec[:, 2]) if nsteps else np.empty(0)
    root_ori_err_deg = quat_angle_error_deg(act_root_quat[sl], ref_root_quat[sl]) if nsteps else np.empty(0)
    root_lin_vel_err = np.linalg.norm(act_root_lin_vel[sl] - ref_root_lin_vel[sl], axis=1) if nsteps else np.empty(0)
    root_ang_vel_err = np.linalg.norm(act_root_ang_vel[sl] - ref_root_ang_vel[sl], axis=1) if nsteps else np.empty(0)

    body_err_vec = act_body[sl] - ref_body[sl]
    body_err = np.linalg.norm(body_err_vec, axis=-1) if nsteps else np.empty((0, len(TRACKED_BODIES)))
    body_frame_mean = np.mean(body_err, axis=1) if nsteps else np.empty(0)
    act_body_rel = act_body[sl] - act_root_pos[sl, None, :]
    ref_body_rel = ref_body[sl] - ref_root_pos[sl, None, :]
    body_rootrel_err = np.linalg.norm(act_body_rel - ref_body_rel, axis=-1) if nsteps else np.empty((0, len(TRACKED_BODIES)))
    body_rootrel_frame_mean = np.mean(body_rootrel_err, axis=1) if nsteps else np.empty(0)
    body_ori_err_deg = quat_angle_error_deg(
        act_body_quat[sl].reshape(-1, 4), ref_body_quat[sl].reshape(-1, 4)
    ).reshape(nsteps, len(TRACKED_BODIES)) if nsteps else np.empty((0, len(TRACKED_BODIES)))

    ref_root_z = ref_root_pos[sl, 2] if nsteps else np.empty(0)
    act_root_z = act_root_pos[sl, 2] if nsteps else np.empty(0)
    fall_mask = (act_root_z < fall_height) if nsteps else np.zeros(0, dtype=bool)
    # A "real" tracking fall is low while the reference pelvis is comfortably upright.
    fall_ref_up_mask = fall_mask & (ref_root_z > (fall_height + 0.10)) if nsteps else np.zeros(0, dtype=bool)
    first_fall = int(frame_index[np.nonzero(fall_mask)[0][0]]) if fall_mask.any() else None
    first_fall_ref_up = int(frame_index[np.nonzero(fall_ref_up_mask)[0][0]]) if fall_ref_up_mask.any() else None

    total_steps = max(1, clip.frames - 1)
    completed = bool(nsteps == total_steps and not terminated_early and not timed_out and not stopped_on_fall)
    success = bool(completed and first_fall_ref_up is None)
    body_pos_err_mean = _finite_stat(body_err, np.mean)
    body_pos_err_p95 = _finite_stat(body_err, lambda x: np.percentile(x, 95))
    body_pos_err_max = _finite_stat(body_err, np.max)
    body_rootrel_pos_err_mean = _finite_stat(body_rootrel_err, np.mean)
    body_rootrel_pos_err_p95 = _finite_stat(body_rootrel_err, lambda x: np.percentile(x, 95))
    body_rootrel_pos_err_max = _finite_stat(body_rootrel_err, np.max)

    arrays = {
        'frame_index': frame_index,
        'time_s': frame_index.astype(np.float32) / np.float32(clip.fps),
        'joint_error_signed': joint_err.astype(np.float32),
        'joint_error_abs': joint_abs.astype(np.float32),
        'joint_frame_rmse': joint_frame_rmse.astype(np.float32),
        'joint_frame_mae': joint_frame_mae.astype(np.float32),
        'joint_vel_error_signed': joint_vel_err.astype(np.float32),
        'joint_vel_error_abs': joint_vel_abs.astype(np.float32),
        'joint_vel_frame_rmse': joint_vel_frame_rmse.astype(np.float32),
        'joint_vel_frame_mae': joint_vel_frame_mae.astype(np.float32),
        'root_error': root_err.astype(np.float32),
        'root_xy_error': root_xy_err.astype(np.float32),
        'root_z_error_abs': root_z_err.astype(np.float32),
        'root_ori_error_deg': root_ori_err_deg.astype(np.float32),
        'root_lin_vel_error': root_lin_vel_err.astype(np.float32),
        'root_ang_vel_error': root_ang_vel_err.astype(np.float32),
        'body_error': body_err.astype(np.float32),
        'body_frame_mean_error': body_frame_mean.astype(np.float32),
        'body_rootrel_error': body_rootrel_err.astype(np.float32),
        'body_rootrel_frame_mean_error': body_rootrel_frame_mean.astype(np.float32),
        'body_ori_error_deg': body_ori_err_deg.astype(np.float32),
        'actual_root_pos': act_root_pos[sl].astype(np.float32),
        'reference_root_pos': ref_root_pos[sl].astype(np.float32),
        'actual_joint_pos': act_joint[sl].astype(np.float32),
        'reference_joint_pos': ref_joint[sl].astype(np.float32),
        'tracked_body_names': np.asarray(TRACKED_BODIES),
        'fall_mask': fall_mask,
        'fall_ref_up_mask': fall_ref_up_mask,
    }

    summary = {
        'clip': clip.name,
        'status': 'ok',
        'metrics_schema_version': METRICS_SCHEMA_VERSION,
        'frames_total': int(clip.frames),
        'frames_recorded': int(nrec),
        'steps_total': int(total_steps),
        'steps_completed': int(nsteps),
        'completion_ratio': float(nsteps / total_steps),
        'completed_full_clip': completed,
        'tracking_success': success,
        'terminated_early': bool(terminated_early),
        'timed_out': bool(timed_out),
        'stopped_on_fall': bool(stopped_on_fall),
        'fall_frame': first_fall,
        'fall_ref_up_frame': first_fall_ref_up,
        'joint_rmse_rad_mean': _finite_stat(joint_frame_rmse, np.mean),
        'joint_rmse_rad_p95': _finite_stat(joint_frame_rmse, lambda x: np.percentile(x, 95)),
        'joint_rmse_rad_max': _finite_stat(joint_frame_rmse, np.max),
        'joint_mae_rad_mean': _finite_stat(joint_frame_mae, np.mean),
        'joint_vel_rmse_rad_s_mean': _finite_stat(joint_vel_frame_rmse, np.mean),
        'joint_vel_mae_rad_s_mean': _finite_stat(joint_vel_frame_mae, np.mean),
        'root_pos_err_m_mean': _finite_stat(root_err, np.mean),
        'root_pos_err_m_p95': _finite_stat(root_err, lambda x: np.percentile(x, 95)),
        'root_pos_err_m_max': _finite_stat(root_err, np.max),
        'root_pos_err_m_final': _finite_stat(root_err, lambda x: x[-1]),
        'root_xy_err_m_mean': _finite_stat(root_xy_err, np.mean),
        'root_z_err_m_mean': _finite_stat(root_z_err, np.mean),
        'root_ori_err_deg_mean': _finite_stat(root_ori_err_deg, np.mean),
        'root_ori_err_deg_max': _finite_stat(root_ori_err_deg, np.max),
        'root_lin_vel_err_m_s_mean': _finite_stat(root_lin_vel_err, np.mean),
        'root_ang_vel_err_rad_s_mean': _finite_stat(root_ang_vel_err, np.mean),
        'tracked_body_pos_err_m_mean': body_pos_err_mean,
        'tracked_body_pos_err_m_p95': body_pos_err_p95,
        'tracked_body_pos_err_m_max': body_pos_err_max,
        'tracked_body_pos_err_mm_mean': None if body_pos_err_mean is None else body_pos_err_mean * 1000.0,
        'tracked_body_pos_err_mm_p95': None if body_pos_err_p95 is None else body_pos_err_p95 * 1000.0,
        'tracked_body_pos_err_mm_max': None if body_pos_err_max is None else body_pos_err_max * 1000.0,
        'tracked_body_rootrel_pos_err_m_mean': body_rootrel_pos_err_mean,
        'tracked_body_rootrel_pos_err_m_p95': body_rootrel_pos_err_p95,
        'tracked_body_rootrel_pos_err_m_max': body_rootrel_pos_err_max,
        'tracked_body_rootrel_pos_err_mm_mean': None if body_rootrel_pos_err_mean is None else body_rootrel_pos_err_mean * 1000.0,
        'tracked_body_rootrel_pos_err_mm_p95': None if body_rootrel_pos_err_p95 is None else body_rootrel_pos_err_p95 * 1000.0,
        'tracked_body_rootrel_pos_err_mm_max': None if body_rootrel_pos_err_max is None else body_rootrel_pos_err_max * 1000.0,
        'tracked_body_ori_err_deg_mean': _finite_stat(body_ori_err_deg, np.mean),
        'tracked_body_ori_err_deg_max': _finite_stat(body_ori_err_deg, np.max),
    }
    return summary, arrays


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), indent=2, ensure_ascii=False, sort_keys=True) + '\n')


def rollout_clip(clip: ReferenceClip,
                 tracker,
                 env,
                 device: str,
                 out_track_npz: Path,
                 out_metrics_json: Path,
                 out_metrics_npz: Path,
                 fall_height: float,
                 stop_on_fall: bool) -> dict:
    ent = env.scene['robot']
    env_ids = torch.zeros(1, dtype=torch.long, device=device)
    obs, _ = env.reset()

    # Exact first-frame initialization. Root velocities in the npz are COM velocities;
    # write zeros in write_root_state first, then use the dedicated COM conversion API.
    pos = torch.as_tensor(clip.body_pos[0, 0], dtype=torch.float32, device=device).unsqueeze(0)
    quat = torch.as_tensor(clip.body_quat[0, 0], dtype=torch.float32, device=device).unsqueeze(0)
    lin = torch.as_tensor(clip.body_lin_vel[0, 0], dtype=torch.float32, device=device).unsqueeze(0)
    ang = torch.as_tensor(clip.body_ang_vel[0, 0], dtype=torch.float32, device=device).unsqueeze(0)
    zero3 = torch.zeros_like(pos)
    ent.write_root_state_to_sim(torch.cat((pos, quat, zero3, zero3), dim=-1), env_ids)
    ent.write_root_com_velocity_to_sim(torch.cat((lin, ang), dim=-1), env_ids)
    jp0 = torch.as_tensor(clip.joint_pos[0], dtype=torch.float32, device=device).unsqueeze(0)
    jv0 = torch.as_tensor(clip.joint_vel[0], dtype=torch.float32, device=device).unsqueeze(0)
    ent.write_joint_state_to_sim(jp0, jv0, env_ids=env_ids)
    env.sim.forward()

    tracker.reset(env_ids, rb=0)
    ct = clip_tensors(clip, device)
    records = [capture_state(ent)]
    terminated_early = False
    timed_out = False
    stopped_on_fall = False

    for frame_idx in range(clip.frames - 1):
        window = build_ref_window(ct, frame_idx, tracker.ref_spec, device)
        with torch.no_grad():
            action = tracker.act(ent, window, 0)
        if action.shape != (1, len(clip.joint_names)):
            raise RuntimeError(f'{clip.name}: tracker returned bad action shape {tuple(action.shape)}')
        if not torch.isfinite(action).all():
            raise RuntimeError(f'{clip.name}: tracker returned non-finite action at frame {frame_idx}')
        obs, _reward, terminated, time_out, _extras = env.step(action.float())
        records.append(capture_state(ent))
        terminated_early = bool(np.asarray(terminated.detach().cpu()).reshape(-1)[0])
        timed_out = bool(np.asarray(time_out.detach().cpu()).reshape(-1)[0])
        if stop_on_fall:
            ref_up = float(clip.body_pos[min(frame_idx + 1, clip.frames - 1), 0, 2]) > fall_height + 0.10
            act_low = float(records[-1]['root_pos'][2]) < fall_height
            if ref_up and act_low:
                stopped_on_fall = True
        if terminated_early or timed_out or stopped_on_fall:
            break

    body_names = tuple(str(x) for x in ent.body_names)
    write_tracked_npz(records, out_track_npz, tuple(clip.joint_names), body_names, clip.fps)
    ent_tracked_ids = [list(ent.body_names).index(b) for b in TRACKED_BODIES]
    summary, arrays = compute_metrics(
        clip, records, ent_tracked_ids, fall_height,
        terminated_early, timed_out, stopped_on_fall,
    )
    out_metrics_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_metrics_npz, **arrays)
    write_json(out_metrics_json, summary)
    return summary


def render_npz_dir(input_dir: Path, output_dir: Path, args, label: str) -> None:
    files = sorted(input_dir.glob('*.npz'))
    if not files:
        print(f'[render:{label}] no npz files, skip', flush=True)
        return
    cmd = [
        sys.executable, str(RENDERER),
        '--input-dir', str(input_dir),
        '--output-dir', str(output_dir),
        '--workers', str(args.render_workers),
        '--width', str(args.width),
        '--height', str(args.height),
        '--stride', str(args.video_stride),
        '--exclude', '__none__',
    ]
    if args.overwrite:
        cmd.append('--overwrite')
    env = os.environ.copy()
    env.setdefault('MUJOCO_GL', 'osmesa')
    print(f'[render:{label}] {len(files)} clips -> {output_dir}', flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.stdout.strip():
        print(r.stdout[-1200:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f'{label} render failed: {r.stderr[-1000:]}')


def write_aggregate(outdir: Path, rows: list[dict], args, clip_count: int) -> dict:
    ok_rows = [r for r in rows if r.get('status') == 'ok']
    err_rows = [r for r in rows if r.get('status') != 'ok']

    def mean_key(key):
        vals = [r[key] for r in ok_rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    aggregate = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tracker': args.tracker,
        'checkpoint': args.checkpoint,
        'clip_dir': str(args.clip_dir),
        'out_dir': str(outdir),
        'device': args.device,
        'fall_height': args.fall_height,
        'clip_count': int(clip_count),
        'evaluated_count': len(ok_rows),
        'error_count': len(err_rows),
        'tracking_success_count': sum(bool(r.get('tracking_success')) for r in ok_rows),
        'completed_full_clip_count': sum(bool(r.get('completed_full_clip')) for r in ok_rows),
        'fall_ref_up_count': sum(r.get('fall_ref_up_frame') is not None for r in ok_rows),
        'mean_completion_ratio': mean_key('completion_ratio'),
        'mean_joint_rmse_rad_mean': mean_key('joint_rmse_rad_mean'),
        'mean_joint_vel_rmse_rad_s_mean': mean_key('joint_vel_rmse_rad_s_mean'),
        'mean_root_pos_err_m_mean': mean_key('root_pos_err_m_mean'),
        'mean_root_ori_err_deg_mean': mean_key('root_ori_err_deg_mean'),
        'mean_root_lin_vel_err_m_s_mean': mean_key('root_lin_vel_err_m_s_mean'),
        'mean_tracked_body_pos_err_m_mean': mean_key('tracked_body_pos_err_m_mean'),
        'mean_tracked_body_pos_err_mm_mean': mean_key('tracked_body_pos_err_mm_mean'),
        'mean_tracked_body_rootrel_pos_err_mm_mean': mean_key('tracked_body_rootrel_pos_err_mm_mean'),
        'clips': sorted(rows, key=lambda r: r.get('clip', '')),
    }
    write_json(outdir / 'summary.json', aggregate)

    fields = [
        'clip', 'status', 'tracking_success', 'completed_full_clip', 'completion_ratio',
        'steps_completed', 'steps_total', 'fall_ref_up_frame',
        'joint_rmse_rad_mean', 'joint_mae_rad_mean', 'joint_vel_rmse_rad_s_mean',
        'root_pos_err_m_mean', 'root_ori_err_deg_mean', 'root_lin_vel_err_m_s_mean',
        'tracked_body_pos_err_m_mean', 'tracked_body_pos_err_mm_mean',
        'tracked_body_rootrel_pos_err_mm_mean', 'error',
    ]
    with (outdir / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for row in sorted(rows, key=lambda r: r.get('clip', '')):
            w.writerow({k: row.get(k) for k in fields})

    lines = [
        '# Tracker clip evaluation summary',
        '',
        f'- tracker: `{args.tracker}`',
        f'- clips evaluated: {len(ok_rows)}/{clip_count}',
        f'- tracking success: {aggregate["tracking_success_count"]}/{len(ok_rows)}',
        f'- full completion: {aggregate["completed_full_clip_count"]}/{len(ok_rows)}',
        f'- falls while reference upright: {aggregate["fall_ref_up_count"]}',
        '- `tracking_success` means full completion without a fall while the reference is upright; it is not an error-threshold quality label.',
        '',
        '| metric | mean over clips |',
        '|---|---:|',
        f'| completion ratio | {fmt(aggregate["mean_completion_ratio"])} |',
        f'| joint RMSE mean (rad) | {fmt(aggregate["mean_joint_rmse_rad_mean"])} |',
        f'| joint velocity RMSE mean (rad/s) | {fmt(aggregate["mean_joint_vel_rmse_rad_s_mean"])} |',
        f'| root position error mean (m) | {fmt(aggregate["mean_root_pos_err_m_mean"])} |',
        f'| root orientation error mean (deg) | {fmt(aggregate["mean_root_ori_err_deg_mean"])} |',
        f'| root linear velocity error mean (m/s) | {fmt(aggregate["mean_root_lin_vel_err_m_s_mean"])} |',
        f'| tracked body position error mean (mm) | {fmt(aggregate["mean_tracked_body_pos_err_mm_mean"])} |',
        f'| root-relative body position error mean (mm) | {fmt(aggregate["mean_tracked_body_rootrel_pos_err_mm_mean"])} |',
        '',
        '| clip | success | completion | joint RMSE | root err (m) | body err (mm) | fall frame |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in sorted(rows, key=lambda x: x.get('clip', '')):
        if r.get('status') != 'ok':
            lines.append(f'| `{r.get("clip")}` | ERROR |  |  |  |  |  |')
        else:
            lines.append(
                f'| `{r["clip"]}` | {bool(r.get("tracking_success"))} | '
                f'{fmt(r.get("completion_ratio"))} | {fmt(r.get("joint_rmse_rad_mean"))} | '
                f'{fmt(r.get("root_pos_err_m_mean"))} | {fmt(r.get("tracked_body_pos_err_mm_mean"))} | '
                f'{r.get("fall_ref_up_frame") or ""} |'
            )
    (outdir / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return aggregate


def fmt(x) -> str:
    return '' if x is None else f'{float(x):.4f}'


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--clip-dir', type=Path, required=True, help='directory containing mjlab_motion_npz_v2 *.npz clips')
    p.add_argument('--out-dir', type=Path, required=True, help='output directory')
    p.add_argument('--tracker', default='supermimic', help='registered tracker adapter name')
    p.add_argument('--checkpoint', default=None, help='optional tracker checkpoint override')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--clips', default='', help='comma-separated exact clip stem filter; empty means all')
    p.add_argument('--max-clips', type=int, default=0, help='debug helper: evaluate at most N clips; 0 means all')
    p.add_argument('--overwrite', action='store_true', help='recompute/re-render existing outputs')
    p.add_argument('--fail-fast', action='store_true')
    p.add_argument('--fall-height', type=float, default=0.45, help='pelvis height threshold for fall statistics')
    p.add_argument('--stop-on-fall', action='store_true', help='stop a clip early when actual pelvis falls while reference is upright')
    p.add_argument('--no-render-reference', action='store_true', help='do not render canonical reference videos')
    p.add_argument('--no-render-track', action='store_true', help='do not render tracked rollout videos')
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--video-stride', type=int, default=1)
    p.add_argument('--render-workers', type=int, default=4)
    p.add_argument('--list-trackers', action='store_true')
    return p.parse_args()


def main() -> int:
    args = parse_args()
    scan_tracker_adapters()
    if args.list_trackers:
        print('\n'.join(sorted(TRACKERS)))
        return 0

    if not args.clip_dir.exists():
        raise FileNotFoundError(f'clip dir does not exist: {args.clip_dir}')
    clip_files = sorted(args.clip_dir.glob('*.npz'))
    only = {x for x in args.clips.split(',') if x}
    if only:
        clip_files = [p for p in clip_files if p.stem in only]
    if args.max_clips > 0:
        clip_files = clip_files[:args.max_clips]
    if not clip_files:
        raise FileNotFoundError(f'no selected *.npz clips in {args.clip_dir}')
    selected_clip_count = len(clip_files)

    outdir = args.out_dir
    dirs = {
        'ref_npz': outdir / 'reference_npz',
        'track_npz': outdir / 'tracked_npz',
        'ref_videos': outdir / 'reference_videos',
        'track_videos': outdir / 'tracked_videos',
        'metrics': outdir / 'metrics',
        'metrics_npz': outdir / 'metrics_npz',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Construct the env once. It is authoritative for action metadata and entity/body ordering.
    from mjlab_skill import make_g1_skill_env
    env = make_g1_skill_env(num_envs=1, device=args.device, seed=args.seed,
                            auto_reset=False, render_mode=None)
    rows: list[dict] = []
    try:
        first_probe = _load_npz_validated(clip_files[0], allow_pickle=False)
        validate_mjlab_motion_npz(first_probe, str(clip_files[0]))
        probe_joint_names = _as_names(first_probe['joint_names'])
        # The temporary spec uses probe names only for validation; canonical order comes from env.
        ent = env.scene['robot']
        entity_joint_names = tuple(str(x) for x in ent.joint_names)
        if set(probe_joint_names) != set(entity_joint_names):
            raise ValueError(f'{clip_files[0].name}: clip joint names do not match skill env joint names')
        action_spec = action_spec_from_skill_env(env, entity_joint_names, args.device)
        tracker = make_tracker(args.tracker, args.checkpoint, args.device, 1, action_spec)
        validate_body_requirements(tracker, TRACKED_BODIES)
        if not getattr(tracker, 'needs_raw_window', True):
            raise ValueError(
                f'{args.tracker}: wide-contract adapter is not supported by standalone clip evaluation '
                '(cordev requires GraphHarness motion-graph context)'
            )

        clips = [load_reference_clip(p, entity_joint_names) for p in clip_files]
        print(f'[eval] tracker={args.tracker} clips={len(clips)} device={args.device}', flush=True)

        for i, clip in enumerate(clips, 1):
            track_npz = dirs['track_npz'] / f'{clip.name}.npz'
            metrics_json = dirs['metrics'] / f'{clip.name}.json'
            metrics_npz = dirs['metrics_npz'] / f'{clip.name}.npz'
            ref_npz = dirs['ref_npz'] / f'{clip.name}.npz'

            ref_current = ref_npz.exists()
            if ref_current:
                try:
                    with np.load(ref_npz, allow_pickle=False) as existing_ref:
                        validate_mjlab_motion_npz(existing_ref, str(ref_npz))
                except Exception:
                    ref_current = False
            if not ref_current or args.overwrite:
                write_reference_npz(clip, ref_npz)

            if metrics_json.exists() and track_npz.exists() and metrics_npz.exists() and not args.overwrite:
                try:
                    row = json.loads(metrics_json.read_text())
                except Exception:
                    row = {}
                cache_ok = (
                    row.get('clip') == clip.name
                    and row.get('status') == 'ok'
                    and row.get('metrics_schema_version') == METRICS_SCHEMA_VERSION
                    and row.get('clip_sha256') == clip.sha256
                )
                if cache_ok:
                    rows.append(row)
                    print(f'[{i:03d}/{len(clips)}] {clip.name} cached', flush=True)
                    continue

            t0 = time.time()
            try:
                row = rollout_clip(
                    clip, tracker, env, args.device,
                    track_npz, metrics_json, metrics_npz,
                    args.fall_height, args.stop_on_fall,
                )
                row['clip_sha256'] = clip.sha256
                row['wall_time_s'] = float(time.time() - t0)
                write_json(metrics_json, row)
                rows.append(row)
                print(
                    f'[{i:03d}/{len(clips)}] {clip.name} '
                    f'jrms={fmt(row.get("joint_rmse_rad_mean"))} '
                    f'root={fmt(row.get("root_pos_err_m_mean"))}m '
                    f'body={fmt(row.get("tracked_body_pos_err_m_mean"))}m '
                    f'success={row.get("tracking_success")}',
                    flush=True,
                )
            except Exception as exc:
                row = {
                    'clip': clip.name,
                    'status': 'error',
                    'tracking_success': False,
                    'error': f'{type(exc).__name__}: {str(exc)[:500]}',
                }
                rows.append(row)
                write_json(metrics_json, row)
                print(f'[{i:03d}/{len(clips)}] {clip.name} ERROR {row["error"]}', flush=True)
                traceback.print_exc(limit=3)
                if args.fail_fast:
                    raise

        aggregate = write_aggregate(outdir, rows, args, len(clips))
    finally:
        try:
            env.close()
        except Exception:
            pass

    if not args.no_render_reference:
        render_npz_dir(dirs['ref_npz'], dirs['ref_videos'], args, 'reference')
    if not args.no_render_track:
        render_npz_dir(dirs['track_npz'], dirs['track_videos'], args, 'tracked')

    # Rendering may reveal output files but metrics are already final; rewrite aggregate after render
    # so summary.json/REPORT.md always reflect the latest completed rollout rows.
    aggregate = write_aggregate(outdir, rows, args, selected_clip_count)
    print(f'[done] tracker={args.tracker}: {aggregate["evaluated_count"]}/{aggregate["clip_count"]} evaluated, '
          f'success={aggregate["tracking_success_count"]}, out={outdir}', flush=True)
    return 0 if not any(r.get('status') != 'ok' for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
