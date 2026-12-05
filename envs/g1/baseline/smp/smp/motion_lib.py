"""Equal-weight multi-clip RoboStriker motion library for SMP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .features import KEY_BODY_NAMES, compute_disc_features, joint_pos_to_rot
from .kinematics import G1ForwardKinematics, quat_to_exp_map, wxyz_to_xyzw
from .motion_format import iter_robostriker_npz, load_robostriker_npz, npz_to_mimickit_frames
from .kinematics import exp_map_to_quat, quat_pos, quat_normalize


def slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Batch slerp with broadcasting-compatible scalar interpolation t [...].

    q0/q1 shape [...,4]; t shape broadcastable to q0.shape[:-1].
    """
    while t.dim() < q0.dim():
        t = t.unsqueeze(-1)
    q1 = torch.where((q0 * q1).sum(dim=-1, keepdim=True) < 0.0, -q1, q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    small = sin_theta.abs() < 1e-6
    a = torch.sin((1.0 - t) * theta) / sin_theta.clamp_min(1e-8)
    b = torch.sin(t * theta) / sin_theta.clamp_min(1e-8)
    linear = (1.0 - t) * q0 + t * q1
    spherical = a * q0 + b * q1
    out = torch.where(small, linear, spherical)
    return quat_normalize(out)


@dataclass
class MotionWindow:
    motion_ids: torch.Tensor
    times: torch.Tensor  # [B,H]
    root_pos: torch.Tensor
    root_rot: torch.Tensor
    root_vel: torch.Tensor
    root_ang_vel: torch.Tensor
    joint_pos: torch.Tensor
    joint_rot: torch.Tensor
    joint_vel: torch.Tensor
    body_pos: torch.Tensor

    def to(self, device: torch.device | str) -> "MotionWindow":
        return MotionWindow(
            motion_ids=self.motion_ids.to(device),
            times=self.times.to(device),
            root_pos=self.root_pos.to(device),
            root_rot=self.root_rot.to(device),
            root_vel=self.root_vel.to(device),
            root_ang_vel=self.root_ang_vel.to(device),
            joint_pos=self.joint_pos.to(device),
            joint_rot=self.joint_rot.to(device),
            joint_vel=self.joint_vel.to(device),
            body_pos=self.body_pos.to(device),
        )


class RoboStrikerMotionLib:
    """MotionLib equivalent backed by the canonical MJCF-order RoboStriker npz files."""

    def __init__(
        self,
        data_dir: str | Path,
        g1_xml: str,
        device: torch.device | str = "cpu",
        key_body_names: tuple[str, ...] = KEY_BODY_NAMES,
        max_clips: int | None = None,
    ):
        self.device = torch.device(device)
        self.fk = G1ForwardKinematics(g1_xml, device=self.device)
        self.key_body_ids = torch.tensor(self.fk.key_indices(key_body_names), device=self.device, dtype=torch.long)
        files = iter_robostriker_npz(data_dir)
        if max_clips is not None:
            files = files[:max_clips]
        if not files:
            raise ValueError("empty motion library")

        self.motion_files = [str(p) for p in files]
        self.motion_names = [p.stem for p in files]
        root_pos_list = []
        root_rot_list = []
        joint_pos_list = []
        joint_rot_list = []
        num_frames = []
        fps_list = []

        # Hinge axes indexed by dof rather than body.
        axes_by_dof = torch.zeros(len(self.fk.joint_names), 3, device=self.device)
        for body_i, dof_i in enumerate(self.fk.joint_dof_index.tolist()):
            if dof_i >= 0:
                axes_by_dof[dof_i] = self.fk.joint_axes[body_i]
        self.joint_axes = axes_by_dof

        for path in files:
            data = load_robostriker_npz(path)
            frames = npz_to_mimickit_frames(data).to(self.device)
            root_pos = frames[:, 0:3].contiguous()
            root_rot = exp_map_to_quat(frames[:, 3:6]).contiguous()
            joint_pos = frames[:, 6:35].contiguous()
            joint_rot = joint_pos_to_rot(joint_pos, self.joint_axes).contiguous()
            root_pos_list.append(root_pos)
            root_rot_list.append(root_rot)
            joint_pos_list.append(joint_pos)
            joint_rot_list.append(joint_rot)
            num_frames.append(root_pos.shape[0])
            fps_list.append(float(data.get("fps", torch.tensor(50.0)).item() if hasattr(data.get("fps", 50.0), "item") else data.get("fps", 50.0)))

        self.frame_root_pos = torch.cat(root_pos_list, dim=0)
        self.frame_root_rot = torch.cat(root_rot_list, dim=0)
        self.frame_joint_pos = torch.cat(joint_pos_list, dim=0)
        self.frame_joint_rot = torch.cat(joint_rot_list, dim=0)
        self.motion_num_frames = torch.tensor(num_frames, device=self.device, dtype=torch.long)
        self.motion_fps = torch.tensor(fps_list, device=self.device, dtype=torch.float32)
        self.motion_lengths = (self.motion_num_frames - 1).float() / self.motion_fps
        starts = torch.zeros_like(self.motion_num_frames)
        if len(starts) > 1:
            starts[1:] = torch.cumsum(self.motion_num_frames, dim=0)[:-1]
        self.motion_start_idx = starts
        self.motion_end_idx = torch.cumsum(self.motion_num_frames, dim=0) - 1
        self.motion_weights = torch.ones_like(self.motion_lengths) / len(self.motion_lengths)
        self._compute_frame_velocities()

    def _compute_frame_velocities(self) -> None:
        frame_fps = torch.repeat_interleave(self.motion_fps, self.motion_num_frames).unsqueeze(-1)
        self.frame_root_vel = torch.zeros_like(self.frame_root_pos)
        self.frame_root_vel[:-1] = frame_fps[:-1] * (self.frame_root_pos[1:] - self.frame_root_pos[:-1])
        end = self.motion_end_idx
        self.frame_root_vel[end] = self.frame_root_vel[end - 1]

        from .kinematics import quat_diff
        self.frame_root_ang_vel = torch.zeros_like(self.frame_root_pos)
        root_drot = quat_diff(self.frame_root_rot[:-1], self.frame_root_rot[1:])
        self.frame_root_ang_vel[:-1] = frame_fps[:-1] * quat_to_exp_map(root_drot)
        self.frame_root_ang_vel[end] = self.frame_root_ang_vel[end - 1]

        self.frame_joint_vel = torch.zeros_like(self.frame_joint_pos)
        self.frame_joint_vel[:-1] = frame_fps[:-1] * (self.frame_joint_pos[1:] - self.frame_joint_pos[:-1])
        self.frame_joint_vel[end] = self.frame_joint_vel[end - 1]

        # Prevent cross-clip leakage at clip boundaries: MimicKit's flattened layout
        # has the same one-frame artifact in forward differences only at boundaries
        # implicitly avoided by end-index overwrite. Explicitly copy the previous
        # in-clip value for starts after the first clip.
        for start, finish in zip(self.motion_start_idx[1:].tolist(), self.motion_end_idx[:-1].tolist()):
            self.frame_root_vel[finish] = self.frame_root_vel[finish - 1]
            self.frame_root_ang_vel[finish] = self.frame_root_ang_vel[finish - 1]
            self.frame_joint_vel[finish] = self.frame_joint_vel[finish - 1]

    @property
    def num_motions(self) -> int:
        return int(self.motion_num_frames.numel())

    @property
    def joint_names(self) -> list[str]:
        return list(self.fk.joint_names)

    @property
    def body_names(self) -> list[str]:
        return list(self.fk.body_names)

    def sample_motions(self, n: int) -> torch.Tensor:
        return torch.multinomial(self.motion_weights, n, replacement=True)

    def sample_times(self, motion_ids: torch.Tensor) -> torch.Tensor:
        phase = torch.rand(motion_ids.shape, device=self.device)
        return phase * self.motion_lengths[motion_ids]

    def calc_motion_state(self, motion_ids: torch.Tensor, times: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Interpolated motion state, equivalent to MimicKit MotionLib CLAMP mode."""
        lengths = self.motion_lengths[motion_ids]
        phase = (times / lengths).clamp(0.0, 1.0)
        num_frames = self.motion_num_frames[motion_ids]
        start = self.motion_start_idx[motion_ids]
        local0 = (phase * (num_frames - 1).float()).long()
        local1 = torch.minimum(local0 + 1, num_frames - 1)
        blend = phase * (num_frames - 1).float() - local0.float()
        idx0 = start + local0
        idx1 = start + local1
        bpos = blend.unsqueeze(-1)

        root_pos = (1.0 - bpos) * self.frame_root_pos[idx0] + bpos * self.frame_root_pos[idx1]
        root_rot = slerp(self.frame_root_rot[idx0], self.frame_root_rot[idx1], blend)
        joint_pos = (1.0 - bpos) * self.frame_joint_pos[idx0] + bpos * self.frame_joint_pos[idx1]
        joint_rot = slerp(self.frame_joint_rot[idx0], self.frame_joint_rot[idx1], blend)
        root_vel = self.frame_root_vel[idx0]
        root_ang_vel = self.frame_root_ang_vel[idx0]
        joint_vel = self.frame_joint_vel[idx0]
        return root_pos, root_rot, root_vel, root_ang_vel, joint_pos, joint_rot, joint_vel

    def fetch_motion_window(self, motion_ids: torch.Tensor, times0: torch.Tensor, num_steps: int, dt: float) -> MotionWindow:
        """Fetch oldest-to-newest windows ending at times0."""
        B = motion_ids.shape[0]
        offsets = -dt * torch.arange(num_steps, device=self.device, dtype=torch.float32).flip(0)
        times = times0.unsqueeze(-1) + offsets.unsqueeze(0)
        flat_ids = motion_ids.unsqueeze(-1).expand(B, num_steps).reshape(-1)
        flat_times = times.reshape(-1)
        root_pos, root_rot, root_vel, root_ang_vel, joint_pos, joint_rot, joint_vel = self.calc_motion_state(flat_ids, flat_times)
        body_pos, _ = self.fk.forward(root_pos, root_rot, joint_pos)
        shape = (B, num_steps)
        return MotionWindow(
            motion_ids=motion_ids,
            times=times,
            root_pos=root_pos.reshape(shape + (3,)),
            root_rot=root_rot.reshape(shape + (4,)),
            root_vel=root_vel.reshape(shape + (3,)),
            root_ang_vel=root_ang_vel.reshape(shape + (3,)),
            joint_pos=joint_pos.reshape(shape + (-1,)),
            joint_rot=joint_rot.reshape(shape + (joint_rot.shape[-2], 4)),
            joint_vel=joint_vel.reshape(shape + (-1,)),
            body_pos=body_pos.reshape(shape + (body_pos.shape[-2], 3)),
        )

    def sample_motion_window(self, batch_size: int, num_steps: int, dt: float) -> MotionWindow:
        motion_ids = self.sample_motions(batch_size)
        times0 = self.sample_times(motion_ids)
        return self.fetch_motion_window(motion_ids, times0, num_steps, dt)

    def sample_disc_obs(
        self,
        batch_size: int,
        num_steps: int = 10,
        dt: float = 0.02,
        global_obs: bool = False,
        root_height_obs: bool = True,
    ) -> torch.Tensor:
        window = self.sample_motion_window(batch_size, num_steps, dt)
        key_pos = window.body_pos.index_select(-2, self.key_body_ids)
        return compute_disc_features(
            root_pos=window.root_pos,
            root_rot=window.root_rot,
            root_vel=window.root_vel,
            root_ang_vel=window.root_ang_vel,
            joint_rot=window.joint_rot,
            key_pos=key_pos,
            global_obs=global_obs,
            root_height_obs=root_height_obs,
        )
