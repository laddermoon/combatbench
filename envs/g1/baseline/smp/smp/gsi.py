"""Generative State Initialization (GSI) sampler for SMP."""

from __future__ import annotations

import torch

from .features import joint_pos_to_rot
from .kinematics import exp_map_to_quat, quat_diff, quat_to_exp_map
from .motion_inverse import smp_obs_to_motion_frames
from .motion_lib import MotionWindow, RoboStrikerMotionLib
from .tinymdm.tinymdm_model import TinyMDMModel


def finite_difference_window(root_pos, root_rot, joint_pos, dt: float):
    root_vel = torch.zeros_like(root_pos)
    root_ang_vel = torch.zeros_like(root_pos)
    joint_vel = torch.zeros_like(joint_pos)
    if root_pos.shape[1] > 1:
        root_vel[:, :-1] = (root_pos[:, 1:] - root_pos[:, :-1]) / dt
        root_vel[:, -1] = root_vel[:, -2]
        drot = quat_diff(root_rot[:, :-1], root_rot[:, 1:])
        root_ang_vel[:, :-1] = quat_to_exp_map(drot) / dt
        root_ang_vel[:, -1] = root_ang_vel[:, -2]
        joint_vel[:, :-1] = (joint_pos[:, 1:] - joint_pos[:, :-1]) / dt
        joint_vel[:, -1] = joint_vel[:, -2]
    return root_vel, root_ang_vel, joint_vel


class GSIInitialStateSampler:
    """Pre-generated buffer of diffusion-derived initial motion windows.

    The generated samples are canonical heading-local windows, exactly as in
    MimicKit: global translation/heading are not recovered because SMP features
    intentionally remove them.
    """

    def __init__(
        self,
        prior_model: TinyMDMModel,
        motion_lib: RoboStrikerMotionLib,
        device: str | torch.device,
        buffer_size: int = 4096,
        num_steps: int = 10,
        dt: float = 0.02,
        sampler: str = "ddim",
        num_inference_steps: int = 10,
        batch_size: int = 256,
    ):
        self.prior_model = prior_model
        self.motion_lib = motion_lib
        self.device = torch.device(device)
        self.buffer_size = int(buffer_size)
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.sampler = sampler
        self.num_inference_steps = int(num_inference_steps)
        self.batch_size = int(batch_size)
        self.buffer: MotionWindow | None = None
        self.regenerate(self.buffer_size)

    @torch.no_grad()
    def _generate_batch(self, n: int) -> MotionWindow:
        shape = (self.prior_model.input_dim,)
        if self.prior_model.model_ema:
            gen_norm = self.prior_model.sample_ema(
                shape=shape,
                batch_size=n,
                device=self.device,
                sampler=self.sampler,
                num_inference_steps=self.num_inference_steps,
            )
        else:
            gen_norm = self.prior_model.sample(
                shape=shape,
                batch_size=n,
                device=self.device,
                sampler=self.sampler,
                num_inference_steps=self.num_inference_steps,
            )
        gen = self.prior_model.unnormalize(
            gen_norm.reshape(n, self.num_steps, self.prior_model.input_channel)
        )
        frames = smp_obs_to_motion_frames(gen, self.motion_lib.joint_axes)
        root_pos = frames[..., 0:3].contiguous()
        root_rot = exp_map_to_quat(frames[..., 3:6].contiguous())
        joint_pos = frames[..., 6:].contiguous()
        joint_rot = joint_pos_to_rot(joint_pos, self.motion_lib.joint_axes)
        root_vel, root_ang_vel, joint_vel = finite_difference_window(root_pos, root_rot, joint_pos, self.dt)
        body_pos, _ = self.motion_lib.fk.forward(root_pos, root_rot, joint_pos)
        offsets = -self.dt * torch.arange(self.num_steps, device=self.device).flip(0)
        return MotionWindow(
            motion_ids=torch.full((n,), -1, dtype=torch.long, device=self.device),
            times=offsets.unsqueeze(0).expand(n, self.num_steps).clone(),
            root_pos=root_pos,
            root_rot=root_rot,
            root_vel=root_vel,
            root_ang_vel=root_ang_vel,
            joint_pos=joint_pos,
            joint_rot=joint_rot,
            joint_vel=joint_vel,
            body_pos=body_pos,
        )

    @torch.no_grad()
    def regenerate(self, n: int) -> None:
        chunks = []
        remaining = int(n)
        while remaining > 0:
            b = min(self.batch_size, remaining)
            chunks.append(self._generate_batch(b))
            remaining -= b
        if len(chunks) == 1:
            self.buffer = chunks[0]
        else:
            self.buffer = MotionWindow(
                motion_ids=torch.cat([c.motion_ids for c in chunks], dim=0),
                times=torch.cat([c.times for c in chunks], dim=0),
                root_pos=torch.cat([c.root_pos for c in chunks], dim=0),
                root_rot=torch.cat([c.root_rot for c in chunks], dim=0),
                root_vel=torch.cat([c.root_vel for c in chunks], dim=0),
                root_ang_vel=torch.cat([c.root_ang_vel for c in chunks], dim=0),
                joint_pos=torch.cat([c.joint_pos for c in chunks], dim=0),
                joint_rot=torch.cat([c.joint_rot for c in chunks], dim=0),
                joint_vel=torch.cat([c.joint_vel for c in chunks], dim=0),
                body_pos=torch.cat([c.body_pos for c in chunks], dim=0),
            )

    def sample(self, n: int) -> MotionWindow:
        assert self.buffer is not None
        ids = torch.randint(0, self.buffer.root_pos.shape[0], (n,), device=self.device)
        b = self.buffer
        return MotionWindow(
            motion_ids=b.motion_ids[ids],
            times=b.times[ids],
            root_pos=b.root_pos[ids],
            root_rot=b.root_rot[ids],
            root_vel=b.root_vel[ids],
            root_ang_vel=b.root_ang_vel[ids],
            joint_pos=b.joint_pos[ids],
            joint_rot=b.joint_rot[ids],
            joint_vel=b.joint_vel[ids],
            body_pos=b.body_pos[ids],
        )
