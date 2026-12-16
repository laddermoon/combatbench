"""Minimal pure-torch inference copy of PinTracker's policy/feature contract.

Only inference math is copied here; no upstream package import is required.  Quaternion
arrays are WXYZ, matching both PinTracker and CombatBench/mjlab entity data.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

NJ = 29
HIST = 10
OBS_DIM = 93
GOAL_DIM = 670
K_FUT = 10

G1_JOINTS = (
  'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint',
  'left_ankle_pitch_joint', 'left_ankle_roll_joint',
  'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint',
  'right_ankle_pitch_joint', 'right_ankle_roll_joint',
  'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
  'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
  'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
  'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
  'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint',
)


def quat_conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack((
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ), dim=-1)


def quat_apply(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w*t + torch.cross(xyz, t, dim=-1)


def quat_apply_inv(q, v):
    return quat_apply(quat_conj(q), v)


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1 - 2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1 - 2*(x*x+y*y),
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))


def rot6d(q):
    return quat_to_mat(q)[..., :, :2].reshape(q.shape[:-1] + (6,))


def gravity_b(q):
    g = torch.zeros(q.shape[:-1] + (3,), device=q.device, dtype=q.dtype)
    g[..., 2] = -1.0
    return quat_apply_inv(q, g)


def mlp(i, hidden, o, act=nn.ELU):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4))
        self.clip = clip

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-6)).clamp(-self.clip, self.clip)


class PinTrackerActor(nn.Module):
    def __init__(self, ref_q0=None, ref_scale=None, hidden=(2048, 1024, 512, 256)):
        super().__init__()
        self.obs_norm = Normalizer(OBS_DIM)
        self.goal_norm = Normalizer(GOAL_DIM)
        self.enc = mlp(GOAL_DIM, hidden, 32)
        self.dec = mlp(32 + HIST * OBS_DIM, hidden, NJ)
        self.ref_skip = ref_q0 is not None
        if self.ref_skip:
            self.register_buffer('ref_q0', ref_q0.clone().float())
            self.register_buffer('ref_scale', ref_scale.clone().float())

    @classmethod
    def from_state_dict(cls, sd):
        hidden = tuple(v.shape[0] for k, v in sorted(
            ((k, v) for k, v in sd.items() if k.startswith('enc.') and k.endswith('.weight')),
            key=lambda kv: int(kv[0].split('.')[1])))[:-1]
        actor = cls(sd['ref_q0'], sd['ref_scale'], hidden) if 'ref_q0' in sd else cls(hidden=hidden)
        actor.load_state_dict(sd)
        return actor

    def forward(self, hist, goal):
        z = torch.tanh(self.enc(self.goal_norm(goal)))
        a = self.dec(torch.cat((z, self.obs_norm(hist).flatten(-2)), dim=-1))
        if self.ref_skip:
            a = a + (goal[..., :NJ] - self.ref_q0) / self.ref_scale
        return a


def load_actor(path, device):
    data = torch.load(Path(path), map_location=device)
    sd = data['actor'] if isinstance(data, dict) and 'actor' in data else data
    actor = PinTrackerActor.from_state_dict(sd).to(device).eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor
