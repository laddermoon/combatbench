"""Small wxyz quaternion helper set used by the harness.

All harness-internal quaternions are MuJoCo order `(w, x, y, z)` unless a
function name explicitly says otherwise.
"""

from __future__ import annotations

import torch


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
  return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  a, b = torch.broadcast_tensors(a, b)
  aw, av = a[..., :1], a[..., 1:]
  bw, bv = b[..., :1], b[..., 1:]
  return torch.cat(
    (
      aw * bw - (av * bv).sum(-1, keepdim=True),
      aw * bv + bw * av + torch.linalg.cross(av, bv),
    ),
    dim=-1,
  )


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  axis, vv = torch.broadcast_tensors(q[..., 1:], v)
  cross = 2 * torch.linalg.cross(axis, vv)
  return vv + q[..., :1] * cross + torch.linalg.cross(axis, cross)


def quat_inverse_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return quat_apply(quat_conjugate(q), v)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
  return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
  zero = torch.zeros_like(yaw)
  return torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), dim=-1)


def wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
  return q[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
  return q[..., [3, 0, 1, 2]]
