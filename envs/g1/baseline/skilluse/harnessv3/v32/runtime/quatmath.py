"""四元数/旋转数学工具(纯 torch,零依赖)。

部分函数为 supermimic 复现契约的数学内核,语义沿袭
skilluse/trackers/supermimic/supermimic_impl.py(上游精确布局),
此处为 v32 原生运行时的独立拷贝——刻意不 import 任何 harnessv1/2/3 或
trackers/ 代码,保持 v32 依赖面最小且自包含。
"""
from __future__ import annotations

import torch


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dim=-1)


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., 1:]
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (q[..., :1] * uv + uuv)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_inv(q), v)


def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
    ), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """rot6 布局 = 旋转矩阵前两行 flatten(supermimic 上游精确语义)。"""
    return matrix_from_quat(q)[..., :2].flatten(-2, -1)


def yaw_of_quat(q: torch.Tensor) -> torch.Tensor:
    """世界系 yaw(绕 z 轴)提取。q: (...,4) wxyz。"""
    fwd = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device, dtype=q.dtype).expand_as(q[..., :3]))
    return torch.atan2(fwd[..., 1], fwd[..., 0])
