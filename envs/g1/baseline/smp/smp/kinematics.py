"""Quaternion math and batch forward kinematics for the MJLab G1 model.

Internal quaternion convention is xyzw. MuJoCo/MJLab exposes wxyz, so all
boundary conversions must happen here rather than in downstream modules.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Sequence

import torch


def wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 1:4], q[..., 0:1]], dim=-1)


def xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 3:4], q[..., 0:3]], dim=-1)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def quat_pos(q: torch.Tensor) -> torch.Tensor:
    return torch.where(q[..., 3:4] < 0.0, -q, q)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = torch.linalg.cross(qv, v)
    return v + 2.0 * (torch.linalg.cross(qv, t) + qw * t)


def quat_diff(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Return q1 * conj(q0), matching MimicKit's torch_util.quat_diff."""
    return quat_mul(q1, quat_conjugate(q0))


def axis_angle_to_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    half = (angle / 2.0).unsqueeze(-1)
    return torch.cat([axis * torch.sin(half), torch.cos(half)], dim=-1)


def quat_to_axis_angle(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = quat_pos(quat_normalize(q))
    qxyz = q[..., :3]
    length = torch.linalg.vector_norm(qxyz, dim=-1)
    angle = 2.0 * torch.atan2(length, q[..., 3])
    eps = 1e-6
    axis = qxyz / length.unsqueeze(-1).clamp_min(eps)
    small = length <= eps
    default_axis = torch.tensor([0.0, 0.0, 1.0], device=q.device, dtype=q.dtype)
    axis = torch.where(small.unsqueeze(-1), default_axis, axis)
    angle = torch.where(small, torch.zeros_like(angle), angle)
    return axis, angle


def normalize_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def exp_map_to_quat(exp_map: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(exp_map, dim=-1)
    angle = normalize_angle(angle)
    eps = 1e-6
    axis = exp_map / angle.unsqueeze(-1).clamp_min(eps)
    small = torch.abs(angle) < eps
    axis = torch.where(
        small.unsqueeze(-1),
        torch.tensor([0.0, 0.0, 1.0], device=exp_map.device, dtype=exp_map.dtype),
        axis,
    )
    angle = torch.where(small, torch.zeros_like(angle), angle)
    return axis_angle_to_quat(axis, angle)


def quat_to_exp_map(q: torch.Tensor) -> torch.Tensor:
    q = quat_pos(quat_normalize(q))
    qxyz = q[..., :3]
    length = torch.linalg.vector_norm(qxyz, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(length, q[..., 3:4])
    return torch.where(length > 1e-6, qxyz * angle / length.clamp_min(1e-12), torch.zeros_like(qxyz))


def calc_heading(q: torch.Tensor) -> torch.Tensor:
    # MimicKit heading: yaw angle of the rotated +x axis about world +z.
    yz = q[..., 1:3]
    xw = q[..., 0::3]
    rot_dir_x = 1.0 - 2.0 * (yz * yz).sum(dim=-1)
    rot_dir_y = 2.0 * (xw * yz).sum(dim=-1)
    return torch.atan2(rot_dir_y, rot_dir_x)


def heading_to_quat(heading: torch.Tensor) -> torch.Tensor:
    half = heading.unsqueeze(-1) / 2.0
    zeros = torch.zeros_like(half)
    return torch.cat([zeros, zeros, torch.sin(half), torch.cos(half)], dim=-1)


def calc_heading_quat_inv(q: torch.Tensor) -> torch.Tensor:
    return heading_to_quat(-calc_heading(q))


def quat_to_tan_norm(q: torch.Tensor) -> torch.Tensor:
    """MimicKit tangent-normal rotation encoding: rotated +x and +z axes."""
    shape = q.shape[:-1] + (2, 3)
    ref = torch.zeros(shape, device=q.device, dtype=q.dtype)
    ref[..., 0, 0] = 1.0
    ref[..., 1, 2] = 1.0
    rot = quat_rotate(q.unsqueeze(-2), ref)
    return rot.reshape(q.shape[:-1] + (6,))


def tan_norm_to_matrix(tan_norm: torch.Tensor) -> torch.Tensor:
    tan = tan_norm[..., 0:3]
    norm = tan_norm[..., 3:6]
    col2 = torch.linalg.cross(norm, tan)
    return torch.stack([tan, col2, norm], dim=-1)


def matrix_to_quat(mat: torch.Tensor) -> torch.Tensor:
    """Vectorized conversion for row-vector rotation matrices [...,3,3].

    Uses the standard four-branch trace method. Inputs are expected to be nearly
    orthonormal; generated diffusion output is orthonormalized before this call.
    """
    out_shape = mat.shape[:-2] + (4,)
    mat_flat = mat.reshape(-1, 3, 3)
    m00, m01, m02 = mat_flat[:, 0, 0], mat_flat[:, 0, 1], mat_flat[:, 0, 2]
    m10, m11, m12 = mat_flat[:, 1, 0], mat_flat[:, 1, 1], mat_flat[:, 1, 2]
    m20, m21, m22 = mat_flat[:, 2, 0], mat_flat[:, 2, 1], mat_flat[:, 2, 2]
    trace = m00 + m11 + m22

    q = torch.zeros((mat_flat.shape[0], 4), device=mat.device, dtype=mat.dtype)

    idx = trace > 0.0
    if idx.any():
        s = torch.sqrt((trace[idx] + 1.0).clamp_min(1e-12)) * 2.0
        q[idx, 3] = 0.25 * s
        q[idx, 0] = (m21[idx] - m12[idx]) / s
        q[idx, 1] = (m02[idx] - m20[idx]) / s
        q[idx, 2] = (m10[idx] - m01[idx]) / s

    rem = ~idx
    idx = rem & (m00 > m11) & (m00 > m22)
    if idx.any():
        s = torch.sqrt((1.0 + m00[idx] - m11[idx] - m22[idx]).clamp_min(1e-12)) * 2.0
        q[idx, 3] = (m21[idx] - m12[idx]) / s
        q[idx, 0] = 0.25 * s
        q[idx, 1] = (m01[idx] + m10[idx]) / s
        q[idx, 2] = (m02[idx] + m20[idx]) / s

    idx = rem & ~((m00 > m11) & (m00 > m22)) & (m11 > m22)
    if idx.any():
        s = torch.sqrt((1.0 + m11[idx] - m00[idx] - m22[idx]).clamp_min(1e-12)) * 2.0
        q[idx, 3] = (m02[idx] - m20[idx]) / s
        q[idx, 0] = (m01[idx] + m10[idx]) / s
        q[idx, 1] = 0.25 * s
        q[idx, 2] = (m12[idx] + m21[idx]) / s

    idx = rem & ~((m00 > m11) & (m00 > m22)) & ~(m11 > m22)
    if idx.any():
        s = torch.sqrt((1.0 + m22[idx] - m00[idx] - m11[idx]).clamp_min(1e-12)) * 2.0
        q[idx, 3] = (m10[idx] - m01[idx]) / s
        q[idx, 0] = (m02[idx] + m20[idx]) / s
        q[idx, 1] = (m12[idx] + m21[idx]) / s
        q[idx, 2] = 0.25 * s

    return quat_normalize(q).reshape(out_shape)


def tan_norm_to_quat(tan_norm: torch.Tensor) -> torch.Tensor:
    # Orthonormalize to reduce diffusion regression noise.
    tan = tan_norm[..., 0:3]
    tan = tan / torch.linalg.vector_norm(tan, dim=-1, keepdim=True).clamp_min(1e-8)
    norm = tan_norm[..., 3:6]
    col2 = torch.linalg.cross(norm, tan)
    col2 = col2 / torch.linalg.vector_norm(col2, dim=-1, keepdim=True).clamp_min(1e-8)
    norm = torch.linalg.cross(tan, col2)
    mat = torch.stack([tan, col2, norm], dim=-1)
    return matrix_to_quat(mat)


def quat_average_finite_difference_ang_vel(q: torch.Tensor, dt: float) -> torch.Tensor:
    """Finite-difference angular velocity from [T,4] xyzw quaternions.

    Returns [T,3] angular velocity in world coordinates. First frame uses the
    first forward difference and the last frame repeats the previous estimate.
    """
    q = quat_normalize(q)
    q_next = q[1:]
    q_prev = q[:-1]
    dq = quat_diff(q_prev, q_next)
    dq = torch.where((dq[..., 3:4] < 0.0), -dq, dq)
    v = 2.0 * dq[..., :3] / dt
    first = v[:1]
    return torch.cat([first, v], dim=0)


@dataclass(frozen=True)
class G1Topology:
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    body_pos: torch.Tensor  # [B,3]
    body_quat: torch.Tensor  # [B,4] xyzw
    joint_axes: torch.Tensor  # [B,3], invalid for root
    joint_dof_index: torch.Tensor  # [B], -1 for root


def _parse_body(elem: ET.Element, parent: int, out: dict) -> int:
    name = elem.attrib["name"]
    idx = len(out["body_names"])
    out["body_names"].append(name)
    out["parents"].append(parent)
    pos = [float(x) for x in elem.attrib.get("pos", "0 0 0").split()]
    quat_wxyz = [float(x) for x in elem.attrib.get("quat", "1 0 0 0").split()]
    out["body_pos"].append(pos)
    out["body_quat"].append([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])

    joints = [j for j in elem.findall("joint")]
    hinge_joints = [j for j in joints if j.attrib.get("type", "hinge") == "hinge"]
    if parent == -1:
        assert len(hinge_joints) == 0, "root body must not contain a hinge joint"
        out["joint_axes"].append([0.0, 0.0, 1.0])
        out["joint_dof_index"].append(-1)
    else:
        assert len(hinge_joints) == 1, f"{name}: expected exactly one hinge joint, got {len(hinge_joints)}"
        j = hinge_joints[0]
        out["joint_names"].append(j.attrib["name"])
        out["joint_axes"].append([float(x) for x in j.attrib.get("axis", "1 0 0").split()])
        out["joint_dof_index"].append(len(out["joint_names"]) - 1)

    for child in elem.findall("body"):
        _parse_body(child, idx, out)
    return idx


def load_g1_topology(xml_path: str) -> G1Topology:
    root = ET.parse(xml_path).getroot()
    world = root.find("worldbody")
    assert world is not None
    bodies = world.findall("body")
    assert len(bodies) == 1, f"expected one root body, got {len(bodies)}"
    out = {"body_names": [], "joint_names": [], "parents": [], "body_pos": [], "body_quat": [], "joint_axes": [], "joint_dof_index": []}
    _parse_body(bodies[0], -1, out)
    return G1Topology(
        body_names=tuple(out["body_names"]),
        joint_names=tuple(out["joint_names"]),
        parents=tuple(out["parents"]),
        body_pos=torch.tensor(out["body_pos"], dtype=torch.float32),
        body_quat=torch.tensor(out["body_quat"], dtype=torch.float32),
        joint_axes=torch.tensor(out["joint_axes"], dtype=torch.float32),
        joint_dof_index=torch.tensor(out["joint_dof_index"], dtype=torch.long),
    )


class G1ForwardKinematics:
    """Batch FK for the fixed MJCF G1 kinematic tree."""

    def __init__(self, xml_path: str, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32):
        self.topology = load_g1_topology(xml_path)
        self.device = torch.device(device)
        self.dtype = dtype
        self.body_pos = self.topology.body_pos.to(self.device, dtype)
        self.body_quat = self.topology.body_quat.to(self.device, dtype)
        self.joint_axes = self.topology.joint_axes.to(self.device, dtype)
        self.joint_dof_index = self.topology.joint_dof_index.to(self.device)
        self.parents = list(self.topology.parents)
        self.body_names = list(self.topology.body_names)
        self.joint_names = list(self.topology.joint_names)
        self.body_index = {n: i for i, n in enumerate(self.body_names)}

    def forward(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return world body positions [...,B,3] and xyzw quats [...,B,4]."""
        assert root_pos.shape[:-1] == root_quat.shape[:-1] == joint_pos.shape[:-1]
        batch_shape = root_pos.shape[:-1]
        nbatch = int(torch.tensor(batch_shape).prod().item()) if batch_shape else 1
        flat_root_pos = root_pos.reshape(nbatch, 3)
        flat_root_quat = root_quat.reshape(nbatch, 4)
        flat_joint_pos = joint_pos.reshape(nbatch, len(self.joint_names))
        num_bodies = len(self.body_names)
        pos = torch.zeros(nbatch, num_bodies, 3, device=self.device, dtype=self.dtype)
        rot = torch.zeros(nbatch, num_bodies, 4, device=self.device, dtype=self.dtype)

        for i, parent in enumerate(self.parents):
            if parent == -1:
                pos[:, i] = flat_root_pos
                rot[:, i] = flat_root_quat
                continue
            dof = int(self.joint_dof_index[i].item())
            axis = self.joint_axes[i].expand(nbatch, 3)
            jq = axis_angle_to_quat(axis, flat_joint_pos[:, dof])
            local_rot = quat_mul(self.body_quat[i].expand(nbatch, 4), jq)
            rot[:, i] = quat_mul(rot[:, parent], local_rot)
            pos[:, i] = pos[:, parent] + quat_rotate(rot[:, parent], self.body_pos[i].expand(nbatch, 3))

        out_shape = batch_shape + (num_bodies,)
        return pos.reshape(out_shape + (3,)), quat_normalize(rot.reshape(out_shape + (4,)))

    def key_indices(self, names: Sequence[str]) -> list[int]:
        return [self.body_index[n] for n in names]
