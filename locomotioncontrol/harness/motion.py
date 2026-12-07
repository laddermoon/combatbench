"""Reference-motion loading, slicing and re-anchoring.

The canonical input is the CombatBench `mjlab_motion_npz_v1` schema at 50 Hz.
A `ReferenceClip` is a torch-backed whole-body motion segment in world frame.
`reanchored()` applies a yaw-only planar rigid transform to the complete
segment; joints are unchanged by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .quaternion import quat_apply, quat_mul, quat_normalize, yaw_from_quat, yaw_quat

MOTION_FIELDS = (
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
)


@dataclass(frozen=True)
class PrimitiveSpec:
  name: str
  clip: str
  start_frame: int
  end_frame: int
  kind: str


@dataclass
class ReferenceClip:
  name: str
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  body_pos_w: torch.Tensor
  body_quat_w: torch.Tensor
  body_lin_vel_w: torch.Tensor
  body_ang_vel_w: torch.Tensor
  joint_names: list[str]
  body_names: list[str]
  fps: float = 50.0

  @property
  def frames(self) -> int:
    return int(self.joint_pos.shape[0])

  @property
  def device(self) -> torch.device:
    return self.joint_pos.device

  def to(self, device: str | torch.device) -> "ReferenceClip":
    return ReferenceClip(
      self.name,
      self.joint_pos.to(device),
      self.joint_vel.to(device),
      self.body_pos_w.to(device),
      self.body_quat_w.to(device),
      self.body_lin_vel_w.to(device),
      self.body_ang_vel_w.to(device),
      self.joint_names,
      self.body_names,
      self.fps,
    )

  def slice(self, start: int, end: int, name: str | None = None) -> "ReferenceClip":
    if not (0 <= start < end <= self.frames):
      raise ValueError(f"invalid slice {start}:{end} for {self.name} ({self.frames} frames)")
    return ReferenceClip(
      name or f"{self.name}[{start}:{end}]",
      self.joint_pos[start:end].clone(),
      self.joint_vel[start:end].clone(),
      self.body_pos_w[start:end].clone(),
      self.body_quat_w[start:end].clone(),
      self.body_lin_vel_w[start:end].clone(),
      self.body_ang_vel_w[start:end].clone(),
      self.joint_names,
      self.body_names,
      self.fps,
    )

  def reanchored(self, root_xy: torch.Tensor, yaw: float | torch.Tensor, height_offset: float = 0.0) -> "ReferenceClip":
    """Rigidly re-anchor the first reference root XY/yaw to the requested pose.

    `root_xy` is a shape `(2,)` tensor in the target world frame. The vertical
    coordinate is preserved except for the optional explicit height offset.
    Rotation/translation are applied to every body position and linear/angular
    velocity; orientation quaternions are pre-multiplied by the yaw delta.
    """
    device = self.device
    root_xy = torch.as_tensor(root_xy, dtype=torch.float32, device=device).reshape(2)
    yaw = torch.as_tensor(yaw, dtype=torch.float32, device=device).reshape(())
    src_yaw = yaw_from_quat(self.body_quat_w[0, 0])
    delta_yaw = yaw - src_yaw
    qdelta = yaw_quat(delta_yaw)
    delta_pos = torch.cat(
      (root_xy - self.body_pos_w[0, 0, :2], torch.as_tensor(height_offset, device=device).reshape(1))
    )
    positions = quat_apply(qdelta, self.body_pos_w - self.body_pos_w[0, 0]) + self.body_pos_w[0, 0] + delta_pos
    quats = quat_normalize(quat_mul(qdelta, self.body_quat_w))
    lin_vel = quat_apply(qdelta, self.body_lin_vel_w)
    ang_vel = quat_apply(qdelta, self.body_ang_vel_w)
    return ReferenceClip(
      self.name + "@anchored",
      self.joint_pos.clone(),
      self.joint_vel.clone(),
      positions,
      quats,
      lin_vel,
      ang_vel,
      self.joint_names,
      self.body_names,
      self.fps,
    )

  def future(self, frame: int, horizon: int) -> dict[str, torch.Tensor]:
    """Return `[horizon, ...]` reference tensors, clamped at the terminal frame."""
    if frame < 0 or frame >= self.frames:
      raise IndexError(f"frame {frame} outside {self.name} ({self.frames})")
    idx = torch.minimum(
      torch.as_tensor(frame, device=self.device, dtype=torch.long) + torch.arange(horizon, device=self.device),
      torch.as_tensor(self.frames - 1, device=self.device, dtype=torch.long),
    )
    return {
      "joint_pos": self.joint_pos[idx],
      "joint_vel": self.joint_vel[idx],
      "body_pos_w": self.body_pos_w[idx],
      "body_quat_w": self.body_quat_w[idx],
      "body_lin_vel_w": self.body_lin_vel_w[idx],
      "body_ang_vel_w": self.body_ang_vel_w[idx],
    }


def load_motion_clip(path: str | Path, device: str | torch.device = "cpu") -> ReferenceClip:
  path = Path(path)
  with np.load(path, allow_pickle=False) as z:
    required = set(MOTION_FIELDS) | {"fps", "quaternion_order", "joint_names", "body_names"}
    missing = required - set(z.files)
    if missing:
      raise ValueError(f"{path} lacks fields: {sorted(missing)}")
    if str(z["quaternion_order"].item()) != "wxyz":
      raise ValueError(f"{path}: quaternion_order must be wxyz")
    fps = float(z["fps"].item())
    if abs(fps - 50.0) > 1e-6:
      raise ValueError(f"{path}: harness requires 50Hz reference, got {fps}")
    arrays = {key: torch.as_tensor(np.array(z[key]), dtype=torch.float32) for key in MOTION_FIELDS}
    if not all(torch.isfinite(x).all() for x in arrays.values()):
      raise ValueError(f"{path}: non-finite motion data")
    return ReferenceClip(
      path.stem,
      *(arrays[key] for key in MOTION_FIELDS),
      z["joint_names"].tolist(),
      z["body_names"].tolist(),
      fps,
    ).to(device)


class PrimitiveLibrary:
  """Named short tactical segments extracted from the RoboStriker corpus."""

  def __init__(self, root: str | Path, specs: list[PrimitiveSpec], device: str | torch.device):
    self.root = Path(root)
    self.device = torch.device(device)
    self.specs = {x.name: x for x in specs}
    self._clips: dict[str, ReferenceClip] = {}
    self.primitives: dict[str, ReferenceClip] = {}
    for spec in specs:
      source = self._load(spec.clip)
      primitive = source.slice(spec.start_frame, spec.end_frame, spec.name)
      if primitive.frames < 10:
        raise ValueError(f"primitive {spec.name} too short: {primitive.frames}")
      self.primitives[spec.name] = primitive

  def _load(self, clip: str) -> ReferenceClip:
    if clip not in self._clips:
      self._clips[clip] = load_motion_clip(self.root / f"{clip}.npz", self.device)
    return self._clips[clip]

  def get(self, name: str) -> ReferenceClip:
    if name not in self.primitives:
      raise KeyError(f"unknown primitive {name!r}; have {sorted(self.primitives)}")
    return self.primitives[name]


def load_primitive_specs(path: str | Path) -> list[PrimitiveSpec]:
  import yaml

  data = yaml.safe_load(Path(path).read_text())
  result = []
  for row in data["primitives"]:
    result.append(
      PrimitiveSpec(
        name=row["name"],
        clip=row["clip"],
        start_frame=int(row["start_frame"]),
        end_frame=int(row["end_frame"]),
        kind=row["kind"],
      )
    )
  return result
