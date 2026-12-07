from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from ..paths import HOLO_ROOT, HOLO_WEIGHTS
from ..quaternion import wxyz_to_xyzw
from .base import ControllerState


class HoloMotionController:
  """C1: MotionChallenge HoloMotion v2.0.0 dense WholeBody-14 tracker.

  The adapter uses the MotionChallenge tensor inference path unchanged. Its
  native output is a PD joint target plus feedforward/gain fields. Per the PoC
  admission rule, only the joint target is consumed here and mapped through
  CombatBench's fixed executor semantics:
  `raw_action = (joint_target - combat_default) / combat_scale`.
  """

  def __init__(
    self,
    device: str,
    joint_names: tuple[str, ...],
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    name: str = "C1-holomotion-v2.0.0",
    converted_cache: str | Path | None = None,
  ):
    self.name = name
    self.device = torch.device(device)
    if not HOLO_ROOT.is_dir():
      raise FileNotFoundError(f"MotionChallenge adapter missing: {HOLO_ROOT}")
    if not HOLO_WEIGHTS.is_file():
      raise FileNotFoundError(f"HoloMotion ONNX missing: {HOLO_WEIGHTS}; run scripts/bootstrap_external.sh")
    for path in (str(HOLO_ROOT), str(HOLO_ROOT / "MotionChallenge-Core" / "src")):
      if path not in sys.path:
        sys.path.insert(0, path)
    import json

    from holo_torch import convert
    from tensor_adapter import TensorHoloMotion

    runtime = json.loads((HOLO_ROOT / "runtime.mjwarp.json").read_text())
    cache = Path(converted_cache) if converted_cache else HOLO_ROOT / "cache" / "converted"
    if not (cache / "weights.safetensors").is_file() or not (cache / "graph.json").is_file():
      cache.mkdir(parents=True, exist_ok=True)
      convert(HOLO_WEIGHTS, cache, runtime["weights_sha256"])
    self.inner = TensorHoloMotion(HOLO_ROOT, runtime, list(joint_names), 1, str(self.device), cache)
    self.action_offset = action_offset.detach().clone().reshape(1, 29).to(self.device)
    self.action_scale = action_scale.detach().clone().reshape(1, 29).to(self.device)
    if not torch.isfinite(self.action_offset).all() or not torch.isfinite(self.action_scale).all():
      raise ValueError("action offset/scale must be finite")
    if (self.action_scale == 0).any():
      raise ValueError("action scale contains zero")
    self.inner.reset(torch.arange(1, device=self.device))

  def reset(self) -> None:
    self.inner.reset(torch.arange(1, device=self.device))

  @torch.no_grad()
  def act(self, state: ControllerState, future_reference: dict[str, torch.Tensor]) -> torch.Tensor:
    ref6 = {}
    for key in (
      "joint_pos",
      "joint_vel",
      "body_pos_w",
      "body_quat_w",
      "body_lin_vel_w",
      "body_ang_vel_w",
    ):
      if future_reference[key].shape[0] < 6:
        raise ValueError(f"future_reference[{key}] needs at least 6 frames")
      ref6[key] = future_reference[key][:6].unsqueeze(0).to(self.device)
    sim_state = SimpleNamespace(
      joint_position_rad=state.joint_pos.to(self.device),
      joint_velocity_rad_s=state.joint_vel.to(self.device),
      root_orientation_xyzw=wxyz_to_xyzw(state.root_quat_w).to(self.device),
      root_angular_velocity_world_rad_s=state.root_ang_vel_w.to(self.device),
    )
    reference = SimpleNamespace(
      root_orientation_xyzw=wxyz_to_xyzw(ref6["body_quat_w"][:, :, 0, :]),
      root_position_world_m=ref6["body_pos_w"][:, :, 0, :],
      joint_position_rad=ref6["joint_pos"],
      root_linear_velocity_world_m_s=ref6["body_lin_vel_w"][:, :, 0, :],
      root_angular_velocity_world_rad_s=ref6["body_ang_vel_w"][:, :, 0, :],
    )
    command = self.inner.act(sim_state, reference)
    if command.shape != (1, 5, 29) or not torch.isfinite(command).all():
      raise RuntimeError(f"HoloMotion returned invalid command shape/values: {tuple(command.shape)}")
    target = command[:, 0, :].float()
    raw = (target - self.action_offset) / self.action_scale
    if raw.shape != (1, 29) or not torch.isfinite(raw).all():
      raise RuntimeError("HoloMotion target to raw-action conversion failed")
    return raw
