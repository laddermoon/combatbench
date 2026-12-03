"""Deployable RoboStriker hierarchical policy adapter for G1 combat.

The combat environment freezes the external policy interface as ``152 -> 29``.
This module keeps that contract while internally reconstructing the Stage2
prior/decoder inputs from the frozen actor observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mjlab_robostriker.stage2.models import StudentTeacherStage2Latent, UpdatingEmpiricalNormalization

COMBAT_ACTOR_OBS_DIM = 152
COMBAT_ACTION_DIM = 29
DECODER_OBS_DIM = 90
AMP_OBS_DIM = 61

# Stage2 decoder/prior single-frame layout:
# base_ang_vel(3) + joint_pos_rel(29) + joint_vel(29) + last_action(29).
DECODER_OBS_SLICES = (slice(3, 6), slice(9, 38), slice(38, 67), slice(67, 96))
# AMP single-frame layout:
# base_ang_vel(3) + joint_pos_rel(29) + joint_vel(29).
AMP_OBS_SLICES = DECODER_OBS_SLICES[:3]


def _as_observation_array(observation: Any) -> np.ndarray:
  if isinstance(observation, torch.Tensor):
    arr = observation.detach().cpu().numpy()
  else:
    arr = np.asarray(observation)
  arr = arr.astype(np.float32, copy=False).reshape(-1)
  if arr.shape != (COMBAT_ACTOR_OBS_DIM,):
    raise ValueError(f"Expected combat actor observation shape (152,), got {arr.shape}")
  if not np.isfinite(arr).all():
    raise ValueError("Combat actor observation contains NaN or Inf")
  return arr


def extract_decoder_observation(observation: Any) -> np.ndarray:
  """Extract the Stage2 90-dim decoder/prior frame from frozen combat obs v1."""
  obs = _as_observation_array(observation)
  out = np.concatenate([obs[s] for s in DECODER_OBS_SLICES], axis=0).astype(np.float32)
  if out.shape != (DECODER_OBS_DIM,):
    raise RuntimeError(f"decoder observation dim {out.shape} != ({DECODER_OBS_DIM},)")
  return out


def extract_amp_observation(observation: Any) -> np.ndarray:
  """Extract the 61-dim single-frame AMP observation from combat obs v1."""
  obs = _as_observation_array(observation)
  out = np.concatenate([obs[s] for s in AMP_OBS_SLICES], axis=0).astype(np.float32)
  if out.shape != (AMP_OBS_DIM,):
    raise RuntimeError(f"AMP observation dim {out.shape} != ({AMP_OBS_DIM},)")
  return out


@dataclass
class PolicyStepInfo:
  z_norm: float
  z_mean_abs: float
  action_min: float
  action_max: float
  action_mean: float
  action_l2: float


class RoboStrikerCombatPolicy:
  """Stateful 152->29 policy wrapping a Stage2 prior/decoder checkpoint.

  With the default zero latent residual, this is a deployable autopilot smoke
  test: ``z`` is exactly the prior mean, normalized, and no high-level combat
  policy is applied. Later Stage3 policies can reuse the same wrapper and add
  a learned latent residual.
  """

  def __init__(
    self,
    stage2_checkpoint: str | Path,
    *,
    device: str = "cpu",
    latent_residual_fn: Any | None = None,
    record_trace: bool = True,
  ) -> None:
    self.stage2_checkpoint = str(stage2_checkpoint)
    self.device = torch.device(device)
    self.latent_residual_fn = latent_residual_fn
    self.record_trace = record_trace

    ckpt = torch.load(self.stage2_checkpoint, map_location="cpu", weights_only=False)
    dims = ckpt["dims"]
    if dims["student_obs"] != DECODER_OBS_DIM or dims["prior_obs"] != DECODER_OBS_DIM:
      raise ValueError(f"Stage2 checkpoint dims do not match combat adapter: {dims}")
    if dims["actions"] != COMBAT_ACTION_DIM:
      raise ValueError(f"Stage2 checkpoint action dim is not 29: {dims}")
    self.dims = dict(dims)
    self.prior_history_length = int(dims["prior_history_length"])
    self.latent_dim = int(dims["latent"])

    self.model = StudentTeacherStage2Latent(
      num_student_obs=dims["student_obs"],
      num_teacher_obs=dims["teacher_obs"],
      num_encoder_obs=dims["encoder_obs"],
      num_prior_obs=dims["prior_obs"] * self.prior_history_length,
      num_actions=dims["actions"],
      latent_dim=self.latent_dim,
    ).to(self.device)
    self.model.load_state_dict(ckpt["model_state_dict"])
    self.model.eval()

    self.student_norm = UpdatingEmpiricalNormalization(dims["student_obs"]).to(self.device)
    self.prior_norm = UpdatingEmpiricalNormalization(
      dims["prior_obs"] * self.prior_history_length
    ).to(self.device)
    self.student_norm.load_state_dict(ckpt["obs_norm_state_dict"])
    self.prior_norm.load_state_dict(ckpt["prior_obs_norm_state_dict"])
    self.student_norm.eval()
    self.prior_norm.eval()

    self._decoder_history: list[np.ndarray] = []
    self.step_count = 0
    self.trace: list[PolicyStepInfo] = []
    self.last_info: PolicyStepInfo | None = None

  def reset(self, seed: int | None = None) -> None:
    del seed
    self._decoder_history = []
    self.step_count = 0
    self.trace = []
    self.last_info = None

  def _update_history(self, frame: np.ndarray) -> np.ndarray:
    """Update and flatten oldest-to-newest history, matching MJLab reset backfill."""
    frame = frame.astype(np.float32, copy=True)
    if not self._decoder_history:
      self._decoder_history = [frame.copy() for _ in range(self.prior_history_length)]
    else:
      self._decoder_history.append(frame)
      self._decoder_history = self._decoder_history[-self.prior_history_length :]
    return np.concatenate(self._decoder_history, axis=0).astype(np.float32)

  def _latent_residual(self, obs152: np.ndarray) -> np.ndarray:
    if self.latent_residual_fn is None:
      return np.zeros(self.latent_dim, dtype=np.float32)
    dz = self.latent_residual_fn(obs152)
    if isinstance(dz, torch.Tensor):
      dz = dz.detach().cpu().numpy()
    dz = np.asarray(dz, dtype=np.float32).reshape(-1)
    if dz.shape != (self.latent_dim,):
      raise ValueError(f"latent residual shape must be ({self.latent_dim},), got {dz.shape}")
    if not np.isfinite(dz).all():
      raise ValueError("latent residual contains NaN or Inf")
    return dz

  @torch.no_grad()
  def act(self, observation: Any) -> np.ndarray:
    obs152 = _as_observation_array(observation)
    decoder_frame = extract_decoder_observation(obs152)
    prior_flat = self._update_history(decoder_frame)

    student_t = torch.from_numpy(decoder_frame).unsqueeze(0).to(self.device)
    prior_t = torch.from_numpy(prior_flat).unsqueeze(0).to(self.device)
    student = self.student_norm(student_t)
    prior = self.prior_norm(prior_t)

    prior_out = self.model.prior(prior)
    z_prior, _ = torch.chunk(prior_out, 2, dim=-1)
    dz = torch.from_numpy(self._latent_residual(obs152)).unsqueeze(0).to(self.device)
    z = z_prior + dz
    if self.model.normalize_z:
      z = F.normalize(z, dim=-1)

    action_t = self.model.act_inference(torch.cat([student, z], dim=-1)).squeeze(0)
    action = action_t.detach().cpu().numpy().astype(np.float32)
    if action.shape != (COMBAT_ACTION_DIM,):
      raise RuntimeError(f"combat action shape {action.shape} != ({COMBAT_ACTION_DIM},)")
    if not np.isfinite(action).all():
      raise RuntimeError("RoboStriker combat policy produced non-finite action")

    info = PolicyStepInfo(
      z_norm=float(torch.linalg.vector_norm(z, dim=-1).mean().item()),
      z_mean_abs=float(z.abs().mean().item()),
      action_min=float(action.min()),
      action_max=float(action.max()),
      action_mean=float(action.mean()),
      action_l2=float(np.linalg.norm(action)),
    )
    self.last_info = info
    if self.record_trace:
      self.trace.append(info)
    self.step_count += 1
    return action

  def trace_dict(self) -> dict[str, list[float]]:
    return {
      "z_norm": [x.z_norm for x in self.trace],
      "z_mean_abs": [x.z_mean_abs for x in self.trace],
      "action_min": [x.action_min for x in self.trace],
      "action_max": [x.action_max for x in self.trace],
      "action_mean": [x.action_mean for x in self.trace],
      "action_l2": [x.action_l2 for x in self.trace],
    }
