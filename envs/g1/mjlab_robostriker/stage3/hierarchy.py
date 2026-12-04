"""Vectorized frozen Stage2 prior/decoder hierarchy and warmup opponents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mjlab_robostriker.combat_policy import COMBAT_ACTION_DIM, DECODER_OBS_DIM, DECODER_OBS_SLICES
from mjlab_robostriker.stage2.models import StudentTeacherStage2Latent, UpdatingEmpiricalNormalization
from mjlab_robostriker.stage3.models import LatentResidualActorCritic


def extract_decoder_observation_batch(obs152: torch.Tensor) -> torch.Tensor:
  """Vectorized torch version of the frozen 152 -> Stage2 90 extraction."""
  if obs152.ndim != 2 or obs152.shape[-1] != 152:
    raise ValueError(f"expected obs152 shape (num_envs,152), got {tuple(obs152.shape)}")
  return torch.cat([obs152[:, s] for s in DECODER_OBS_SLICES], dim=-1).contiguous()


class FrozenStage2LowLevel:
  """Batched frozen Stage2 prior/decoder controller with per-env prior history.

  Histories are stored oldest-to-newest. Reset backfills every slot with the
  current frame, matching MJLab's history semantics and the single-env combat
  bridge validated in the previous step.
  """

  def __init__(
    self,
    stage2_checkpoint: str | Path,
    *,
    num_envs: int,
    device: str,
    prior_base_mode: str = "raw",
    residual_scale: float = 1.0,
  ) -> None:
    if prior_base_mode not in {"raw", "unit"}:
      raise ValueError(f"unknown prior_base_mode {prior_base_mode!r}")
    self.prior_base_mode = prior_base_mode
    self.residual_scale = float(residual_scale)
    self.stage2_checkpoint = str(stage2_checkpoint)
    self.device = torch.device(device)
    self.num_envs = int(num_envs)

    ckpt = torch.load(self.stage2_checkpoint, map_location="cpu", weights_only=False)
    dims = ckpt["dims"]
    if dims["student_obs"] != DECODER_OBS_DIM or dims["prior_obs"] != DECODER_OBS_DIM:
      raise ValueError(f"Stage2 checkpoint dims do not match combat adapter: {dims}")
    if dims["actions"] != COMBAT_ACTION_DIM:
      raise ValueError(f"Stage2 checkpoint action dim is not 29: {dims}")
    self.dims = dict(dims)
    self.history_length = int(dims["prior_history_length"])
    self.latent_dim = int(dims["latent"])

    self.model = StudentTeacherStage2Latent(
      num_student_obs=dims["student_obs"],
      num_teacher_obs=dims["teacher_obs"],
      num_encoder_obs=dims["encoder_obs"],
      num_prior_obs=dims["prior_obs"] * self.history_length,
      num_actions=dims["actions"],
      latent_dim=self.latent_dim,
    ).to(self.device)
    self.model.load_state_dict(ckpt["model_state_dict"])
    self.model.eval()
    for param in self.model.parameters():
      param.requires_grad_(False)

    self.student_norm = UpdatingEmpiricalNormalization(dims["student_obs"]).to(self.device)
    self.prior_norm = UpdatingEmpiricalNormalization(dims["prior_obs"] * self.history_length).to(self.device)
    self.student_norm.load_state_dict(ckpt["obs_norm_state_dict"])
    self.prior_norm.load_state_dict(ckpt["prior_obs_norm_state_dict"])
    self.student_norm.eval()
    self.prior_norm.eval()
    for module in (self.student_norm, self.prior_norm):
      for param in module.parameters(recurse=True):
        param.requires_grad_(False)

    self.history = torch.zeros(
      self.num_envs,
      self.history_length,
      DECODER_OBS_DIM,
      device=self.device,
      dtype=torch.float32,
    )
    # False means the current frame is already represented by reset backfill and
    # must not be duplicated on the next policy invocation.
    self._needs_append = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

  @torch.no_grad()
  def reset_history(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    frame = frame.detach().to(self.device, dtype=torch.float32)
    if env_ids is None:
      self.history.copy_(frame.unsqueeze(1).expand(-1, self.history_length, -1))
      self._needs_append.fill_(False)
      return
    env_ids = env_ids.to(self.device, dtype=torch.long).reshape(-1)
    if env_ids.numel() == 0:
      return
    self.history[env_ids] = frame[env_ids].unsqueeze(1).expand(-1, self.history_length, -1)
    self._needs_append[env_ids] = False

  @torch.no_grad()
  def update_history(self, frame: torch.Tensor) -> torch.Tensor:
    """Append current frame where needed and return flattened normalized prior input."""
    frame = frame.detach().to(self.device, dtype=torch.float32)
    if bool(self._needs_append.any().item()):
      rolled = torch.roll(self.history, shifts=-1, dims=1)
      rolled[:, -1] = frame
      mask = self._needs_append[:, None, None]
      # Copy back in-place rather than rebinding the buffer. Rebinding inside
      # torch.inference_mode would permanently turn the history into an inference
      # tensor and later manual resets outside inference mode would fail.
      self.history.copy_(torch.where(mask, rolled, self.history))
    # For reset envs this is the same frame already backfilled; for continuing
    # envs it was already written into the rolled history. Keeping this line
    # makes the invariant explicit and protects against accidental aliasing.
    self.history[:, -1] = frame
    self._needs_append.fill_(True)
    flat = self.history.reshape(self.num_envs, -1)
    return self.prior_norm(flat)

  @torch.no_grad()
  def compute_action(
    self,
    obs152: torch.Tensor,
    latent_residual: torch.Tensor,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute raw 29-dim joint actions from a batch of combat observations."""
    frame = extract_decoder_observation_batch(obs152)
    prior_obs_norm = self.update_history(frame)
    decoder_obs_norm = self.student_norm(frame)

    latent_residual = latent_residual.detach().to(self.device, dtype=torch.float32)
    if latent_residual.shape != (self.num_envs, self.latent_dim):
      raise ValueError(
        f"latent residual shape must be {(self.num_envs, self.latent_dim)}, got {tuple(latent_residual.shape)}"
      )
    prior_out = self.model.prior(prior_obs_norm)
    z_prior, _ = torch.chunk(prior_out, 2, dim=-1)
    z_base = F.normalize(z_prior, dim=-1) if self.prior_base_mode == "unit" else z_prior
    z = z_base + self.residual_scale * latent_residual
    if self.model.normalize_z:
      z = F.normalize(z, dim=-1)
    joint_action = self.model.act_inference(torch.cat([decoder_obs_norm, z], dim=-1))
    if joint_action.shape != (self.num_envs, COMBAT_ACTION_DIM):
      raise RuntimeError(f"joint action shape {tuple(joint_action.shape)} is incorrect")
    if not bool(torch.isfinite(joint_action).all().item()):
      raise RuntimeError("frozen low-level decoder produced non-finite action")
    info = {
      "decoder_obs": decoder_obs_norm,
      "prior_obs": prior_obs_norm,
      "z_prior": z_prior,
      "z_input": z,
    }
    return joint_action, info


class ZeroVectorOpponent:
  def __init__(self, num_envs: int, device: str) -> None:
    self.num_envs = num_envs
    self.device = torch.device(device)

  def reset(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    del frame, env_ids

  def act(self, obs152: torch.Tensor) -> torch.Tensor:
    del obs152
    return torch.zeros(self.num_envs, COMBAT_ACTION_DIM, device=self.device)


class RandomVectorOpponent:
  def __init__(self, num_envs: int, device: str, low: float = -0.2, high: float = 0.2, seed: int = 0) -> None:
    self.num_envs = num_envs
    self.device = torch.device(device)
    self.low = float(low)
    self.high = float(high)
    self.generator = torch.Generator(device=self.device)
    self.generator.manual_seed(seed)

  def reset(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    del frame, env_ids

  def act(self, obs152: torch.Tensor) -> torch.Tensor:
    del obs152
    return torch.rand(
      self.num_envs,
      COMBAT_ACTION_DIM,
      device=self.device,
      generator=self.generator,
    ) * (self.high - self.low) + self.low


class AutopilotVectorOpponent:
  """Frozen Stage2 prior-mean autopilot opponent."""

  def __init__(self, stage2_checkpoint: str | Path, num_envs: int, device: str, prior_base_mode: str = "raw", residual_scale: float = 1.0) -> None:
    self.lowlevel = FrozenStage2LowLevel(stage2_checkpoint, num_envs=num_envs, device=device, prior_base_mode=prior_base_mode, residual_scale=residual_scale)

  def reset(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    self.lowlevel.reset_history(frame, env_ids)

  def act(self, obs152: torch.Tensor) -> torch.Tensor:
    zero_dz = torch.zeros(
      self.lowlevel.num_envs,
      self.lowlevel.latent_dim,
      device=self.lowlevel.device,
    )
    action, _ = self.lowlevel.compute_action(obs152, zero_dz)
    return action


class SelfPlayVectorOpponent:
  """Frozen Stage3 latent-residual opponent with periodically synced ego weights.

  The opponent is deterministic at deployment time: it uses the frozen actor mean
  residual, then the same frozen Stage2 prior/decoder low-level as the ego agent.
  This matches the effective upstream self-play behavior, where the ego policy is
  periodically copied to the opponent while training continues for the ego side.
  """

  def __init__(
    self,
    stage2_checkpoint: str | Path,
    warmup_checkpoint: str | Path,
    *,
    num_envs: int,
    device: str,
    prior_base_mode: str = "raw",
    residual_scale: float = 1.0,
  ) -> None:
    self.lowlevel = FrozenStage2LowLevel(stage2_checkpoint, num_envs=num_envs, device=device, prior_base_mode=prior_base_mode, residual_scale=residual_scale)
    self.device = torch.device(device)
    self.num_envs = int(num_envs)
    self.warmup_checkpoint = str(warmup_checkpoint)

    ckpt = torch.load(self.warmup_checkpoint, map_location="cpu", weights_only=False)
    dims = ckpt["dims"]
    if dims["actor_obs"] != 152 or dims["latent"] != self.lowlevel.latent_dim:
      raise ValueError(f"Stage3 warmup checkpoint dims do not match combat adapter: {dims}")
    self.latent_dim = int(dims["latent"])
    self.model = LatentResidualActorCritic(
      num_actor_obs=dims["actor_obs"],
      num_critic_obs=dims["critic_obs"],
      latent_dim=dims["latent"],
    ).to(self.device)
    self.actor_norm = UpdatingEmpiricalNormalization(dims["actor_obs"]).to(self.device)
    self.load_checkpoint(ckpt)

  def load_checkpoint(self, ckpt: dict) -> None:
    self.model.load_state_dict(ckpt["model_state_dict"])
    self.actor_norm.load_state_dict(ckpt["actor_obs_normalizer_state_dict"])
    self.model.eval()
    self.actor_norm.eval()
    for param in self.model.parameters():
      param.requires_grad_(False)
    for param in self.actor_norm.parameters(recurse=True):
      param.requires_grad_(False)

  def sync_from(self, model: LatentResidualActorCritic, actor_norm: UpdatingEmpiricalNormalization) -> None:
    """Copy the current trainable ego actor and observation normalizer."""
    self.model.load_state_dict(model.state_dict())
    self.actor_norm.load_state_dict(actor_norm.state_dict())
    self.model.eval()
    self.actor_norm.eval()
    for param in self.model.parameters():
      param.requires_grad_(False)

  def reset(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    self.lowlevel.reset_history(frame, env_ids)

  def act(self, obs152: torch.Tensor) -> torch.Tensor:
    obs152 = obs152.detach().to(self.device, dtype=torch.float32)
    actor_obs = self.actor_norm(obs152)
    latent_residual = self.model.act_inference(actor_obs)
    action, _ = self.lowlevel.compute_action(obs152, latent_residual)
    return action


def make_vector_opponent(
  mode: str,
  *,
  num_envs: int,
  device: str,
  stage2_checkpoint: str | Path,
  seed: int = 0,
  warmup_checkpoint: str | Path | None = None,
  prior_base_mode: str = "raw",
  residual_scale: float = 1.0,
) -> Any:
  if mode == "zero":
    return ZeroVectorOpponent(num_envs, device)
  if mode == "random":
    return RandomVectorOpponent(num_envs, device, seed=seed)
  if mode == "autopilot":
    return AutopilotVectorOpponent(stage2_checkpoint, num_envs, device, prior_base_mode=prior_base_mode, residual_scale=residual_scale)
  if mode == "selfplay":
    if warmup_checkpoint is None:
      raise ValueError("warmup_checkpoint is required for selfplay opponent")
    return SelfPlayVectorOpponent(stage2_checkpoint, warmup_checkpoint, num_envs=num_envs, device=device, prior_base_mode=prior_base_mode, residual_scale=residual_scale)
  raise ValueError(f"unknown vector opponent mode {mode!r}")
