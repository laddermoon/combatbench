"""Deploy-time loader for Stage3 latent-residual combat checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from mjlab_robostriker.combat_policy import RoboStrikerCombatPolicy
from mjlab_robostriker.stage2.models import UpdatingEmpiricalNormalization
from mjlab_robostriker.stage3.models import LatentResidualActorCritic


def _resolve_checkpoint_path(path_value: str) -> str:
  path = Path(path_value)
  if path.exists():
    return str(path)
  # Older smoke checkpoints may store paths relative to envs/g1.
  g1_root = Path(__file__).resolve().parents[2]
  candidate = g1_root / path_value
  if candidate.exists():
    return str(candidate)
  raise FileNotFoundError(f"Stage2 checkpoint recorded in Stage3 checkpoint does not exist: {path_value}")


class Stage3LatentResidual:
  """Deterministic high-level actor mapping raw obs152 to latent residual dz."""

  def __init__(self, stage3_checkpoint: str | Path, *, device: str = "cpu", record_trace: bool = True) -> None:
    self.stage3_checkpoint = str(stage3_checkpoint)
    self.device = torch.device(device)
    self.record_trace = record_trace
    ckpt = torch.load(self.stage3_checkpoint, map_location="cpu", weights_only=False)
    dims = ckpt["dims"]
    if dims["actor_obs"] != 152 or dims["latent"] != 32:
      raise ValueError(f"unsupported Stage3 checkpoint dims: {dims}")
    self.stage2_checkpoint = _resolve_checkpoint_path(ckpt["stage2_checkpoint"])
    self.train_side = ckpt.get("train_side", "robot_a")
    self.latent_dim = int(dims["latent"])

    self.model = LatentResidualActorCritic(
      num_actor_obs=dims["actor_obs"],
      num_critic_obs=dims["critic_obs"],
      latent_dim=dims["latent"],
    ).to(self.device)
    self.model.load_state_dict(ckpt["model_state_dict"])
    self.model.eval()
    for p in self.model.parameters():
      p.requires_grad_(False)

    self.actor_norm = UpdatingEmpiricalNormalization(dims["actor_obs"]).to(self.device)
    self.actor_norm.load_state_dict(ckpt["actor_obs_normalizer_state_dict"])
    self.actor_norm.eval()
    self.last_dz: np.ndarray | None = None
    self.trace: list[dict[str, float]] = []

  def reset(self) -> None:
    self.last_dz = None
    self.trace = []

  @torch.no_grad()
  def __call__(self, obs152: Any) -> np.ndarray:
    obs = torch.as_tensor(np.asarray(obs152), dtype=torch.float32, device=self.device).reshape(1, -1)
    if obs.shape[-1] != 152:
      raise ValueError(f"expected obs152 final dim 152, got {tuple(obs.shape)}")
    dz = self.model.act_inference(self.actor_norm(obs)).squeeze(0)
    out = dz.detach().cpu().numpy().astype(np.float32)
    if out.shape != (self.latent_dim,) or not np.isfinite(out).all():
      raise RuntimeError(f"invalid Stage3 latent residual shape/values: {out.shape}")
    self.last_dz = out
    if self.record_trace:
      self.trace.append(
        {
          "dz_l2": float(np.linalg.norm(out)),
          "dz_mean_abs": float(np.abs(out).mean()),
          "dz_max_abs": float(np.abs(out).max()),
        }
      )
    return out

  def trace_dict(self) -> dict[str, list[float]]:
    keys = ("dz_l2", "dz_mean_abs", "dz_max_abs")
    return {k: [x[k] for x in self.trace] for k in keys}


def load_stage3_combat_policy(
  stage3_checkpoint: str | Path,
  *,
  device: str = "cpu",
  record_trace: bool = True,
) -> tuple[RoboStrikerCombatPolicy, Stage3LatentResidual]:
  """Create the deployable 152->29 hierarchical policy from a Stage3 checkpoint."""
  residual = Stage3LatentResidual(stage3_checkpoint, device=device, record_trace=record_trace)
  policy = RoboStrikerCombatPolicy(
    residual.stage2_checkpoint,
    device=device,
    latent_residual_fn=residual,
    record_trace=record_trace,
  )
  return policy, residual
