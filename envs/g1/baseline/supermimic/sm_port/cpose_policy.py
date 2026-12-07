"""CPose-input actor sharing the dense SuperMimic decoder latent space."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.tasks.supermimic.models.execution import run_mlp
from src.tasks.supermimic.models.policy import MotionActor, mlp

from .cpose import (
  CPOSE_DIM,
  CPOSE_FRAME_DIM,
  CPOSE_WINDOW_LENGTH,
  SUPERMIMIC_TRACKED_BODY_NAMES,
  cpose_features,
  flatten_cpose_clip,
)


class CPoseEncoder(nn.Module):
  """Pure intent-channel encoder: flattened CPoseClip -> shared 32-d latent."""

  def __init__(
    self,
    input_mean: Tensor | None = None,
    input_std: Tensor | None = None,
    *,
    hidden_dims=(512, 512, 256),
    amp="none",
  ):
    super().__init__()
    self.amp = amp
    if input_mean is None:
      input_mean = torch.zeros(CPOSE_DIM)
    if input_std is None:
      input_std = torch.ones(CPOSE_DIM)
    self.register_buffer("input_mean", input_mean.detach().clone().float())
    self.register_buffer("input_std", input_std.detach().clone().float().clamp_min(1e-6))
    self.network = mlp(CPOSE_DIM, tuple(hidden_dims), 32)

  def forward(self, cpose_clip: Tensor) -> Tensor:
    if cpose_clip.shape[-2:] == (CPOSE_WINDOW_LENGTH, CPOSE_FRAME_DIM):
      cpose_clip = flatten_cpose_clip(cpose_clip)
    if cpose_clip.shape[-1] != CPOSE_DIM:
      raise ValueError(f"Expected CPoseClip width {CPOSE_DIM}, got {cpose_clip.shape}")
    features = (cpose_clip - self.input_mean) / self.input_std
    return run_mlp(self.network, features, self.amp).tanh()


class CPoseMotionActor(MotionActor):
  """MotionActor whose control forward path consumes CPose instead of dense goals.

  The dense encoder/decoder structure and checkpoint keys remain intact. The
  dense encoder is retained as the frozen latent-BC teacher; the CPose encoder
  is the trainable replacement interface. ``forward_features(history, goal)``
  expects a flattened CPose goal, while ``forward(history, reference)`` accepts
  the same reference dict as MotionActor, which keeps eval/env code unchanged.
  """

  def __init__(
    self,
    *args,
    cpose_input_mean: Tensor | None = None,
    cpose_input_std: Tensor | None = None,
    cpose_body_names=SUPERMIMIC_TRACKED_BODY_NAMES,
    **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self.cpose_body_names = tuple(cpose_body_names)
    self.cpose_encoder = CPoseEncoder(
      cpose_input_mean,
      cpose_input_std,
      amp=self.amp,
    )
    # Bootstrap collection can use the dense teacher before the randomly
    # initialized CPose interface has completed latent-BC warmup. Imagination
    # bypasses this flag because it calls forward_features with explicit CPose
    # goals after warmup.
    self.use_dense_teacher = False

  def cpose_from_reference(self, future_reference: dict[str, Tensor]) -> Tensor:
    return flatten_cpose_clip(
      cpose_features(future_reference, body_names=self.cpose_body_names)
    )

  def encode_cpose(self, cpose_clip: Tensor) -> Tensor:
    return self.cpose_encoder(cpose_clip)

  def forward_features(self, history: Tensor, cpose_goal: Tensor) -> Tensor:
    return self.decode(history, self.encode_cpose(cpose_goal))

  def forward_dense_features(self, history: Tensor, dense_goal: Tensor) -> Tensor:
    return super().forward_features(history, dense_goal)

  def forward(self, history: Tensor, future_reference: dict[str, Tensor]) -> Tensor:
    if self.use_dense_teacher:
      dense_goal = self.reference_features(future_reference, self.default_q)
      return self.forward_dense_features(history, dense_goal)
    return self.forward_features(history, self.cpose_from_reference(future_reference))
