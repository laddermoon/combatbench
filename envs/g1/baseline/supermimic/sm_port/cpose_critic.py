"""CPose-input critic for weakly supervised CPose-only tracking."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.tasks.supermimic.config.morphology import RobotLayout, state_layout
from src.tasks.supermimic.models.execution import run_mlp
from src.tasks.supermimic.models.policy import RunningNorm, mlp
from src.tasks.supermimic.mdp.state import quat_apply, quat_mul, quat_normalize, yaw_quat, quat_conjugate

from .cpose import CPOSE_DIM


class CPoseMotionCritic(nn.Module):
  """Value critic using physical state + CPoseClip intent + physics context.

  Unlike MotionCritic, no dense reference features are consumed. Physical
  orientation/velocity are expressed in the robot's current pelvis-yaw frame,
  so the input is reference-free and available for external CPose-only data.
  """

  physical_dim = 69  # height(1)+quat(4)+q(29)+linvel(3)+angvel(3)+qd(29)

  def __init__(
    self,
    default_q: Tensor,
    hidden_dims: tuple[int, ...] = (256, 128),
    amp: str = "none",
    *,
    input_normalization: bool = False,
    cpose_input_mean: Tensor | None = None,
    cpose_input_std: Tensor | None = None,
  ):
    super().__init__()
    self.hidden_dims = tuple(hidden_dims)
    self.amp = amp
    self.input_normalization = input_normalization
    layout = RobotLayout(default_q.numel())
    input_dim = self.physical_dim + CPOSE_DIM + layout.context_dim
    self.input_norm = RunningNorm(input_dim) if input_normalization else nn.Identity()
    self.value = mlp(input_dim, self.hidden_dims, 1)
    self.register_buffer("default_q", default_q.detach().clone().float())
    self.register_buffer(
      "context_scale",
      torch.tensor([1.0] + [0.01] * layout.num_joints + [0.025, 0.05, 0.05]),
    )
    if cpose_input_mean is None:
      cpose_input_mean = torch.zeros(CPOSE_DIM)
    if cpose_input_std is None:
      cpose_input_std = torch.ones(CPOSE_DIM)
    self.register_buffer("cpose_input_mean", cpose_input_mean.detach().clone().float())
    self.register_buffer(
      "cpose_input_std", cpose_input_std.detach().clone().float().clamp_min(1e-6)
    )

  def physical_features(self, state: Tensor) -> Tensor:
    layout = state_layout(state)
    root_quat = quat_normalize(state[..., 3:7])
    inverse_yaw = quat_conjugate(yaw_quat(root_quat))
    quaternion = quat_normalize(quat_mul(inverse_yaw, root_quat))
    quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
    return torch.cat(
      (
        state[..., 2:3] / 0.3,
        quaternion,
        (state[..., layout.q] - self.default_q) / 0.3,
        quat_apply(inverse_yaw, state[..., layout.v]),
        quat_apply(inverse_yaw, state[..., layout.w]) / 3.14,
        state[..., layout.qd] / 5,
      ),
      -1,
    )

  def features(self, state: Tensor, cpose_goal: Tensor, context: Tensor) -> Tensor:
    if cpose_goal.shape[-1] != CPOSE_DIM:
      raise ValueError(f"Expected flattened CPose goal width {CPOSE_DIM}")
    cpose = (cpose_goal - self.cpose_input_mean) / self.cpose_input_std
    return torch.cat(
      (self.physical_features(state), cpose, context / self.context_scale), -1
    )

  def forward(self, state: Tensor, cpose_goal: Tensor, context: Tensor) -> Tensor:
    return self.forward_features(self.features(state, cpose_goal, context)).squeeze(-1)

  def forward_features(self, features: Tensor) -> Tensor:
    return run_mlp(self.value, self.input_norm(features), self.amp)

  @torch.no_grad()
  def update_normalization(self, features: Tensor) -> None:
    if self.input_normalization:
      self.input_norm.update(features)
