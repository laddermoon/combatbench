from __future__ import annotations

import sys
from pathlib import Path

import torch

from ..paths import SUPERMIMIC_ROOT, SUPERMIMIC_VENDOR
from ..quaternion import quat_apply, quat_conjugate, quat_mul, quat_normalize
from .base import ControllerState


def _motion_anchor_ori_b(robot_anchor_quat: torch.Tensor, motion_anchor_quat: torch.Tensor) -> torch.Tensor:
  rotation = quat_normalize(quat_mul(quat_conjugate(robot_anchor_quat), motion_anchor_quat))
  x_axis = quat_apply(rotation, rotation.new_tensor([1.0, 0.0, 0.0]))
  y_axis = quat_apply(rotation, rotation.new_tensor([0.0, 1.0, 0.0]))
  return torch.stack((x_axis, y_axis), dim=-1).flatten(-2)


class SuperMimicController:
  """C0: CombatBench SuperMimic tracker checkpoint.

  Input reconstruction follows the trained model exactly: ten frames of the
  CombatBench 97-dim proprioception plus the 6-dim `motion_anchor_ori_b`
  feature, and ten 50Hz future reference frames in `root_joint_73_v1` schema.
  """

  def __init__(
    self,
    checkpoint: str | Path,
    device: str = "cuda:0",
    name: str = "C0-supermimic-full86",
    history_length: int = 10,
  ):
    self.name = name
    self.device = torch.device(device)
    self.history_length = int(history_length)
    for path in (str(SUPERMIMIC_VENDOR), str(SUPERMIMIC_ROOT)):
      if path not in sys.path:
        sys.path.insert(0, path)
    # Pure-inference patch: importing sm_port.patches would import the training
    # environment, which requires an older mjlab API. The actor loader itself is
    # environment-free; it only needs the 97+6 observation width and matching
    # normalization buffer layout used by the CombatBench port.
    import src.tasks.supermimic.rl.inference as sm_inference
    from src.tasks.supermimic.config.morphology import RobotLayout
    from src.tasks.supermimic.models.policy import MotionActor
    import torch as _torch

    RobotLayout.observation_dim = property(lambda self: 97)
    proprio_scale = (
      [5.0] * 3 + [3.14] * 3 + [1.0] * 3 + [0.3] * 29 + [5.0] * 29 + [1.0] * 29 + [1.0]
    )

    class CbMotionActor(MotionActor):
      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        extra = self.observation_dim - len(proprio_scale)
        self.observation_scale = _torch.tensor(
          proprio_scale + [1.0] * extra, device=self.observation_scale.device
        )

    sm_inference.MotionActor = CbMotionActor
    self.policy, self.saved, _ = sm_inference.load_actor(Path(checkpoint), None, str(self.device), ())
    self.observation_dim = int(self.policy.observation_dim)
    if self.observation_dim != 103:
      raise ValueError(f"expected 103-dim C0 observation, got {self.observation_dim}")
    self.history = torch.zeros((1, self.history_length, self.observation_dim), device=self.device)

  def reset(self) -> None:
    self.history.zero_()

  def _observation(self, state: ControllerState, future_reference: dict[str, torch.Tensor]) -> torch.Tensor:
    body_names = getattr(state, "body_names", None)
    # In the CombatBench G1 XML torso_link is body index 15. Do not silently
    # depend on the positional constant if a names tuple is available.
    torso_index = 15 if body_names is None else list(body_names).index("torso_link")
    ref_torso = future_reference["body_quat_w"][0, torso_index].unsqueeze(0)
    robot_torso = state.body_quat_w[:, torso_index]
    anchor = _motion_anchor_ori_b(robot_torso, ref_torso)
    obs = torch.cat((state.proprio97, anchor), dim=-1)
    if obs.shape != (1, self.observation_dim):
      raise RuntimeError(f"C0 observation shape {tuple(obs.shape)} != (1,{self.observation_dim})")
    if not torch.isfinite(obs).all():
      raise FloatingPointError("C0 observation contains non-finite values")
    return obs

  @torch.no_grad()
  def act(self, state: ControllerState, future_reference: dict[str, torch.Tensor]) -> torch.Tensor:
    obs = self._observation(state, future_reference)
    if self.history[0, 0].abs().sum() == 0 and self.history[0, -1].abs().sum() == 0:
      self.history[:] = obs[:, None, :]
    else:
      self.history = torch.cat((self.history[:, 1:], obs[:, None]), dim=1)
    reference10 = {}
    for key in (
      "joint_pos",
      "joint_vel",
      "body_pos_w",
      "body_quat_w",
      "body_lin_vel_w",
      "body_ang_vel_w",
    ):
      value = future_reference[key]
      if value.shape[0] < 10:
        raise ValueError(f"future_reference[{key}] needs at least 10 frames, got {value.shape[0]}")
      reference10[key] = value[:10].unsqueeze(0).to(self.device)
    action = self.policy(self.history, reference10)
    if action.shape != (1, 29) or not torch.isfinite(action).all():
      raise RuntimeError(f"C0 returned invalid action shape/values: {tuple(action.shape)}")
    return action.float()
