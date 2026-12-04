"""AMP (Adversarial Motion Prior) components for Stage3 combat training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mjlab.utils.lab_api.math import quat_apply_inverse

from mjlab_robostriker.stage2.models import UpdatingEmpiricalNormalization

AMP_SINGLE_OBS_DIM = 61  # base_ang_vel(3) + joint_pos_rel(29) + joint_vel(29)
AMP_HISTORY_LEN = 2
AMP_OBS_DIM = AMP_SINGLE_OBS_DIM * AMP_HISTORY_LEN


@dataclass
class AMPCfg:
  """AMP configuration.

  The default schedule follows the intended upstream design rather than the
  polluted checked-in upstream config: first learn motion-prior behavior, then
  mix in more task reward. ``reward_schedule_epoch`` can be set to 0 to use the
  final mixed weights from the beginning.
  """

  enable_amp: bool = True
  disc_learning_rate: float = 5.0e-5
  disc_weight_decay: float = 1.0e-4
  disc_max_grad_norm: float = 50.0
  disc_coef: float = 5.0
  disc_logit_reg: float = 0.01
  disc_grad_penalty: float = 5.0
  disc_reward_scale: float = 0.1
  amp_batch_size: int = 512
  amp_replay_buffer_size: int = 100000
  discriminator_hidden_dims: tuple[int, ...] = (1024, 1024, 512)
  discriminator_activation: str = "relu"
  task_reward_w_initial: float = 0.0
  disc_reward_w_initial: float = 1.0
  task_reward_w_final: float = 0.8
  disc_reward_w_final: float = 0.2
  reward_schedule_epoch: int = 400
  motion_max_clips: int | None = None


def extract_amp_frame_batch(obs152: torch.Tensor) -> torch.Tensor:
  """Extract the single-frame AMP observation from frozen combat obs.

  Layout: base_ang_vel(3) + joint_pos_rel(29) + joint_vel(29). This uses the
  same joint_pos_rel definition as the deployable combat observation.
  """
  if obs152.ndim != 2 or obs152.shape[-1] != 152:
    raise ValueError(f"expected obs152 shape (num_envs,152), got {tuple(obs152.shape)}")
  return torch.cat([obs152[:, 3:6], obs152[:, 9:38], obs152[:, 38:67]], dim=-1).contiguous()


class CircularBuffer:
  """Simple fixed-size circular tensor buffer."""

  def __init__(self, max_length: int, item_dim: int, device: str) -> None:
    self.max_length = int(max_length)
    self.item_dim = int(item_dim)
    self.device = torch.device(device)
    self.buffer = torch.zeros(self.max_length, self.item_dim, device=self.device)
    self.ptr = 0
    self.size = 0

  def __len__(self) -> int:
    return self.size

  def store(self, x: torch.Tensor) -> None:
    x = x.detach().to(self.device, dtype=torch.float32).reshape(-1, self.item_dim)
    if x.shape[0] == 0:
      return
    if x.shape[0] >= self.max_length:
      x = x[-self.max_length :]
    start = 0
    while start < x.shape[0]:
      n = min(x.shape[0] - start, self.max_length - self.ptr)
      end = self.ptr + n
      self.buffer[self.ptr : end].copy_(x[start : start + n])
      self.ptr = (self.ptr + n) % self.max_length
      self.size = min(self.max_length, self.size + n)
      start += n

  def sample(self, batch_size: int) -> torch.Tensor:
    if self.size == 0:
      raise RuntimeError("cannot sample from an empty CircularBuffer")
    indices = torch.randint(0, self.size, (int(batch_size),), device=self.device)
    return self.buffer[indices]


class AMPDiscriminator(nn.Module):
  """MLP discriminator: positive logits mean reference-like motion."""

  def __init__(self, input_dim: int = AMP_OBS_DIM, hidden_dims: tuple[int, ...] = (1024, 1024, 512), activation: str = "relu") -> None:
    super().__init__()
    if activation == "relu":
      act = nn.ReLU
    elif activation == "elu":
      act = nn.ELU
    else:
      raise ValueError(f"unsupported AMP discriminator activation {activation!r}")
    layers: list[nn.Module] = []
    prev = input_dim
    for width in hidden_dims:
      layers.extend([nn.Linear(prev, width), act()])
      prev = width
    layers.append(nn.Linear(prev, 1))
    self.trunk = nn.Sequential(*layers)
    for module in self.trunk[:-1]:
      if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        nn.init.zeros_(module.bias)
    final = self.trunk[-1]
    assert isinstance(final, nn.Linear)
    nn.init.uniform_(final.weight, -1.0, 1.0)
    nn.init.zeros_(final.bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.trunk(x)


def _validate_motion_npz(data, path: Path) -> None:
  ordering = str(data["ordering_convention"].item()) if "ordering_convention" in data.files else ""
  schema = str(data["schema_version"].item()) if "schema_version" in data.files else ""
  if ordering != "mjcf":
    raise ValueError(f"{path} ordering_convention is {ordering!r}, expected 'mjcf'")
  if schema != "mjlab_motion_npz_v1":
    raise ValueError(f"{path} schema_version is {schema!r}, expected mjlab_motion_npz_v1")
  fps = int(np.asarray(data["fps"]).reshape(-1)[0])
  if fps != 50:
    raise ValueError(f"{path} fps is {fps}, expected 50 to match 20ms control steps")
  if str(np.asarray(data["body_names"][0])) != "pelvis":
    raise ValueError(f"{path} body 0 is not pelvis")


def build_amp_samples_from_motion_file(
  path: str | Path,
  *,
  default_joint_pos: np.ndarray,
  device: str,
) -> torch.Tensor:
  """Build chronological 2-step AMP samples from one converted MJCF-order npz.

  Two upstream inconsistencies are intentionally corrected here:
  1. demo joint positions are converted to ``joint_pos_rel`` to match the env;
  2. pelvis world angular velocity is transformed into pelvis/body frame to
     match the pelvis IMU gyro used by the combat observation.
  """
  path = Path(path)
  data = np.load(path)
  _validate_motion_npz(data, path)
  joint_pos = torch.as_tensor(data["joint_pos"], dtype=torch.float32, device=device)
  joint_vel = torch.as_tensor(data["joint_vel"], dtype=torch.float32, device=device)
  default = torch.as_tensor(default_joint_pos, dtype=torch.float32, device=device).reshape(1, -1)
  if joint_pos.shape[-1] != 29 or joint_vel.shape[-1] != 29 or default.shape[-1] != 29:
    raise ValueError(f"{path} joint dimensions do not match G1 29-dof AMP")
  joint_pos_rel = joint_pos - default

  body_ang_vel_w = torch.as_tensor(data["body_ang_vel_w"][:, 0, :], dtype=torch.float32, device=device)
  pelvis_quat_w = torch.as_tensor(data["body_quat_w"][:, 0, :], dtype=torch.float32, device=device)
  base_ang_vel_b = quat_apply_inverse(pelvis_quat_w, body_ang_vel_w)

  single = torch.cat([base_ang_vel_b, joint_pos_rel, joint_vel], dim=-1)
  if single.shape[-1] != AMP_SINGLE_OBS_DIM:
    raise RuntimeError(f"AMP single obs dim {single.shape[-1]} != {AMP_SINGLE_OBS_DIM}")
  if single.shape[0] < AMP_HISTORY_LEN:
    return torch.zeros(0, AMP_OBS_DIM, device=device)
  hist = torch.cat([single[:-1], single[1:]], dim=-1)
  if not bool(torch.isfinite(hist).all().item()):
    raise ValueError(f"{path} produced non-finite AMP samples")
  return hist.contiguous()


def load_amp_demo_buffer(
  motion_dir: str | Path,
  *,
  default_joint_pos: np.ndarray,
  device: str,
  max_clips: int | None = None,
  buffer_size: int | None = None,
) -> tuple[CircularBuffer, dict]:
  """Load all converted MJCF-order clips into an AMP demo circular buffer."""
  motion_dir = Path(motion_dir)
  files = sorted(motion_dir.glob("*.npz"))
  if max_clips is not None:
    files = files[: int(max_clips)]
  if not files:
    raise FileNotFoundError(f"no npz motion files found in {motion_dir}")
  samples = []
  per_clip = {}
  for path in files:
    x = build_amp_samples_from_motion_file(path, default_joint_pos=default_joint_pos, device=device)
    samples.append(x)
    per_clip[path.name] = int(x.shape[0])
  all_samples = torch.cat(samples, dim=0)
  buf = CircularBuffer(buffer_size or int(all_samples.shape[0]), AMP_OBS_DIM, device)
  buf.store(all_samples)
  meta = {
    "motion_dir": str(motion_dir),
    "clip_count": len(files),
    "sample_count": int(all_samples.shape[0]),
    "per_clip_samples": per_clip,
    "history_len": AMP_HISTORY_LEN,
    "single_obs_dim": AMP_SINGLE_OBS_DIM,
    "obs_dim": AMP_OBS_DIM,
    "joint_pos_definition": "joint_pos_rel",
    "base_ang_vel_definition": "pelvis/body-frame angular velocity",
    "history_order": "chronological [previous,current]",
  }
  return buf, meta


class AMPHistory:
  """Per-env two-frame AMP history using chronological [previous,current] order."""

  def __init__(self, num_envs: int, device: str) -> None:
    self.num_envs = int(num_envs)
    self.device = torch.device(device)
    self.previous = torch.zeros(self.num_envs, AMP_SINGLE_OBS_DIM, device=self.device)

  def reset(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    frame = frame.detach().to(self.device, dtype=torch.float32)
    if env_ids is None:
      self.previous.copy_(frame)
      return
    env_ids = env_ids.to(self.device, dtype=torch.long).reshape(-1)
    if env_ids.numel() > 0:
      self.previous[env_ids] = frame[env_ids]

  def append(self, obs152: torch.Tensor) -> torch.Tensor:
    frame = extract_amp_frame_batch(obs152).detach().to(self.device, dtype=torch.float32)
    hist = torch.cat([self.previous, frame], dim=-1)
    self.previous.copy_(frame)
    return hist


class AMPSystem:
  """Discriminator, demo/replay buffers, reward mixing, and AMP history."""

  def __init__(
    self,
    cfg: AMPCfg,
    *,
    motion_dir: str | Path,
    default_joint_pos: np.ndarray,
    num_envs: int,
    device: str,
  ) -> None:
    self.cfg = cfg
    self.device = torch.device(device)
    self.num_envs = int(num_envs)
    self.discriminator = AMPDiscriminator(
      input_dim=AMP_OBS_DIM,
      hidden_dims=cfg.discriminator_hidden_dims,
      activation=cfg.discriminator_activation,
    ).to(self.device)
    self.optimizer = torch.optim.Adam(
      self.discriminator.parameters(),
      lr=cfg.disc_learning_rate,
      weight_decay=cfg.disc_weight_decay,
    )
    self.normalizer = UpdatingEmpiricalNormalization(AMP_SINGLE_OBS_DIM).to(self.device)
    self.normalizer.eval()
    self.demo_buffer, self.demo_meta = load_amp_demo_buffer(
      motion_dir,
      default_joint_pos=default_joint_pos,
      device=device,
      max_clips=cfg.motion_max_clips,
    )
    self.replay_buffer = CircularBuffer(cfg.amp_replay_buffer_size, AMP_OBS_DIM, device)
    self.history = AMPHistory(num_envs, device)
    self.task_reward_w = cfg.task_reward_w_initial
    self.disc_reward_w = cfg.disc_reward_w_initial

  def reset_history(self, obs152: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    self.history.reset(extract_amp_frame_batch(obs152), env_ids)

  def append_history(self, obs152: torch.Tensor) -> torch.Tensor:
    return self.history.append(obs152)

  def update_reward_schedule(self, iteration: int) -> None:
    if iteration < self.cfg.reward_schedule_epoch:
      self.task_reward_w = self.cfg.task_reward_w_initial
      self.disc_reward_w = self.cfg.disc_reward_w_initial
    else:
      self.task_reward_w = self.cfg.task_reward_w_final
      self.disc_reward_w = self.cfg.disc_reward_w_final

  def normalize_history(self, x: torch.Tensor) -> torch.Tensor:
    mean = self.normalizer._mean
    std = self.normalizer._std
    eps = self.normalizer.eps
    first = (x[:, :AMP_SINGLE_OBS_DIM] - mean) / (std + eps)
    second = (x[:, AMP_SINGLE_OBS_DIM:] - mean) / (std + eps)
    return torch.cat([first, second], dim=-1)

  def _update_normalizer(self, *xs: torch.Tensor) -> None:
    with torch.no_grad():
      vals = []
      for x in xs:
        if x is not None and x.shape[0] > 0:
          vals.append(x[:, :AMP_SINGLE_OBS_DIM])
          vals.append(x[:, AMP_SINGLE_OBS_DIM:])
      if vals:
        self.normalizer.update(torch.cat(vals, dim=0))

  @torch.no_grad()
  def compute_reward(self, amp_obs_norm: torch.Tensor) -> torch.Tensor:
    logits = self.discriminator(amp_obs_norm)
    prob = torch.sigmoid(logits)
    reward = -torch.log(torch.clamp(1.0 - prob, min=1.0e-4)) * self.cfg.disc_reward_scale
    return reward.squeeze(-1)

  def mix_reward(self, task_reward: torch.Tensor, disc_reward: torch.Tensor) -> torch.Tensor:
    return self.task_reward_w * task_reward + self.disc_reward_w * disc_reward

  def _sample_rows(self, x: torch.Tensor, n: int) -> torch.Tensor:
    indices = torch.randint(0, x.shape[0], (int(n),), device=self.device)
    return x[indices]

  def train_discriminator(self, current_amp_obs: torch.Tensor, num_updates: int) -> dict[str, float]:
    """Train on current agent samples, replayed agent samples, and reference demos."""
    current_amp_obs = current_amp_obs.detach().to(self.device, dtype=torch.float32).reshape(-1, AMP_OBS_DIM)
    if current_amp_obs.shape[0] == 0:
      raise RuntimeError("cannot train AMP discriminator with zero current samples")
    demo_probe = self.demo_buffer.sample(min(self.cfg.amp_batch_size, len(self.demo_buffer)))
    replay_probe = self.replay_buffer.sample(min(self.cfg.amp_batch_size, len(self.replay_buffer))) if len(self.replay_buffer) else None
    self._update_normalizer(current_amp_obs, demo_probe, replay_probe)

    bce = nn.BCEWithLogitsLoss()
    metrics: dict[str, float] = {}
    count = 0
    for _ in range(int(num_updates)):
      agent = self._sample_rows(current_amp_obs, self.cfg.amp_batch_size)
      if len(self.replay_buffer):
        replay = self.replay_buffer.sample(self.cfg.amp_batch_size)
      else:
        replay = agent.clone()
      demo = self.demo_buffer.sample(self.cfg.amp_batch_size)

      agent_norm = self.normalize_history(agent)
      replay_norm = self.normalize_history(replay)
      demo_norm = self.normalize_history(demo).detach().requires_grad_(True)

      agent_logit = self.discriminator(agent_norm)
      replay_logit = self.discriminator(replay_norm)
      demo_logit = self.discriminator(demo_norm)

      loss_agent = bce(agent_logit, torch.zeros_like(agent_logit))
      loss_replay = bce(replay_logit, torch.zeros_like(replay_logit))
      loss_demo = bce(demo_logit, torch.ones_like(demo_logit))
      loss = 0.5 * (loss_agent + loss_replay) + loss_demo

      output_layer = self.discriminator.trunk[-1]
      assert isinstance(output_layer, nn.Linear)
      logit_loss = torch.sum(torch.square(output_layer.weight.reshape(-1)))
      loss = loss + self.cfg.disc_logit_reg * logit_loss

      demo_grad = torch.autograd.grad(
        demo_logit,
        demo_norm,
        grad_outputs=torch.ones_like(demo_logit),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
      )[0]
      grad_penalty = torch.mean(torch.sum(torch.square(demo_grad), dim=-1))
      loss = loss + self.cfg.disc_grad_penalty * grad_penalty

      self.optimizer.zero_grad()
      (loss * self.cfg.disc_coef).backward()
      torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.cfg.disc_max_grad_norm)
      self.optimizer.step()

      vals = {
        "disc_loss": float(loss.item()),
        "disc_agent_acc": float((agent_logit < 0.0).to(torch.float32).mean().item()),
        "disc_agent_replay_acc": float((replay_logit < 0.0).to(torch.float32).mean().item()),
        "disc_demo_acc": float((demo_logit > 0.0).to(torch.float32).mean().item()),
        "disc_agent_logit": float(agent_logit.mean().item()),
        "disc_agent_replay_logit": float(replay_logit.mean().item()),
        "disc_demo_logit": float(demo_logit.mean().item()),
        "disc_grad_penalty": float(grad_penalty.item()),
        "disc_logit_loss": float(logit_loss.item()),
      }
      for key, value in vals.items():
        metrics[key] = metrics.get(key, 0.0) + value
      count += 1

    self.replay_buffer.store(current_amp_obs)
    if count == 0:
      raise RuntimeError("num_updates must be positive for AMP discriminator training")
    return {key: value / count for key, value in metrics.items()}

  def state_dict(self) -> dict:
    return {
      "discriminator_state_dict": self.discriminator.state_dict(),
      "optimizer_state_dict": self.optimizer.state_dict(),
      "normalizer_state_dict": self.normalizer.state_dict(),
      "task_reward_w": self.task_reward_w,
      "disc_reward_w": self.disc_reward_w,
      "demo_meta": self.demo_meta,
    }

  def load_state_dict(self, state: dict) -> None:
    """Load discriminator/optimizer state saved by ``state_dict``.

    The replay buffer is intentionally not serialized; it refills quickly during
    continued training. Reward weights are restored and then controlled by the
    normal iteration-based schedule on subsequent iterations.
    """
    self.discriminator.load_state_dict(state["discriminator_state_dict"])
    self.optimizer.load_state_dict(state["optimizer_state_dict"])
    self.normalizer.load_state_dict(state["normalizer_state_dict"])
    self.task_reward_w = float(state.get("task_reward_w", self.cfg.task_reward_w_initial))
    self.disc_reward_w = float(state.get("disc_reward_w", self.cfg.disc_reward_w_initial))
