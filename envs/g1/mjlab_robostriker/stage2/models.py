"""Student/teacher/latent models for RoboStriker Stage2 distillation."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal


def _mlp(input_dim: int, hidden_dims: list[int], output_dim: int) -> nn.Sequential:
  layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dims[0]), nn.ELU()]
  for i, width in enumerate(hidden_dims):
    if i == len(hidden_dims) - 1:
      layers.append(nn.Linear(width, output_dim))
    else:
      layers.extend([nn.Linear(width, hidden_dims[i + 1]), nn.ELU()])
  return nn.Sequential(*layers)


class UpdatingEmpiricalNormalization(nn.Module):
  """Upstream-style empirical normalizer that updates statistics in train mode."""

  def __init__(self, shape: int, eps: float = 1e-2, until: int | None = int(1.0e8)) -> None:
    super().__init__()
    self.eps = eps
    self.until = until
    self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
    self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
    self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
    self.register_buffer("count", torch.tensor(0, dtype=torch.long))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if self.training:
      self.update(x)
    return (x - self._mean) / (self._std + self.eps)

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    if self.until is not None and self.count >= self.until:
      return
    count_x = x.shape[0]
    self.count += count_x
    rate = count_x / self.count
    var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
    mean_x = torch.mean(x, dim=0, keepdim=True)
    delta_mean = mean_x - self._mean
    self._mean += rate * delta_mean
    self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
    self._std = torch.sqrt(self._var)


class StudentTeacherStage2Latent(nn.Module):
  """Continuous-latent Stage2 student/teacher/encoder/prior model.

  This is the main upstream configuration path: no FSQ/VQ, latent_dim=32,
  VAE-style encoder and prior, normalized latent samples.
  """

  is_recurrent = False

  def __init__(
    self,
    num_student_obs: int,
    num_teacher_obs: int,
    num_encoder_obs: int,
    num_prior_obs: int,
    num_actions: int,
    student_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
    teacher_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
    encoder_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
    prior_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
    latent_dim: int = 32,
    activation: str = "elu",
    init_noise_std: float = 0.01,
    normalize_z: bool = True,
    **kwargs,
  ) -> None:
    super().__init__()
    if kwargs:
      print(f"[WARN] Ignoring unexpected model kwargs: {sorted(kwargs)}")
    if activation != "elu":
      raise ValueError("Only ELU is implemented in the MJLab Stage2 port")
    self.latent_dim = latent_dim
    self.normalize_z = normalize_z
    self.loaded_teacher = False
    self.student = _mlp(num_student_obs + latent_dim, list(student_hidden_dims), num_actions)
    self.teacher = _mlp(num_teacher_obs, list(teacher_hidden_dims), num_actions)
    self.encoder = _mlp(num_encoder_obs, list(encoder_hidden_dims), 2 * latent_dim)
    self.prior = _mlp(num_prior_obs, list(prior_hidden_dims), 2 * latent_dim)
    self.teacher.eval()
    self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
    self.distribution: Normal | None = None
    Normal.set_default_validate_args = False

  def reset(self, dones=None, hidden_states=None) -> None:
    pass

  def get_hidden_states(self):
    return None

  def detach_hidden_states(self, dones=None) -> None:
    pass

  def update_distribution(self, observations: torch.Tensor) -> None:
    mean = self.student(observations)
    self.distribution = Normal(mean, self.std.expand_as(mean))

  def act(self, observations: torch.Tensor) -> torch.Tensor:
    self.update_distribution(observations)
    return self.distribution.sample()

  def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
    return self.student(observations)

  @property
  def action_std(self) -> torch.Tensor:
    return self.std

  @torch.no_grad()
  def evaluate(self, teacher_observations: torch.Tensor) -> torch.Tensor:
    return self.teacher(teacher_observations)

  def encode(self, encoder_observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output = self.encoder(encoder_observations)
    mu, logvar = torch.chunk(output, 2, dim=-1)
    logvar = torch.clamp(logvar, min=-5.0, max=2.0)
    std = torch.exp(0.5 * logvar) + 1e-7
    z = mu + torch.randn_like(std) * std
    if self.normalize_z:
      z = nn.functional.normalize(z, dim=-1)
    return z, mu, logvar

  def prior_encode(self, prior_observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output = self.prior(prior_observations)
    mu, logvar = torch.chunk(output, 2, dim=-1)
    logvar = torch.clamp(logvar, min=-5.0, max=2.0)
    std = torch.exp(0.5 * logvar) + 1e-7
    z = mu + torch.randn_like(std) * std
    return z, mu, logvar

  def load_stage1_teacher(self, actor_state_dict: dict[str, torch.Tensor]) -> None:
    teacher_sd = {
      k.removeprefix("mlp."): v
      for k, v in actor_state_dict.items()
      if k.startswith("mlp.")
    }
    self.teacher.load_state_dict(teacher_sd, strict=True)
    for param in self.teacher.parameters():
      param.requires_grad_(False)
    self.loaded_teacher = True
    self.teacher.eval()
