"""High-level latent-residual actor-critic model for RoboStriker Stage3."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal


def build_mlp(input_dim: int, hidden_dims: list[int] | tuple[int, ...], output_dim: int) -> nn.Sequential:
  layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dims[0]), nn.ELU()]
  for i, width in enumerate(hidden_dims):
    if i == len(hidden_dims) - 1:
      layers.append(nn.Linear(width, output_dim))
    else:
      layers.extend([nn.Linear(width, hidden_dims[i + 1]), nn.ELU()])
  return nn.Sequential(*layers)


class LatentResidualActorCritic(nn.Module):
  """Feedforward Gaussian latent-residual policy with a privileged critic.

  The actor consumes only the frozen deployable combat actor observation and emits
  a residual in the Stage2 latent space. The final actor layer is zero-initialized
  so the initial mean residual is exactly zero and the starting behavior is the
  Stage2 prior autopilot; PPO exploration comes from the learned Gaussian noise.
  """

  is_recurrent = False

  def __init__(
    self,
    num_actor_obs: int = 152,
    num_critic_obs: int = 339,
    latent_dim: int = 32,
    actor_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
    critic_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
    init_noise_std: float = 1.0,
    zero_init_actor_output: bool = True,
  ) -> None:
    super().__init__()
    self.latent_dim = latent_dim
    self.actor = build_mlp(num_actor_obs, list(actor_hidden_dims), latent_dim)
    self.critic = build_mlp(num_critic_obs, list(critic_hidden_dims), 1)
    if zero_init_actor_output:
      final = self.actor[-1]
      assert isinstance(final, nn.Linear)
      nn.init.zeros_(final.weight)
      nn.init.zeros_(final.bias)
    self.log_std = nn.Parameter(torch.log(torch.full((latent_dim,), float(init_noise_std))))
    self.distribution: Normal | None = None
    Normal.set_default_validate_args(False)

  def update_distribution(self, observations: torch.Tensor) -> None:
    mean = self.actor(observations)
    std = torch.exp(self.log_std).clamp(min=1e-4, max=10.0).expand_as(mean)
    self.distribution = Normal(mean, std)

  def act(self, observations: torch.Tensor) -> torch.Tensor:
    self.update_distribution(observations)
    return self.distribution.sample()

  def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
    return self.actor(observations)

  def evaluate(self, critic_observations: torch.Tensor) -> torch.Tensor:
    return self.critic(critic_observations)

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    if self.distribution is None:
      raise RuntimeError("update_distribution must be called before get_actions_log_prob")
    return self.distribution.log_prob(actions).sum(dim=-1)

  @property
  def action_mean(self) -> torch.Tensor:
    if self.distribution is None:
      raise RuntimeError("distribution is not initialized")
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    if self.distribution is None:
      raise RuntimeError("distribution is not initialized")
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    if self.distribution is None:
      raise RuntimeError("distribution is not initialized")
    return self.distribution.entropy().sum(dim=-1)

  def reset(self, dones=None) -> None:
    del dones
