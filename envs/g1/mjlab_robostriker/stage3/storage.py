"""Compact rollout storage for Stage3a latent-residual PPO."""

from __future__ import annotations

import torch


class Stage3RolloutStorage:
  def __init__(
    self,
    num_steps: int,
    num_envs: int,
    actor_obs_dim: int,
    critic_obs_dim: int,
    latent_dim: int,
    device: str,
  ) -> None:
    self.num_steps = num_steps
    self.num_envs = num_envs
    self.device = torch.device(device)
    self.actor_obs = torch.zeros(num_steps, num_envs, actor_obs_dim, device=self.device)
    self.critic_obs = torch.zeros(num_steps, num_envs, critic_obs_dim, device=self.device)
    self.actions = torch.zeros(num_steps, num_envs, latent_dim, device=self.device)
    self.rewards = torch.zeros(num_steps, num_envs, device=self.device)
    self.dones = torch.zeros(num_steps, num_envs, device=self.device)
    self.time_outs = torch.zeros(num_steps, num_envs, device=self.device)
    self.values = torch.zeros(num_steps, num_envs, device=self.device)
    self.returns = torch.zeros(num_steps, num_envs, device=self.device)
    self.advantages = torch.zeros(num_steps, num_envs, device=self.device)
    self.actions_log_prob = torch.zeros(num_steps, num_envs, device=self.device)
    self.action_mean = torch.zeros(num_steps, num_envs, latent_dim, device=self.device)
    self.action_sigma = torch.zeros(num_steps, num_envs, latent_dim, device=self.device)
    self.step = 0

  def add(
    self,
    *,
    actor_obs: torch.Tensor,
    critic_obs: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    time_outs: torch.Tensor,
    values: torch.Tensor,
    actions_log_prob: torch.Tensor,
    action_mean: torch.Tensor,
    action_sigma: torch.Tensor,
  ) -> None:
    if self.step >= self.num_steps:
      raise OverflowError("rollout storage overflow")
    self.actor_obs[self.step].copy_(actor_obs)
    self.critic_obs[self.step].copy_(critic_obs)
    self.actions[self.step].copy_(actions)
    self.rewards[self.step].copy_(rewards)
    self.dones[self.step].copy_(dones.to(torch.float32))
    self.time_outs[self.step].copy_(time_outs.to(torch.float32))
    self.values[self.step].copy_(values.reshape(-1))
    self.actions_log_prob[self.step].copy_(actions_log_prob.reshape(-1))
    self.action_mean[self.step].copy_(action_mean)
    self.action_sigma[self.step].copy_(action_sigma)
    self.step += 1

  def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float, normalize_advantage: bool = True) -> None:
    advantage = torch.zeros(self.num_envs, device=self.device)
    last_values = last_values.reshape(-1)
    for step in reversed(range(self.num_steps)):
      next_values = last_values if step == self.num_steps - 1 else self.values[step + 1]
      next_non_terminal = 1.0 - self.dones[step]
      delta = self.rewards[step] + next_non_terminal * gamma * next_values - self.values[step]
      advantage = delta + next_non_terminal * gamma * lam * advantage
      self.returns[step] = advantage + self.values[step]
    self.advantages = self.returns - self.values
    if normalize_advantage:
      self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

  def mini_batch_generator(self, num_mini_batches: int, num_epochs: int):
    batch_size = self.num_steps * self.num_envs
    mini_batch_size = batch_size // num_mini_batches
    if mini_batch_size <= 0:
      raise ValueError("num_mini_batches is too large for rollout batch size")

    flat = {
      "actor_obs": self.actor_obs.reshape(batch_size, -1),
      "critic_obs": self.critic_obs.reshape(batch_size, -1),
      "actions": self.actions.reshape(batch_size, -1),
      "values": self.values.reshape(batch_size),
      "returns": self.returns.reshape(batch_size),
      "advantages": self.advantages.reshape(batch_size),
      "old_log_prob": self.actions_log_prob.reshape(batch_size),
      "old_mean": self.action_mean.reshape(batch_size, -1),
      "old_sigma": self.action_sigma.reshape(batch_size, -1),
    }
    for _ in range(num_epochs):
      indices = torch.randperm(batch_size, device=self.device)
      for start in range(0, batch_size, mini_batch_size):
        mb = indices[start : start + mini_batch_size]
        yield {key: value[mb] for key, value in flat.items()}

  def clear(self) -> None:
    self.step = 0
