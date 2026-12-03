"""MJLab runner for RoboStriker Stage2 latent distillation."""

from __future__ import annotations

import os
import statistics
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from mjlab_robostriker.stage2.models import StudentTeacherStage2Latent, UpdatingEmpiricalNormalization


class Stage2LatentDistillationRunner:
  """On-policy behavior-cloning runner matching upstream Stage2 latent distillation.

  The rollout policy is the student conditioned on the encoder posterior latent.
  The teacher is a frozen Stage1 tracking policy. The prior learns to predict the
  encoder posterior from deployable proprioceptive history.
  """

  def __init__(
    self,
    env,
    teacher_checkpoint: str,
    log_dir: str | Path,
    device: str = "cuda:0",
    num_steps_per_env: int = 24,
    num_learning_epochs: int = 4,
    learning_rate: float = 5e-4,
    gradient_length: int = 1,
    max_grad_norm: float = 1.0,
    start_kl: float = 0.01,
    end_kl: float = 0.001,
    warmup_iters: int = 3000,
    anneal_iters: int = 6000,
    latent_reg: bool = True,
    latent_reg_coef: float = 0.005,
    latent_dim: int = 32,
    encoder_history_length: int = 2,
    prior_history_length: int = 10,
    save_interval: int = 250,
    kl_mode: str = "forward",
    init_from: str | None = None,
    prior_rollout_fraction: float = 0.0,
  ) -> None:
    self.env = env
    self.device = torch.device(device)
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.num_steps_per_env = num_steps_per_env
    self.num_learning_epochs = num_learning_epochs
    self.learning_rate = learning_rate
    self.gradient_length = gradient_length
    self.max_grad_norm = max_grad_norm
    self.start_kl = start_kl
    self.end_kl = end_kl
    self.warmup_iters = warmup_iters
    self.anneal_iters = anneal_iters
    self.latent_reg = latent_reg
    self.latent_reg_coef = latent_reg_coef
    self.latent_dim = latent_dim
    self.encoder_history_length = encoder_history_length
    self.prior_history_length = prior_history_length
    self.save_interval = save_interval
    valid_kl_modes = {"forward", "inverse", "forward_normalized", "inverse_normalized"}
    if kl_mode not in valid_kl_modes:
      raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected one of {sorted(valid_kl_modes)}")
    self.kl_mode = kl_mode
    if not 0.0 <= prior_rollout_fraction <= 1.0:
      raise ValueError(f"prior_rollout_fraction must be in [0, 1], got {prior_rollout_fraction}")
    self.prior_rollout_fraction = prior_rollout_fraction

    obs, _ = self.env.reset()
    self.num_envs = self.env.num_envs
    self.num_actions = self.env.action_manager.total_action_dim
    self.num_student_obs = obs["policy"].shape[-1]
    self.num_teacher_obs = obs["teacher"].shape[-1]
    self.num_encoder_obs = obs["encoder"].shape[-1]
    self.num_prior_obs = obs["prior"].shape[-1]
    assert obs["encoder"].shape[1] == encoder_history_length
    assert obs["prior"].shape[1] == prior_history_length

    self.policy = StudentTeacherStage2Latent(
      num_student_obs=self.num_student_obs,
      num_teacher_obs=self.num_teacher_obs,
      num_encoder_obs=self.num_encoder_obs,
      num_prior_obs=self.num_prior_obs * prior_history_length,
      num_actions=self.num_actions,
      latent_dim=latent_dim,
    ).to(self.device)
    self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)

    self.obs_normalizer = UpdatingEmpiricalNormalization(self.num_student_obs).to(self.device)
    self.teacher_obs_normalizer = UpdatingEmpiricalNormalization(self.num_teacher_obs).to(self.device)
    self.encoder_obs_normalizer = UpdatingEmpiricalNormalization(
      self.num_encoder_obs * encoder_history_length
    ).to(self.device)
    self.prior_obs_normalizer = UpdatingEmpiricalNormalization(
      self.num_prior_obs * prior_history_length
    ).to(self.device)
    # The teacher normalizer is part of the frozen Stage1 teacher interface.
    self.teacher_obs_normalizer.eval()

    ckpt = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    actor_sd = ckpt["actor_state_dict"]
    self.policy.load_stage1_teacher(actor_sd)
    norm_sd = {
      k.removeprefix("obs_normalizer."): v
      for k, v in actor_sd.items()
      if k.startswith("obs_normalizer.")
    }
    self.teacher_obs_normalizer.load_state_dict(norm_sd)
    self.teacher_obs_normalizer.eval()
    self.teacher_checkpoint = teacher_checkpoint
    self.init_from = init_from

    self.current_learning_iteration = 0
    if init_from is not None:
      init_ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
      self.policy.load_state_dict(init_ckpt["model_state_dict"])
      self.obs_normalizer.load_state_dict(init_ckpt["obs_norm_state_dict"])
      self.encoder_obs_normalizer.load_state_dict(init_ckpt["encoder_obs_norm_state_dict"])
      self.prior_obs_normalizer.load_state_dict(init_ckpt["prior_obs_norm_state_dict"])
      self.current_learning_iteration = int(init_ckpt.get("iter", 0))
      for param in self.policy.teacher.parameters():
        param.requires_grad_(False)
      self.policy.teacher.eval()

    self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)
    self.tot_timesteps = 0
    self.tot_time = 0.0

  def _normalize(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    student = self.obs_normalizer(obs["policy"].to(self.device))
    teacher = self.teacher_obs_normalizer(obs["teacher"].to(self.device))
    n = self.num_envs
    encoder_flat = obs["encoder"].reshape(n, -1).to(self.device)
    encoder = self.encoder_obs_normalizer(encoder_flat).reshape(n, self.encoder_history_length, -1)
    prior = self.prior_obs_normalizer(obs["prior"].reshape(n, -1).to(self.device))
    return student, teacher, encoder, prior

  def _anneal_kl_coef(self, iteration: int) -> float:
    if iteration < self.warmup_iters:
      return self.start_kl
    if iteration < self.anneal_iters:
      progress = (iteration - self.warmup_iters) / (self.anneal_iters - self.warmup_iters)
      return self.start_kl + (self.end_kl - self.start_kl) * progress
    return self.end_kl

  @staticmethod
  def _gaussian_kl(mu_q, logvar_q, mu_p, logvar_p):
    """Elementwise KL(q || p) for diagonal Gaussian distributions."""
    return 0.5 * (
      logvar_p
      - logvar_q
      + torch.exp(logvar_q) / torch.exp(logvar_p)
      + (mu_q - mu_p) ** 2 / torch.exp(logvar_p)
      - 1.0
    )

  def _kl_encoder_prior(self, prior_mu, prior_logvar, encoder_mu, encoder_logvar):
    normalized = self.kl_mode.endswith("_normalized")
    if normalized:
      # First-order projected-Gaussian surrogate on the unit latent sphere.  The
      # decoder only consumes normalized z, so both the mean direction and the
      # tangent covariance scale as 1 / ||mu||.  Keeping raw logvars here would
      # otherwise compare unit-sphere directions against unscaled raw-space noise.
      eps = 1e-8
      prior_scale = torch.linalg.vector_norm(prior_mu, dim=-1, keepdim=True).clamp_min(eps)
      encoder_scale = torch.linalg.vector_norm(encoder_mu, dim=-1, keepdim=True).clamp_min(eps)
      prior_mu = prior_mu / prior_scale
      encoder_mu = encoder_mu / encoder_scale
      prior_logvar = prior_logvar - 2.0 * torch.log(prior_scale)
      encoder_logvar = encoder_logvar - 2.0 * torch.log(encoder_scale)
    if self.kl_mode.startswith("inverse"):
      # KL(Prior || Encoder), mode-seeking with respect to the encoder posterior.
      return self._gaussian_kl(prior_mu, prior_logvar, encoder_mu, encoder_logvar)
    # KL(Encoder || Prior), matching upstream's non-inverse default.
    return self._gaussian_kl(encoder_mu, encoder_logvar, prior_mu, prior_logvar)

  def _update(self, storage: dict[str, torch.Tensor], iteration: int) -> dict[str, float]:
    kl_coef = self._anneal_kl_coef(iteration)
    counts = 0
    mean_behavior = 0.0
    mean_kl = 0.0
    mean_latent_reg = 0.0
    mean_mu_cos = 0.0
    mean_encoder_mu_norm = 0.0
    mean_prior_mu_norm = 0.0
    mean_prior_action_mse = 0.0
    loss_acc: torch.Tensor | float = 0.0

    for _ in range(self.num_learning_epochs):
      for t in range(self.num_steps_per_env):
        encoder_obs = storage["encoder_obs"][t]
        encoder_z, encoder_mu, encoder_logvar = self.policy.encode(encoder_obs[:, -1])
        past_encoder_z, _, _ = self.policy.encode(encoder_obs[:, 0])
        student_input = torch.cat([storage["student_obs"][t], encoder_z], dim=-1)
        pred_actions = self.policy.act_inference(student_input)
        behavior_loss = F.mse_loss(pred_actions, storage["teacher_actions"][t])

        _, prior_mu, prior_logvar = self.policy.prior_encode(storage["prior_obs"][t])
        kl_tensor = self._kl_encoder_prior(prior_mu, prior_logvar, encoder_mu, encoder_logvar)
        kl_loss = torch.mean(torch.sum(kl_tensor, dim=-1))
        loss = behavior_loss + kl_coef * kl_loss
        if self.latent_reg:
          latent_reg_loss = F.mse_loss(encoder_z, past_encoder_z)
          loss = loss + self.latent_reg_coef * latent_reg_loss
          mean_latent_reg += float(latent_reg_loss.item())
        else:
          latent_reg_loss = torch.tensor(0.0, device=self.device)

        loss_acc = loss_acc + loss
        counts += 1
        mean_behavior += float(behavior_loss.item())
        mean_kl += float(kl_loss.item())
        with torch.no_grad():
          mean_mu_cos += float(F.cosine_similarity(prior_mu, encoder_mu, dim=-1).mean().item())
          mean_encoder_mu_norm += float(torch.linalg.vector_norm(encoder_mu, dim=-1).mean().item())
          mean_prior_mu_norm += float(torch.linalg.vector_norm(prior_mu, dim=-1).mean().item())
          deploy_prior_z = F.normalize(prior_mu, dim=-1)
          deploy_encoder_z = F.normalize(encoder_mu, dim=-1)
          prior_student_input = torch.cat([storage["student_obs"][t], deploy_prior_z], dim=-1)
          encoder_student_input = torch.cat([storage["student_obs"][t], deploy_encoder_z], dim=-1)
          prior_actions = self.policy.act_inference(prior_student_input)
          encoder_mean_actions = self.policy.act_inference(encoder_student_input)
          mean_prior_action_mse += float(F.mse_loss(prior_actions, encoder_mean_actions).item())
        if counts % self.gradient_length == 0:
          self.optimizer.zero_grad()
          loss_acc.backward()
          torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
          self.optimizer.step()
          loss_acc = 0.0

    return {
      "behavior": mean_behavior / counts,
      "kl_loss": mean_kl / counts,
      "latent_reg_loss": mean_latent_reg / counts,
      "kl_coef": kl_coef,
      "prior_encoder_mu_cos": mean_mu_cos / counts,
      "encoder_mu_norm": mean_encoder_mu_norm / counts,
      "prior_mu_norm": mean_prior_mu_norm / counts,
      "prior_encoder_action_mse": mean_prior_action_mse / counts,
    }

  def learn(self, num_learning_iterations: int) -> None:
    obs, _ = self.env.reset()
    student_obs, teacher_obs, encoder_obs, prior_obs = self._normalize(obs)
    ep_infos = []
    rewbuffer = deque(maxlen=100)
    lenbuffer = deque(maxlen=100)
    cur_reward_sum = torch.zeros(self.num_envs, device=self.device)
    cur_episode_length = torch.zeros(self.num_envs, device=self.device)
    start_iter = self.current_learning_iteration
    tot_iter = start_iter + num_learning_iterations

    for it in range(start_iter, tot_iter):
      start = time.time()
      storage = {
        "student_obs": torch.zeros(self.num_steps_per_env, self.num_envs, self.num_student_obs, device=self.device),
        "encoder_obs": torch.zeros(
          self.num_steps_per_env, self.num_envs, self.encoder_history_length, self.num_encoder_obs, device=self.device
        ),
        "prior_obs": torch.zeros(
          self.num_steps_per_env, self.num_envs, self.prior_history_length * self.num_prior_obs, device=self.device
        ),
        "teacher_actions": torch.zeros(self.num_steps_per_env, self.num_envs, self.num_actions, device=self.device),
      }
      prior_rollout_mask = None
      if self.prior_rollout_fraction > 0.0:
        prior_rollout_mask = torch.rand(self.num_envs, device=self.device) < self.prior_rollout_fraction
      with torch.inference_mode():
        for t in range(self.num_steps_per_env):
          encoder_z, _, _ = self.policy.encode(encoder_obs[:, -1])
          rollout_z = encoder_z
          if prior_rollout_mask is not None:
            prior_z, _, _ = self.policy.prior_encode(prior_obs)
            prior_z = F.normalize(prior_z, dim=-1)
            rollout_z = torch.where(prior_rollout_mask.unsqueeze(-1), prior_z, encoder_z)
          actions = self.policy.act(torch.cat([student_obs, rollout_z], dim=-1)).detach()
          teacher_actions = self.policy.evaluate(teacher_obs).detach()
          storage["student_obs"][t].copy_(student_obs)
          storage["encoder_obs"][t].copy_(encoder_obs)
          storage["prior_obs"][t].copy_(prior_obs)
          storage["teacher_actions"][t].copy_(teacher_actions)

          obs, rewards, terminated, truncated, infos = self.env.step(actions.to(self.env.device))
          dones = (terminated | truncated).to(self.device)
          rewards = rewards.to(self.device)
          student_obs, teacher_obs, encoder_obs, prior_obs = self._normalize(obs)
          cur_reward_sum += rewards
          cur_episode_length += 1
          new_ids = (dones > 0).nonzero(as_tuple=False)
          rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
          lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
          cur_reward_sum[new_ids] = 0
          cur_episode_length[new_ids] = 0
          if "log" in infos:
            ep_infos.append(infos["log"])

      collection_time = time.time() - start
      learn_start = time.time()
      loss_dict = self._update(storage, it)
      learn_time = time.time() - learn_start
      iteration_time = collection_time + learn_time
      collection_size = self.num_steps_per_env * self.num_envs
      self.tot_timesteps += collection_size
      self.tot_time += iteration_time
      self.current_learning_iteration = it

      for key, value in loss_dict.items():
        self.writer.add_scalar(f"Loss/{key}", value, it)
      self.writer.add_scalar("Policy/mean_noise_std", float(self.policy.action_std.mean().item()), it)
      self.writer.add_scalar("Perf/total_fps", int(collection_size / iteration_time), it)
      self.writer.add_scalar("Perf/collection_time", collection_time, it)
      self.writer.add_scalar("Perf/learning_time", learn_time, it)
      if rewbuffer:
        self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), it)
        self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), it)
      if ep_infos:
        keys = set().union(*(x.keys() for x in ep_infos if isinstance(x, dict)))
        for key in keys:
          vals = []
          for ep_info in ep_infos:
            if isinstance(ep_info, dict) and key in ep_info:
              v = ep_info[key]
              vals.append(float(v.mean().item()) if torch.is_tensor(v) else float(v))
          if vals:
            name = key if "/" in key else f"Episode/{key}"
            self.writer.add_scalar(name, sum(vals) / len(vals), it)

      print(
        f"iter {it}/{tot_iter - 1} behavior={loss_dict['behavior']:.5f} "
        f"kl={loss_dict['kl_loss']:.5f} fps={int(collection_size / iteration_time)} "
        f"reward={(statistics.mean(rewbuffer) if rewbuffer else float('nan')):.3f} "
        f"len={(statistics.mean(lenbuffer) if lenbuffer else float('nan')):.2f}"
      )
      if it % self.save_interval == 0:
        self.save(self.log_dir / f"model_{it}.pt")
      ep_infos.clear()

    self.save(self.log_dir / f"model_{self.current_learning_iteration}.pt")

  def save(self, path: str | Path) -> None:
    torch.save(
      {
        "model_state_dict": self.policy.state_dict(),
        "optimizer_state_dict": self.optimizer.state_dict(),
        "iter": self.current_learning_iteration,
        "obs_norm_state_dict": self.obs_normalizer.state_dict(),
        "teacher_obs_norm_state_dict": self.teacher_obs_normalizer.state_dict(),
        "encoder_obs_norm_state_dict": self.encoder_obs_normalizer.state_dict(),
        "prior_obs_norm_state_dict": self.prior_obs_normalizer.state_dict(),
        "teacher_checkpoint": self.teacher_checkpoint,
        "dims": {
          "student_obs": self.num_student_obs,
          "teacher_obs": self.num_teacher_obs,
          "encoder_obs": self.num_encoder_obs,
          "prior_obs": self.num_prior_obs,
          "actions": self.num_actions,
          "latent": self.latent_dim,
          "encoder_history_length": self.encoder_history_length,
          "prior_history_length": self.prior_history_length,
        },
      },
      path,
    )
