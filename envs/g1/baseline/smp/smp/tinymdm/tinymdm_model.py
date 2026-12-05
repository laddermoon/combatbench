"""TinyMDM diffusion model adapted from MimicKit for CombatBench G1."""

from __future__ import annotations

import torch
import torch.nn as nn
from diffusers.schedulers import DDIMScheduler, DDPMScheduler

from smp.normalizer import Normalizer
from smp.tinymdm.EMA import EMA
from smp.tinymdm.arch import TinyStableMotionDiTModel
from smp.tinymdm.cfg_model import ClassifierFreeSampleModel


class TinyMDMModel(nn.Module):
    def __init__(self, config: dict, device):
        super().__init__()
        self.num_disc_obs_steps = int(config["num_disc_obs_steps"])
        self._obs_dtype = torch.float32
        self._device = torch.device(device)
        self.T = int(config["T"])
        self.input_dim = int(config["input_dim"])
        self.input_channel = int(self.input_dim / self.num_disc_obs_steps)
        self.num_layers = int(config["num_layers"])
        self.dropout = float(config.get("dropout", 0.0))
        self.estimate_mode = config["estimate_mode"]
        self.loss_type = config["loss_type"]
        self.schedule_mode = config["noise_schedule_mode"]
        self.arch_name = config.get("arch_name", "DiT")
        self.model_ema = bool(config.get("model_ema", False))
        self.config = dict(config)

        if self.arch_name != "DiT":
            raise ValueError(f"only unconditional DiT is supported here, got {self.arch_name}")
        self.num_attention_heads = int(config.get("num_attention_heads", 4))
        self.attention_head_dim = int(config.get("attention_head_dim", 64))
        self.dmodel = TinyStableMotionDiTModel(
            in_channels=self.input_channel,
            num_layers=self.num_layers,
            attention_head_dim=self.attention_head_dim,
            num_attention_heads=self.num_attention_heads,
            out_channels=self.input_channel,
            dropout=self.dropout,
        )
        if self.model_ema:
            self.ema_dmodel = EMA(
                self.dmodel,
                beta=float(config["model_ema_decay"]),
                update_every=int(config["model_ema_steps"]),
                update_after_step=int(config["model_ema_update_after"]),
            )

        self.diffusion_scheduler = DDPMScheduler(
            num_train_timesteps=self.T,
            beta_schedule=self.schedule_mode,
            prediction_type=self.estimate_mode,
            clip_sample=False,
        )
        self.ddim_scheduler = DDIMScheduler(
            num_train_timesteps=self.T,
            beta_schedule=self.schedule_mode,
            prediction_type=self.estimate_mode,
            clip_sample=False,
        )
        self.ddim_scheduler.set_timesteps(self.T, device=self._device)
        self.diffusion_scheduler.alphas_cumprod = self.diffusion_scheduler.alphas_cumprod.to(self._device)
        self.diffusion_scheduler.timesteps = self.diffusion_scheduler.timesteps.to(self._device)
        self.obs_normalizer = Normalizer(
            self.input_channel,
            device=self._device,
            dtype=self._obs_dtype,
            std_clip=config.get("normalizer_std_clip", 0.2),
        )

    def update_normalizer(self, samples: torch.Tensor) -> None:
        self.obs_normalizer.record(samples.reshape(-1, self.input_channel).to(self._device))
        self.obs_normalizer.update()

    def normalize(self, samples: torch.Tensor) -> torch.Tensor:
        return self.obs_normalizer.normalize(samples.reshape(-1, self.input_channel)).reshape(samples.shape)

    def unnormalize(self, norm_samples: torch.Tensor) -> torch.Tensor:
        return self.obs_normalizer.unnormalize(norm_samples.reshape(-1, self.input_channel)).reshape(norm_samples.shape)

    def _get_epsilon(self, t, x_noised, pred_x_start):
        alpha_prod_t = self.diffusion_scheduler.alphas_cumprod[t].unsqueeze(-1)
        beta_prod_t = 1.0 - alpha_prod_t
        return (x_noised - pred_x_start * alpha_prod_t ** 0.5) / beta_prod_t ** 0.5

    def _get_sampling_denoiser(self, use_ema=False, cfg_scale=1.0):
        denoiser = self.ema_dmodel if use_ema else self.dmodel
        if cfg_scale != 1.0:
            denoiser = ClassifierFreeSampleModel(denoiser)
        return denoiser

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        bsz = x.shape[0]
        device = x.device
        if timesteps is None:
            timesteps = torch.randint(0, len(self.diffusion_scheduler.timesteps), (bsz,), device=device)
        noise = torch.randn_like(x)
        noised_x = self.diffusion_scheduler.add_noise(x, noise, timesteps)
        pred = self.dmodel(noised_x, timesteps, **kwargs)
        if self.diffusion_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.diffusion_scheduler.config.prediction_type == "sample":
            target = x
        elif self.diffusion_scheduler.config.prediction_type == "v_prediction":
            target = self.diffusion_scheduler.get_velocity(x, noise, timesteps)
        else:
            raise NotImplementedError
        if self.loss_type == "l1":
            return torch.nn.functional.l1_loss(pred, target.squeeze())
        if self.loss_type == "l2":
            return torch.nn.functional.mse_loss(pred, target.squeeze())
        raise NotImplementedError(self.loss_type)

    @torch.no_grad()
    def _sample_with_scheduler(self, denoiser, scheduler, timesteps, shape, batch_size, device, **kwargs):
        x_t = torch.randn(batch_size, *shape, device=device)
        scheduler_output = None
        for t in timesteps:
            timestep = torch.full((batch_size,), int(t), dtype=torch.long, device=device)
            pred = denoiser(x_t, timestep, **kwargs)
            scheduler_output = scheduler.step(pred, int(t), x_t)
            x_t = scheduler_output.prev_sample
        return scheduler_output.pred_original_sample

    @torch.no_grad()
    def sample(self, shape, batch_size, device, sampler="ddpm", num_inference_steps=None, use_ema=False, **kwargs):
        denoiser = self._get_sampling_denoiser(use_ema=use_ema, cfg_scale=kwargs.get("cfg_scale", 1.0))
        if sampler == "ddpm":
            scheduler = self.diffusion_scheduler
            timesteps = scheduler.timesteps
        elif sampler == "ddim":
            self.ddim_scheduler.set_timesteps(num_inference_steps or self.T, device=device)
            scheduler = self.ddim_scheduler
            timesteps = scheduler.timesteps
        else:
            raise ValueError(f"unsupported sampler {sampler}")
        return self._sample_with_scheduler(denoiser, scheduler, timesteps, shape, batch_size, device, **kwargs)

    @torch.no_grad()
    def sample_ema(self, shape, batch_size, device, sampler="ddpm", num_inference_steps=None, **kwargs):
        return self.sample(shape, batch_size, device, sampler, num_inference_steps, use_ema=True, **kwargs)

    @torch.no_grad()
    def ESM_SDS_loss(self, norm_x_obs: torch.Tensor, t_lst=None, **kwargs) -> torch.Tensor:
        denoiser = self._get_sampling_denoiser(use_ema=self.model_ema, cfg_scale=kwargs.get("cfg_scale", 1.0))
        t_lst = [22, 15, 8] if t_lst is None else t_lst
        bsz = norm_x_obs.shape[0]
        device = norm_x_obs.device
        losses = []
        for t_value in t_lst:
            t = torch.full((bsz,), int(t_value), dtype=torch.long, device=device)
            noise = torch.randn_like(norm_x_obs)
            noised = self.diffusion_scheduler.add_noise(norm_x_obs, noise, t)
            pred = denoiser(noised, timestep=t, **kwargs)
            step_out = self.ddim_scheduler.step(pred, int(t_value), noised)
            x0_pred = step_out.pred_original_sample
            eps_pred = self._get_epsilon(t=t, x_noised=noised, pred_x_start=x0_pred)
            pred_err = eps_pred - noise
            losses.append(torch.mean(pred_err**2, dim=list(range(1, noised.dim()))))
        return torch.stack(losses, dim=1)
