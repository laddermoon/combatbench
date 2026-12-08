"""Upper actor loading for Plan B: latent policy + frozen motion decoder."""

import sys

import torch
from torch import nn

HOLOMOTION_ROOT = "/data1/mono/things/combatbench-research/learn/HoloMotion"
if HOLOMOTION_ROOT not in sys.path:
    sys.path.insert(0, HOLOMOTION_ROOT)

from holoboxing.evaluation.runtime.representation import project_xz, rot_xz  # noqa: E402
from holoboxing.training.motion_prior import unit_vector  # noqa: E402

CHECKPOINT_640 = "/data1/mono/things/combatbench-research/learn/reproduce/holoboxing/runs/paper/boxing-rl-long/model_640.pt"


def mlp(width, output, hidden_dims):
    layers = []
    for hidden in hidden_dims:
        layers.extend((nn.Linear(width, hidden), nn.ELU()))
        width = hidden
    layers.append(nn.Linear(width, output))
    return nn.Sequential(*layers)


class FrozenDecoder(nn.Module):
    """MotionDecoder semantics: mean + scale * network(unit_vector(latent)),
    then XZ rotation projection."""

    def __init__(self, mean, scale, hidden=(256, 512)):
        super().__init__()
        self.network = mlp(32, 225, hidden)
        self.register_buffer("reference_mean", mean)
        self.register_buffer("reference_scale", scale)

    def forward(self, latent):
        value = self.reference_mean + self.reference_scale * self.network(
            unit_vector(latent)
        )
        points = value.reshape(-1, 5, 5, 9)
        return torch.cat(
            (points[..., :3], rot_xz(project_xz(points[..., 3:]))), -1
        ).flatten(1)


class UpperActor(nn.Module):
    """latent_policy(obs[..., :1095]) -> unit latent; decode via frozen decoder."""

    def __init__(self, hidden=(256, 128)):
        super().__init__()
        self.latent_policy = mlp(1095, 32, hidden)

    def latent(self, observations):
        return unit_vector(self.latent_policy(observations[..., :1095]))

    def forward(self, observations):
        return self.latent(observations)


def load_upper_actor(checkpoint=CHECKPOINT_640, role="ego", device="cpu"):
    """Reconstruct actor+decoder from the selfplay checkpoint."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = saved["policy"]
    prefix = f"taskpolicy_{role}."
    mean = policy[prefix + "decoder.reference_mean"]
    scale = policy[prefix + "decoder.reference_scale"]
    decoder = FrozenDecoder(mean, scale)
    actor = UpperActor()

    dec_state = {
        k[len(prefix + "decoder.network."):]: v
        for k, v in policy.items()
        if k.startswith(prefix + "decoder.network.")
    }
    decoder.network.load_state_dict(dec_state, strict=True)
    lat_state = {
        k[len(prefix + "latent_policy."):]: v
        for k, v in policy.items()
        if k.startswith(prefix + "latent_policy.")
    }
    actor.latent_policy.load_state_dict(lat_state, strict=True)
    std = policy[f"std_{role}"].detach().clone()

    decoder.eval().requires_grad_(False)
    norm_state = {
        k[len("actor_ego."):]: v
        for k, v in saved["normalizers"].items()
        if k.startswith("actor_ego.")
    } if "normalizers" in saved else None
    actor.to(device)
    decoder.to(device)
    return actor, decoder, std, saved, norm_state


class ObsNormalizer:
    """Frozen deployment normalizer: history1080 + task15 + zeros2."""

    def __init__(self, norm_state, device):
        self.self_mean = norm_state["self_mean"].float().to(device)
        self.self_std = norm_state["self_variance"].clamp_min(1e-6).sqrt().float().to(device)
        self.task_mean = norm_state["task_mean"].float().to(device)
        self.task_std = norm_state["task_variance"].clamp_min(1e-6).sqrt().float().to(device)

    def __call__(self, obs):
        history = obs[..., :1080]
        current = history[..., -108:]
        other = obs[..., 1080:1095]
        task = torch.cat((current, other), -1)
        h = ((history - self.self_mean.repeat(10)) / self.self_std.repeat(10)).clamp(-10, 10)
        t = (((task - self.task_mean) / self.task_std).clamp(-10, 10))[..., -15:]
        return torch.cat((h, t, torch.zeros_like(current[..., :2])), -1)


class UpperPolicy(torch.nn.Module if False else object):
    """Convenience wrapper: deterministic or sampling forward to target_pose225."""

    def __init__(self, actor, decoder, std, normalizer=None):
        self.actor = actor
        self.decoder = decoder
        self.log_std = torch.nn.Parameter(std.clone())  # std stored as log
        self.normalizer = normalizer
        self.device = next(actor.parameters()).device

    def normalize(self, obs):
        return self.normalizer(obs) if self.normalizer is not None else obs

    def mean_latent(self, obs):
        return self.actor.latent(self.normalize(obs))

    def decode(self, raw_latent):
        return self.decoder(raw_latent)

    def sample(self, obs):
        mean = self.actor.latent(self.normalize(obs))
        std = self.log_std.exp().to(obs.device)
        noise = torch.randn_like(mean) * std
        action = mean + noise
        return action, mean, std

    def log_prob(self, action, mean, std):
        var = std ** 2
        return (-0.5 * ((action - mean) ** 2 / var + torch.log(var) + torch.log(torch.tensor(2 * torch.pi, device=action.device)))).sum(-1)

    def deterministic_target(self, obs):
        return self.decoder(self.actor.latent(self.normalize(obs)))
