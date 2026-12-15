"""Residual PULSE student for online distillation from a frozen tracker."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from tensordict import TensorDict
from torch import nn

from my_rsl_rl.networks import MLP


class PulseLatents(NamedTuple):
    mu_p: torch.Tensor
    delta: torch.Tensor

    @property
    def mu_q(self) -> torch.Tensor:
        return self.mu_p + self.delta


class _DecoderLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, activate: bool = True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, output_dim), nn.ELU() if activate else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PulseDecoder(nn.Module):
    """Inject the latent at every layer and emit raw joint actions."""

    def __init__(self, proprio_dim: int, num_actions: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.fc1 = _DecoderLayer(latent_dim + proprio_dim, hidden_dim)
        self.fc2 = _DecoderLayer(latent_dim + hidden_dim, hidden_dim)
        self.out = _DecoderLayer(latent_dim + hidden_dim, num_actions, activate=False)

    def forward(self, latent: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        h1 = self.fc1(torch.cat((latent, proprio), dim=-1))
        h2 = self.fc2(torch.cat((latent, h1), dim=-1))
        return self.out(torch.cat((latent, h2), dim=-1))


class PulsePolicy(nn.Module):
    """The only reference-conditioned path is the posterior's mean residual."""

    def __init__(
        self,
        proprio_dim: int,
        task_shape: tuple[int, int] | list[int],
        num_actions: int,
        obs_groups: dict[str, list[str]],
        hidden_dim: int = 256,
        latent_dim: int = 32,
        frame_dim: int = 128,
        latent_std: float = 0.3,
    ):
        super().__init__()
        if not math.isfinite(latent_std) or latent_std <= 0:
            raise ValueError("latent_std must be finite and positive for the Gaussian KL.")
        self.latent_std = latent_std
        self.log_variance = 2 * math.log(latent_std)
        (self.proprio_key,) = obs_groups["policy"]
        (self.task_key,) = obs_groups["target"]
        frames, features = task_shape
        self.policy_config = {
            "proprio_dim": proprio_dim,
            "task_shape": list(task_shape),
            "num_actions": num_actions,
            "obs_groups": obs_groups,
            "hidden_dim": hidden_dim,
            "latent_dim": latent_dim,
            "frame_dim": frame_dim,
            "latent_std": latent_std,
        }
        self.prior = MLP(proprio_dim, latent_dim, [hidden_dim, hidden_dim])
        self.frame_encoder = nn.Sequential(nn.Linear(features, frame_dim), nn.ELU())
        self.posterior = MLP(proprio_dim + frames * frame_dim, latent_dim, [hidden_dim, hidden_dim])
        self.decoder = PulseDecoder(proprio_dim, num_actions, hidden_dim, latent_dim)

    def encode(self, obs: TensorDict) -> PulseLatents:
        proprio, task = obs[self.proprio_key], obs[self.task_key]
        # The tracker consumes the original frame offsets (0..32). Never edit its shared tensor.
        goal = torch.cat((task[..., :-1], task[..., -1:] / 32.0), dim=-1)
        frames = self.frame_encoder(goal).flatten(-2)
        delta = self.posterior(torch.cat((proprio, frames), dim=-1))
        return PulseLatents(self.prior(proprio), delta)

    def kl_per_dim(self, latents: PulseLatents) -> torch.Tensor:
        """KL(q || p) with shared fixed variance and mu_q = mu_p + delta."""
        return 0.5 * (latents.delta / self.latent_std).square()

    def forward(self, obs: TensorDict, deterministic: bool = False) -> tuple[torch.Tensor, PulseLatents]:
        latents = self.encode(obs)
        z = latents.mu_q
        if not deterministic:
            z = z + self.latent_std * torch.randn_like(z)
        return self.decoder(z, obs[self.proprio_key]), latents

    @torch.no_grad()
    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        return self(obs, deterministic=True)[0]

    @torch.no_grad()
    def act_prior(self, proprio: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        z = self.prior(proprio)
        if not deterministic:
            z = z + self.latent_std * torch.randn_like(z)
        return self.decoder(z, proprio)


def load_pulse_policy(checkpoint: dict, device: str | torch.device = "cpu") -> PulsePolicy:
    """Load a residual PULSE student for playback or evaluation."""
    policy = PulsePolicy(**checkpoint["policy_config"])
    policy.load_state_dict(checkpoint["model_state_dict"])
    return policy.to(device).eval()
