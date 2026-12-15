from __future__ import annotations

import torch
import torch.distributed as dist
from torch import optim
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from my_rsl_rl.modules import PulsePolicy
from my_rsl_rl.storage import PulseStorage


def temporal_loss(mu_q: torch.Tensor, valid: torch.Tensor, world_size: int = 1) -> torch.Tensor:
    """Per-coordinate squared change of full posterior means, with gradients to both frames."""
    squared_step = mu_q.diff(dim=0).square().mean(dim=-1)
    count = valid.sum()
    if world_size > 1:
        dist.all_reduce(count)
    # DDP averages rank gradients. A batch containing only resets contributes zero.
    return (squared_step * valid).sum() * world_size / count.clamp_min(1)


class Pulse:
    """Online action distillation with a conditional KL and temporal regularization."""

    def __init__(
        self,
        policy: PulsePolicy,
        storage: PulseStorage,
        num_learning_epochs: int,
        num_mini_batches: int,
        learning_rate: float,
        weight_decay: float,
        max_grad_norm: float,
        kl_weight: float,
        temporal_weight: float,
        schedule_iterations: int,
        min_learning_rate: float,
        world_size: int = 1,
    ):
        if temporal_weight and storage.dones.shape[0] < 2:
            raise ValueError("Temporal regularization needs at least two rollout steps per environment.")
        self.policy = policy
        self.storage = storage
        self.world_size = world_size
        self.model = DistributedDataParallel(policy) if world_size > 1 else policy
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.max_grad_norm = max_grad_norm
        self.kl_weight = kl_weight
        self.temporal_weight = temporal_weight
        self.optimizer = optim.AdamW(policy.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=schedule_iterations, eta_min=min_learning_rate
        )

    def update(self) -> dict[str, float]:
        device = self.storage.dones.device
        totals = torch.zeros(5, device=device)
        updates = 0
        for _ in range(self.num_learning_epochs):
            for obs, labels, valid in self.storage.batches(self.num_mini_batches):
                actions, latents = self.model(obs)
                action_loss = F.mse_loss(actions, labels)
                kl = self.policy.kl_per_dim(latents)
                kl_loss = kl.mean()
                smooth_loss = temporal_loss(latents.mu_q, valid, self.world_size)
                loss = action_loss + self.kl_weight * kl_loss + self.temporal_weight * smooth_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                totals += torch.stack((action_loss, kl_loss, smooth_loss, loss, grad_norm)).detach()
                updates += 1

        pairs = (~self.storage.dones[:-1]).sum()
        if self.world_size > 1:
            dist.all_reduce(totals)
            dist.all_reduce(pairs)
        totals /= updates * self.world_size
        metrics = dict(zip(("action_loss", "kl_loss", "temporal_loss", "total_loss", "grad_norm"), totals.tolist()))
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
        metrics["valid_pairs"] = pairs.item()
        # Resuming beyond the original horizon would otherwise raise the cosine LR again.
        if self.scheduler.last_epoch < self.scheduler.T_max:
            self.scheduler.step()
        return metrics
