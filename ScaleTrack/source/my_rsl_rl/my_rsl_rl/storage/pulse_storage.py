from __future__ import annotations

from collections.abc import Iterator

import torch
from tensordict import TensorDict


class PulseStorage:
    """One [time, environment] rollout. Keep whole sequences together when shuffling."""

    def __init__(self, horizon: int, obs: TensorDict, keys: tuple[str, str], num_actions: int, device: str):
        self.num_envs = obs.batch_size[0]
        shape = (horizon, self.num_envs)
        self.observations = TensorDict(
            {key: torch.empty(horizon, *obs[key].shape, device=device, dtype=obs[key].dtype) for key in keys},
            batch_size=shape,
            device=device,
        )
        self.teacher_actions = torch.empty(*shape, num_actions, device=device)
        self.dones = torch.empty(shape, dtype=torch.bool, device=device)

    def record(self, step: int, obs: TensorDict, teacher_actions: torch.Tensor) -> None:
        # The simulator may reuse observation tensors in step().
        for key, values in self.observations.items():
            values[step].copy_(obs[key])
        self.teacher_actions[step].copy_(teacher_actions)

    def batches(self, num_mini_batches: int) -> Iterator[tuple[TensorDict, torch.Tensor, torch.Tensor]]:
        order = torch.randperm(self.num_envs, device=self.dones.device)
        # A small simulation can have fewer environments than the configured batch count.
        for env_ids in order.tensor_split(min(num_mini_batches, self.num_envs)):
            # done[t] describes the transition from observation t to t+1, including timeout resets.
            yield self.observations[:, env_ids], self.teacher_actions[:, env_ids], ~self.dones[:-1, env_ids]
