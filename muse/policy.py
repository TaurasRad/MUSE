"""Connectome graph with trainable synapse weights and a fixed motor readout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .connectome import FLIGHT_DIR, load_flight_graph
from .outputs import ACT_DIM, motor_pools, FixedMotorReadout
from .sensors import OBS_DIM, SensoryEncoder, sensory_channel_mask


class ConnectomeFlightPolicy(nn.Module):
    """Sparse message-passing controller.

    Frozen: which synapses exist, which sensors hit which cells, and which
    motor pools mean thrust/roll/pitch/yaw.
    Learned: synapse weights, sensory gains, four pool scales, a critic.
    """

    def __init__(
        self,
        graph_dir: Path | None = None,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        steps: int = 4,
        leak: float = 0.2,
    ) -> None:
        super().__init__()
        packed = load_flight_graph(graph_dir or FLIGHT_DIR)
        npz = packed["npz"]
        data = torch.tensor(npz["data"], dtype=torch.float32)
        indices = torch.tensor(npz["indices"], dtype=torch.int64)
        indptr = torch.tensor(npz["indptr"], dtype=torch.int64)
        n = int(len(indptr) - 1)

        self.n = n
        self.steps = steps
        self.leak = leak
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        counts = (indptr[1:] - indptr[:-1]).to(torch.long)
        rows = torch.repeat_interleave(torch.arange(n, dtype=torch.long), counts)
        self.csr_values = nn.Parameter(data)
        self.register_buffer("csr_indices", indices)
        self.register_buffer("csr_rows", rows)
        self.register_buffer("sensory_idx", torch.tensor(npz["sensory_idx"], dtype=torch.long))
        self.register_buffer("motor_idx", torch.tensor(npz["motor_idx"], dtype=torch.long))

        mask, groups = sensory_channel_mask(packed["neurons"], npz["sensory_idx"])
        self.sensory = SensoryEncoder(mask)
        self.sensor_groups = list(groups)
        self.motor = FixedMotorReadout(motor_pools(packed["neurons"], npz["motor_idx"]))
        self.bias = nn.Parameter(torch.zeros(n))
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def load_state_dict(self, state_dict, *args, **kwargs):
        state = dict(state_dict)
        if "gain" in state:
            base = state.get("csr_values", self.csr_values.detach())
            state["csr_values"] = base * torch.nn.functional.softplus(state.pop("gain"))
        return super().load_state_dict(state, *args, **kwargs)

    def _sparse_values(self) -> torch.Tensor:
        return self.csr_values

    def _spmm(self, h: torch.Tensor) -> torch.Tensor:
        values = self._sparse_values()
        edge_h = h[:, self.csr_indices] * values.unsqueeze(0)
        out = h.new_zeros(h.shape[0], self.n)
        out.scatter_add_(1, self.csr_rows.unsqueeze(0).expand_as(edge_h), edge_h)
        return out

    def hidden(self, obs: torch.Tensor) -> torch.Tensor:
        h = obs.new_zeros(obs.shape[0], self.n)
        drive = self.sensory(obs) if self.sensory_idx.numel() else None
        for _ in range(self.steps):
            if drive is not None:
                h = h.index_copy(1, self.sensory_idx, drive)
            incoming = self._spmm(h) + self.bias
            h = (1.0 - self.leak) * torch.tanh(incoming) + self.leak * h
        return h

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.hidden(obs)
        mean = self.motor(h)
        std = self.log_std.exp().expand_as(mean)
        value = self.critic(obs).squeeze(-1)
        return mean, std, value

    def act(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.csr_values.device).unsqueeze(0)
        mean, std, value = self.forward(x)
        dist = torch.distributions.Normal(mean, std)
        action = mean if deterministic else dist.sample()
        action = action.clamp(-1.0, 1.0)
        logp = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return (
            action.squeeze(0).detach().cpu().numpy(),
            logp.squeeze(0),
            entropy.squeeze(0),
            value.squeeze(0),
        )
