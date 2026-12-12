"""Connectome graph with trainable weight modes, compound-eye sensory drive, and learnable circuit arbitration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .circuits import FlightCircuits
from .connectome import FLIGHT_DIR, load_flight_graph, transmitter_class_ids
from .outputs import ACT_DIM, FixedMotorReadout, descending_pools, motor_pools
from .sensors import (
    OBS_DIM,
    RunningObsNorm,
    SensoryEncoder,
    _side_sign,
    bilateral_indices,
    expanded_sensory_indices,
    sensory_channel_mask,
)

WEIGHT_MODES = ("unlocked", "type_scale", "frozen")
CIRCUIT_MODES = ("learnable", "fixed", "off")
_SCALE_AT_ONE = math.log(math.e - 1.0)
LOG_STD_MIN = -2.0
LOG_STD_MAX = -0.8


def _squash_log_prob(mean: torch.Tensor, std: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.distributions.Normal]:
    """Log density of a tanh-squashed diagonal Normal, evaluated at the plant action."""
    dist = torch.distributions.Normal(mean, std)
    clipped = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    pre = 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))
    logp = dist.log_prob(pre) - torch.log(1.0 - clipped.pow(2) + 1e-6)
    return logp.sum(-1), dist


class ConnectomeFlightPolicy(nn.Module):
    """Sparse MaleCNS message-passing controller with compound-eye vision.

    `unlocked` trains every synapse. `type_scale` trains one positive scale
    per presynaptic transmitter class and multiplies the frozen counts.
    `frozen` trains sensory gains, motor-pool scales, biases, and the critic.
    `circuit_mode` controls how the auxiliary compass/emergency circuits blend
    with the MaleCNS connectome (`learnable` by default, or `fixed` / `off`).
    """

    def __init__(
        self,
        graph_dir: Path | None = None,
        steps: int = 3,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        weight_mode: str = "type_scale",
        circuit_mode: str = "learnable",
    ) -> None:
        super().__init__()
        if weight_mode not in WEIGHT_MODES:
            raise ValueError(f"weight_mode must be one of {WEIGHT_MODES}, got {weight_mode!r}")
        if circuit_mode not in CIRCUIT_MODES:
            raise ValueError(f"circuit_mode must be one of {CIRCUIT_MODES}, got {circuit_mode!r}")
        packed = load_flight_graph(graph_dir or FLIGHT_DIR)
        npz = packed["npz"]
        neurons = packed["neurons"]
        indptr = npz["indptr"].astype(np.int64)
        indices = npz["indices"].astype(np.int64)
        data = npz["data"].astype(np.float32)

        n = len(indptr) - 1
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        self.n = n
        self.steps = steps
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.weight_mode = weight_mode
        self.circuit_mode = circuit_mode
        self.leak = 0.5

        edge_class = transmitter_class_ids(neurons, indices)
        n_classes = int(edge_class.max()) + 1 if len(edge_class) else 1

        self.register_buffer("csr_rows", torch.tensor(rows, dtype=torch.long))
        self.register_buffer("csr_indices", torch.tensor(indices, dtype=torch.long))
        self.register_buffer("bio_values", torch.tensor(data, dtype=torch.float32))
        self.register_buffer("edge_class", torch.tensor(edge_class, dtype=torch.long))

        if weight_mode == "unlocked":
            self.csr_values = nn.Parameter(torch.tensor(data, dtype=torch.float32))
            self.register_buffer("class_scale", torch.full((n_classes,), _SCALE_AT_ONE))
        elif weight_mode == "type_scale":
            self.register_buffer("csr_values", torch.tensor(data, dtype=torch.float32))
            self.class_scale = nn.Parameter(torch.full((n_classes,), _SCALE_AT_ONE))
        else:
            self.register_buffer("csr_values", torch.tensor(data, dtype=torch.float32))
            self.register_buffer("class_scale", torch.full((n_classes,), _SCALE_AT_ONE))

        # Expand sensory drive to include all MaleCNS visual projection/OL cells and
        # visuomotor target DNs (DNp loom + DNa/DNg steering).
        expanded_idx = expanded_sensory_indices(neurons, npz["sensory_idx"])
        self.register_buffer("sensory_idx", torch.tensor(expanded_idx, dtype=torch.long))
        self.register_buffer("motor_left", torch.tensor(npz["motor_left_idx"], dtype=torch.long))
        self.register_buffer("motor_right", torch.tensor(npz["motor_right_idx"], dtype=torch.long))
        self.register_buffer("motor_idx", torch.tensor(npz["motor_idx"], dtype=torch.long))

        mask, groups = sensory_channel_mask(neurons, expanded_idx)
        self.sensory_groups = groups
        rows_s = neurons.loc[expanded_idx]
        if "somaSide" in rows_s.columns:
            side_col = rows_s["somaSide"].fillna(rows_s.get("rootSide", "")).fillna("")
        else:
            side_col = np.full(len(rows_s), "")
        side_s = np.asarray([_side_sign(v) for v in side_col], dtype=np.float32)
        is_hs = np.asarray([1.0 if g == "visual_hs" else 0.0 for g in groups], dtype=np.float32)
        self.sensory = SensoryEncoder(mask, side_s, is_hs)

        pairs = bilateral_indices(neurons, expanded_idx, groups)
        for key, vals in pairs.items():
            self.register_buffer(key, torch.tensor(vals, dtype=torch.long))
        self.register_buffer("hs_couple", torch.tensor(0.2))
        self.saccade_active = False

        pools = motor_pools(neurons, npz["motor_idx"])
        self.dn_pools = descending_pools(neurons, npz["dn_idx"] if "dn_idx" in npz else None)
        pools.update(self.dn_pools)
        self.motor = FixedMotorReadout(pools)
        self.circuits = FlightCircuits()

        if circuit_mode == "learnable":
            # Sigmoid-gated blend: PPO can dial compass assist & emergency reflex up or down
            # as the MaleCNS connectome learns full visuomotor navigation.
            self.compass_logit = nn.Parameter(torch.tensor(0.4))
            self.reflex_logit = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("compass_logit", torch.tensor(0.4))
            self.register_buffer("reflex_logit", torch.tensor(0.0))

        self.bias = nn.Parameter(torch.zeros(n))
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))
        self.obs_norm = RunningObsNorm(obs_dim)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.register_buffer("prev_action", torch.zeros(1, act_dim))

    def load_state_dict(self, state_dict, *args, **kwargs):
        state = dict(state_dict)
        if "gain" in state:
            base = state.get("csr_values", self.csr_values.detach())
            state["csr_values"] = base * torch.nn.functional.softplus(state.pop("gain"))
        own = self.state_dict()
        filtered = {k: v for k, v in state.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
        return super().load_state_dict(filtered, strict=False)

    def actor_parameters(self) -> list[nn.Parameter]:
        critic_ids = {id(p) for p in self.critic.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in critic_ids]

    def actor_param_groups(self, lr: float) -> list[dict]:
        """Separate readout/transmitter/arbitration scales, visuomotor sensory gains, action std, and core biases."""
        fast_ids = {
            id(self.motor.scale),
            id(self.motor.bias),
            id(self.class_scale),
            id(self.compass_logit),
            id(self.reflex_logit),
        }
        sensory_ids = {
            id(self.sensory.gain),
            id(self.sensory.bias),
        }
        if isinstance(self.circuits.mb_w, nn.Parameter):
            sensory_ids.add(id(self.circuits.mb_w))
        std_id = id(self.log_std)
        fast = [p for p in self.actor_parameters() if id(p) in fast_ids]
        sensory = [p for p in self.actor_parameters() if id(p) in sensory_ids]
        std_params = [p for p in self.actor_parameters() if id(p) == std_id]
        slow = [
            p
            for p in self.actor_parameters()
            if id(p) not in fast_ids and id(p) not in sensory_ids and id(p) != std_id
        ]
        groups: list[dict] = []
        if fast:
            groups.append({"params": fast, "lr": lr * 3.0})
        if sensory:
            groups.append({"params": sensory, "lr": lr * 1.0})
        if std_params:
            groups.append({"params": std_params, "lr": lr * 0.25})
        if slow:
            groups.append({"params": slow, "lr": lr * 0.05})
        return groups

    def clamp_log_std(self, lo: float = LOG_STD_MIN, hi: float = LOG_STD_MAX) -> None:
        with torch.no_grad():
            self.log_std.clamp_(lo, hi)

    def critic_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.critic.parameters() if p.requires_grad]

    def synapse_values(self) -> torch.Tensor:
        if self.weight_mode == "type_scale":
            scale = torch.nn.functional.softplus(self.class_scale)[self.edge_class]
            return self.bio_values * scale
        if self.weight_mode == "frozen":
            return self.bio_values
        return self.csr_values

    def weight_prior(self) -> torch.Tensor:
        if self.weight_mode == "frozen":
            return self.bio_values.new_zeros(())
        return (self.synapse_values() - self.bio_values).pow(2).mean()

    def reset_memory(self) -> None:
        self.prev_action.zero_()
        self.saccade_active = False

    def _spmm(self, h: torch.Tensor) -> torch.Tensor:
        values = self.synapse_values()
        edge_h = h[:, self.csr_indices] * values.unsqueeze(0)
        out = h.new_zeros(h.shape[0], self.n)
        out.scatter_add_(1, self.csr_rows.unsqueeze(0).expand_as(edge_h), edge_h)
        return out

    def _bilateral(self, h: torch.Tensor) -> torch.Tensor:
        if self.hs_left.numel() == 0 or self.hs_right.numel() == 0:
            return h
        left = h.index_select(1, self.hs_left).mean(dim=1, keepdim=True)
        right = h.index_select(1, self.hs_right).mean(dim=1, keepdim=True)
        onto_left = right
        onto_right = left
        if self.h2_right.numel():
            onto_left = onto_left + h.index_select(1, self.h2_right).mean(dim=1, keepdim=True)
        if self.h2_left.numel():
            onto_right = onto_right + h.index_select(1, self.h2_left).mean(dim=1, keepdim=True)
        extra = torch.zeros_like(h)
        extra[:, self.hs_left] = self.hs_couple * onto_left
        extra[:, self.hs_right] = self.hs_couple * onto_right
        return h + extra

    def hidden(
        self,
        obs: torch.Tensor,
        prev_action: torch.Tensor | None,
        raw_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = obs.new_zeros(obs.shape[0], self.n)
        drive = self.sensory(obs, prev_action, raw_obs=raw_obs) if self.sensory_idx.numel() else None
        for _ in range(self.steps):
            incoming = self._spmm(h) + self.bias
            h = (1.0 - self.leak) * torch.tanh(incoming) + self.leak * h
            if drive is not None:
                h = h.index_add(1, self.sensory_idx, drive)
            h = self._bilateral(h)
        return h

    def _align_prev(self, obs: torch.Tensor, prev_action: torch.Tensor | None) -> torch.Tensor:
        if prev_action is None:
            prev = self.prev_action
            if prev.shape[0] == obs.shape[0]:
                return prev
            return prev[:1].expand(obs.shape[0], -1)
        if prev_action.ndim == 1:
            prev_action = prev_action.unsqueeze(0)
        return prev_action

    def forward(
        self,
        obs: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prev = self._align_prev(obs, prev_action)
        normed = self.obs_norm(obs)
        h = self.hidden(normed, prev, raw_obs=obs)
        raw = self.motor(h)
        if self.circuit_mode == "off":
            mean = raw
            flag = obs.new_zeros(obs.shape[0])
        else:
            shaped = self.circuits(obs)
            if self.circuit_mode == "learnable":
                c_gain = torch.sigmoid(self.compass_logit)
                r_gain = torch.sigmoid(self.reflex_logit)
            else:
                c_gain = 1.0
                r_gain = 1.0
            inhibit = r_gain * shaped["inhibit"]
            mean = raw * (1.0 - inhibit.unsqueeze(-1)) + c_gain * shaped["compass"] + r_gain * shaped["reflex"]
            flag = shaped["saccade"].detach().reshape(-1)
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().expand_as(mean)
        value = self.critic(normed).squeeze(-1)
        self._last_saccade = flag
        self.saccade_active = bool(flag[0].item() > 0.5) if flag.numel() else False
        return mean, std, value

    def note_reward(self, obs: np.ndarray, pulse: float) -> None:
        if pulse <= 0.0:
            return
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.bio_values.device).unsqueeze(0)
        self.circuits.depress(x, pulse)

    def act(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.bio_values.device).unsqueeze(0)
        mean, std, value = self.forward(x, self.prev_action)
        dist = torch.distributions.Normal(mean, std)
        pre = mean if deterministic else dist.sample()
        action = torch.tanh(pre)
        logp, _ = _squash_log_prob(mean, std, action)
        entropy = dist.entropy().sum(-1)
        self.prev_action.copy_(action.detach().view(1, -1))
        return (
            action.squeeze(0).detach().cpu().numpy(),
            logp.squeeze(0),
            entropy.squeeze(0),
            value.squeeze(0),
        )

    @torch.no_grad()
    def act_batch(
        self,
        obs_batch: np.ndarray,
        prev_action: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        """Batched forward/sample across N parallel environments on the active device."""
        x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.bio_values.device)
        mean, std, value = self.forward(x, prev_action)
        dist = torch.distributions.Normal(mean, std)
        pre = mean if deterministic else dist.sample()
        action = torch.tanh(pre)
        logp, _ = _squash_log_prob(mean, std, action)
        saccade = (self._last_saccade > 0.5).cpu().numpy()
        return (
            action.detach().cpu().numpy().astype(np.float32, copy=True),
            logp.detach().cpu().numpy().astype(np.float32, copy=True),
            value.detach().cpu().numpy().astype(np.float32, copy=True),
            saccade,
            action.detach(),
        )


def policy_from_checkpoint(packed, device: torch.device | str | None = None):
    """Build a policy in the checkpoint's weight mode. Old files were unlocked."""
    state = packed["model"] if isinstance(packed, dict) and "model" in packed else packed
    kind = "connectome"
    mode = "unlocked"
    circuit_mode = "learnable"
    if isinstance(packed, dict):
        kind = str(packed.get("policy_kind", "connectome"))
        mode = str(packed.get("weight_mode", "unlocked"))
        circuit_mode = str(packed.get("circuit_mode", "learnable"))
    if kind == "tiny":
        from .tiny import TinyFlightPolicy

        policy = TinyFlightPolicy()
    else:
        policy = ConnectomeFlightPolicy(weight_mode=mode, circuit_mode=circuit_mode)
    if device is not None:
        policy = policy.to(device)
    policy.load_state_dict(state)
    return policy
