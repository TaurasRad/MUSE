"""Compass, PFL3, mushroom body, and loom arbitration.

These are the pieces a one-hop wiring diagram does not compute. They are
fixed circuits: PPO does not train them, and the critic does not write
into the mushroom body. A reward pulse depresses the Kenyon synapses that
were active, and those outputs bias the goal bump.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .outputs import ACT_DIM
from .sensors import GOAL, LOOM_AGE, LOOM_FRONT, LOOM_LAT, YAW, flow_from_obs


class FlightCircuits(nn.Module):
    N_WEDGES = 8
    N_KC = 48

    def __init__(self) -> None:
        super().__init__()
        phases = torch.linspace(0, 2 * math.pi, self.N_WEDGES + 1)[:-1]
        self.register_buffer("phases", phases)
        self.register_buffer("wedge_sin", torch.sin(phases))
        self.register_buffer("wedge_cos", torch.cos(phases))
        n_feat = 6
        proj = torch.zeros(self.N_KC, n_feat)
        generator = torch.Generator().manual_seed(7)
        for i in range(self.N_KC):
            cols = torch.randperm(n_feat, generator=generator)[:3]
            proj[i, cols] = torch.randn(3, generator=generator)
        self.register_buffer("kc_proj", proj)
        self.register_buffer("mb_w", torch.full((2, self.N_KC), 0.15))
        self.mb_lr = 0.05

    def _features(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        horiz, vert, speed, wx, wy, _wz = flow_from_obs(obs)
        goal = obs[:, GOAL]
        feat = torch.stack([horiz, vert, speed, goal, wx, wy], dim=-1)
        return feat, horiz, speed

    def _bump_phase(self, angle_over_pi: torch.Tensor) -> torch.Tensor:
        ang = angle_over_pi * math.pi
        activity = torch.relu(torch.cos(ang.unsqueeze(-1) - self.phases))
        sin_part = (activity * self.wedge_sin).sum(dim=-1)
        cos_part = (activity * self.wedge_cos).sum(dim=-1)
        return torch.atan2(sin_part, cos_part)

    def _mb(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kenyon = torch.relu(feat @ self.kc_proj.T)
        outputs = kenyon @ self.mb_w.T
        return outputs[:, 0] - outputs[:, 1], kenyon

    def forward(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        feat, horiz, speed = self._features(obs)
        bias, _kenyon = self._mb(feat)
        gate = speed / (speed + 0.15)
        # Proprioceptive yaw, corrected by horizontal flow only when airspeed is high.
        heading = obs[:, YAW] + 0.25 * gate * horiz
        goal = obs[:, GOAL] + 0.35 * torch.tanh(bias)
        turn = torch.sin(self._bump_phase(goal) - self._bump_phase(heading))

        lat = obs[:, LOOM_LAT]
        front = obs[:, LOOM_FRONT]
        age = obs[:, LOOM_AGE].clamp(0.0, 1.0)
        threat = (lat.abs() + front).clamp(0.0, 1.0)
        active = threat > 0.2
        inhibit = torch.where(active, 0.85 * threat, obs.new_zeros(threat.shape))
        add = obs.new_zeros(obs.shape[0], ACT_DIM)
        # PFL3 comparison drives yaw and a modest coordinated ENU bank (-roll = bank left).
        # Looming obstacles trigger a banked escape saccade (roll then yaw) plus braking.
        add[:, 1] = -0.25 * turn - 0.85 * lat * (1.0 - age)
        add[:, 2] = -0.45 * front
        add[:, 3] = 0.85 * turn + 1.25 * lat * (0.35 + 0.65 * age)
        add[:, 0] = -0.65 * front
        return {"add": add, "inhibit": inhibit, "saccade": active.float()}

    @torch.no_grad()
    def depress(self, obs: torch.Tensor, pulse: float) -> None:
        """Dopamine-like depression of Kenyon cells that were active on a reward pulse."""
        if pulse <= 0.0:
            return
        feat, _horiz, _speed = self._features(obs)
        _bias, kenyon = self._mb(feat)
        active = (kenyon > 0).float()
        self.mb_w.mul_(1.0 - self.mb_lr * float(pulse) * active)
        self.mb_w.clamp_(min=0.0)
