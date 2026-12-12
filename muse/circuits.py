"""Compass, PFL3, mushroom body, and gentle emergency loom arbitration.

Supplies the pieces a one-hop MaleCNS wiring diagram does not compute on its
own (ring-attractor heading comparison and mushroom-body reward depression),
while keeping fixed reflexes soft so the MaleCNS connectome learns to steer
through obstacles from its multi-sector compound eye.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .outputs import ACT_DIM
from .sensors import (
    EYE_CENTER,
    EYE_END,
    EYE_START,
    GOAL,
    LOOM_AGE,
    LOOM_FRONT,
    LOOM_LAT,
    YAW,
    flow_from_obs,
)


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
        # 2 x 48 Kenyon readout. PPO trains it; depress() still writes the reward tag.
        self.mb_w = nn.Parameter(torch.full((2, self.N_KC), 0.15))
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

        # Attenuate the fixed compass assist when the frontal compound eye sees clutter,
        # so the compass never forces the drone straight into an obstacle on the goal line.
        if obs.shape[1] >= EYE_END:
            eye = obs[:, EYE_START:EYE_END].clamp(0.0, 1.0)
            front_clutter = torch.maximum(
                eye[:, EYE_CENTER],
                0.75 * torch.maximum(eye[:, EYE_CENTER - 1], eye[:, EYE_CENTER + 1]),
            )
        else:
            front_clutter = front.clamp(0.0, 1.0)
        # Dodge starts while there is still room to turn. Clutter can zero the
        # compass; the old 0.1 floor kept steering into the obstacle.
        threat = torch.maximum(lat.abs(), front).clamp(0.0, 1.0)
        emerg = ((threat - 0.25) / 0.75).clamp(0.0, 1.0)
        active = threat > 0.25
        compass_scale = (1.0 - 0.85 * front_clutter).clamp(0.0, 1.0)
        compass_scale = torch.where(active, torch.zeros_like(compass_scale), compass_scale)

        compass = obs.new_zeros(obs.shape[0], ACT_DIM)
        compass[:, 1] = -0.15 * compass_scale * turn
        compass[:, 3] = 0.50 * compass_scale * turn

        # Lateral loom banks then yaws and leaves thrust alone. Frontal loom
        # only trims thrust, so a gap does not pitch the vehicle into the floor.
        # Inhibition stays capped so the connectome is never silenced.
        inhibit = 0.35 * emerg

        reflex = obs.new_zeros(obs.shape[0], ACT_DIM)
        lat_e = lat * emerg
        front_e = front * emerg
        reflex[:, 0] = -0.20 * front_e
        reflex[:, 1] = -0.85 * lat_e * (1.0 - age)
        reflex[:, 2] = 0.0
        reflex[:, 3] = 1.25 * lat_e * (0.35 + 0.65 * age)

        return {
            "compass": compass,
            "reflex": reflex,
            "add": compass + reflex,
            "inhibit": inhibit,
            "saccade": active.float(),
        }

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
