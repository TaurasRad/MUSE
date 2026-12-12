"""A few-thousand-parameter policy for a cheap onboard board.

It reads the compound-eye strip, goal bearing, optic flow, and angular rate,
and writes the four motor axes. It does not carry the MaleCNS graph.
"""

from __future__ import annotations

import torch
from torch import nn

from .outputs import ACT_DIM
from .policy import LOG_STD_MAX, LOG_STD_MIN, _squash_log_prob
from .sensors import EYE_END, EYE_START, GOAL, OBS_DIM, WX, WZ, RunningObsNorm, flow_from_obs

FEAT_DIM = 16
HIDDEN = 64


class TinyFlightPolicy(nn.Module):
    policy_kind = "tiny"
    weight_mode = "tiny"
    circuit_mode = "off"

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.obs_dim = OBS_DIM
        self.act_dim = ACT_DIM
        self.steps = 1
        self.hidden = hidden
        self.saccade_active = False
        self.body = nn.Sequential(
            nn.Linear(FEAT_DIM, hidden),
            nn.Tanh(),
            nn.Linear(hidden, ACT_DIM),
        )
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.2))
        self.obs_norm = RunningObsNorm(OBS_DIM)
        self.critic = nn.Sequential(
            nn.Linear(FEAT_DIM, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.register_buffer("bio_values", torch.zeros(0))
        self.register_buffer("sensory_idx", torch.zeros(0, dtype=torch.long))
        self.register_buffer("prev_action", torch.zeros(1, ACT_DIM))

    def load_state_dict(self, state_dict, *args, **kwargs):
        own = self.state_dict()
        filtered = {k: v for k, v in dict(state_dict).items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
        return super().load_state_dict(filtered, strict=False)

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        horiz, vert, speed, _wx, _wy, _wz = flow_from_obs(obs)
        eye = obs[:, EYE_START:EYE_END]
        goal = obs[:, GOAL : GOAL + 1]
        rates = obs[:, WX : WZ + 1]
        flow = torch.stack((horiz, vert, speed), dim=-1)
        return torch.cat((eye, goal, flow, rates), dim=-1)

    def actor_parameters(self) -> list[nn.Parameter]:
        critic_ids = {id(p) for p in self.critic.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in critic_ids]

    def actor_param_groups(self, lr: float) -> list[dict]:
        std_id = id(self.log_std)
        body = [p for p in self.actor_parameters() if id(p) != std_id]
        groups = []
        if body:
            groups.append({"params": body, "lr": lr})
        groups.append({"params": [self.log_std], "lr": lr * 0.25})
        return groups

    def clamp_log_std(self, lo: float = LOG_STD_MIN, hi: float = LOG_STD_MAX) -> None:
        with torch.no_grad():
            self.log_std.clamp_(lo, hi)

    def critic_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.critic.parameters() if p.requires_grad]

    def weight_prior(self) -> torch.Tensor:
        return self.log_std.new_zeros(())

    def reset_memory(self) -> None:
        self.prev_action.zero_()
        self.saccade_active = False

    def forward(
        self,
        obs: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del prev_action
        feat = self._features(self.obs_norm(obs))
        mean = self.body(feat)
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().expand_as(mean)
        value = self.critic(feat).squeeze(-1)
        self._last_saccade = obs.new_zeros(obs.shape[0])
        self.saccade_active = False
        return mean, std, value

    def note_reward(self, obs, pulse: float) -> None:
        del obs, pulse

    def act(
        self, obs, deterministic: bool = False
    ) -> tuple:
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
    def act_batch(self, obs_batch, prev_action: torch.Tensor, deterministic: bool = False):
        x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.bio_values.device)
        mean, std, value = self.forward(x, prev_action)
        dist = torch.distributions.Normal(mean, std)
        pre = mean if deterministic else dist.sample()
        action = torch.tanh(pre)
        logp, _ = _squash_log_prob(mean, std, action)
        saccade = (self._last_saccade > 0.5).cpu().numpy()
        return (
            action.detach().cpu().numpy().astype("float32", copy=True),
            logp.detach().cpu().numpy().astype("float32", copy=True),
            value.detach().cpu().numpy().astype("float32", copy=True),
            saccade,
            action.detach(),
        )
