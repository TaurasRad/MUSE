"""Fixed motor-neuron readout: four named flight axes.

Wing motor cells are pooled by biological role. Training may scale each
pool, but cannot remap which neurons mean thrust vs roll vs pitch vs yaw.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import torch
from torch import nn

ACTION_NAMES = ("thrust", "roll", "pitch", "yaw")
ACT_DIM = len(ACTION_NAMES)

_POWER = re.compile(r"(?i)DLMn|DVMn")
_PITCH = re.compile(r"(?i)TTMn|STTMm|tpn MN|tp[12] MN|tergopleural")
_YAW = re.compile(r"(?i)^b1 MN")
_STEER = re.compile(r"(?i)^(?:b[123]|i[12]|iii1|hg[1-4]|hi[12]|hiii2) MN")


def _side_is_right(instance: object, soma_side: object) -> bool:
    inst = str(instance or "")
    side = str(soma_side or "").upper()
    if inst.endswith("_R") or side in {"R", "RIGHT"}:
        return True
    return False


def motor_pools(neurons: pd.DataFrame, motor_idx: np.ndarray) -> dict[str, np.ndarray]:
    rows = neurons.loc[np.asarray(motor_idx)]
    types = rows["type"].fillna("").astype(str).to_numpy()
    inst = rows["instance"].fillna("").astype(str).to_numpy()
    side = rows["somaSide"].fillna("").astype(str).to_numpy()
    graph_idx = np.asarray(motor_idx, dtype=np.int64)

    power, pitch, yaw_l, yaw_r, steer_l, steer_r = [], [], [], [], [], []
    for i, t in enumerate(types):
        gid = int(graph_idx[i])
        right = _side_is_right(inst[i], side[i])
        if _POWER.search(t):
            power.append(gid)
        elif _PITCH.search(t):
            pitch.append(gid)
        elif _YAW.search(t):
            (yaw_r if right else yaw_l).append(gid)
        elif _STEER.search(t):
            (steer_r if right else steer_l).append(gid)
        else:
            (steer_r if right else steer_l).append(gid)
    return {
        "power": np.asarray(power, dtype=np.int64),
        "pitch": np.asarray(pitch, dtype=np.int64),
        "yaw_left": np.asarray(yaw_l, dtype=np.int64),
        "yaw_right": np.asarray(yaw_r, dtype=np.int64),
        "steer_left": np.asarray(steer_l, dtype=np.int64),
        "steer_right": np.asarray(steer_r, dtype=np.int64),
    }


def _mean_or_zero(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    if idx.numel() == 0:
        return h.new_zeros(h.shape[0])
    return h.index_select(1, idx).mean(dim=1)


class FixedMotorReadout(nn.Module):
    """Map motor-neuron rates onto (thrust, roll, pitch, yaw)."""

    def __init__(self, pools: dict[str, np.ndarray]) -> None:
        super().__init__()
        for name, ids in pools.items():
            self.register_buffer(name, torch.tensor(ids, dtype=torch.long))
        self.scale = nn.Parameter(torch.ones(ACT_DIM))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        thrust = _mean_or_zero(h, self.power)
        roll = _mean_or_zero(h, self.steer_right) - _mean_or_zero(h, self.steer_left)
        pitch = _mean_or_zero(h, self.pitch)
        yaw = _mean_or_zero(h, self.yaw_right) - _mean_or_zero(h, self.yaw_left)
        raw = torch.stack([thrust, roll, pitch, yaw], dim=-1)
        return torch.tanh(self.scale * raw)

    def pool_sizes(self) -> dict[str, int]:
        return {
            "power": int(self.power.numel()),
            "pitch": int(self.pitch.numel()),
            "yaw_left": int(self.yaw_left.numel()),
            "yaw_right": int(self.yaw_right.numel()),
            "steer_left": int(self.steer_left.numel()),
            "steer_right": int(self.steer_right.numel()),
        }
