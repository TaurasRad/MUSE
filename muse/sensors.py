"""Map drone/body observations onto MaleCNS sensory neurons.

Observation layout (matches FlappingWingHoverEnv.observe):

    0:x  1:y  2:z  3:roll  4:pitch  5:yaw  6:vx  7:vy  8:vz  9:wx  10:wy  11:wz

Wiring is frozen (which sensor drives which cell). Only per-connection
gains and a per-cell bias are learned.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

OBS_DIM = 12
OBS_NAMES = ("x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz", "wx", "wy", "wz")
X, Y, Z, ROLL, PITCH, YAW, VX, VY, VZ, WX, WY, WZ = range(OBS_DIM)


def _side_sign(side: object) -> float:
    text = str(side or "").strip().upper()
    if text in {"R", "RIGHT"}:
        return -1.0
    return 1.0


def classify_sensory_row(type_name: object, subclass: object, superclass: object) -> str:
    t = str(type_name or "")
    sc = str(subclass or "")
    sp = str(superclass or "")
    if sp == "visual_projection" or t.startswith("HS") or t.startswith("VS"):
        if t.startswith("HS"):
            return "visual_hs"
        return "visual_vs"
    if sc == "haltere":
        return "haltere"
    if sc == "wing":
        return "wing"
    if sc == "campaniform sensilla":
        return "campaniform"
    return "other"


def sensory_channel_mask(neurons: pd.DataFrame, sensory_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_sensory, 12) ±1 mask and channel-group labels, in sensory_idx order."""
    rows = neurons.loc[np.asarray(sensory_idx)]
    mask = np.zeros((len(rows), OBS_DIM), dtype=np.float32)
    groups = np.empty(len(rows), dtype=object)
    type_s = rows["type"].fillna("").astype(str).to_numpy()
    subclass = rows["subclass"].fillna("").astype(str).to_numpy()
    super_c = rows["superclass"].fillna("").astype(str).to_numpy()
    if "somaSide" in rows.columns:
        side = rows["somaSide"].fillna(rows.get("rootSide", "")).fillna("").astype(str).to_numpy()
    else:
        side = np.full(len(rows), "")

    for i in range(len(rows)):
        group = classify_sensory_row(type_s[i], subclass[i], super_c[i])
        groups[i] = group
        lr = _side_sign(side[i])
        if group == "visual_hs":
            # Horizontal system: yaw / sideslip optic flow.
            mask[i, [VY, YAW, WZ]] = [1.0, 1.0, lr]
        elif group == "visual_vs":
            # Vertical system: pitch, altitude rate, roll.
            mask[i, [VZ, PITCH, WY]] = [1.0, 1.0, 1.0]
            mask[i, [ROLL, WX]] = [lr, lr]
        elif group == "haltere":
            # Gyro / angular-rate organs.
            mask[i, [WX, WY, WZ, ROLL, PITCH]] = [lr, 1.0, 1.0, lr, 1.0]
        elif group == "wing":
            # Wing load / airspeed.
            mask[i, [VX, VZ, Z]] = [1.0, 1.0, 1.0]
        elif group == "campaniform":
            # Cuticular strain; left/right for roll.
            mask[i, [VX, VZ, WX, ROLL]] = [1.0, 1.0, lr, lr]
        else:
            mask[i, [Z, VX, VY, VZ, WX, WY, WZ]] = 1.0
    return mask, groups


class SensoryEncoder(nn.Module):
    """Inject observations into connectome sensory cells through a frozen channel mask."""

    def __init__(self, mask: np.ndarray) -> None:
        super().__init__()
        mask_t = torch.tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", mask_t)
        self.gain = nn.Parameter(torch.ones_like(mask_t))
        self.bias = nn.Parameter(torch.zeros(mask_t.shape[0]))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (B, 12)  ->  drive: (B, n_sensory)
        weights = self.gain * self.mask
        return torch.tanh(obs @ weights.T + self.bias)


def save_sensor_wiring(
    neurons: pd.DataFrame,
    sensory_idx: np.ndarray,
    out_dir: Path,
) -> dict:
    mask, groups = sensory_channel_mask(neurons, sensory_idx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sensor_wiring.npz"
    np.savez_compressed(
        path,
        mask=mask,
        groups=np.asarray(groups, dtype=object),
        sensory_idx=np.asarray(sensory_idx, dtype=np.int32),
        obs_names=np.asarray(OBS_NAMES),
    )
    counts = {str(g): int((groups == g).sum()) for g in sorted(set(groups))}
    return {"path": str(path), "n_sensory": int(len(groups)), "groups": counts}
