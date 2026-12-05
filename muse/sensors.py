"""Map drone/body observations onto MaleCNS sensory neurons.

Kinematic channels (the plant still owns these):

    0:x  1:y  2:z  3:roll  4:pitch  5:yaw  6:vx  7:vy  8:vz  9:wx  10:wy  11:wz

Context channels the compass, mushroom body, and loom pulse read:

    12:goal heading/pi  13:loom escape sign  14:frontal loom  15:saccade age

HS/VS see optic flow, not Euler angles. Flow is gated by airspeed, so it
collapses in hover and the haltere rate path is what remains. Wing and
campaniform cells see airspeed and the previous thrust command.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

KIN_DIM = 12
GOAL, LOOM_LAT, LOOM_FRONT, LOOM_AGE = 12, 13, 14, 15
OBS_DIM = 16
OBS_NAMES = (
    "x",
    "y",
    "z",
    "roll",
    "pitch",
    "yaw",
    "vx",
    "vy",
    "vz",
    "wx",
    "wy",
    "wz",
    "goal",
    "loom_lat",
    "loom_front",
    "loom_age",
)
X, Y, Z, ROLL, PITCH, YAW, VX, VY, VZ, WX, WY, WZ = range(KIN_DIM)

# Columns of the derived sensory feature vector (not the raw observation).
F_VX, F_VY, F_VZ, F_SPEED, F_HORIZ, F_VERT, F_WX, F_WY, F_WZ, F_THRUST, F_VENTRAL, F_DIV = range(12)
SCENE_DISTANCE = 1.0
HOVER_FLOW = 0.15


def _side_sign(side: object) -> float:
    text = str(side or "").strip().upper()
    if text in {"R", "RIGHT"}:
        return -1.0
    return 1.0


def _is_right(instance: object, soma_side: object) -> bool:
    inst = str(instance or "")
    side = str(soma_side or "").upper()
    return inst.endswith("_R") or side in {"R", "RIGHT"}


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


def flow_from_obs(obs: torch.Tensor, raw_obs: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
    """Horizontal flow, vertical flow, airspeed, and angular rate.

    Translational and rotational visual flow share one airspeed gate.
    Ground-relative distance comes from raw altitude so ventral flow scales as 1 / z.
    """
    vx, vy, vz = obs[:, VX], obs[:, VY], obs[:, VZ]
    wx, wy, wz = obs[:, WX], obs[:, WY], obs[:, WZ]
    speed = torch.sqrt(vx * vx + vy * vy + vz * vz + 1e-8)
    gate = speed / (speed + HOVER_FLOW)
    src = obs if raw_obs is None else raw_obs
    height = (2.0 * src[:, Z]).clamp(0.2, 3.0)
    horiz = gate * (vy / height - wz)
    vert = gate * (vz / height - wy)
    return horiz, vert, speed, wx, wy, wz


def sensory_features(
    obs: torch.Tensor,
    prev_action: torch.Tensor | None,
    raw_obs: torch.Tensor | None = None,
) -> torch.Tensor:
    """12-D features the frozen sensory mask reads. No roll/pitch/yaw angles."""
    horiz, vert, speed, wx, wy, wz = flow_from_obs(obs, raw_obs=raw_obs)
    src = obs if raw_obs is None else raw_obs
    height = (2.0 * src[:, Z]).clamp(0.2, 3.0)
    raw_speed = torch.sqrt(src[:, VX].pow(2) + src[:, VY].pow(2) + src[:, VZ].pow(2) + 1e-8)
    # Ventral optic flow (v / z) and vertical divergence (vz / z) give a biological height cue.
    ventral = ((0.35 + raw_speed) / height - 1.0).clamp(-3.0, 3.0)
    div = (src[:, VZ] / height).clamp(-3.0, 3.0)
    feat = obs.new_zeros(obs.shape[0], KIN_DIM)
    feat[:, F_VX] = obs[:, VX]
    feat[:, F_VY] = obs[:, VY]
    feat[:, F_VZ] = obs[:, VZ]
    feat[:, F_SPEED] = speed
    feat[:, F_HORIZ] = horiz
    feat[:, F_VERT] = vert
    feat[:, F_WX] = wx
    feat[:, F_WY] = wy
    feat[:, F_WZ] = wz
    if prev_action is not None:
        feat[:, F_THRUST] = prev_action[:, 0]
    feat[:, F_VENTRAL] = ventral
    feat[:, F_DIV] = div
    return feat


def pack_obs(
    *parts: np.ndarray,
    goal: float | None = None,
    loom_lat: float = 0.0,
    loom_front: float = 0.0,
    loom_age: float = 0.0,
) -> np.ndarray:
    """Stack kinematic parts and write the compass / loom context channels."""
    kin = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts])
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    n = min(KIN_DIM, int(kin.shape[0]))
    obs[:n] = kin[:n]
    obs[GOAL] = float(obs[YAW] if goal is None else goal)
    obs[LOOM_LAT] = float(loom_lat)
    obs[LOOM_FRONT] = float(loom_front)
    obs[LOOM_AGE] = float(loom_age)
    return obs


def sensory_channel_mask(neurons: pd.DataFrame, sensory_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_sensory, 12) ±1 mask over derived features, plus group labels."""
    rows = neurons.loc[np.asarray(sensory_idx)]
    mask = np.zeros((len(rows), KIN_DIM), dtype=np.float32)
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
            mask[i, F_HORIZ] = lr
        elif group == "visual_vs":
            mask[i, [F_VERT, F_WX, F_VENTRAL, F_DIV]] = [1.0, lr, 1.0, 1.0]
        elif group == "haltere":
            mask[i, [F_WX, F_WY, F_WZ]] = [lr, 1.0, 1.0]
        elif group == "wing":
            mask[i, [F_SPEED, F_THRUST]] = [1.0, 1.0]
        elif group == "campaniform":
            mask[i, [F_SPEED, F_WX, F_THRUST]] = [1.0, lr, 0.5]
        else:
            mask[i, [F_SPEED, F_WX, F_WY, F_WZ]] = 1.0
    return mask, groups


def bilateral_indices(
    neurons: pd.DataFrame,
    sensory_idx: np.ndarray,
    groups: np.ndarray,
) -> dict[str, np.ndarray]:
    """Graph indices for left/right HS and H2. Coupling uses these, not trained weights."""
    hs_left: list[int] = []
    hs_right: list[int] = []
    idx = np.asarray(sensory_idx)
    for i, gid in enumerate(idx):
        if groups[i] != "visual_hs":
            continue
        row = neurons.loc[int(gid)]
        bucket = hs_right if _is_right(row.get("instance", ""), row.get("somaSide", "")) else hs_left
        bucket.append(int(gid))

    h2_left: list[int] = []
    h2_right: list[int] = []
    types = neurons["type"].fillna("").astype(str)
    for gid, tname in types.items():
        if not str(tname).upper().startswith("H2"):
            continue
        row = neurons.loc[int(gid)]
        bucket = h2_right if _is_right(row.get("instance", ""), row.get("somaSide", "")) else h2_left
        bucket.append(int(gid))

    def arr(values: list[int]) -> np.ndarray:
        return np.asarray(values, dtype=np.int64)

    return {
        "hs_left": arr(hs_left),
        "hs_right": arr(hs_right),
        "h2_left": arr(h2_left),
        "h2_right": arr(h2_right),
    }


class RunningObsNorm(nn.Module):
    """Welford normalizer. Updated on rollout observations, frozen during the PPO pass."""

    def __init__(self, dim: int, clip: float = 5.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1.0))
        self.clip = clip

    def update(self, obs: torch.Tensor) -> None:
        x = obs.detach()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        batch = int(x.shape[0])
        if batch == 0:
            return
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        n = self.count
        total = n + batch
        delta = batch_mean - self.mean
        self.mean.copy_(self.mean + delta * (batch / total))
        merged = self.var * n + batch_var * batch + delta.pow(2) * n * batch / total
        self.var.copy_(merged / total)
        self.count.copy_(total)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        y = (obs - self.mean) / torch.sqrt(self.var + 1e-6)
        return y.clamp(-self.clip, self.clip)


class SensoryEncoder(nn.Module):
    """Add derived sensory current through a frozen channel mask.

    Gains and per-cell bias train. The efference gain is a fixed buffer:
    the previous roll and yaw are removed from the ipsilateral HS drive.
    """

    def __init__(self, mask: np.ndarray, side: np.ndarray, is_hs: np.ndarray) -> None:
        super().__init__()
        mask_t = torch.tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", mask_t)
        self.register_buffer("side", torch.tensor(side, dtype=torch.float32))
        self.register_buffer("is_hs", torch.tensor(is_hs, dtype=torch.float32))
        self.register_buffer("efference", torch.tensor(0.35))
        self.gain = nn.Parameter(torch.full_like(mask_t, 0.2))
        self.bias = nn.Parameter(torch.zeros(mask_t.shape[0]))

    def forward(
        self,
        obs: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        raw_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = sensory_features(obs, prev_action, raw_obs=raw_obs)
        drive = torch.tanh(feat @ (self.gain * self.mask).T + self.bias)
        if prev_action is not None and self.is_hs.any():
            turn = prev_action[:, 1] + prev_action[:, 3]
            copy = self.efference * self.side * self.is_hs * turn.unsqueeze(-1)
            drive = drive - copy
        return drive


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
