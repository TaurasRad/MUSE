"""Map drone/body observations and compound-eye visual sectors onto MaleCNS neurons.

Kinematic channels (the plant still owns these):

    0:x  1:y  2:z  3:roll  4:pitch  5:yaw  6:vx  7:vy  8:vz  9:wx  10:wy  11:wz

Context channels (compass + fallback loom summary):

    12:goal heading/pi  13:loom escape sign  14:frontal loom  15:saccade age

Compound-eye horizontal retinal array (9 sectors, +90 deg left to -90 deg right):

    16:eye_l4  17:eye_l3  18:eye_l2  19:eye_l1  20:eye_c
    21:eye_r1  22:eye_r2  23:eye_r3  24:eye_r4

Each eye sector carries normalized proximity / local retinal looming in [0, 1]
(0 = open gap, 1 = close approaching obstacle), directly analogous to a 1D ToF
depth strip, stereo horizon slice, or monocular optic-flow profile.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

KIN_DIM = 12
GOAL, LOOM_LAT, LOOM_FRONT, LOOM_AGE = 12, 13, 14, 15
EYE_SECTORS = 9
EYE_START = 16
EYE_END = EYE_START + EYE_SECTORS
EYE_LEFT = (0, 1, 2, 3)
EYE_CENTER = 4
EYE_RIGHT = (5, 6, 7, 8)
# Sector center azimuths in body frame (+theta = left, -theta = right).
EYE_ANGLES = np.linspace(0.5 * math.pi, -0.5 * math.pi, EYE_SECTORS, dtype=np.float64)
EYE_NAMES = (
    "eye_l4",
    "eye_l3",
    "eye_l2",
    "eye_l1",
    "eye_c",
    "eye_r1",
    "eye_r2",
    "eye_r3",
    "eye_r4",
)

OBS_DIM = EYE_END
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
    *EYE_NAMES,
)
X, Y, Z, ROLL, PITCH, YAW, VX, VY, VZ, WX, WY, WZ = range(KIN_DIM)

# Columns of the derived 24-D sensory feature vector fed into MaleCNS neurons.
(
    F_VX,
    F_VY,
    F_VZ,
    F_SPEED,
    F_HORIZ,
    F_VERT,
    F_WX,
    F_WY,
    F_WZ,
    F_THRUST,
    F_VENTRAL,
    F_DIV,
    F_EYE_L4,
    F_EYE_L3,
    F_EYE_L2,
    F_EYE_L1,
    F_EYE_C,
    F_EYE_R1,
    F_EYE_R2,
    F_EYE_R3,
    F_EYE_R4,
    F_EYE_BAL,
    F_GOAL_SIN,
    F_GOAL_COS,
) = range(24)
SENSORY_FEAT_DIM = 24
F_EYE_SLICE = slice(F_EYE_L4, F_EYE_R4 + 1)
F_EYE_LEFT = (F_EYE_L4, F_EYE_L3, F_EYE_L2, F_EYE_L1)
F_EYE_RIGHT = (F_EYE_R1, F_EYE_R2, F_EYE_R3, F_EYE_R4)

SCENE_DISTANCE = 1.0
HOVER_FLOW = 0.15

_LOOM_DN_RE = re.compile(r"^(?:DNp0[1234679]|DNp11)(?:$|[^0-9])", re.IGNORECASE)
_STEER_DN_RE = re.compile(r"^(?:DNa0[23]|DNg02)(?:$|[^0-9])", re.IGNORECASE)
_VISUAL_LOOM_RE = re.compile(r"^(?:LC|LPLC|OCG|vCal|Nod|MeVP|LPi|V1|Am1)", re.IGNORECASE)


def _side_sign(side: object) -> float:
    text = str(side or "").strip().upper()
    if text in {"R", "RIGHT"} or text.endswith("_R"):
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
    if t.startswith("HS") or t == "H2":
        return "visual_hs"
    if t.startswith("VS"):
        return "visual_vs"
    if _VISUAL_LOOM_RE.match(t) or sp in {"visual_projection", "ol_intrinsic"}:
        return "visual_loom"
    if sp == "descending_neuron":
        if _LOOM_DN_RE.match(t):
            return "dn_loom"
        if _STEER_DN_RE.match(t):
            return "dn_steer"
    if sc == "haltere":
        return "haltere"
    if sc == "wing":
        return "wing"
    if sc == "campaniform sensilla":
        return "campaniform"
    return "other"


def expanded_sensory_indices(neurons: pd.DataFrame, base_sensory_idx: np.ndarray) -> np.ndarray:
    """Include all MaleCNS visual projection, optic-lobe, and visuomotor target DNs."""
    base = np.asarray(base_sensory_idx, dtype=np.int64)
    type_s = neurons["type"].fillna("").astype(str)
    super_c = neurons["superclass"].fillna("").astype(str)
    extra_mask = (
        super_c.isin(["visual_projection", "ol_intrinsic"])
        | ((super_c == "descending_neuron") & (type_s.str.match(_LOOM_DN_RE) | type_s.str.match(_STEER_DN_RE)))
    )
    extra = neurons.index[extra_mask].to_numpy(dtype=np.int64)
    return np.unique(np.concatenate([base, extra])).astype(np.int32)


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
    """24-D visuomotor + mechanosensory features for the MaleCNS sensory layer."""
    horiz, vert, speed, wx, wy, wz = flow_from_obs(obs, raw_obs=raw_obs)
    src = obs if raw_obs is None else raw_obs
    height = (2.0 * src[:, Z]).clamp(0.2, 3.0)
    raw_speed = torch.sqrt(src[:, VX].pow(2) + src[:, VY].pow(2) + src[:, VZ].pow(2) + 1e-8)
    # Ventral optic flow (v / z) and vertical divergence (vz / z) give a biological height cue.
    ventral = ((0.35 + raw_speed) / height - 1.0).clamp(-3.0, 3.0)
    div = (src[:, VZ] / height).clamp(-3.0, 3.0)

    feat = obs.new_zeros(obs.shape[0], SENSORY_FEAT_DIM)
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

    # Compound-eye sectors and egocentric goal heading are always read from raw physical obs.
    if src.shape[1] >= EYE_END:
        eye = src[:, EYE_START:EYE_END].clamp(0.0, 1.0)
        feat[:, F_EYE_SLICE] = eye
        # Forward-weighted left-minus-right retinal clutter balance (+ => left blocked, steer right).
        w_l = eye.new_tensor([0.5, 0.8, 1.0, 1.2])
        w_r = eye.new_tensor([1.2, 1.0, 0.8, 0.5])
        left_load = (eye[:, :4] * w_l).sum(dim=-1) / w_l.sum()
        right_load = (eye[:, 5:9] * w_r).sum(dim=-1) / w_r.sum()
        feat[:, F_EYE_BAL] = (left_load - right_load).clamp(-1.0, 1.0)
    elif src.shape[1] > LOOM_FRONT:
        # Backward compatibility for legacy 16-D vectors.
        feat[:, F_EYE_C] = src[:, LOOM_FRONT].clamp(0.0, 1.0)
        feat[:, F_EYE_BAL] = (-src[:, LOOM_LAT]).clamp(-1.0, 1.0)

    # Egocentric goal bearing error (body frame): sin > 0 means goal is to the left.
    goal_err = (src[:, GOAL] - src[:, YAW]) * math.pi
    feat[:, F_GOAL_SIN] = torch.sin(goal_err)
    feat[:, F_GOAL_COS] = torch.cos(goal_err)
    return feat


def pack_obs(
    *parts: np.ndarray,
    goal: float | None = None,
    loom_lat: float = 0.0,
    loom_front: float = 0.0,
    loom_age: float = 0.0,
    eye: np.ndarray | None = None,
) -> np.ndarray:
    """Stack kinematic parts, compass/loom context, and optional 9-sector compound eye."""
    kin = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts])
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    n = min(KIN_DIM, int(kin.shape[0]))
    obs[:n] = kin[:n]
    obs[GOAL] = float(obs[YAW] if goal is None else goal)
    obs[LOOM_LAT] = float(loom_lat)
    obs[LOOM_FRONT] = float(loom_front)
    obs[LOOM_AGE] = float(loom_age)
    if eye is not None:
        arr = np.asarray(eye, dtype=np.float32).reshape(-1)
        m = min(EYE_SECTORS, int(arr.shape[0]))
        obs[EYE_START : EYE_START + m] = np.clip(arr[:m], 0.0, 1.0)
    return obs


def sensory_channel_mask(neurons: pd.DataFrame, sensory_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_sensory, 24) biological channel mask over derived features, plus group labels."""
    rows = neurons.loc[np.asarray(sensory_idx)]
    mask = np.zeros((len(rows), SENSORY_FEAT_DIM), dtype=np.float32)
    groups = np.empty(len(rows), dtype=object)
    type_s = rows["type"].fillna("").astype(str).to_numpy()
    subclass = rows["subclass"].fillna("").astype(str).to_numpy()
    super_c = rows["superclass"].fillna("").astype(str).to_numpy()
    inst = rows["instance"].fillna("").astype(str).to_numpy() if "instance" in rows.columns else np.full(len(rows), "")
    if "somaSide" in rows.columns:
        side = rows["somaSide"].fillna(rows.get("rootSide", "")).fillna("").astype(str).to_numpy()
    else:
        side = np.full(len(rows), "")

    # Track per-hemisphere index among visual_loom cells so they tile peripheral -> frontal sectors.
    loom_counter = {"L": 0, "R": 0}

    for i in range(len(rows)):
        group = classify_sensory_row(type_s[i], subclass[i], super_c[i])
        groups[i] = group
        right = _is_right(inst[i], side[i])
        lr = -1.0 if right else 1.0
        ipsi = F_EYE_RIGHT if right else F_EYE_LEFT
        # Order ipsilateral sectors from inner-frontal -> outer-peripheral.
        ipsi_inner_to_outer = ipsi if right else tuple(reversed(ipsi))

        if group == "visual_hs":
            mask[i, F_HORIZ] = lr
            mask[i, list(ipsi_inner_to_outer)] = [0.9, 0.7, 0.5, 0.35]
            mask[i, F_EYE_BAL] = lr
        elif group == "visual_vs":
            mask[i, [F_VERT, F_WX, F_VENTRAL, F_DIV]] = [1.0, lr, 1.0, 1.0]
            mask[i, [F_EYE_C, ipsi_inner_to_outer[0], ipsi_inner_to_outer[1]]] = [0.6, 0.5, 0.3]
        elif group == "visual_loom":
            hemi = "R" if right else "L"
            k = loom_counter[hemi] % 4
            loom_counter[hemi] += 1
            # Retinotopic receptive field: peaked on one ipsilateral sector + neighbors + frontal center.
            rf = np.array([0.35, 0.35, 0.35, 0.35], dtype=np.float32)
            rf[k] = 1.0
            if k > 0:
                rf[k - 1] = 0.65
            if k < 3:
                rf[k + 1] = 0.65
            mask[i, list(ipsi_inner_to_outer)] = rf
            mask[i, F_EYE_C] = 0.85 if k <= 1 else 0.45
            mask[i, F_EYE_BAL] = lr * 0.75
        elif group == "dn_loom":
            # Looming target DNs (DNp01/03/06/11 etc.) receive ipsilateral eye sectors + frontal loom.
            mask[i, list(ipsi_inner_to_outer)] = [1.0, 0.85, 0.6, 0.4]
            mask[i, F_EYE_C] = 1.0
            mask[i, F_EYE_BAL] = lr
        elif group == "dn_steer":
            # Compass/flight steering DNs (DNa02/03, DNg02): goal bearing + visual gap balance.
            # FixedMotorReadout computes turn = right - left (+turn = left), so goal-left (+sin)
            # drives right (-lr), while left-eye clutter (+bal) drives left (+lr) to steer right.
            mask[i, F_GOAL_SIN] = -lr
            mask[i, F_GOAL_COS] = 0.8
            mask[i, F_EYE_BAL] = lr
            mask[i, F_EYE_C] = -0.8
            mask[i, F_SPEED] = 0.5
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

    def __init__(self, dim: int, clip: float = 5.0, min_var: float = 0.04) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1.0))
        self.clip = clip
        self.min_var = min_var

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
        # Variance floor keeps zero-activity hover/menotaxis eye channels from exploding on AvoidBench.
        denom = torch.sqrt(self.var.clamp(min=self.min_var) + 1e-6)
        y = (obs - self.mean) / denom
        return y.clamp(-self.clip, self.clip)


class SensoryEncoder(nn.Module):
    """Add derived sensory current through a frozen biological channel mask.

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
    expanded = expanded_sensory_indices(neurons, sensory_idx)
    mask, groups = sensory_channel_mask(neurons, expanded)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sensor_wiring.npz"
    np.savez_compressed(
        path,
        mask=mask,
        groups=np.asarray(groups, dtype=object),
        sensory_idx=np.asarray(expanded, dtype=np.int32),
        obs_names=np.asarray(OBS_NAMES),
    )
    counts = {str(g): int((groups == g).sum()) for g in sorted(set(groups))}
    return {"path": str(path), "n_sensory": int(len(groups)), "groups": counts}
