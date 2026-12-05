"""One loom cue per episode. Lateral success is a turn away. Frontal success is a thrust drop."""

from __future__ import annotations

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import EYE_CENTER, EYE_SECTORS, OBS_DIM, pack_obs
from .hover import integrate_body


class LoomTask:
    name = "loom"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(self, dt: float = 0.02, max_steps: int = 180, cue_at: int = 20, window: int = 8) -> None:
        self.dt = dt
        self.max_steps = max_steps
        self.cue_at = cue_at
        self.window = window
        self.mass = 0.03
        self.inertia = np.array([1.8e-4, 2.2e-4, 3.5e-4], dtype=np.float64)
        self.lin_damp = 0.45
        self.ang_damp = 0.55
        self.state = np.zeros(12, dtype=np.float64)
        self.kind = "front"
        self.escape = 0.0
        self.resolved = False
        self.t = 0
        self.np_random = np.random.default_rng()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.kind = str(self.np_random.choice(["left", "right", "front"]))
        # Positive loom_lat is the escape turn (away from a lateral threat).
        self.escape = {"left": 1.0, "right": -1.0, "front": 0.0}[self.kind]
        self.resolved = False
        pos = np.array([0.0, 0.0, 1.0]) + self.np_random.normal(0.0, 0.05, size=3)
        euler = self.np_random.normal(0.0, 0.05, size=3)
        vel = self.np_random.normal(0.0, 0.02, size=3)
        omega = self.np_random.normal(0.0, 0.02, size=3)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.t = 0
        return self.observe()

    def _cue(self) -> tuple[float, float, float]:
        if self.t < self.cue_at:
            return 0.0, 0.0, 0.0
        age = float(np.clip((self.t - self.cue_at) / max(1, self.window), 0.0, 1.0))
        if age >= 1.0:
            return 0.0, 0.0, 1.0
        if self.kind == "front":
            return 0.0, 1.0, age
        return self.escape, 0.0, age

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        lat, front, age = self._cue()
        eye = np.zeros(EYE_SECTORS, dtype=np.float32)
        if front > 0.0:
            eye[EYE_CENTER] = front
            eye[EYE_CENTER - 1] = 0.7 * front
            eye[EYE_CENTER + 1] = 0.7 * front
        elif lat > 0.0:
            # Escape left => obstacle looming in the right eye.
            eye[EYE_CENTER + 1 :] = np.array([1.0, 0.8, 0.5, 0.25], dtype=np.float32) * lat
        elif lat < 0.0:
            # Escape right => obstacle looming in the left eye.
            eye[:EYE_CENTER] = np.array([0.25, 0.5, 0.8, 1.0], dtype=np.float32) * (-lat)
        return pack_obs(
            pos / 2.0,
            np.clip(euler, -np.pi, np.pi) / np.pi,
            vel / 2.0,
            omega / 8.0,
            loom_lat=lat,
            loom_front=front,
            loom_age=age,
            eye=eye,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        lat, front, _age = self._cue()
        state, aux, a = integrate_body(
            self.state,
            action,
            mass=self.mass,
            inertia=self.inertia,
            lin_damp=self.lin_damp,
            ang_damp=self.ang_damp,
            dt=self.dt,
        )
        self.state = state
        self.t += 1
        pos = aux["pos"]
        roll, pitch, _yaw = aux["euler"]
        reward = 0.05
        pulse = 0.0
        if not self.resolved and (abs(lat) > 0.0 or front > 0.0):
            if front > 0.5 and a[0] < -0.25:
                reward += 2.0
                self.resolved = True
                pulse = 1.0
            elif abs(lat) > 0.0 and lat * (a[3] - a[1]) > 0.4:
                reward += 2.0
                self.resolved = True
                pulse = 1.0
        flipped = abs(roll) > 1.15 or abs(pitch) > 1.15 or pos[2] < 0.05
        done = flipped or self.t >= self.max_steps
        if flipped:
            reward -= 5.0
        info = {
            "z": float(pos[2]),
            "upright": aux["upright"],
            "xy": aux["xy"],
            "loom": self.kind,
            "escaped": self.resolved,
            "reward_pulse": pulse,
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
        }
        return self.observe(), float(reward), bool(done), info
