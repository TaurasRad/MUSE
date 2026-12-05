"""Menotaxis: keep a random world heading. Heading error is a PFL feature, not the return."""

from __future__ import annotations

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM, pack_obs
from .hover import integrate_body


class MenotaxisTask:
    name = "menotaxis"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(self, dt: float = 0.02, max_steps: int = 250) -> None:
        self.dt = dt
        self.max_steps = max_steps
        self.mass = 0.03
        self.inertia = np.array([1.8e-4, 2.2e-4, 3.5e-4], dtype=np.float64)
        self.lin_damp = 0.35
        self.ang_damp = 0.55
        self.state = np.zeros(12, dtype=np.float64)
        self.goal = 0.0
        self.t = 0
        self.np_random = np.random.default_rng()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.goal = float(self.np_random.uniform(-np.pi, np.pi))
        pos = self.np_random.normal(0.0, 0.15, size=3)
        pos[2] = 1.0 + self.np_random.normal(0.0, 0.1)
        euler = self.np_random.normal(0.0, 0.1, size=3)
        vel = self.np_random.normal(0.0, 0.05, size=3)
        omega = self.np_random.normal(0.0, 0.04, size=3)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.t = 0
        return self.observe()

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        roll, pitch, yaw = euler
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rot = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )
        vel_body = rot.T @ vel
        return pack_obs(
            pos / 2.0,
            np.clip(euler, -np.pi, np.pi) / np.pi,
            vel_body / 2.0,
            omega / 8.0,
            goal=self.goal / np.pi,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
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
        vel = aux["vel"]
        roll, pitch, yaw = aux["euler"]
        direction = np.array([np.cos(self.goal), np.sin(self.goal)])
        progress = float(vel[0] * direction[0] + vel[1] * direction[1])
        alt_err = float(pos[2] - 1.0)
        reward = 0.25 * max(0.0, aux["upright"]) + 0.45 * float(np.exp(-2.0 * alt_err * alt_err)) + 0.6 * progress
        flipped = abs(roll) > 1.15 or abs(pitch) > 1.15 or pos[2] < 0.05 or pos[2] > 2.6
        done = flipped or self.t >= self.max_steps
        if flipped:
            reward -= 5.0
        info = {
            "z": float(pos[2]),
            "upright": aux["upright"],
            "xy": aux["xy"],
            "progress": progress,
            "heading_error": float((self.goal - yaw + np.pi) % (2 * np.pi) - np.pi),
            "reward_pulse": 0.0,
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
        }
        return self.observe(), float(reward), bool(done), info
