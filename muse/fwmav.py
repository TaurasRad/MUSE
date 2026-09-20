"""Minimal two-wing flapping-wing vehicle for connectome training.

This is a quasi-steady FWMAV, not a quadrotor: two wings make lift, and
left/right amplitude difference makes roll. A connectome policy outputs
stroke commands, not rotor RPM.
"""

from __future__ import annotations

import numpy as np

from .sensors import OBS_DIM

ACT_DIM = 4  # left amp, right amp, frequency, pitch bias


class FlappingWingHoverEnv:
    def __init__(self, dt: float = 0.01, hover_amp: float = 0.55) -> None:
        self.dt = dt
        self.hover_amp = hover_amp
        self.mass = 0.018  # ~18 g hummingbird-scale FWMAV
        self.arm = 0.05
        self.inertia = np.array([4.0e-5, 5.0e-5, 6.0e-5], dtype=np.float64)
        self.lift_coeff = 0.291  # two wings at hover_amp cancel gravity
        self.drag_coeff = 0.05
        self.pitch_coeff = 0.008
        self.lin_damp = 0.35
        self.ang_damp = 0.25
        self.max_steps = 400
        self.state = np.zeros(12, dtype=np.float64)
        self.t = 0
        self.np_random = np.random.default_rng()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        pos = self.np_random.normal(0.0, 0.15, size=3)
        pos[2] = 1.0 + self.np_random.normal(0.0, 0.1)
        euler = self.np_random.normal(0.0, 0.12, size=3)
        vel = self.np_random.normal(0.0, 0.05, size=3)
        omega = self.np_random.normal(0.0, 0.05, size=3)
        self.state = np.concatenate([pos, euler, vel, omega]).astype(np.float64)
        self.t = 0
        return self.observe()

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        return np.concatenate(
            [
                pos / 2.0,
                np.clip(euler, -np.pi, np.pi) / np.pi,
                vel / 2.0,
                omega / 8.0,
            ]
        ).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        left = self.hover_amp * (1.0 + 0.35 * a[0])
        right = self.hover_amp * (1.0 + 0.35 * a[1])
        freq = 34.0 * (1.0 + 0.15 * a[2])
        pitch_bias = 0.25 * a[3]

        pos, euler, vel, omega = np.split(self.state.copy(), 4)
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

        # Quasi-steady: lift ~ (stroke amp * frequency)^2 per wing.
        lift_l = self.lift_coeff * (left * freq / 34.0) ** 2
        lift_r = self.lift_coeff * (right * freq / 34.0) ** 2
        body_force = np.array(
            [
                self.drag_coeff * (lift_l + lift_r) * 0.15 * pitch_bias,
                0.0,
                lift_l + lift_r,
            ]
        )
        world_force = rot @ body_force
        world_force[2] -= 9.81 * self.mass
        acc = world_force / self.mass - self.lin_damp * vel

        torque = np.array(
            [
                self.arm * (lift_r - lift_l),
                self.pitch_coeff * pitch_bias * (lift_l + lift_r),
                0.25 * self.arm * (lift_r - lift_l) * np.sin(pitch),
            ]
        )
        omega_dot = (torque - self.ang_damp * omega) / self.inertia

        omega = np.clip(omega + omega_dot * self.dt, -12.0, 12.0)
        vel = np.clip(vel + acc * self.dt, -8.0, 8.0)
        pos = pos + vel * self.dt
        euler = euler + omega * self.dt
        euler = (euler + np.pi) % (2 * np.pi) - np.pi
        self.state = np.concatenate([pos, euler, vel, omega])
        self.t += 1

        upright = float(np.cos(roll) * np.cos(pitch))
        alt_err = float(pos[2] - 1.0)
        xy = float(np.linalg.norm(pos[:2]))
        spin = float(np.linalg.norm(omega))
        effort = float(np.mean(a**2))
        reward = (
            1.2 * upright
            - 2.5 * min(abs(alt_err), 2.0)
            - 1.4 * min(xy, 2.0)
            - 0.08 * min(spin, 8.0)
            - 0.05 * effort
        )
        flipped = abs(roll) > 1.2 or abs(pitch) > 1.2 or pos[2] < 0.05
        done = flipped or self.t >= self.max_steps
        if flipped:
            reward -= 2.0
        return self.observe(), float(reward), bool(done), {"upright": upright, "z": float(pos[2])}
