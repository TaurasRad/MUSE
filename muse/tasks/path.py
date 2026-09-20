"""3D path-tracking task with wind, quadratic air-drag, and moving lookahead goals."""

from __future__ import annotations

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM

GRAVITY = 9.81


def _rot_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def make_figure8_path(radius: float = 1.6, z0: float = 1.3, z_amp: float = 0.45, n: int = 360) -> tuple[np.ndarray, np.ndarray, float]:
    """Horizontal lemniscate with a vertical sine so the path is fully 3D."""
    u = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = np.stack(
        [
            radius * np.sin(u),
            radius * np.sin(u) * np.cos(u),
            z0 + z_amp * np.sin(2.0 * u),
        ],
        axis=1,
    )
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return pts, cum, float(cum[-1])


class PathTask:
    """Follow a 3D figure-8 through wind using the same four motor outputs.

    Observations stay 12-D so the fly sensory wiring is unchanged:
    position channels are body-frame error to the lookahead goal, and
    velocity channels are air-relative (ground speed minus wind).
    """

    name = "path"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(
        self,
        dt: float = 0.02,
        max_steps: int = 400,
        lookahead: float = 1.0,
        wind_xy: float = 0.7,
        drag_lin: float = 0.35,
        drag_quad: float = 0.18,
    ) -> None:
        self.dt = dt
        self.max_steps = max_steps
        self.lookahead = lookahead
        self.wind_xy = wind_xy
        self.drag_lin = drag_lin
        self.drag_quad = drag_quad
        self.mass = 0.03
        self.inertia = np.array([1.8e-4, 2.2e-4, 3.5e-4], dtype=np.float64)
        self.ang_damp = 0.55
        self.pts, self.cum, self.path_length = make_figure8_path()
        self.state = np.zeros(12, dtype=np.float64)
        self.wind = np.zeros(3, dtype=np.float64)
        self.gust = np.zeros(3, dtype=np.float64)
        self.s = 0.0
        self.prev_s = 0.0
        self.t = 0
        self.np_random = np.random.default_rng()

    def _point_at(self, s: float) -> np.ndarray:
        s = float(s % self.path_length)
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = int(np.clip(i, 0, len(self.pts) - 1))
        j = (i + 1) % len(self.pts)
        span = self.cum[i + 1] - self.cum[i]
        alpha = 0.0 if span < 1e-8 else (s - self.cum[i]) / span
        return self.pts[i] + alpha * (self.pts[j] - self.pts[i])

    def _nearest_s(self, pos: np.ndarray) -> tuple[float, float]:
        dist = np.linalg.norm(self.pts - pos, axis=1)
        i = int(np.argmin(dist))
        return float(self.cum[i]), float(dist[i])

    def _wind_step(self) -> np.ndarray:
        # Ornstein–Uhlenbeck gusts on top of a steady wind vector.
        self.gust += (-self.gust / 0.8) * self.dt + 0.55 * np.sqrt(self.dt) * self.np_random.normal(0.0, 1.0, size=3)
        self.gust[2] *= 0.4
        return self.wind + self.gust

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        i = int(self.np_random.integers(0, len(self.pts)))
        self.s = float(self.cum[i])
        self.prev_s = self.s
        pos = self.pts[i] + self.np_random.normal(0.0, 0.12, size=3)
        pos[2] = max(pos[2], 0.4)
        tangent = self._point_at(self.s + 0.4) - self._point_at(self.s)
        heading = np.arctan2(tangent[1], tangent[0])
        euler = np.array([0.0, 0.0, heading], dtype=np.float64)
        euler[:2] += self.np_random.normal(0.0, 0.08, size=2)
        vel = 0.4 * tangent / (np.linalg.norm(tangent) + 1e-6)
        omega = self.np_random.normal(0.0, 0.03, size=3)
        self.wind = self.np_random.normal(0.0, self.wind_xy, size=3)
        self.wind[2] *= 0.25
        self.gust = np.zeros(3, dtype=np.float64)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.t = 0
        return self.observe()

    def _goal(self) -> np.ndarray:
        return self._point_at(self.s + self.lookahead)

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        rot = _rot_zyx(*euler)
        goal_err_body = rot.T @ (self._goal() - pos)
        wind = self.wind + self.gust
        air_vel_body = rot.T @ (vel - wind)
        return np.concatenate(
            [
                np.clip(goal_err_body / 2.0, -2.0, 2.0),
                np.clip(euler, -np.pi, np.pi) / np.pi,
                np.clip(air_vel_body / 2.0, -2.0, 2.0),
                np.clip(omega / 8.0, -2.0, 2.0),
            ]
        ).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        thrust, roll_cmd, pitch_cmd, yaw_cmd = a
        pos, euler, vel, omega = np.split(self.state.copy(), 4)
        roll, pitch, yaw = euler
        rot = _rot_zyx(roll, pitch, yaw)

        wind = self._wind_step()
        v_air = vel - wind
        speed = float(np.linalg.norm(v_air))
        drag_acc = -self.drag_lin * v_air - self.drag_quad * speed * v_air

        body_force = np.array([0.0, 0.0, self.mass * GRAVITY * (1.0 + 0.55 * thrust)])
        acc = (rot @ body_force) / self.mass
        acc[2] -= GRAVITY
        acc += drag_acc
        torque = np.array([2.2 * roll_cmd, 2.2 * pitch_cmd, 1.4 * yaw_cmd])
        omega_dot = (torque - self.ang_damp * omega) / self.inertia

        omega = np.clip(omega + omega_dot * self.dt, -10.0, 10.0)
        vel = np.clip(vel + acc * self.dt, -6.0, 6.0)
        pos = pos + vel * self.dt
        euler = (euler + omega * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.state = np.concatenate([pos, euler, vel, omega])
        self.t += 1

        self.prev_s = self.s
        self.s, path_err = self._nearest_s(pos)
        ds = self.s - self.prev_s
        if ds < -0.5 * self.path_length:
            ds += self.path_length
        if ds > 0.5 * self.path_length:
            ds -= self.path_length
        goal_err = float(np.linalg.norm(self._goal() - pos))
        upright = float(np.cos(roll) * np.cos(pitch))
        reward = (
            1.6 * np.clip(ds / 0.08, -1.0, 1.5)
            - 1.5 * min(path_err, 2.5)
            - 0.8 * min(goal_err, 2.5)
            + 0.8 * upright
            - 0.05 * min(float(np.linalg.norm(omega)), 6.0)
            - 0.04 * float(np.mean(a**2))
        )
        flipped = abs(roll) > 1.15 or abs(pitch) > 1.15 or pos[2] < 0.08
        lost = path_err > 3.0
        done = flipped or lost or self.t >= self.max_steps
        if flipped or lost:
            reward -= 2.0
        info = {
            "z": float(pos[2]),
            "upright": upright,
            "path_error": path_err,
            "goal_error": goal_err,
            "progress": float(ds),
            "s": self.s,
            "wind": wind.astype(float).tolist(),
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
        }
        return self.observe(), float(reward), bool(done), info
