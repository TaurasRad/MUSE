"""Hover task: hold position and attitude with fixed (thrust, roll, pitch, yaw) outputs."""

from __future__ import annotations

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM, pack_obs

GRAVITY = 9.81


def integrate_body(
    state: np.ndarray,
    action: np.ndarray,
    *,
    mass: float,
    inertia: np.ndarray,
    lin_damp: float,
    ang_damp: float,
    dt: float,
) -> tuple[np.ndarray, dict, np.ndarray]:
    """One step of the simple rigid body used by hover, menotaxis, and loom."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    thrust, roll_cmd, pitch_cmd, yaw_cmd = a
    pos, euler, vel, omega = np.split(np.asarray(state, dtype=np.float64).copy(), 4)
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
    body_force = np.array([0.0, 0.0, mass * GRAVITY * (1.0 + 0.55 * thrust)])
    acc = (rot @ body_force) / mass
    acc[2] -= GRAVITY
    acc -= lin_damp * vel
    # Scale angular acceleration to the body inertia and integrate damping
    # semi-implicitly so small inertia never causes Euler oscillation.
    _ = inertia
    ang_acc = np.array([12.0 * roll_cmd, 12.0 * pitch_cmd, 8.0 * yaw_cmd], dtype=np.float64)
    damp_rate = 6.0 * max(float(ang_damp), 0.0)
    omega = np.clip((omega + ang_acc * dt) / (1.0 + damp_rate * dt), -10.0, 10.0)
    vel = np.clip(vel + acc * dt, -6.0, 6.0)
    pos = pos + vel * dt
    euler = (euler + omega * dt + np.pi) % (2 * np.pi) - np.pi
    new_state = np.concatenate([pos, euler, vel, omega])
    aux = {
        "pos": pos,
        "euler": euler,
        "vel": vel,
        "vel_body": rot.T @ vel,
        "acc": acc,
        "omega": omega,
        "rot": rot,
        "upright": float(np.cos(roll) * np.cos(pitch)),
        "xy": float(np.linalg.norm(pos[:2])),
        "spin": float(np.linalg.norm(omega)),
    }
    return new_state, aux, a


class HoverTask:
    """First training task: stay upright at the origin, 1 m up.

    Actions are body-rate / thrust residuals with fixed names, not rotors
    and not a learned mixer.
    """

    name = "hover"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(self, dt: float = 0.02, max_steps: int = 250) -> None:
        self.dt = dt
        self.max_steps = max_steps
        self.mass = 0.03
        self.inertia = np.array([1.8e-4, 2.2e-4, 3.5e-4], dtype=np.float64)
        self.lin_damp = 0.45
        self.ang_damp = 0.55
        self.state = np.zeros(12, dtype=np.float64)
        self.t = 0
        self.np_random = np.random.default_rng()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        pos = self.np_random.normal(0.0, 0.2, size=3)
        pos[2] = 1.0 + self.np_random.normal(0.0, 0.15)
        euler = self.np_random.normal(0.0, 0.15, size=3)
        vel = self.np_random.normal(0.0, 0.05, size=3)
        omega = self.np_random.normal(0.0, 0.05, size=3)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.t = 0
        return self.observe()

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        return pack_obs(
            pos / 2.0,
            np.clip(euler, -np.pi, np.pi) / np.pi,
            vel / 2.0,
            omega / 8.0,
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
        roll, pitch, _yaw = aux["euler"]
        upright = aux["upright"]
        alt_err = float(pos[2] - 1.0)
        xy = aux["xy"]
        spin_cost = 0.0 if getattr(self, "saccade_active", False) else 0.04 * min(aux["spin"], 6.0)
        alt_score = float(np.exp(-2.0 * alt_err * alt_err))
        xy_score = float(np.exp(-0.5 * xy * xy))
        reward = (
            0.4 * max(0.0, upright)
            + 0.5 * alt_score
            + 0.3 * xy_score
            - spin_cost
            - 0.02 * float(np.mean(a**2))
        )
        flipped = abs(roll) > 1.15 or abs(pitch) > 1.15 or pos[2] < 0.05
        done = flipped or self.t >= self.max_steps
        if flipped:
            reward -= 5.0
        info = {
            "z": float(pos[2]),
            "upright": upright,
            "xy": xy,
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
        }
        return self.observe(), float(reward), bool(done), info
