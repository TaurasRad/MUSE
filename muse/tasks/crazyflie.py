"""Crazyflie nano-quad plant via gym-pybullet-drones.

The fly graph still outputs (thrust, roll, pitch, yaw). This module mixes
those four axes into the four Crazyflie 2.X rotors and steps PyBullet.
"""

from __future__ import annotations

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM, pack_obs
from .path import _rot_zyx, make_figure8_path

# CF2X mixer: columns are roll, pitch, yaw (from DSLPIDControl).
CF2X_MIXER = np.array(
    [
        [-0.5, -0.5, -1.0],
        [-0.5, 0.5, 1.0],
        [0.5, 0.5, -1.0],
        [0.5, -0.5, 1.0],
    ],
    dtype=np.float64,
)


def axes_to_rpm_action(thrust: float, roll: float, pitch: float, yaw: float) -> np.ndarray:
    motors = 0.65 * thrust + 0.40 * (CF2X_MIXER @ np.array([roll, pitch, yaw], dtype=np.float64))
    return np.clip(motors, -1.0, 1.0).astype(np.float32).reshape(1, 4)


class MuseCrazyflieAviary(HoverAviary):
    """HoverAviary with a larger flight volume and no 'perfect hover' terminate."""

    def __init__(self, episode_len: float = 12.0, dome: float = 4.0, **kwargs):
        self._dome = dome
        super().__init__(**kwargs)
        self.EPISODE_LEN_SEC = episode_len

    def _computeTerminated(self):
        return False

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        if abs(state[7]) > 0.85 or abs(state[8]) > 0.85 or state[2] < 0.04:
            return True
        if abs(state[0]) > self._dome or abs(state[1]) > self._dome or state[2] > 3.5:
            return True
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        return False

    def _computeReward(self):
        return 0.0


class _CrazyflieBase:
    name = "cf"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(self, gui: bool = False, wind_xy: float = 0.15, max_steps: int = 300):
        self.gui = gui
        self.wind_xy = wind_xy
        self.max_steps = max_steps
        self.env: MuseCrazyflieAviary | None = None
        self.t = 0
        self.wind = np.zeros(3, dtype=np.float64)
        self.gust = np.zeros(3, dtype=np.float64)
        self.np_random = np.random.default_rng()

    def _ensure_env(self) -> MuseCrazyflieAviary:
        if self.env is None:
            self.env = MuseCrazyflieAviary(
                drone_model=DroneModel.CF2X,
                physics=Physics.PYB_DRAG,
                pyb_freq=240,
                ctrl_freq=30,
                gui=self.gui,
                record=False,
                obs=ObservationType.KIN,
                act=ActionType.RPM,
                episode_len=max(8.0, self.max_steps / 30.0 + 1.0),
                dome=4.0,
            )
        return self.env

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def _wind_step(self) -> np.ndarray:
        self.gust += (-self.gust / 0.7) * (1.0 / 30.0) + 0.08 * self.np_random.normal(0.0, 1.0, size=3)
        self.gust[2] *= 0.35
        return self.wind + self.gust

    def _apply_wind(self, env: MuseCrazyflieAviary, wind: np.ndarray) -> None:
        # Approximate a body-on-air force once per control step.
        force = 0.012 * wind
        p.applyExternalForce(
            env.DRONE_IDS[0],
            -1,
            forceObj=force.tolist(),
            posObj=[0, 0, 0],
            flags=p.WORLD_FRAME,
            physicsClientId=env.CLIENT,
        )

    def _kin(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        state = self.env._getDroneStateVector(0)
        pos = np.asarray(state[0:3], dtype=np.float64)
        rpy = np.asarray(state[7:10], dtype=np.float64)
        vel = np.asarray(state[10:13], dtype=np.float64)
        omega = np.asarray(state[13:16], dtype=np.float64)
        return pos, rpy, vel, omega

    def _obs_from_goal(self, goal: np.ndarray) -> np.ndarray:
        pos, rpy, vel, omega = self._kin()
        rot = _rot_zyx(*rpy)
        wind = self.wind + self.gust
        goal_err_body = rot.T @ (goal - pos)
        air_vel_body = rot.T @ (vel - wind)
        return pack_obs(
            np.clip(goal_err_body / 2.0, -2.0, 2.0),
            np.clip(rpy, -np.pi, np.pi) / np.pi,
            np.clip(air_vel_body / 2.0, -2.0, 2.0),
            np.clip(omega / 8.0, -2.0, 2.0),
        )

    def _step_plant(self, action: np.ndarray) -> tuple[bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        rpm = axes_to_rpm_action(*a)
        env = self._ensure_env()
        wind = self._wind_step()
        self._apply_wind(env, wind)
        _, _, terminated, truncated, _ = env.step(rpm)
        self.t += 1
        pos, rpy, _, omega = self._kin()
        flipped = abs(rpy[0]) > 0.85 or abs(rpy[1]) > 0.85 or pos[2] < 0.05
        done = bool(terminated or truncated or flipped or self.t >= self.max_steps)
        info = {
            "z": float(pos[2]),
            "upright": float(np.cos(rpy[0]) * np.cos(rpy[1])),
            "xy": float(np.linalg.norm(pos[:2])),
            "wind": wind.astype(float).tolist(),
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
            "spin": float(np.linalg.norm(omega)),
        }
        return done, info


class CrazyflieHoverTask(_CrazyflieBase):
    """Hover a Crazyflie at 1 m using the fly graph's four axes."""

    name = "cf_hover"

    def __init__(self, gui: bool = False):
        super().__init__(gui=gui, wind_xy=0.12, max_steps=240)
        self.goal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        env = self._ensure_env()
        start = np.array([[self.np_random.normal(0, 0.08), self.np_random.normal(0, 0.08), 0.85]])
        env.INIT_XYZS = start
        env.reset()
        self.t = 0
        self.wind = self.np_random.normal(0.0, self.wind_xy, size=3)
        self.wind[2] *= 0.2
        self.gust = np.zeros(3)
        return self._obs_from_goal(self.goal)

    def step(self, action: np.ndarray):
        done, info = self._step_plant(action)
        pos, rpy, _, _ = self._kin()
        err = float(np.linalg.norm(pos - self.goal))
        spin_cost = 0.0 if getattr(self, "saccade_active", False) else 0.08 * min(info["spin"], 6.0)
        reward = (
            1.0 * info["upright"]
            - 1.8 * min(abs(pos[2] - 1.0), 2.0)
            - 1.2 * min(info["xy"], 2.0)
            - spin_cost
            - 0.04 * float(np.mean(np.clip(action, -1, 1) ** 2))
        )
        if done and (abs(rpy[0]) > 0.85 or abs(rpy[1]) > 0.85 or pos[2] < 0.05):
            reward -= 2.0
        info["path_error"] = err
        info["goal_error"] = err
        return self._obs_from_goal(self.goal), float(reward), done, info


class CrazyfliePathTask(_CrazyflieBase):
    """Track a 3D figure-8 with a Crazyflie in wind."""

    name = "cf_path"

    def __init__(self, gui: bool = False, lookahead: float = 0.6):
        super().__init__(gui=gui, wind_xy=0.12, max_steps=360)
        self.lookahead = lookahead
        self.pts, self.cum, self.path_length = make_figure8_path(radius=0.9, z0=1.1, z_amp=0.25)
        self.s = 0.0
        self.prev_s = 0.0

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

    def _goal(self) -> np.ndarray:
        return self._point_at(self.s + self.lookahead)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        i = int(self.np_random.integers(0, len(self.pts)))
        self.s = float(self.cum[i])
        self.prev_s = self.s
        start = self.pts[i] + self.np_random.normal(0.0, 0.05, size=3)
        start[2] = max(start[2], 0.4)
        env = self._ensure_env()
        env.INIT_XYZS = start.reshape(1, 3)
        env.reset()
        self.t = 0
        self.wind = self.np_random.normal(0.0, self.wind_xy, size=3)
        self.wind[2] *= 0.2
        self.gust = np.zeros(3)
        return self._obs_from_goal(self._goal())

    def step(self, action: np.ndarray):
        done, info = self._step_plant(action)
        pos, rpy, _, _ = self._kin()
        self.prev_s = self.s
        self.s, path_err = self._nearest_s(pos)
        ds = self.s - self.prev_s
        if ds < -0.5 * self.path_length:
            ds += self.path_length
        if ds > 0.5 * self.path_length:
            ds -= self.path_length
        goal_err = float(np.linalg.norm(self._goal() - pos))
        reward = (
            1.6 * np.clip(ds / 0.06, -1.0, 1.5)
            - 1.5 * min(path_err, 2.5)
            - 0.8 * min(goal_err, 2.5)
            + 0.8 * info["upright"]
            - 0.05 * min(info["spin"], 6.0)
            - 0.04 * float(np.mean(np.clip(action, -1, 1) ** 2))
        )
        lost = path_err > 2.2
        if lost or pos[2] < 0.05 or abs(rpy[0]) > 0.85 or abs(rpy[1]) > 0.85:
            reward -= 2.0
            done = True
        info["path_error"] = path_err
        info["goal_error"] = goal_err
        info["progress"] = float(ds)
        info["s"] = self.s
        return self._obs_from_goal(self._goal()), float(reward), bool(done), info


class CrazyflieEightLandTask(CrazyfliePathTask):
    """Fly one figure-8, then land on an elevated pad in the same PyBullet scene."""

    name = "cf_eight_land"

    def __init__(self, gui: bool = False, lookahead: float = 0.55):
        super().__init__(gui=gui, lookahead=lookahead)
        self.max_steps = 480
        self.pad_xy = np.array([1.32, 0.0], dtype=np.float64)
        self.pad_top = 0.42
        self.pad_half = 0.22
        self.phase = "path"
        self.traveled = 0.0
        self.settle = 0

    def _spawn_pad(self) -> None:
        env = self._ensure_env()
        hz = 0.045
        half = [self.pad_half, self.pad_half, hz]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=env.CLIENT)
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half,
            rgbaColor=[0.76, 0.48, 0.18, 1.0],
            physicsClientId=env.CLIENT,
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[float(self.pad_xy[0]), float(self.pad_xy[1]), self.pad_top - hz],
            physicsClientId=env.CLIENT,
        )

    def _pad_goal(self) -> np.ndarray:
        hover_z = self.pad_top + 0.36 if self.phase != "land" else self.pad_top + 0.03
        return np.array([self.pad_xy[0], self.pad_xy[1], hover_z], dtype=np.float64)

    def _goal(self) -> np.ndarray:
        if self.phase == "path":
            return super()._goal()
        return self._pad_goal()

    def _on_pad(self, pos: np.ndarray, vel: np.ndarray, rpy: np.ndarray) -> bool:
        xy = float(np.linalg.norm(pos[:2] - self.pad_xy))
        dz = abs(pos[2] - (self.pad_top + 0.03))
        speed = float(np.linalg.norm(vel))
        upright = float(np.cos(rpy[0]) * np.cos(rpy[1]))
        return xy < 0.18 and dz < 0.09 and speed < 0.35 and upright > 0.85

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.phase = "path"
        self.traveled = 0.0
        self.settle = 0
        self.s = 0.0
        self.prev_s = 0.0
        start = self.pts[0] + self.np_random.normal(0.0, 0.04, size=3)
        start[2] = max(start[2], 0.5)
        env = self._ensure_env()
        env.INIT_XYZS = start.reshape(1, 3)
        env.reset()
        self._spawn_pad()
        self.t = 0
        self.wind = self.np_random.normal(0.0, self.wind_xy, size=3)
        self.wind[2] *= 0.2
        self.gust = np.zeros(3)
        return self._obs_from_goal(self._goal())

    def step(self, action: np.ndarray):
        done, info = self._step_plant(action)
        pos, rpy, vel, _ = self._kin()
        self.prev_s = self.s
        self.s, path_err = self._nearest_s(pos)
        ds = self.s - self.prev_s
        if ds < -0.5 * self.path_length:
            ds += self.path_length
        if ds > 0.5 * self.path_length:
            ds -= self.path_length
        if self.phase == "path":
            self.traveled += max(ds, 0.0)
            if self.traveled >= 0.85 * self.path_length:
                self.phase = "approach"
        pad_xy_err = float(np.linalg.norm(pos[:2] - self.pad_xy))
        if self.phase == "approach" and pad_xy_err < 0.22 and pos[2] < self.pad_top + 0.55:
            self.phase = "land"
        goal = self._goal()
        goal_err = float(np.linalg.norm(goal - pos))
        speed = float(np.linalg.norm(vel))
        if self.phase == "path":
            reward = (
                1.6 * np.clip(ds / 0.06, -1.0, 1.5)
                - 1.5 * min(path_err, 2.5)
                - 0.8 * min(goal_err, 2.5)
                + 0.8 * info["upright"]
                - 0.05 * min(info["spin"], 6.0)
            )
            lost = path_err > 2.2
        else:
            reward = (
                1.2 * info["upright"]
                - 1.6 * min(pad_xy_err, 2.5)
                - 1.2 * min(abs(pos[2] - goal[2]), 2.0)
                - 0.25 * min(speed, 4.0)
                - 0.05 * min(info["spin"], 6.0)
            )
            lost = pad_xy_err > 2.4
            if self.phase == "land":
                reward += 0.6 * max(0.0, 0.25 - abs(pos[2] - (self.pad_top + 0.03)))
        landed = self._on_pad(pos, vel, rpy)
        if landed:
            self.settle += 1
            reward += 0.4
            if self.settle >= 8:
                reward += 4.0
                done = True
        else:
            self.settle = 0
        hit_ground = pos[2] < 0.08
        if lost or hit_ground or abs(rpy[0]) > 0.85 or abs(rpy[1]) > 0.85:
            reward -= 2.0
            done = True
        info["path_error"] = path_err
        info["goal_error"] = goal_err
        info["progress"] = float(ds)
        info["s"] = self.s
        info["phase"] = self.phase
        info["landed"] = bool(landed and self.settle >= 8)
        info["pad_error"] = pad_xy_err
        return self._obs_from_goal(goal), float(reward), bool(done), info
