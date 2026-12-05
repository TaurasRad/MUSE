"""AvoidBench-style indoor obstacle-avoidance task and benchmark metrics.

Implements the Poisson-disc cylindrical obstacle arena and the performance /
environment metrics from Yu, de Croon, and De Wagter (ICRA 2023, AvoidBench):

    - Success Rate (SR): reaching within 1.0 m of the goal without collision
    - Path Excess Factor (PEF, %): (d_trav - d_min) / d_min * 100 via 2D A*
    - Average Goal Velocity (AGV, m/s): d_min / t_trial
    - Relative End Distance (RED): ||goal - pos_end|| / ||goal - start||
    - Energy Cost (EC): integral of ||jerk||_2 dt
    - Relative Gap Size (RGS): (r_poisson - 2 * r_obs) / (2 * r_drone)

The connectome sees the scene through the existing 16-D biological channels:
body-frame optic flow, haltere rates, compass goal bearing, and retinal looming
from the nearest cylinders in the forward field of view.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM, pack_obs
from .hover import integrate_body


def _poisson_cylinders(
    rng: np.random.Generator,
    *,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    r_poisson: float,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    clear_radius: float = 1.5,
    max_attempts: int = 30,
) -> np.ndarray:
    """Bridson Poisson-disc sampling of 2D cylinder centers."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    width = x1 - x0
    height = y1 - y0
    cell = r_poisson / math.sqrt(2.0)
    gx = max(1, int(math.ceil(width / cell)))
    gy = max(1, int(math.ceil(height / cell)))
    grid = np.full((gx, gy), -1, dtype=np.int32)
    points: list[np.ndarray] = []
    active: list[int] = []

    def valid(pt: np.ndarray) -> bool:
        if pt[0] < x0 or pt[0] > x1 or pt[1] < y0 or pt[1] > y1:
            return False
        if np.linalg.norm(pt - start_xy) < clear_radius or np.linalg.norm(pt - goal_xy) < clear_radius:
            return False
        ix = min(gx - 1, max(0, int((pt[0] - x0) / cell)))
        iy = min(gy - 1, max(0, int((pt[1] - y0) / cell)))
        for nx in range(max(0, ix - 2), min(gx, ix + 3)):
            for ny in range(max(0, iy - 2), min(gy, iy + 3)):
                idx = int(grid[nx, ny])
                if idx >= 0 and np.linalg.norm(pt - points[idx]) < r_poisson:
                    return False
        return True

    def add(pt: np.ndarray) -> None:
        idx = len(points)
        points.append(pt)
        active.append(idx)
        ix = min(gx - 1, max(0, int((pt[0] - x0) / cell)))
        iy = min(gy - 1, max(0, int((pt[1] - y0) / cell)))
        grid[ix, iy] = idx

    for _ in range(40):
        seed_pt = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)], dtype=np.float64)
        if valid(seed_pt):
            add(seed_pt)
            break

    while active:
        pick = int(rng.integers(0, len(active)))
        base = points[active[pick]]
        placed = False
        for _ in range(max_attempts):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(r_poisson, 2.0 * r_poisson))
            cand = base + np.array([rad * math.cos(ang), rad * math.sin(ang)], dtype=np.float64)
            if valid(cand):
                add(cand)
                placed = True
                break
        if not placed:
            active.pop(pick)

    if not points:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)


def _shortest_path_length(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: np.ndarray,
    *,
    inflate: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    res: float = 0.25,
) -> float | None:
    """2D 8-connected A* shortest collision-free distance d_min (AvoidBench Eq. 4)."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    nx = int(round((x1 - x0) / res)) + 1
    ny = int(round((y1 - y0) / res)) + 1
    blocked = np.zeros((nx, ny), dtype=bool)
    if len(obstacles) > 0:
        xs = x0 + np.arange(nx) * res
        ys = y0 + np.arange(ny) * res
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        r2 = inflate * inflate
        for cx, cy in obstacles:
            blocked |= (xx - cx) ** 2 + (yy - cy) ** 2 < r2

    def to_cell(pt: np.ndarray) -> tuple[int, int]:
        ix = int(np.clip(round((float(pt[0]) - x0) / res), 0, nx - 1))
        iy = int(np.clip(round((float(pt[1]) - y0) / res), 0, ny - 1))
        return ix, iy

    s_cell = to_cell(start_xy)
    g_cell = to_cell(goal_xy)
    blocked[s_cell] = False
    blocked[g_cell] = False

    g_score = np.full((nx, ny), np.inf, dtype=np.float64)
    g_score[s_cell] = 0.0
    diag = math.sqrt(2.0) * res
    neighbors = (
        (-1, 0, res),
        (1, 0, res),
        (0, -1, res),
        (0, 1, res),
        (-1, -1, diag),
        (-1, 1, diag),
        (1, -1, diag),
        (1, 1, diag),
    )

    def h(cell: tuple[int, int]) -> float:
        return math.hypot((cell[0] - g_cell[0]) * res, (cell[1] - g_cell[1]) * res)

    heap: list[tuple[float, float, int, int]] = [(h(s_cell), 0.0, s_cell[0], s_cell[1])]
    while heap:
        _f, cost, ix, iy = heapq.heappop(heap)
        if cost > g_score[ix, iy] + 1e-9:
            continue
        if (ix, iy) == g_cell:
            return float(max(cost, float(np.linalg.norm(goal_xy - start_xy))))
        for dx, dy, step_cost in neighbors:
            nx_i = ix + dx
            ny_i = iy + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny and not blocked[nx_i, ny_i]:
                cand = cost + step_cost
                if cand < g_score[nx_i, ny_i]:
                    g_score[nx_i, ny_i] = cand
                    heapq.heappush(heap, (cand + h((nx_i, ny_i)), cand, nx_i, ny_i))
    return None


class AvoidBenchTask:
    """Fly from start to goal through Poisson-disc cylinders and score AvoidBench metrics."""

    name = "avoidbench"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(
        self,
        dt: float = 0.02,
        max_steps: int = 400,
        goal_dist: float = 10.0,
        r_poisson: float = 2.2,
        r_obs: float = 0.25,
        r_drone: float = 0.15,
        goal_radius: float = 1.0,
        sense_range: float = 3.5,
    ) -> None:
        self.dt = dt
        self.max_steps = max_steps
        self.goal_dist = goal_dist
        self.r_poisson = r_poisson
        self.r_obs = r_obs
        self.r_drone = r_drone
        self.goal_radius = goal_radius
        self.sense_range = sense_range
        self.rgs = float((r_poisson - 2.0 * r_obs) / (2.0 * r_drone))

        self.mass = 0.03
        self.inertia = np.array([1.8e-4, 2.2e-4, 3.5e-4], dtype=np.float64)
        self.lin_damp = 0.35
        self.ang_damp = 0.55
        self.x_bounds = (-2.0, goal_dist + 2.5)
        self.y_bounds = (-5.0, 5.0)
        self.z_bounds = (0.05, 2.6)

        self.state = np.zeros(12, dtype=np.float64)
        self.start = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.goal = np.array([goal_dist, 0.0, 1.0], dtype=np.float64)
        self.obstacles = np.zeros((0, 2), dtype=np.float64)
        self.d_min = goal_dist
        self.d_trav = 0.0
        self.prev_dist = goal_dist
        self.prev_acc = np.zeros(3, dtype=np.float64)
        self.energy_cost = 0.0
        self.loom_steps = 0
        self.t = 0
        self.np_random = np.random.default_rng()

    def _body_rotation(self, euler: np.ndarray) -> np.ndarray:
        roll, pitch, yaw = euler
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float64,
        )

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        y_start = float(self.np_random.uniform(-1.5, 1.5))
        y_goal = float(self.np_random.uniform(-2.0, 2.0))
        self.start = np.array([0.0, y_start, 1.0], dtype=np.float64)
        self.goal = np.array([self.goal_dist, y_goal, 1.0], dtype=np.float64)

        inflate = self.r_obs + self.r_drone
        d_min: float | None = None
        for _ in range(10):
            obs_xy = _poisson_cylinders(
                self.np_random,
                x_bounds=(1.2, self.goal_dist - 1.2),
                y_bounds=(-4.5, 4.5),
                r_poisson=self.r_poisson,
                start_xy=self.start[:2],
                goal_xy=self.goal[:2],
                clear_radius=1.5,
            )
            d_min = _shortest_path_length(
                self.start[:2],
                self.goal[:2],
                obs_xy,
                inflate=inflate,
                x_bounds=self.x_bounds,
                y_bounds=self.y_bounds,
            )
            if d_min is not None:
                self.obstacles = obs_xy
                break
        if d_min is None:
            self.obstacles = np.zeros((0, 2), dtype=np.float64)
            d_min = float(np.linalg.norm(self.goal[:2] - self.start[:2]))
        self.d_min = float(d_min)

        goal_vec = self.goal[:2] - self.start[:2]
        heading = math.atan2(float(goal_vec[1]), float(goal_vec[0]))
        pos = self.start + self.np_random.normal(0.0, 0.05, size=3)
        pos[2] = float(np.clip(pos[2], 0.75, 1.25))
        euler = np.array(
            [
                float(self.np_random.normal(0.0, 0.04)),
                float(self.np_random.normal(0.0, 0.04)),
                heading + float(self.np_random.normal(0.0, 0.12)),
            ],
            dtype=np.float64,
        )
        euler[2] = (euler[2] + math.pi) % (2.0 * math.pi) - math.pi
        vel = np.array([0.4 * math.cos(heading), 0.4 * math.sin(heading), 0.0], dtype=np.float64)
        omega = self.np_random.normal(0.0, 0.02, size=3)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.d_trav = 0.0
        self.prev_dist = float(np.linalg.norm(self.goal - pos))
        self.prev_acc = np.zeros(3, dtype=np.float64)
        self.energy_cost = 0.0
        self.loom_steps = 0
        self.t = 0
        return self.observe()

    def _looming(self, pos: np.ndarray, yaw: float, vel_body: np.ndarray) -> tuple[float, float, float, float]:
        """Retinal looming cues (lat escape sign, frontal loom, saccade age, min clearance)."""
        if len(self.obstacles) == 0:
            return 0.0, 0.0, 0.0, self.sense_range

        rel = self.obstacles - pos[:2]
        dists = np.linalg.norm(rel, axis=1)
        clear = dists - (self.r_obs + self.r_drone)
        min_clear = float(np.min(clear))

        cy, sy = math.cos(yaw), math.sin(yaw)
        # Rotate world offset into horizontal body frame (+dx forward, +dy left).
        dx = cy * rel[:, 0] + sy * rel[:, 1]
        dy = -sy * rel[:, 0] + cy * rel[:, 1]
        goal_rel = self.goal[:2] - pos[:2]
        goal_dy = -sy * float(goal_rel[0]) + cy * float(goal_rel[1])

        best_lat_mag = 0.0
        best_lat = 0.0
        best_front = 0.0
        vx_b, vy_b = float(vel_body[0]), float(vel_body[1])

        for i in range(len(self.obstacles)):
            dist = float(dists[i])
            if dist > self.sense_range or dx[i] <= -self.r_obs:
                continue
            theta = math.atan2(float(dy[i]), float(dx[i]))
            if abs(theta) > 1.25:
                continue
            d_surf = max(0.05, float(clear[i]))
            v_app = max(0.0, (vx_b * float(dx[i]) + vy_b * float(dy[i])) / max(dist, 1e-6))
            loom = float(np.clip((self.r_obs / d_surf) * (0.45 + 0.55 * v_app / 2.0), 0.0, 1.0))
            if loom > best_lat_mag:
                best_lat_mag = loom
                if abs(float(dy[i])) < 0.15:
                    # Obstacle dead ahead: turn toward the side the goal lies on.
                    sign = 1.0 if goal_dy >= 0.0 else -1.0
                else:
                    # Obstacle on left (+dy) -> escape right (-1); on right (-dy) -> escape left (+1).
                    sign = -1.0 if dy[i] > 0.0 else 1.0
                best_lat = sign * loom
            if abs(theta) < 0.35 and d_surf < 1.8:
                front = float(np.clip((self.r_obs / d_surf) * (0.5 + 0.5 * v_app / 2.0), 0.0, 1.0))
                if front > best_front:
                    best_front = front

        age = float(np.clip(self.loom_steps / 8.0, 0.0, 1.0)) if (abs(best_lat) + best_front) > 0.2 else 0.0
        return best_lat, best_front, age, min_clear

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        rot = self._body_rotation(euler)
        vel_body = rot.T @ vel
        goal_rel_world = self.goal - pos
        goal_rel_body = rot.T @ goal_rel_world
        goal_bearing = math.atan2(float(goal_rel_world[1]), float(goal_rel_world[0]))
        lat, front, age, _clear = self._looming(pos, float(euler[2]), vel_body)
        # Keep channel Z as pos[2] / 2.0 (same as hover/menotaxis) so ventral flow reads height.
        pos_chan = np.array(
            [
                float(np.clip(goal_rel_body[0] / 5.0, -2.0, 2.0)),
                float(np.clip(goal_rel_body[1] / 5.0, -2.0, 2.0)),
                float(np.clip(pos[2] / 2.0, 0.0, 2.0)),
            ],
            dtype=np.float32,
        )
        return pack_obs(
            pos_chan,
            np.clip(euler, -math.pi, math.pi) / math.pi,
            np.clip(vel_body / 2.0, -3.0, 3.0),
            np.clip(omega / 8.0, -2.0, 2.0),
            goal=goal_bearing / math.pi,
            loom_lat=lat,
            loom_front=front,
            loom_age=age,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        prev_pos = self.state[:3].copy()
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
        roll, pitch, yaw = aux["euler"]
        vel_body = aux["vel_body"]
        acc = aux["acc"]

        self.d_trav += float(np.linalg.norm(pos - prev_pos))
        if self.t > 1:
            # Integral of ||jerk||_2 dt = sum ||acc_t - acc_{t-1}||_2.
            self.energy_cost += float(np.linalg.norm(acc - self.prev_acc))
        self.prev_acc = acc.copy()

        lat, front, _age, min_clear = self._looming(pos, float(yaw), vel_body)
        if abs(lat) + front > 0.2:
            self.loom_steps = min(self.loom_steps + 1, 8)
        else:
            self.loom_steps = 0

        dist_goal = float(np.linalg.norm(self.goal - pos))
        dist_xy = float(np.linalg.norm(self.goal[:2] - pos[:2]))
        progress = self.prev_dist - dist_goal
        self.prev_dist = dist_goal

        hit_obs = min_clear <= 0.0
        out_of_box = (
            pos[0] < self.x_bounds[0]
            or pos[0] > self.x_bounds[1]
            or pos[1] < self.y_bounds[0]
            or pos[1] > self.y_bounds[1]
            or pos[2] < self.z_bounds[0]
            or pos[2] > self.z_bounds[1]
        )
        flipped = abs(roll) > 1.15 or abs(pitch) > 1.15
        collided = bool(hit_obs or out_of_box or flipped)
        finished = bool((not collided) and dist_xy <= self.goal_radius and abs(float(pos[2]) - float(self.goal[2])) <= 0.75)

        alt_err = float(pos[2] - float(self.goal[2]))
        clear_pen = 0.0
        if min_clear < 0.8:
            margin = max(0.0, 1.0 - max(0.0, min_clear) / 0.8)
            clear_pen = 0.25 * margin * margin
        reward = (
            0.12 * max(0.0, aux["upright"])
            + 0.12 * float(math.exp(-2.0 * alt_err * alt_err))
            + 3.0 * progress
            - clear_pen
            - 0.02 * float(np.mean(a**2))
        )
        pulse = 0.0
        if finished:
            reward += 15.0
            pulse = 1.0
        elif collided:
            reward -= 5.0

        done = bool(finished or collided or self.t >= self.max_steps)
        start_goal = max(float(np.linalg.norm(self.goal - self.start)), 1e-6)
        red = float(dist_goal / start_goal)
        trial_time = max(self.t * self.dt, self.dt)
        pef = float((self.d_trav - self.d_min) / max(self.d_min, 1e-6) * 100.0)
        agv = float(self.d_min / trial_time)

        info = {
            "z": float(pos[2]),
            "upright": aux["upright"],
            "xy": aux["xy"],
            "progress": float(progress),
            "finished": finished,
            "collided": collided,
            "red": red,
            "pef": pef,
            "agv": agv,
            "energy_cost": float(self.energy_cost),
            "rgs": self.rgs,
            "d_min": float(self.d_min),
            "d_trav": float(self.d_trav),
            "min_clearance": float(min_clear),
            "n_obstacles": int(len(self.obstacles)),
            "reward_pulse": pulse,
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
        }
        return self.observe(), float(reward), done, info
