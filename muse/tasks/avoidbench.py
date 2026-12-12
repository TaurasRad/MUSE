"""AvoidBench-style indoor obstacle-avoidance task and benchmark metrics.

Implements the Poisson-disc cylindrical obstacle arena and the performance /
environment metrics from Yu, de Croon, and De Wagter (ICRA 2023, AvoidBench):

    - Success Rate (SR): reaching within 1.0 m of the goal without collision
    - Path Excess Factor (PEF, %): (d_trav - d_min) / d_min * 100 via 2D Dijkstra
    - Average Goal Velocity (AGV, m/s): d_min / t_trial
    - Relative End Distance (RED): ||goal - pos_end|| / ||goal - start||
    - Energy Cost (EC): integral of ||jerk||_2 dt
    - Relative Gap Size (RGS): (r_poisson - 2 * r_obs) / (2 * r_drone)

The connectome perceives the arena through a 9-sector compound-eye horizontal
retinal array (+90 deg left to -90 deg right) cast against cylinders, flat wall
panels, and room boundaries, alongside body-frame optic flow, ventral height
flow, haltere angular rates, and egocentric compass goal bearing.

With `randomize=True` (default), each episode draws one of five indoor visual
worlds (`forest`, `gap`, `slalom`, `corridor`, `clutter`) with 360-degree
compass rotation, light wind/trim drift, mass/damping variation, and realistic
compound-eye noise. A 2D geodesic distance field provides collision-free reward
shaping during training without leaking any map information into observations.
`randomize=False` preserves the fixed 10 m AvoidBench cylinder forest for
controlled camera-vs-compound-eye benchmarks.
"""

from __future__ import annotations

import math

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import EYE_ANGLES, EYE_CENTER, EYE_SECTORS, OBS_DIM, pack_obs
from .hover import integrate_body

LAYOUTS = ("forest", "gap", "slalom", "corridor", "clutter")
LAYOUT_PROBS = (0.30, 0.20, 0.18, 0.16, 0.16)

# Three sub-rays per ommatidial sector (+/- 7.5 deg) so narrow pillars never slip between rays.
_SUB_OFFSETS = np.array([-0.13, 0.0, 0.13], dtype=np.float64)
_RAY_ANGLES = (EYE_ANGLES[:, None] + _SUB_OFFSETS[None, :]).reshape(-1)
_COS_EYE = np.cos(EYE_ANGLES)
_SIN_EYE = np.sin(EYE_ANGLES)


def _wrap_angle(ang: float) -> float:
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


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


def _still_blocks(tops: np.ndarray | None, count: int, z: float) -> np.ndarray:
    """True where an obstacle still occupies the drone's altitude. Missing tops mean full height."""
    if tops is None or len(tops) != count:
        return np.ones(count, dtype=bool)
    return np.asarray(tops, dtype=np.float64) + 0.05 >= z


def _frame_boxes(frames, z: float, y_lo: float, y_hi: float) -> np.ndarray:
    """Wall slabs of a tilted gate. The opening slides sideways as altitude changes."""
    rows: list[list[float]] = []
    for frame in frames:
        center = float(frame["y0"]) + (z - float(frame["z_ref"])) * math.tan(float(frame["tilt"]))
        half = 0.5 * float(frame["gap"])
        x0, x1 = float(frame["x0"]), float(frame["x1"])
        low = center - half
        high = center + half
        if low > y_lo + 0.05:
            rows.append([x0, y_lo, x1, low])
        if high < y_hi - 0.05:
            rows.append([x0, high, x1, y_hi])
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _doorway_boxes(
    x: float,
    y_lo: float,
    y_hi: float,
    gap_center: float,
    gap_width: float,
    thickness: float = 0.28,
) -> np.ndarray:
    """Return 1-2 flat rectangular wall panels `(x0, y0, x1, y1)` leaving one opening."""
    half_t = 0.5 * thickness
    gap_lo = gap_center - 0.5 * gap_width
    gap_hi = gap_center + 0.5 * gap_width
    panels: list[list[float]] = []
    if gap_lo > y_lo + 0.10:
        panels.append([x - half_t, y_lo, x + half_t, gap_lo])
    if gap_hi < y_hi - 0.10:
        panels.append([x - half_t, gap_hi, x + half_t, y_hi])
    if not panels:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(panels, dtype=np.float64)


def _build_distance_field(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: np.ndarray,
    radii: np.ndarray,
    boxes: np.ndarray,
    *,
    inflate: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    res: float = 0.35,
) -> tuple[float | None, np.ndarray]:
    """Vectorized 2D 8-connected geodesic distance field from goal over cylinders and flat walls.

    Returns `(d_min, dist_grid)` where `d_min` is the shortest collision-free
    distance from start to goal (AvoidBench Eq. 4), or `None` if blocked.
    """
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    nx = int(round((x1 - x0) / res)) + 1
    ny = int(round((y1 - y0) / res)) + 1
    blocked = np.zeros((nx, ny), dtype=bool)
    xs = x0 + np.arange(nx) * res
    ys = y0 + np.arange(ny) * res
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    if len(obstacles) > 0:
        rad = np.asarray(radii, dtype=np.float64) + inflate
        for (cx, cy), radius in zip(obstacles, rad):
            blocked |= (xx - cx) ** 2 + (yy - cy) ** 2 < float(radius) * float(radius)

    if len(boxes) > 0:
        for bx0, by0, bx1, by1 in boxes:
            dx = np.maximum(np.maximum(bx0 - xx, 0.0), xx - bx1)
            dy = np.maximum(np.maximum(by0 - yy, 0.0), yy - by1)
            blocked |= (dx * dx + dy * dy) < (inflate * inflate)

    def to_cell(pt: np.ndarray) -> tuple[int, int]:
        ix = int(np.clip(round((float(pt[0]) - x0) / res), 0, nx - 1))
        iy = int(np.clip(round((float(pt[1]) - y0) / res), 0, ny - 1))
        return ix, iy

    s_cell = to_cell(start_xy)
    g_cell = to_cell(goal_xy)
    blocked[s_cell] = False
    blocked[g_cell] = False

    dist = np.full((nx, ny), np.inf, dtype=np.float64)
    dist[g_cell] = 0.0
    diag = math.sqrt(2.0) * res
    free = ~blocked

    # Fast vectorized 8-connected wave propagation (converges in ~max(nx, ny) steps).
    pad = np.full((nx + 2, ny + 2), np.inf, dtype=np.float64)
    max_iters = nx + ny + 20
    for _ in range(max_iters):
        pad[1:-1, 1:-1] = dist
        cand = np.minimum(
            np.minimum(pad[:-2, 1:-1] + res, pad[2:, 1:-1] + res),
            np.minimum(pad[1:-1, :-2] + res, pad[1:-1, 2:] + res),
        )
        cand_d = np.minimum(
            np.minimum(pad[:-2, :-2] + diag, pad[:-2, 2:] + diag),
            np.minimum(pad[2:, :-2] + diag, pad[2:, 2:] + diag),
        )
        nxt = np.where(free, np.minimum(dist, np.minimum(cand, cand_d)), np.inf)
        if np.array_equal(nxt, dist):
            break
        dist = nxt

    if not np.isfinite(dist[s_cell]):
        return None, dist
    d_min = float(max(float(dist[s_cell]), float(np.linalg.norm(goal_xy - start_xy))))
    return d_min, dist


class AvoidBenchTask:
    """Fly from start to goal through visual obstacle worlds and score AvoidBench metrics.

    `randomize=True` (training default) draws from five indoor layouts (`forest`,
    `gap`, `slalom`, `corridor`, `clutter`) with 360-deg compass symmetry, light
    wind/trim drift, mass/damping variation, and realistic compound-eye noise.
    `randomize=False` keeps the fixed 10 m AvoidBench cylinder forest.
    """

    name = "avoidbench"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(
        self,
        dt: float = 0.02,
        max_steps: int = 550,
        goal_dist: float = 10.0,
        r_poisson: float = 2.2,
        r_obs: float = 0.25,
        r_drone: float = 0.15,
        goal_radius: float = 1.0,
        sense_range: float = 4.0,
        sensor_noise: float = 0.015,
        randomize: bool = True,
        physics: str = "random",
    ) -> None:
        self.dt = dt
        self.max_steps = max_steps
        self.base_goal_dist = float(goal_dist)
        self.goal_dist = float(goal_dist)
        self.r_poisson = r_poisson
        self.r_obs = r_obs
        self.r_drone = r_drone
        self.goal_radius = goal_radius
        self.sense_range = sense_range
        self.sensor_noise = sensor_noise
        self.randomize = randomize
        self.physics = physics
        self.rgs = float((r_poisson - 2.0 * r_obs) / (2.0 * r_drone))
        self.layout = "forest"

        self.base_mass = 0.03
        self.base_lin_damp = 0.35
        self.base_ang_damp = 0.55
        self.mass = self.base_mass
        self.inertia = np.array([1.8e-4, 2.2e-4, 3.5e-4], dtype=np.float64)
        self.lin_damp = self.base_lin_damp
        self.ang_damp = self.base_ang_damp
        self.wind_acc = np.zeros(2, dtype=np.float64)
        self.compass_offset = 0.0
        self.sensor_noise_episode = sensor_noise
        self.sector_dropout = 0.0

        self.x_bounds = (-2.0, self.base_goal_dist + 2.5)
        self.y_bounds = (-5.0, 5.0)
        self.z_bounds = (0.05, 2.6)
        self._grid_res = 0.35
        self._dist_field = np.zeros((1, 1), dtype=np.float64)

        self.state = np.zeros(12, dtype=np.float64)
        self.start = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.goal = np.array([self.base_goal_dist, 0.0, 1.0], dtype=np.float64)
        self.obstacles = np.zeros((0, 2), dtype=np.float64)
        self.radii = np.zeros(0, dtype=np.float64)
        self.boxes = np.zeros((0, 4), dtype=np.float64)
        self.cyl_top = np.zeros(0, dtype=np.float64)
        self.box_top = np.zeros(0, dtype=np.float64)
        self.frames: tuple = ()
        self.d_min = self.base_goal_dist
        self.d_trav = 0.0
        self.prev_dist = self.base_goal_dist
        self.prev_geo = self.base_goal_dist
        self.prev_acc = np.zeros(3, dtype=np.float64)
        self.energy_cost = 0.0
        self.loom_steps = 0
        self.t = 0
        self.np_random = np.random.default_rng()

    def set_curriculum(self, frac: float) -> None:
        """The first 400 AvoidBench epochs stay on the fixed forest.

        `frac` is completed epochs divided by 400. At 1 the five layouts,
        wind, mass, and compass randomization begin.
        """
        if float(frac) < 1.0:
            self.randomize = False
            self.physics = "nominal"
        else:
            self.randomize = True
            self.physics = "random"

    def _nominal_physics(self) -> None:
        self.mass = self.base_mass
        self.lin_damp = self.base_lin_damp
        self.ang_damp = self.base_ang_damp
        self.wind_acc = np.zeros(2, dtype=np.float64)
        self.compass_offset = 0.0
        self.sensor_noise_episode = self.sensor_noise
        self.sector_dropout = 0.0

    def _outcome(self, pos: np.ndarray, roll: float, pitch: float, hit_obs: bool, finished: bool) -> str:
        if finished:
            return "success"
        if abs(roll) > 1.15 or abs(pitch) > 1.15:
            return "flip"
        if pos[2] > self.z_bounds[1]:
            return "ceiling"
        if pos[2] < self.z_bounds[0]:
            return "floor"
        if (
            pos[0] < self.x_bounds[0]
            or pos[0] > self.x_bounds[1]
            or pos[1] < self.y_bounds[0]
            or pos[1] > self.y_bounds[1]
        ):
            return "wall"
        if hit_obs:
            return "obstacle"
        if self.t >= self.max_steps:
            return "timeout"
        return "flying"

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

    def _obstacle_radii(self) -> np.ndarray:
        n = len(self.obstacles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.radii is not None and len(self.radii) == n:
            return np.asarray(self.radii, dtype=np.float64)
        return np.full(n, self.r_obs, dtype=np.float64)

    def _accept_scene(
        self,
        cylinders: np.ndarray,
        boxes: np.ndarray,
        layout: str,
        rgs: float,
    ) -> bool:
        xy = cylinders[:, :2] if len(cylinders) else np.zeros((0, 2), dtype=np.float64)
        radii = cylinders[:, 2] if len(cylinders) else np.zeros(0, dtype=np.float64)
        box_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) if len(boxes) else np.zeros((0, 4), dtype=np.float64)
        d_min, field = _build_distance_field(
            self.start[:2],
            self.goal[:2],
            xy,
            radii,
            box_arr,
            inflate=self.r_drone,
            x_bounds=self.x_bounds,
            y_bounds=self.y_bounds,
            res=self._grid_res,
        )
        if d_min is None:
            return False
        self.obstacles = xy
        self.radii = radii
        self.boxes = box_arr
        self.d_min = float(d_min)
        self._dist_field = field
        self.layout = layout
        self.rgs = float(rgs)
        return True

    def _geodesic_dist(self, pos: np.ndarray) -> float:
        """Collision-free shortest-path distance to goal (training reward shaping only)."""
        euclid = float(np.linalg.norm(self.goal - pos))
        if self._dist_field.size <= 1:
            return euclid
        nx, ny = self._dist_field.shape
        x0, y0 = self.x_bounds[0], self.y_bounds[0]
        res = self._grid_res
        ix = int(np.clip(round((float(pos[0]) - x0) / res), 0, nx - 1))
        iy = int(np.clip(round((float(pos[1]) - y0) / res), 0, ny - 1))
        val = float(self._dist_field[ix, iy])
        if not np.isfinite(val):
            # Look at immediate 3x3 cells when grazing an inflated obstacle boundary.
            patch = self._dist_field[max(0, ix - 1) : min(nx, ix + 2), max(0, iy - 1) : min(ny, iy + 2)]
            finite = patch[np.isfinite(patch)]
            if finite.size:
                val = float(np.min(finite)) + res
            else:
                return euclid
        dz = float(pos[2] - self.goal[2])
        return float(math.hypot(val, dz))

    def _sample_forest(self) -> bool:
        rng = self.np_random
        for _ in range(4):
            goal_dist = float(rng.uniform(7.5, 12.5))
            half_y = float(rng.uniform(3.6, 5.4))
            r_obs = float(rng.uniform(0.18, 0.40))
            r_poisson = float(rng.uniform(max(1.7, 2.2 * r_obs + 0.85), 3.2))
            self.goal_dist = goal_dist
            self.x_bounds = (-2.0, goal_dist + 2.5)
            self.y_bounds = (-half_y, half_y)
            y_start = float(rng.uniform(-1.2, 1.2))
            y_goal = float(rng.uniform(-1.8, 1.8))
            self.start = np.array([0.0, y_start, 1.0], dtype=np.float64)
            self.goal = np.array([goal_dist, y_goal, 1.0], dtype=np.float64)
            centers = _poisson_cylinders(
                rng,
                x_bounds=(1.3, goal_dist - 1.3),
                y_bounds=(-half_y + 0.6, half_y - 0.6),
                r_poisson=r_poisson,
                start_xy=self.start[:2],
                goal_xy=self.goal[:2],
                clear_radius=1.5,
            )
            cylinders = np.column_stack([centers, np.full(len(centers), r_obs)]) if len(centers) else np.zeros((0, 3))
            rgs = (r_poisson - 2.0 * r_obs) / (2.0 * self.r_drone)
            if self._accept_scene(cylinders, np.zeros((0, 4)), "forest", rgs):
                return True
        return False

    def _sample_gap(self, layout: str = "gap", walls: int | None = None) -> bool:
        rng = self.np_random
        goal_dist = float(rng.uniform(8.0, 11.5))
        half_y = float(rng.uniform(3.8, 5.2))
        self.goal_dist = goal_dist
        self.x_bounds = (-2.0, goal_dist + 2.5)
        self.y_bounds = (-half_y, half_y)
        y_start = float(rng.uniform(-1.0, 1.0))
        y_goal = float(rng.uniform(-1.6, 1.6))
        self.start = np.array([0.0, y_start, 1.0], dtype=np.float64)
        self.goal = np.array([goal_dist, y_goal, 1.0], dtype=np.float64)
        n_walls = walls if walls is not None else (1 if layout == "gap" else int(rng.integers(2, 4)))
        xs = np.linspace(2.6, goal_dist - 2.4, n_walls)
        side = 1.0 if rng.random() < 0.5 else -1.0
        panels: list[np.ndarray] = []
        gap_widths: list[float] = []
        for x in xs:
            gap_w = float(rng.uniform(1.15, 1.85))
            gap_c = float(np.clip(side * rng.uniform(0.65, 1.85), -half_y + 1.3, half_y - 1.3))
            side = -side
            wall = _doorway_boxes(float(x), -half_y, half_y, gap_c, gap_w)
            if len(wall):
                panels.append(wall)
            gap_widths.append(gap_w)
        boxes = np.vstack(panels) if panels else np.zeros((0, 4))
        rgs = (float(np.mean(gap_widths)) - 2.0 * self.r_drone) / (2.0 * self.r_drone)
        return self._accept_scene(np.zeros((0, 3)), boxes, layout, rgs)

    def _sample_corridor(self) -> bool:
        """Narrow indoor hallway with staggered side baffles/pillars for optic-flow centering."""
        rng = self.np_random
        goal_dist = float(rng.uniform(8.5, 12.5))
        half_y = float(rng.uniform(1.25, 1.90))
        self.goal_dist = goal_dist
        self.x_bounds = (-1.8, goal_dist + 2.2)
        self.y_bounds = (-half_y, half_y)
        y_start = float(rng.uniform(-0.45, 0.45))
        y_goal = float(rng.uniform(-0.55, 0.55))
        self.start = np.array([0.0, y_start, 1.0], dtype=np.float64)
        self.goal = np.array([goal_dist, y_goal, 1.0], dtype=np.float64)

        n_baffles = int(rng.integers(2, 5))
        xs = np.linspace(2.2, goal_dist - 2.0, n_baffles)
        side = 1.0 if rng.random() < 0.5 else -1.0
        panels: list[np.ndarray] = []
        cyls: list[np.ndarray] = []
        clear_widths: list[float] = []
        for x in xs:
            baffle_len = float(rng.uniform(0.45 * half_y, 0.90 * half_y))
            clear_widths.append(2.0 * half_y - baffle_len)
            if rng.random() < 0.65:
                if side > 0:
                    panels.append(np.array([[x - 0.14, half_y - baffle_len, x + 0.14, half_y]], dtype=np.float64))
                else:
                    panels.append(np.array([[x - 0.14, -half_y, x + 0.14, -half_y + baffle_len]], dtype=np.float64))
            else:
                rad = float(rng.uniform(0.22, 0.36))
                cy = side * (half_y - rad - float(rng.uniform(0.15, 0.45)))
                cyls.append(np.array([x, cy, rad], dtype=np.float64))
            side = -side

        boxes = np.vstack(panels) if panels else np.zeros((0, 4))
        cylinders = np.vstack(cyls) if cyls else np.zeros((0, 3))
        rgs = (float(np.mean(clear_widths)) - 2.0 * self.r_drone) / (2.0 * self.r_drone)
        return self._accept_scene(cylinders, boxes, "corridor", rgs)

    def _sample_clutter(self) -> bool:
        """Indoor room with mixed-size pillars and boxy obstacles."""
        rng = self.np_random
        for _ in range(5):
            goal_dist = float(rng.uniform(8.0, 12.0))
            half_y = float(rng.uniform(3.6, 5.2))
            self.goal_dist = goal_dist
            self.x_bounds = (-2.0, goal_dist + 2.5)
            self.y_bounds = (-half_y, half_y)
            y_start = float(rng.uniform(-1.0, 1.0))
            y_goal = float(rng.uniform(-1.5, 1.5))
            self.start = np.array([0.0, y_start, 1.0], dtype=np.float64)
            self.goal = np.array([goal_dist, y_goal, 1.0], dtype=np.float64)

            n_cyl = int(rng.integers(5, 12))
            n_box = int(rng.integers(2, 6))
            picked_c: list[np.ndarray] = []
            picked_b: list[np.ndarray] = []
            for _try in range(70):
                if len(picked_c) >= n_cyl:
                    break
                center = np.array(
                    [rng.uniform(1.6, goal_dist - 1.6), rng.uniform(-half_y + 0.7, half_y - 0.7)],
                    dtype=np.float64,
                )
                radius = float(rng.uniform(0.16, 0.48))
                if np.linalg.norm(center - self.start[:2]) < 1.6 or np.linalg.norm(center - self.goal[:2]) < 1.6:
                    continue
                if any(np.linalg.norm(center - p[:2]) < radius + p[2] + 0.6 for p in picked_c):
                    continue
                picked_c.append(np.array([center[0], center[1], radius], dtype=np.float64))

            for _try in range(40):
                if len(picked_b) >= n_box:
                    break
                cx = float(rng.uniform(1.9, goal_dist - 1.9))
                cy = float(rng.uniform(-half_y + 0.9, half_y - 0.9))
                hx = float(rng.uniform(0.20, 0.55))
                hy = float(rng.uniform(0.30, 0.95))
                if math.hypot(cx - self.start[0], cy - self.start[1]) < max(hx, hy) + 1.5:
                    continue
                if math.hypot(cx - self.goal[0], cy - self.goal[1]) < max(hx, hy) + 1.5:
                    continue
                picked_b.append(np.array([cx - hx, cy - hy, cx + hx, cy + hy], dtype=np.float64))

            cylinders = np.vstack(picked_c) if picked_c else np.zeros((0, 3))
            boxes = np.vstack(picked_b) if picked_b else np.zeros((0, 4))
            mean_r = float(np.mean(cylinders[:, 2])) if len(cylinders) else self.r_obs
            rgs = (1.8 - 2.0 * mean_r) / (2.0 * self.r_drone)
            if self._accept_scene(cylinders, boxes, "clutter", rgs):
                return True
        return False

    def _sample_random_world(self, seed: int | None = None) -> None:
        # Deterministic evaluation seeds cycle cleanly through all 5 indoor layouts.
        if seed is not None:
            layout = LAYOUTS[int(seed) % len(LAYOUTS)]
        else:
            layout = str(self.np_random.choice(LAYOUTS, p=LAYOUT_PROBS))

        if layout == "forest":
            ok = self._sample_forest()
        elif layout == "corridor":
            ok = self._sample_corridor()
        elif layout == "clutter":
            ok = self._sample_clutter()
        else:
            ok = self._sample_gap(layout, walls=1 if layout == "gap" else None)
        if ok:
            return

        self.goal_dist = self.base_goal_dist
        self.x_bounds = (-2.0, self.base_goal_dist + 2.5)
        self.y_bounds = (-5.0, 5.0)
        self.start = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.goal = np.array([self.base_goal_dist, 0.0, 1.0], dtype=np.float64)
        if self._sample_gap("gap", walls=1):
            return
        self._accept_scene(np.zeros((0, 3)), np.zeros((0, 4)), "open", (self.r_poisson - 2.0 * self.r_obs) / (2.0 * self.r_drone))

    def _sample_fixed_forest(self) -> None:
        self.goal_dist = self.base_goal_dist
        y_start = float(self.np_random.uniform(-1.5, 1.5))
        y_goal = float(self.np_random.uniform(-2.0, 2.0))
        self.x_bounds = (-2.0, self.goal_dist + 2.5)
        self.y_bounds = (-5.0, 5.0)
        self.start = np.array([0.0, y_start, 1.0], dtype=np.float64)
        self.goal = np.array([self.goal_dist, y_goal, 1.0], dtype=np.float64)
        for _ in range(8):
            centers = _poisson_cylinders(
                self.np_random,
                x_bounds=(1.2, self.goal_dist - 1.2),
                y_bounds=(-4.5, 4.5),
                r_poisson=self.r_poisson,
                start_xy=self.start[:2],
                goal_xy=self.goal[:2],
                clear_radius=1.5,
            )
            cylinders = np.column_stack([centers, np.full(len(centers), self.r_obs)]) if len(centers) else np.zeros((0, 3))
            rgs = (self.r_poisson - 2.0 * self.r_obs) / (2.0 * self.r_drone)
            if self._accept_scene(cylinders, np.zeros((0, 4)), "forest", rgs):
                return
        self._accept_scene(np.zeros((0, 3)), np.zeros((0, 4)), "forest", (self.r_poisson - 2.0 * self.r_obs) / (2.0 * self.r_drone))

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        if self.randomize:
            self._sample_random_world(seed=seed)
            if self.physics == "nominal":
                self._nominal_physics()
                heading_jitter = 0.12
            else:
                # Physical & visual domain randomization for real-life robustness.
                self.mass = self.base_mass * float(self.np_random.uniform(0.90, 1.10))
                self.lin_damp = self.base_lin_damp * float(self.np_random.uniform(0.88, 1.12))
                self.ang_damp = self.base_ang_damp * float(self.np_random.uniform(0.88, 1.12))
                self.wind_acc = self.np_random.uniform(-0.25, 0.25, size=2)
                self.compass_offset = float(self.np_random.uniform(-math.pi, math.pi))
                self.sensor_noise_episode = float(self.np_random.uniform(0.0, 0.03)) if self.sensor_noise > 0.0 else 0.0
                self.sector_dropout = 0.03 if self.sensor_noise > 0.0 else 0.0
                heading_jitter = 0.30
        else:
            self._sample_fixed_forest()
            self._nominal_physics()
            heading_jitter = 0.12

        goal_vec = self.goal[:2] - self.start[:2]
        heading = math.atan2(float(goal_vec[1]), float(goal_vec[0]))
        pos = self.start + self.np_random.normal(0.0, 0.05, size=3)
        pos[2] = float(np.clip(pos[2], 0.75, 1.25))
        euler = np.array(
            [
                float(self.np_random.normal(0.0, 0.04)),
                float(self.np_random.normal(0.0, 0.04)),
                _wrap_angle(heading + float(self.np_random.normal(0.0, heading_jitter))),
            ],
            dtype=np.float64,
        )
        vel = np.array([0.4 * math.cos(heading), 0.4 * math.sin(heading), 0.0], dtype=np.float64)
        omega = self.np_random.normal(0.0, 0.02, size=3)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.d_trav = 0.0
        self.prev_dist = float(np.linalg.norm(self.goal - pos))
        self.prev_geo = self._geodesic_dist(pos)
        self.prev_acc = np.zeros(3, dtype=np.float64)
        self.energy_cost = 0.0
        self.loom_steps = 0
        self.t = 0
        return self.observe()

    def _compound_eye(
        self, pos: np.ndarray, yaw: float, vel_body: np.ndarray
    ) -> tuple[np.ndarray, float, float, float, float]:
        """Vectorized 9-sector compound-eye ray-cast against cylinders, wall boxes, and room walls.

        Returns `(eye[9], loom_lat, loom_front, loom_age, min_clear)`.
        """
        r_max = self.sense_range
        world_angles = yaw + _RAY_ANGLES
        ux = np.cos(world_angles)
        uy = np.sin(world_angles)
        ray_dists = np.full(len(_RAY_ANGLES), r_max, dtype=np.float64)

        # Ray-room-boundary intersections (x_bounds, y_bounds).
        px, py = float(pos[0]), float(pos[1])
        eps = 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(ux > eps, (self.x_bounds[1] - px) / ux, np.where(ux < -eps, (self.x_bounds[0] - px) / ux, r_max))
            ty = np.where(uy > eps, (self.y_bounds[1] - py) / uy, np.where(uy < -eps, (self.y_bounds[0] - py) / uy, r_max))
        wall_t = np.minimum(np.where(tx > 0.0, tx, r_max), np.where(ty > 0.0, ty, r_max))
        ray_dists = np.minimum(ray_dists, wall_t)

        min_clear = float(
            min(
                px - self.x_bounds[0],
                self.x_bounds[1] - px,
                py - self.y_bounds[0],
                self.y_bounds[1] - py,
            )
            - self.r_drone
        )

        # Ray-cylinder intersections. Pillars the drone has already climbed over are invisible.
        z_here = float(pos[2])
        radii = self._obstacle_radii()
        obstacles = self.obstacles
        if len(obstacles) > 0:
            keep = _still_blocks(self.cyl_top, len(obstacles), z_here)
            obstacles = obstacles[keep]
            radii = radii[keep]
        boxes = self.boxes
        if len(boxes) > 0:
            boxes = boxes[_still_blocks(self.box_top, len(boxes), z_here)]
        frame_boxes = _frame_boxes(getattr(self, "frames", ()), z_here, self.y_bounds[0], self.y_bounds[1])
        if len(frame_boxes):
            boxes = np.vstack([boxes, frame_boxes]) if len(boxes) else frame_boxes
        if len(obstacles) > 0:
            rel = obstacles - pos[:2]  # (M, 2)
            rel_x = rel[:, 0:1]
            rel_y = rel[:, 1:2]
            c_dist2 = rel_x * rel_x + rel_y * rel_y
            c_clear = np.sqrt(c_dist2[:, 0]) - (radii + self.r_drone)
            min_clear = min(min_clear, float(np.min(c_clear)))

            proj = rel_x * ux[None, :] + rel_y * uy[None, :]
            perp2 = c_dist2 - proj * proj
            r2 = (radii ** 2)[:, None]
            hit = (proj > 0.0) & (perp2 < r2)
            if np.any(hit):
                delta = np.sqrt(np.maximum(0.0, r2 - np.where(hit, perp2, r2)))
                t_hit = np.where(hit, np.maximum(0.0, proj - delta), r_max)
                ray_dists = np.minimum(ray_dists, np.min(t_hit, axis=0))

        # Ray-box (flat wall / partition / furniture) slab intersections.
        if len(boxes) > 0:
            bx0 = boxes[:, 0:1]
            by0 = boxes[:, 1:2]
            bx1 = boxes[:, 2:3]
            by1 = boxes[:, 3:4]

            # Exact point-to-AABB clearance (negative if inside box).
            dx_out = np.maximum(np.maximum(bx0[:, 0] - px, 0.0), px - bx1[:, 0])
            dy_out = np.maximum(np.maximum(by0[:, 0] - py, 0.0), py - by1[:, 0])
            inside = (px >= bx0[:, 0]) & (px <= bx1[:, 0]) & (py >= by0[:, 0]) & (py <= by1[:, 0])
            pen = np.minimum(np.minimum(px - bx0[:, 0], bx1[:, 0] - px), np.minimum(py - by0[:, 0], by1[:, 0] - py))
            b_dist = np.where(inside, -pen, np.hypot(dx_out, dy_out))
            min_clear = min(min_clear, float(np.min(b_dist - self.r_drone)))

            ux_ok = (np.abs(ux) > eps)[None, :]
            uy_ok = (np.abs(uy) > eps)[None, :]
            inv_ux = np.where(ux_ok, 1.0 / np.where(ux_ok, ux[None, :], 1.0), 0.0)
            inv_uy = np.where(uy_ok, 1.0 / np.where(uy_ok, uy[None, :], 1.0), 0.0)

            tx1 = (bx0 - px) * inv_ux
            tx2 = (bx1 - px) * inv_ux
            in_x = (px >= bx0) & (px <= bx1)
            tx_lo = np.where(ux_ok, np.minimum(tx1, tx2), np.where(in_x, -np.inf, np.inf))
            tx_hi = np.where(ux_ok, np.maximum(tx1, tx2), np.where(in_x, np.inf, -np.inf))

            ty1 = (by0 - py) * inv_uy
            ty2 = (by1 - py) * inv_uy
            in_y = (py >= by0) & (py <= by1)
            ty_lo = np.where(uy_ok, np.minimum(ty1, ty2), np.where(in_y, -np.inf, np.inf))
            ty_hi = np.where(uy_ok, np.maximum(ty1, ty2), np.where(in_y, np.inf, -np.inf))

            tmin = np.maximum(tx_lo, ty_lo)
            tmax = np.minimum(tx_hi, ty_hi)
            hit_b = (tmax >= np.maximum(0.0, tmin)) & (tmin < r_max)
            if np.any(hit_b):
                t_hit_b = np.where(hit_b, np.maximum(0.0, tmin), r_max)
                ray_dists = np.minimum(ray_dists, np.min(t_hit_b, axis=0))

        # Collapse 3 sub-rays per ommatidial sector by minimum distance; subtract drone radius on hits.
        sector_dist = ray_dists.reshape(EYE_SECTORS, len(_SUB_OFFSETS)).min(axis=1)
        sector_clear = np.where(sector_dist < r_max, np.maximum(0.0, sector_dist - self.r_drone), r_max)
        prox = np.clip((r_max - sector_clear) / r_max, 0.0, 1.0)
        vx_b, vy_b = float(vel_body[0]), float(vel_body[1])
        v_app = np.maximum(0.0, vx_b * _COS_EYE + vy_b * _SIN_EYE)
        eye = np.clip(prox * (0.65 + 0.35 * np.clip(v_app / 2.0, 0.0, 1.0)), 0.0, 1.0)
        if self.sensor_noise_episode > 0.0:
            eye = np.clip(eye + self.np_random.normal(0.0, self.sensor_noise_episode, size=EYE_SECTORS), 0.0, 1.0)
        if self.sector_dropout > 0.0 and self.np_random.random() < self.sector_dropout:
            drop_idx = int(self.np_random.integers(0, EYE_SECTORS))
            eye[drop_idx] *= float(self.np_random.uniform(0.0, 0.4))

        # Derive emergency loom summary directly from the compound eye.
        left_peak = float(np.max(eye[:EYE_CENTER]))
        right_peak = float(np.max(eye[EYE_CENTER + 1 :]))
        front = float(eye[EYE_CENTER])
        # Positive loom_lat = escape left (right eye blocked); negative = escape right (left eye blocked).
        if abs(right_peak - left_peak) < 0.05 and front > 0.4:
            cy, sy = math.cos(yaw), math.sin(yaw)
            goal_rel = self.goal[:2] - pos[:2]
            goal_dy = -sy * float(goal_rel[0]) + cy * float(goal_rel[1])
            lat = (1.0 if goal_dy >= 0.0 else -1.0) * front
        else:
            lat = float(np.clip(right_peak - left_peak, -1.0, 1.0))
        threat = max(abs(lat), front)
        age = float(np.clip(self.loom_steps / 8.0, 0.0, 1.0)) if threat > 0.55 else 0.0
        return eye.astype(np.float32), lat, front, age, min_clear

    def _pack_observation(
        self,
        pos: np.ndarray,
        euler: np.ndarray,
        vel_body: np.ndarray,
        omega: np.ndarray,
        eye: np.ndarray,
        lat: float,
        front: float,
        age: float,
    ) -> np.ndarray:
        rot = self._body_rotation(euler)
        goal_rel_world = self.goal - pos
        goal_rel_body = rot.T @ goal_rel_world
        goal_bearing = math.atan2(float(goal_rel_world[1]), float(goal_rel_world[0]))

        # Apply the episode compass rotation uniformly to yaw and goal bearing.
        obs_euler = euler.copy()
        obs_euler[2] = _wrap_angle(float(euler[2]) + self.compass_offset)
        obs_goal = _wrap_angle(goal_bearing + self.compass_offset)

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
            np.clip(obs_euler, -math.pi, math.pi) / math.pi,
            np.clip(vel_body / 2.0, -3.0, 3.0),
            np.clip(omega / 8.0, -2.0, 2.0),
            goal=obs_goal / math.pi,
            loom_lat=lat,
            loom_front=front,
            loom_age=age,
            eye=eye,
        )

    def observe(self) -> np.ndarray:
        pos, euler, vel, omega = np.split(self.state, 4)
        rot = self._body_rotation(euler)
        vel_body = rot.T @ vel
        eye, lat, front, age, _clear = self._compound_eye(pos, float(euler[2]), vel_body)
        return self._pack_observation(pos, euler, vel_body, omega, eye, lat, front, age)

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
        if np.any(self.wind_acc != 0.0):
            state[6:8] += self.dt * self.wind_acc
            aux["vel"] = state[6:9]
            rot = self._body_rotation(state[3:6])
            aux["vel_body"] = rot.T @ state[6:9]
        self.state = state
        self.t += 1
        pos = aux["pos"]
        euler = aux["euler"]
        roll, pitch, yaw = euler
        vel_body = aux["vel_body"]
        omega = state[9:12]
        acc = aux["acc"]

        self.d_trav += float(np.linalg.norm(pos - prev_pos))
        jerk_step = 0.0
        if self.t > 1:
            # Integral of ||jerk||_2 dt = sum ||acc_t - acc_{t-1}||_2.
            jerk_step = float(np.linalg.norm(acc - self.prev_acc))
            self.energy_cost += jerk_step
        self.prev_acc = acc.copy()

        # Single compound-eye ray-cast per step (reused for observation and collision check).
        eye, lat, front, age, min_clear = self._compound_eye(pos, float(yaw), vel_body)
        if max(abs(lat), front) > 0.55:
            self.loom_steps = min(self.loom_steps + 1, 8)
            age = float(np.clip(self.loom_steps / 8.0, 0.0, 1.0))
        else:
            self.loom_steps = 0
            age = 0.0

        dist_goal = float(np.linalg.norm(self.goal - pos))
        dist_xy = float(np.linalg.norm(self.goal[:2] - pos[:2]))
        progress = self.prev_dist - dist_goal
        self.prev_dist = dist_goal

        geo = self._geodesic_dist(pos)
        geo_progress = float(np.clip(self.prev_geo - geo, -0.35, 0.35))
        self.prev_geo = geo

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
        if min_clear < 0.75:
            margin = max(0.0, 1.0 - max(0.0, min_clear) / 0.75)
            clear_pen = 0.35 * margin * margin

        # Progress is paid only while the vehicle is clear of obstacles. A crash
        # costs more than the progress the last half-metre could have earned.
        shaped_progress = 5.0 * geo_progress if min_clear > 0.5 else 0.0
        # Net hover reward is tiny (~+0.02/step) so stalling never beats weaving to the goal.
        reward = (
            0.03 * max(0.0, aux["upright"])
            + 0.03 * float(math.exp(-2.0 * alt_err * alt_err))
            - 0.04
            + shaped_progress
            - clear_pen
            - 0.02 * float(np.mean(a**2))
            - 0.005 * min(jerk_step, 5.0)
        )
        pulse = 0.0
        if finished:
            time_bonus = 5.0 * max(0.0, 1.0 - self.t / max(1, self.max_steps))
            reward += 25.0 + time_bonus
            pulse = 1.0
        elif collided:
            reward -= 25.0

        done = bool(finished or collided or self.t >= self.max_steps)
        fail = self._outcome(pos, roll, pitch, hit_obs, finished)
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
            "geo_progress": geo_progress,
            "finished": finished,
            "collided": collided,
            "fail": fail,
            "red": red,
            "pef": pef,
            "agv": agv,
            "energy_cost": float(self.energy_cost),
            "rgs": self.rgs,
            "d_min": float(self.d_min),
            "d_trav": float(self.d_trav),
            "min_clearance": float(min_clear),
            "n_obstacles": int(len(self.obstacles) + len(self.boxes)),
            "layout": self.layout,
            "reward_pulse": pulse,
            "action": {name: float(v) for name, v in zip(self.action_names, a)},
        }
        obs = self._pack_observation(pos, euler, vel_body, omega, eye, lat, front, age)
        return obs, float(reward), done, info
