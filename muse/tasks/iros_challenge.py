"""Held-out IROS 2025 Aerial Autonomy Challenge course.

One continuous flight through the five published areas, in order:

    1. structural obstacles and one moving pillar
    2. a fixed grove the training sampler never rebuilds
    3. wind blowing into a corner
    4. humps that must be climbed or flown over
    5. a narrow gate whose opening slides sideways with altitude

The geometry is frozen. Trial seeds change only the mover's phase and the
wind scale, so this is a test, not another training layout. The reported
score is the fraction of the five areas cleared.
"""

from __future__ import annotations

import math

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM
from .avoidbench import AvoidBenchTask, _doorway_boxes, _poisson_cylinders

ZONE_NAMES = ("structural", "forest", "wind", "undulating", "tilted_frame")
ZONE_ENDS = np.array([6.0, 12.0, 17.5, 23.5, 29.0], dtype=np.float64)
# Fixed grove. Training episodes do not use this seed.
GROVE_SEED = 17


class IrosChallengeTask(AvoidBenchTask):
    """Fly the five-area IROS course. `test_score` is areas cleared / 5."""

    name = "iros"
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    action_names = ACTION_NAMES

    def __init__(self, dt: float = 0.02, max_steps: int = 1400) -> None:
        super().__init__(
            dt=dt,
            max_steps=max_steps,
            goal_dist=30.0,
            sensor_noise=0.01,
            randomize=False,
        )
        self.zone_ends = ZONE_ENDS.copy()
        self.zone_names = ZONE_NAMES
        self._mover_index = 0
        self._mover_x = 3.3
        self._mover_amp = 1.15
        self._mover_phase = 0.0
        self._wind_scale = 1.0
        self._wind_vector = np.array([-0.65, 0.55], dtype=np.float64)

    def _build_course(self) -> None:
        self.goal_dist = 30.0
        self.x_bounds = (-1.5, 32.5)
        self.y_bounds = (-4.0, 4.0)
        self.z_bounds = (0.05, 2.8)
        self.start = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.goal = np.array([30.2, 0.0, 1.15], dtype=np.float64)

        mover = np.array([[self._mover_x, 0.0, 0.28]], dtype=np.float64)
        grove_rng = np.random.default_rng(GROVE_SEED)
        trees = _poisson_cylinders(
            grove_rng,
            x_bounds=(7.0, 11.4),
            y_bounds=(-3.2, 3.2),
            r_poisson=1.85,
            start_xy=np.array([6.2, 0.0]),
            goal_xy=np.array([12.4, 0.0]),
            clear_radius=1.2,
        )
        tree_r = np.full((len(trees), 1), 0.22, dtype=np.float64) if len(trees) else np.zeros((0, 1))
        tree_cyl = np.hstack([trees, tree_r]) if len(trees) else np.zeros((0, 3))
        # A tall trunk beside the climb, so the eye still has a pillar to steer around.
        trunk = np.array([[20.6, 1.35, 0.30]], dtype=np.float64)
        cylinders = np.vstack([mover, tree_cyl, trunk]) if len(tree_cyl) else np.vstack([mover, trunk])
        cyl_top = np.full(len(cylinders), 3.0, dtype=np.float64)

        walls = [
            _doorway_boxes(2.15, -4.0, 4.0, gap_center=0.85, gap_width=1.25),
            _doorway_boxes(4.55, -4.0, 4.0, gap_center=-0.75, gap_width=1.15),
        ]
        # Corner the zone-3 wind pushes the drone into.
        corner = np.array([[14.15, 0.15, 15.35, 4.0]], dtype=np.float64)
        # Low hump (fly over), a bar at cruise height (climb), and a low pad after it.
        hump = np.array(
            [
                [18.4, -1.3, 19.5, 1.3],
                [21.3, -1.6, 22.15, 1.6],
            ],
            dtype=np.float64,
        )
        boxes = np.vstack([*walls, corner, hump])
        box_top = np.concatenate(
            [
                np.full(sum(len(w) for w in walls), 3.0),
                np.array([3.0]),
                np.array([0.55, 1.05]),
            ]
        )

        self.frames = (
            {
                "x0": 25.15,
                "x1": 25.55,
                "y0": 0.65,
                "z_ref": 1.0,
                "tilt": math.radians(-42.0),
                "gap": 0.80,
            },
        )
        rgs = (1.25 - 2.0 * self.r_drone) / (2.0 * self.r_drone)
        if not self._accept_scene(cylinders, boxes, "iros", rgs):
            self.obstacles = cylinders[:, :2]
            self.radii = cylinders[:, 2]
            self.boxes = boxes
            self.d_min = 30.0
            self.layout = "iros"
            self.rgs = rgs
            self._dist_field = np.zeros((1, 1), dtype=np.float64)
        self.cyl_top = cyl_top
        self.box_top = box_top
        self._mover_index = 0

    def _place_mover(self) -> None:
        if len(self.obstacles) == 0:
            return
        phase = self._mover_phase + self.t * self.dt * 1.35
        self.obstacles[self._mover_index, 0] = self._mover_x
        self.obstacles[self._mover_index, 1] = self._mover_amp * math.sin(phase)

    def _place_wind(self) -> None:
        x = float(self.state[0])
        if 12.0 <= x < 17.5:
            self.wind_acc = self._wind_scale * self._wind_vector
        else:
            self.wind_acc = np.zeros(2, dtype=np.float64)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self._build_course()
        self.mass = self.base_mass
        self.lin_damp = self.base_lin_damp
        self.ang_damp = self.base_ang_damp
        self.compass_offset = 0.0
        self.sensor_noise_episode = self.sensor_noise
        self.sector_dropout = 0.0
        self._mover_phase = 0.0 if seed is None else float((int(seed) % 8) * 0.55)
        self._wind_scale = 1.0 if seed is None else float(0.9 + 0.025 * (int(seed) % 5))
        self._place_mover()
        self.wind_acc = np.zeros(2, dtype=np.float64)

        heading = 0.0
        pos = self.start + self.np_random.normal(0.0, 0.02, size=3)
        pos[2] = float(np.clip(pos[2], 0.9, 1.15))
        euler = np.array(
            [
                float(self.np_random.normal(0.0, 0.02)),
                float(self.np_random.normal(0.0, 0.02)),
                float(self.np_random.normal(0.0, 0.04)),
            ],
            dtype=np.float64,
        )
        vel = np.array([0.45 * math.cos(heading), 0.45 * math.sin(heading), 0.0], dtype=np.float64)
        omega = self.np_random.normal(0.0, 0.01, size=3)
        self.state = np.concatenate([pos, euler, vel, omega])
        self.d_trav = 0.0
        self.prev_dist = float(np.linalg.norm(self.goal - pos))
        self.prev_geo = self._geodesic_dist(pos)
        self.prev_acc = np.zeros(3, dtype=np.float64)
        self.energy_cost = 0.0
        self.loom_steps = 0
        self.t = 0
        return self.observe()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        self._place_mover()
        self._place_wind()
        x_before = float(self.state[0])
        obs, reward, done, info = super().step(action)
        x_after = float(self.state[0])
        x_score = x_before if info.get("collided") else x_after
        cleared = int(np.sum(self.zone_ends <= x_score))
        info["zones_cleared"] = cleared
        info["zones_total"] = int(len(self.zone_ends))
        info["test_score"] = float(cleared / len(self.zone_ends))
        info["zone"] = ZONE_NAMES[min(cleared, len(ZONE_NAMES) - 1)]
        info["challenge_finished"] = bool(info.get("finished", False))
        return obs, reward, done, info
