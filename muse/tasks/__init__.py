"""Task interface: one observation spec, one fixed 4-axis action spec, one reward."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..outputs import ACTION_NAMES, ACT_DIM
from ..sensors import OBS_DIM


class FlightTask(Protocol):
    name: str
    obs_dim: int
    act_dim: int
    action_names: tuple[str, ...]

    def reset(self, seed: int | None = None) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]: ...


def available_tasks() -> dict[str, type]:
    from .avoidbench import AvoidBenchTask
    from .hover import HoverTask
    from .iros_challenge import IrosChallengeTask
    from .loom import LoomTask
    from .menotaxis import MenotaxisTask
    from .path import PathTask

    tasks: dict[str, type] = {
        "hover": HoverTask,
        "path": PathTask,
        "menotaxis": MenotaxisTask,
        "loom": LoomTask,
        "avoidbench": AvoidBenchTask,
        "iros": IrosChallengeTask,
    }
    try:
        from .crazyflie import CrazyflieEightLandTask, CrazyflieHoverTask, CrazyfliePathTask

        tasks["cf_hover"] = CrazyflieHoverTask
        tasks["cf_path"] = CrazyfliePathTask
        tasks["cf_eight_land"] = CrazyflieEightLandTask
    except ImportError:
        pass
    return tasks


__all__ = ["ACTION_NAMES", "ACT_DIM", "OBS_DIM", "FlightTask", "available_tasks"]
