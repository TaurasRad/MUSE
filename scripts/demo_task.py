"""Step a named flight task, optionally with the PyBullet GUI.

Usage:
    py -3 scripts/demo_task.py --task cf_eight_land
    py -3 scripts/demo_task.py --task cf_eight_land --gui
    py -3 scripts/demo_task.py --task cf_path --ckpt data/flight/cf_path_policy.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.policy import ConnectomeFlightPolicy  # noqa: E402
from muse.tasks import available_tasks  # noqa: E402


def main() -> None:
    tasks = available_tasks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(tasks), default="cf_eight_land")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    task_cls = tasks[args.task]
    task = task_cls(gui=args.gui) if "gui" in task_cls.__init__.__code__.co_varnames else task_cls()
    policy = ConnectomeFlightPolicy()
    if args.ckpt is not None:
        packed = torch.load(args.ckpt, map_location="cpu")
        policy.load_state_dict(packed["model"] if isinstance(packed, dict) and "model" in packed else packed)
    obs = task.reset(seed=args.seed)
    phases = []
    try:
        for t in range(args.steps):
            action, _, _, _ = policy.act(obs, deterministic=True)
            obs, reward, done, info = task.step(action)
            phases.append(info.get("phase", task_cls.name))
            if t % 30 == 0 or done:
                print(
                    json.dumps(
                        {
                            "t": t,
                            "reward": round(reward, 3),
                            "z": round(info.get("z", 0.0), 3),
                            "phase": info.get("phase"),
                            "path_error": round(info.get("path_error", 0.0), 3),
                            "pad_error": round(info.get("pad_error", 0.0), 3) if "pad_error" in info else None,
                            "landed": info.get("landed"),
                            "done": done,
                        }
                    )
                )
            if done:
                break
    finally:
        if hasattr(task, "close"):
            task.close()
    print(json.dumps({"steps": t + 1, "phases": sorted(set(phases))}, indent=2))


if __name__ == "__main__":
    main()
