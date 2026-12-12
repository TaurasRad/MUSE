"""Step a named flight task, optionally with the PyBullet GUI.

Usage:
    py -3 scripts/demo_task.py --task cf_eight_land --gui
    py -3 scripts/demo_task.py --task cf_eight_land --gui --slow 15
    py -3 scripts/demo_task.py --task cf_path --ckpt data/flight/cf_path_policy.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.device import select_device  # noqa: E402
from muse.policy import ConnectomeFlightPolicy, policy_from_checkpoint  # noqa: E402
from muse.tasks import available_tasks  # noqa: E402

CTRL_HZ = 30.0


def _aim_camera(task, pos) -> None:
    env = getattr(task, "env", None)
    if env is None:
        return
    import pybullet as p

    p.resetDebugVisualizerCamera(
        cameraDistance=1.6,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[float(pos[0]), float(pos[1]), float(pos[2])],
        physicsClientId=env.CLIENT,
    )


def _print_step(t: int, reward: float, info: dict, done: bool) -> None:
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


def main() -> None:
    tasks = available_tasks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(tasks), default="cf_eight_land")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slow", type=float, default=None, help="GUI slowdown vs realtime. Default 12 with --gui.")
    parser.add_argument("--hold", type=float, default=6.0, help="Seconds to keep the GUI open after a crash.")
    parser.add_argument("--once", action="store_true", help="Do not replay after the episode ends.")
    args = parser.parse_args()
    task_cls = tasks[args.task]
    task = task_cls(gui=args.gui) if "gui" in task_cls.__init__.__code__.co_varnames else task_cls()
    device = select_device("auto")
    ckpt = args.ckpt or (ROOT / "data" / "flight" / f"{task_cls.name}_policy.pt")
    if ckpt.exists():
        packed = torch.load(ckpt, map_location=device, weights_only=False)
        policy = policy_from_checkpoint(packed, device)
        print(f"loaded {ckpt} ({policy.weight_mode})")
    else:
        policy = ConnectomeFlightPolicy().to(device)
        print("no checkpoint; using an untrained policy with free synapse weights")
    slow = args.slow if args.slow is not None else (12.0 if args.gui else 1.0)
    delay = (1.0 / CTRL_HZ) * slow
    if args.gui:
        print(
            f"PyBullet window is the animation. Playback is {slow:.0f}x slow-mo "
            f"({delay:.2f}s/step). Replay until Ctrl+C."
        )
    episode = 0
    phases: list[str] = []
    last_t = 0
    try:
        while True:
            obs = task.reset(seed=args.seed + episode)
            if args.gui:
                pos, _, _, _ = task._kin()
                _aim_camera(task, pos)
                time.sleep(0.4)
            done = False
            for t in range(args.steps):
                last_t = t
                action, _, _, _ = policy.act(obs, deterministic=True)
                obs, reward, done, info = task.step(action)
                phases.append(info.get("phase", task_cls.name))
                if args.gui:
                    pos, _, _, _ = task._kin()
                    _aim_camera(task, pos)
                    time.sleep(delay)
                if t % 30 == 0 or done:
                    _print_step(t, reward, info, done)
                if done:
                    break
            if args.gui:
                print(f"episode {episode} ended at step {last_t}; holding {args.hold:.0f}s")
                time.sleep(args.hold)
            if args.once or not args.gui:
                break
            episode += 1
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if hasattr(task, "close"):
            task.close()
    print(json.dumps({"steps": last_t + 1, "phases": sorted(set(phases)), "episodes": episode + 1}, indent=2))


if __name__ == "__main__":
    main()
