"""Train the fly graph on a named task with fixed (thrust, roll, pitch, yaw) outputs.

Usage:
    py -3 scripts/train_task.py
    py -3 scripts/train_task.py --task cf_hover --steps 8000
    py -3 scripts/train_task.py --task cf_path --steps 16000
    py -3 scripts/train_task.py --task cf_eight_land --epochs 500
    py -3 scripts/train_task.py --eval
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

from muse.device import select_device  # noqa: E402
from muse.policy import ConnectomeFlightPolicy  # noqa: E402
from muse.rl import evaluate, train  # noqa: E402
from muse.tasks import available_tasks  # noqa: E402

CKPT_DIR = ROOT / "data" / "flight"


def main() -> None:
    tasks = available_tasks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(tasks), default="cf_path")
    parser.add_argument("--steps", type=int, default=8_192)
    parser.add_argument("--epochs", type=int, default=None, help="PPO batches; overrides --steps as epochs*horizon.")
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=25, help="Write latest snapshot every N PPO batches.")
    parser.add_argument("--keep-last", type=int, default=0, help="Keep only the newest N batch snapshots; 0 keeps all.")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or auto.")
    args = parser.parse_args()
    task_cls = tasks[args.task]
    ckpt = args.ckpt or (CKPT_DIR / f"{args.task}_policy.pt")
    steps = args.epochs * args.horizon if args.epochs else args.steps
    device = select_device(args.device)

    epochs = args.epochs or steps // args.horizon
    print(f"training {task_cls.name}  {epochs} epochs  save every {args.save_every}")
    if args.eval:
        policy = ConnectomeFlightPolicy().to(device)
        packed = torch.load(ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(packed["model"] if isinstance(packed, dict) and "model" in packed else packed)
        print(json.dumps(evaluate(task_cls, policy), indent=2))
        return

    result = train(
        task_cls,
        steps=steps,
        horizon=args.horizon,
        lr=args.lr,
        ckpt=ckpt,
        save_every=args.save_every,
        keep_last=args.keep_last,
        epochs=epochs,
        device=args.device,
    )
    print("motor pools", json.dumps(result["pools"], indent=2))


if __name__ == "__main__":
    main()
