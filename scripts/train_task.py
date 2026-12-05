"""Train the fly graph on a named task with fixed (thrust, roll, pitch, yaw) outputs.

Usage:
    py -3 scripts/train_task.py --task hover --weight-mode frozen
    py -3 scripts/train_task.py --task menotaxis --weight-mode type_scale
    py -3 scripts/train_task.py --task loom --weight-mode type_scale
    py -3 scripts/train_task.py --task hover --weight-mode unlocked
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
from muse.policy import policy_from_checkpoint  # noqa: E402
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
    parser.add_argument("--weight-mode", choices=("frozen", "type_scale", "unlocked"), default="frozen")
    parser.add_argument("--circuit-mode", choices=("learnable", "fixed", "off"), default="learnable")
    parser.add_argument("--prior", type=float, default=1e-3, help="Pull synapses toward their biological counts.")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--init", type=Path, default=None, help="Warm-start weights from a checkpoint.")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=25, help="Write latest snapshot every N PPO batches.")
    parser.add_argument("--keep-last", type=int, default=0, help="Keep only the newest N batch snapshots; 0 keeps all.")
    parser.add_argument("--n-envs", type=int, default=0, help="Parallel envs per rollout (0 = 16 on CUDA, 1 on CPU).")
    parser.add_argument("--eval-every", type=int, default=1, help="Evaluate every N epochs.")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or auto.")
    args = parser.parse_args()
    task_cls = tasks[args.task]
    ckpt = args.ckpt or (CKPT_DIR / f"{args.task}_policy.pt")
    steps = args.epochs * args.horizon if args.epochs else args.steps
    device = select_device(args.device)
    n_envs = args.n_envs if args.n_envs > 0 else (16 if device.type == "cuda" else 1)

    epochs = args.epochs or steps // args.horizon
    print(f"training {task_cls.name}  {epochs} epochs  {args.weight_mode}  envs {n_envs}  save every {args.save_every}")
    if args.eval:
        packed = torch.load(ckpt, map_location=device, weights_only=False)
        policy = policy_from_checkpoint(packed, device)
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
        weight_mode=args.weight_mode,
        circuit_mode=args.circuit_mode,
        init_ckpt=args.init,
        prior_coef=args.prior,
        ppo_epochs=args.ppo_epochs,
        minibatch=args.minibatch,
        target_kl=args.target_kl,
        n_envs=n_envs,
        eval_every=args.eval_every,
    )
    print("motor pools", json.dumps(result["pools"], indent=2))


if __name__ == "__main__":
    main()
