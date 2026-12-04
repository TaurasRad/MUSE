"""Train frozen hover, then type-scale menotaxis, then type-scale AvoidBench.

Unlocked synapses stay an ablation:

    py -3 scripts/train_task.py --task avoidbench --weight-mode unlocked

Usage:
    py -3 scripts/train_curriculum.py
    py -3 scripts/train_curriculum.py --epochs 2 --horizon 128 --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.rl import train  # noqa: E402
from muse.tasks import available_tasks  # noqa: E402

CKPT_DIR = ROOT / "data" / "flight"
HISTORY = CKPT_DIR / "curriculum_history.jsonl"
STAGES = (
    ("hover", "frozen"),
    ("menotaxis", "type_scale"),
    ("avoidbench", "type_scale"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8, help="PPO batches per stage.")
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--prior", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    tasks = available_tasks()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    previous: Path | None = None
    for task_name, mode in STAGES:
        task_cls = tasks[task_name]
        ckpt = CKPT_DIR / f"{task_name}_{mode}_policy.pt"
        print(f"\n=== {task_name}  {mode} ===")
        train(
            task_cls,
            steps=args.epochs * args.horizon,
            horizon=args.horizon,
            lr=args.lr,
            ckpt=ckpt,
            save_every=max(1, args.epochs),
            keep_last=1,
            epochs=args.epochs,
            device=args.device,
            weight_mode=mode,
            init_ckpt=previous,
            prior_coef=args.prior,
            history_path=HISTORY,
            run_id=run_id,
        )
        previous = ckpt
    figure = ROOT / "figures" / f"curriculum_{run_id}.png"
    try:
        from muse.progress_plot import plot_history

        print(f"figure {plot_history(HISTORY, figure, run_id=run_id)}")
    except Exception as exc:
        print(f"progress figure skipped: {exc}")


if __name__ == "__main__":
    main()
