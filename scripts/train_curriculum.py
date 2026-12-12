"""Train hover, menotaxis, then AvoidBench with one free weight per synapse.

Type-scale (one gain per transmitter class) stays available as an ablation:

    py -3 scripts/train_task.py --task avoidbench --weight-mode type_scale

Usage:
    py -3 scripts/train_curriculum.py
    py -3 scripts/train_curriculum.py --epochs 2 --horizon 128 --device cpu

After the last stage, the best AvoidBench checkpoint is scored on the held-out
AvoidBench protocol. Success rate is the headline number. The IROS course is
the later stress test. `--policy tiny` trains the small onboard network on
the same course, without the hand-written dodge:

    py -3 scripts/train_curriculum.py --policy tiny --stage-epochs 100,50,4000 --horizon 2048 --n-envs 16 --eval-every 20 --device cuda
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.device import select_device  # noqa: E402
from muse.rl import train  # noqa: E402
from muse.tasks import available_tasks  # noqa: E402

CKPT_DIR = ROOT / "data" / "flight"
HISTORY = CKPT_DIR / "curriculum_history.jsonl"
STAGES = (
    ("hover", "unlocked"),
    ("menotaxis", "unlocked"),
    ("avoidbench", "unlocked"),
)


def _parse_stage_epochs(spec: str | None, default_epochs: int) -> list[int]:
    if not spec:
        return [default_epochs] * len(STAGES)
    parts = [int(p.strip()) for p in spec.split(",") if p.strip()]
    if len(parts) != len(STAGES):
        raise ValueError(f"--stage-epochs expects {len(STAGES)} comma-separated ints, got {spec!r}")
    return parts


def _load_validator(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _score_avoidbench(run_id: str, device: str, trials: int, policy_kind: str) -> None:
    """Score the best AvoidBench checkpoint. Success rate is the result."""
    from muse.rl import append_history

    stem = "tiny" if policy_kind == "tiny" else "unlocked"
    best = CKPT_DIR / f"avoidbench_{stem}_policy.pt"
    if not best.exists():
        best = CKPT_DIR / "avoidbench_latest.pt"
    if not best.exists():
        print("AvoidBench protocol skipped: no AvoidBench checkpoint")
        return
    validate_avoidbench = _load_validator("validate_avoidbench")
    report = validate_avoidbench.validate_checkpoint(best, trials=trials, device=device)
    print("\n" + validate_avoidbench.format_report(report))
    out = CKPT_DIR / f"avoidbench_protocol_{run_id}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    nominal = report["nominal"]
    append_history(
        HISTORY,
        {
            "run_id": run_id,
            "task": "avoidbench",
            "kind": "protocol",
            "success_rate": nominal["success_rate"],
            "collision_rate": nominal["collision_rate"],
            "relative_end_distance": nominal["relative_end_distance"],
            "checkpoint": str(best),
            "trials": trials,
            "budget": report["budget"],
        },
    )


def _score_iros(run_id: str, device: str, trials: int, policy_kind: str) -> None:
    """Score the best AvoidBench checkpoint. The printed test score is the result."""
    from muse.rl import append_history

    stem = "tiny" if policy_kind == "tiny" else "unlocked"
    best = CKPT_DIR / f"avoidbench_{stem}_policy.pt"
    if not best.exists():
        best = CKPT_DIR / "avoidbench_latest.pt"
    if not best.exists():
        print("IROS test skipped: no AvoidBench checkpoint")
        return
    validate_iros = _load_validator("validate_iros")
    format_report = validate_iros.format_report
    validate_checkpoint = validate_iros.validate_checkpoint

    report = validate_checkpoint(best, trials=trials, device=device)
    print("\n" + format_report(report))
    out = CKPT_DIR / f"iros_challenge_{run_id}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    append_history(
        HISTORY,
        {
            "run_id": run_id,
            "task": "iros",
            "kind": "test",
            "test_score": report["test_score"],
            "finish_rate": report["finish_rate"],
            "mean_zones_cleared": report["mean_zones_cleared"],
            "zone_clear_rate": report["zone_clear_rate"],
            "checkpoint": str(best),
            "trials": trials,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8, help="PPO batches per stage (overridden by --stage-epochs).")
    parser.add_argument(
        "--stage-epochs",
        default=None,
        help="Comma-separated epochs for hover,menotaxis,avoidbench (e.g. 200,100,500).",
    )
    parser.add_argument("--horizon", type=int, default=512, help="Total rollout steps per epoch across all envs.")
    parser.add_argument("--n-envs", type=int, default=0, help="Parallel envs per rollout (0 = 16 on CUDA, 1 on CPU).")
    parser.add_argument("--eval-every", type=int, default=1, help="Evaluate and log every N epochs.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--prior", type=float, default=1e-3)
    parser.add_argument(
        "--circuit-mode",
        choices=("learnable", "fixed", "off"),
        default="learnable",
        help="Auxiliary compass/emergency circuit arbitration mode.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--policy",
        choices=("connectome", "tiny"),
        default="connectome",
        help="connectome keeps the MaleCNS graph. tiny is the small onboard network.",
    )
    parser.add_argument("--avoid-trials", type=int, default=20, help="Held-out AvoidBench trials after training.")
    parser.add_argument("--skip-avoidbench", action="store_true", help="Do not run the AvoidBench protocol after training.")
    parser.add_argument("--iros-trials", type=int, default=8, help="Held-out IROS course trials after training.")
    parser.add_argument("--skip-iros", action="store_true", help="Do not run the IROS test after training.")
    args = parser.parse_args()
    tasks = available_tasks()
    stage_epochs = _parse_stage_epochs(args.stage_epochs, args.epochs)
    torch_device = select_device(args.device)
    n_envs = args.n_envs if args.n_envs > 0 else (16 if torch_device.type == "cuda" else 1)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    previous: Path | None = None
    for (task_name, mode), n_ep in zip(STAGES, stage_epochs):
        if n_ep <= 0:
            continue
        task_cls = tasks[task_name]
        stem = "tiny" if args.policy == "tiny" else mode
        ckpt = CKPT_DIR / f"{task_name}_{stem}_policy.pt"
        print(f"\n=== {task_name}  {mode}  ({n_ep} epochs) ===")
        train(
            task_cls,
            steps=n_ep * args.horizon,
            horizon=args.horizon,
            lr=args.lr,
            ckpt=ckpt,
            save_every=max(1, min(25, n_ep)),
            keep_last=1,
            epochs=n_ep,
            device=args.device,
            weight_mode=mode,
            circuit_mode=args.circuit_mode,
            init_ckpt=previous,
            prior_coef=args.prior,
            history_path=HISTORY,
            run_id=run_id,
            n_envs=n_envs,
            eval_every=args.eval_every,
            policy_kind=args.policy,
        )
        previous = ckpt
    figure = ROOT / "figures" / f"curriculum_{run_id}.png"
    try:
        from muse.progress_plot import plot_history

        print(f"figure {plot_history(HISTORY, figure, run_id=run_id)}")
    except Exception as exc:
        print(f"progress figure skipped: {exc}")
    if not args.skip_avoidbench:
        _score_avoidbench(run_id, args.device, args.avoid_trials, args.policy)
    if not args.skip_iros:
        _score_iros(run_id, args.device, args.iros_trials, args.policy)


if __name__ == "__main__":
    main()
