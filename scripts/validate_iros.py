"""Score a checkpoint on the held-out IROS Aerial Autonomy Challenge course.

The headline number is the test score: the fraction of the five areas cleared,
averaged over trials. Training return is not used.

Usage:
    py -3 scripts/validate_iros.py
    py -3 scripts/validate_iros.py --ckpt data/flight/avoidbench_type_scale_policy.pt --trials 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.policy import policy_from_checkpoint  # noqa: E402
from muse.tasks.iros_challenge import ZONE_NAMES  # noqa: E402
from muse.tasks.iros_challenge import IrosChallengeTask  # noqa: E402

CKPT_DIR = ROOT / "data" / "flight"
DEFAULT_CKPT = CKPT_DIR / "avoidbench_type_scale_policy.pt"


def run_challenge(policy, trials: int = 8, base_seed: int = 91000) -> dict:
    """Deterministic test. Seeds only change mover phase and wind scale."""
    task = IrosChallengeTask()
    was_training = policy.training
    policy.eval()
    rows = []
    try:
        for i in range(trials):
            policy.reset_memory()
            obs = task.reset(seed=base_seed + i)
            done = False
            info: dict = {}
            while not done:
                action, _, _, _ = policy.act(obs, deterministic=True)
                obs, _reward, done, info = task.step(action)
            cleared = int(info.get("zones_cleared", 0))
            rows.append(
                {
                    "seed": base_seed + i,
                    "test_score": float(info.get("test_score", 0.0)),
                    "zones_cleared": cleared,
                    "finished": bool(info.get("challenge_finished", False)),
                    "collided": bool(info.get("collided", False)),
                    "length": int(task.t),
                    "red": float(info.get("red", 1.0)),
                    "altitude": float(info.get("z", 0.0)),
                }
            )
    finally:
        policy.train(was_training)
    scores = np.array([row["test_score"] for row in rows], dtype=np.float64)
    zone_rates = {
        name: float(np.mean([row["zones_cleared"] > k for row in rows]))
        for k, name in enumerate(ZONE_NAMES)
    }
    return {
        "test_score": float(np.mean(scores)),
        "finish_rate": float(np.mean([row["finished"] for row in rows])),
        "collision_rate": float(np.mean([row["collided"] for row in rows])),
        "mean_zones_cleared": float(np.mean([row["zones_cleared"] for row in rows])),
        "zone_clear_rate": zone_rates,
        "trials": rows,
    }


def validate_checkpoint(ckpt: Path, trials: int = 8, device: str = "cpu") -> dict:
    packed = torch.load(ckpt, map_location=device, weights_only=False)
    policy = policy_from_checkpoint(packed, device)
    report = run_challenge(policy, trials=trials)
    report["checkpoint"] = str(ckpt)
    report["batch"] = packed.get("batch") if isinstance(packed, dict) else None
    return report


def format_report(report: dict) -> str:
    lines = [
        "IROS Aerial Autonomy Challenge",
        f"checkpoint {report['checkpoint']}  batch {report.get('batch')}",
        f"TEST SCORE {report['test_score']:.3f}   "
        f"({report['mean_zones_cleared']:.2f}/5 areas, finish rate {report['finish_rate']:.2f})",
    ]
    for name, rate in report["zone_clear_rate"].items():
        lines.append(f"  {name:16s} {rate:.2f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if not args.ckpt.exists():
        raise SystemExit(f"checkpoint not found: {args.ckpt}")
    report = validate_checkpoint(args.ckpt, trials=args.trials, device=args.device)
    print(format_report(report))
    out = args.out or (CKPT_DIR / "iros_challenge_latest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
