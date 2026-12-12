"""Score a checkpoint with the AvoidBench metric protocol.

The headline number is success rate: the fraction of trials that reach the
goal without a collision. The nominal block cycles the five layouts with
mass, wind, and compass held at the plant defaults. The robust block turns
the training randomization back on. Seeds start at 70000 so they do not
overlap training eval seeds.

Usage:
    py -3 scripts/validate_avoidbench.py
    py -3 scripts/validate_avoidbench.py --ckpt data/flight/avoidbench_type_scale_policy.pt --trials 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.policy import policy_from_checkpoint  # noqa: E402
from muse.tasks.avoidbench import AvoidBenchTask  # noqa: E402

CKPT_DIR = ROOT / "data" / "flight"
DEFAULT_CKPT = CKPT_DIR / "avoidbench_type_scale_policy.pt"
FALLBACK_CKPT = CKPT_DIR / "avoidbench_latest.pt"
FAILS = ("flip", "ceiling", "floor", "wall", "obstacle", "timeout")
# A Crazyflie-class board: about 10 kB of weights and under 1e6 multiply-adds
# per control step, so the loop can hold 20-50 Hz.
CRAZYFLIE_BYTES = 10 * 1024
CRAZYFLIE_MACS = 1_000_000


def _empty_fails() -> dict[str, int]:
    return {name: 0 for name in FAILS}


def run_block(policy, trials: int, base_seed: int, physics: str) -> dict:
    task = AvoidBenchTask(randomize=True, physics=physics)
    was_training = policy.training
    policy.eval()
    rows = []
    proc_ms = []
    try:
        for i in range(trials):
            policy.reset_memory()
            obs = task.reset(seed=base_seed + i)
            done = False
            info: dict = {}
            while not done:
                t0 = time.perf_counter()
                action, _, _, _ = policy.act(obs, deterministic=True)
                proc_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, _reward, done, info = task.step(action)
            rows.append(
                {
                    "seed": base_seed + i,
                    "layout": str(info.get("layout", "")),
                    "success": bool(info.get("finished", False)),
                    "collided": bool(info.get("collided", False)),
                    "fail": str(info.get("fail", "flying")),
                    "length": int(task.t),
                    "altitude": float(info.get("z", 0.0)),
                    "relative_end_distance": float(info.get("red", 1.0)),
                    "path_excess_factor": float(info.get("pef", 0.0)),
                    "avg_goal_velocity": float(info.get("agv", 0.0)),
                    "energy_cost": float(info.get("energy_cost", 0.0)),
                    "rgs": float(info.get("rgs", 0.0)),
                }
            )
    finally:
        policy.train(was_training)
    fails = _empty_fails()
    for row in rows:
        if not row["success"] and row["fail"] in fails:
            fails[row["fail"]] += 1
    n = max(1, len(rows))
    return {
        "physics": physics,
        "trials": len(rows),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "collision_rate": float(np.mean([row["collided"] for row in rows])),
        "relative_end_distance": float(np.mean([row["relative_end_distance"] for row in rows])),
        "path_excess_factor": float(np.mean([row["path_excess_factor"] for row in rows])),
        "avg_goal_velocity": float(np.mean([row["avg_goal_velocity"] for row in rows])),
        "energy_cost": float(np.mean([row["energy_cost"] for row in rows])),
        "proc_time_ms": float(np.mean(proc_ms)) if proc_ms else 0.0,
        "rgs": float(np.mean([row["rgs"] for row in rows])),
        "mean_length": float(np.mean([row["length"] for row in rows])),
        "mean_altitude": float(np.mean([row["altitude"] for row in rows])),
        "fail_counts": fails,
        "fail_rate": {name: count / n for name, count in fails.items()},
        "rows": rows,
    }


def controller_budget(policy) -> dict:
    """Weights and multiply-adds for one control step, against a Crazyflie-class board."""
    critic_ids = {id(p) for p in policy.critic.parameters()}
    actor = sum(int(p.numel()) for p in policy.parameters() if p.requires_grad and id(p) not in critic_ids)
    critic = sum(int(p.numel()) for p in policy.critic.parameters() if p.requires_grad)
    kind = getattr(policy, "policy_kind", "connectome")
    if kind == "tiny":
        hidden = int(getattr(policy, "hidden", 64))
        macs = 16 * hidden + hidden * 4
        weight_bytes = actor * 4
        index_bytes = 0
        synapses = 0
    else:
        synapses = int(policy.bio_values.numel())
        steps = int(getattr(policy, "steps", 3))
        sensory = int(policy.sensory.gain.numel()) if hasattr(policy, "sensory") else 0
        macs = synapses * steps + sensory * 24 + 4
        weight_bytes = (synapses + actor) * 4
        index_bytes = int(policy.csr_rows.numel() + policy.csr_indices.numel()) * 8
    return {
        "policy_kind": kind,
        "synapses": synapses if kind != "tiny" else 0,
        "trainable": actor,
        "critic": critic,
        "macs_per_step": int(macs),
        "weight_bytes": int(weight_bytes),
        "index_bytes": int(index_bytes),
        "crazyflie_bytes": CRAZYFLIE_BYTES,
        "crazyflie_macs": CRAZYFLIE_MACS,
        "fits_bytes": bool(weight_bytes + index_bytes <= CRAZYFLIE_BYTES),
        "fits_macs": bool(macs <= CRAZYFLIE_MACS),
    }


def validate_checkpoint(ckpt: Path, trials: int = 20, device: str = "cpu") -> dict:
    packed = torch.load(ckpt, map_location=device, weights_only=False)
    policy = policy_from_checkpoint(packed, device)
    nominal = run_block(policy, trials=trials, base_seed=70000, physics="nominal")
    robust = run_block(policy, trials=trials, base_seed=80000, physics="random")
    return {
        "checkpoint": str(ckpt),
        "batch": packed.get("batch") if isinstance(packed, dict) else None,
        "policy_kind": getattr(policy, "policy_kind", "connectome"),
        "nominal": nominal,
        "robust": robust,
        "budget": controller_budget(policy),
    }


def _block_lines(title: str, block: dict) -> list[str]:
    lines = [
        f"{title}  success {block['success_rate']:.3f}  "
        f"collision {block['collision_rate']:.3f}  "
        f"end distance {block['relative_end_distance']:.3f}",
        f"  path excess {block['path_excess_factor']:.1f}  "
        f"goal velocity {block['avg_goal_velocity']:.3f}  "
        f"energy {block['energy_cost']:.2f}  "
        f"step {block['proc_time_ms']:.2f} ms  "
        f"gap {block['rgs']:.2f}",
        f"  length {block['mean_length']:.0f}  altitude {block['mean_altitude']:.2f} m",
    ]
    tags = "  ".join(f"{name} {block['fail_counts'][name]}" for name in FAILS if block["fail_counts"][name])
    lines.append(f"  crashes  {tags or 'none'}")
    return lines


def format_report(report: dict) -> str:
    budget = report["budget"]
    lines = [
        "AvoidBench protocol",
        f"checkpoint {report['checkpoint']}  batch {report.get('batch')}",
        f"SUCCESS {report['nominal']['success_rate']:.3f}",
        *_block_lines("nominal", report["nominal"]),
        *_block_lines("robust ", report["robust"]),
        "compute",
        f"  synapses {budget['synapses']}  flight weights {budget['trainable']}  "
        f"critic {budget['critic']}  macs/step {budget['macs_per_step']}",
        f"  weights {budget['weight_bytes'] / 1024:.1f} kB  "
        f"index {budget['index_bytes'] / 1024:.1f} kB  "
        f"board {budget['crazyflie_bytes'] / 1024:.0f} kB and {budget['crazyflie_macs']} macs",
        f"  fits weights {budget['fits_bytes']}  fits macs {budget['fits_macs']}",
    ]
    return "\n".join(lines)


def resolve_checkpoint(path: Path) -> Path:
    if path.exists():
        return path
    if path == DEFAULT_CKPT and FALLBACK_CKPT.exists():
        return FALLBACK_CKPT
    raise SystemExit(f"checkpoint not found: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    ckpt = resolve_checkpoint(args.ckpt)
    report = validate_checkpoint(ckpt, trials=args.trials, device=args.device)
    print(format_report(report))
    out = args.out or (CKPT_DIR / "avoidbench_protocol_latest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
