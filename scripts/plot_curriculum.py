"""Plot one curriculum run from data/flight/curriculum_history.jsonl.

Usage:
    py -3 scripts/plot_curriculum.py
    py -3 scripts/plot_curriculum.py --run 20261204-2208
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.progress_plot import latest_run_id, load_history, plot_history  # noqa: E402

HISTORY = ROOT / "data" / "flight" / "curriculum_history.jsonl"
FIGURES = ROOT / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--run", default=None, help="Run id. Defaults to the latest in the file.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    run_id = args.run if args.run is not None else latest_run_id(load_history(args.history))
    out = args.out or FIGURES / f"curriculum_{run_id}.png"
    figure = plot_history(args.history, out, run_id=run_id)
    print(figure)


if __name__ == "__main__":
    main()
