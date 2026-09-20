"""Build a signed MaleCNS flight subgraph.

Usage:
    py -3 scripts/build_flight_weights.py
    py -3 scripts/build_flight_weights.py --min-weight 8 --max-extra 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.connectome import build_flight_weights  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-weight", type=int, default=5, help="Drop weaker synapses")
    parser.add_argument(
        "--max-extra",
        type=int,
        default=2500,
        help="Max one-hop partners added around the flight seeds",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    build_flight_weights(
        min_weight=args.min_weight,
        max_extra=args.max_extra,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
