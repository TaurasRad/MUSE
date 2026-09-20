"""Write observation-to-sensory wiring from the existing flight subgraph.

Usage:
    py -3 scripts/wire_sensors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.connectome import FLIGHT_DIR, load_flight_graph  # noqa: E402
from muse.sensors import save_sensor_wiring  # noqa: E402


def main() -> None:
    packed = load_flight_graph()
    info = save_sensor_wiring(packed["neurons"], packed["npz"]["sensory_idx"], FLIGHT_DIR)
    meta_path = FLIGHT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("files", {})["sensor_wiring"] = "sensor_wiring.npz"
    meta["sensor_groups"] = info["groups"]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
