"""Interactive 3D skeleton view of the MaleCNS connectome.

Downloads a curated set of SWC skeletons (brain, visual system, descending
neurons, ascending neurons, motor neurons) and writes a rotatable Plotly HTML.

Usage:
    py -3 scripts/visualize_connectome_3d.py
    py -3 scripts/visualize_connectome_3d.py --open
"""

from __future__ import annotations

import argparse
import urllib.request
import webbrowser
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
MCNS_DIR = ROOT / "data" / "malecns"
SKEL_DIR = MCNS_DIR / "skeletons"
FIG_DIR = ROOT / "figures"
ANN_PATH = MCNS_DIR / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
SWC_URL = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/"
    "segmentation/skeletons-malecns/skeletons-swc/{body_id}.swc"
)
NM_PER_VOXEL = 8.0
UM_PER_VOXEL = NM_PER_VOXEL / 1000.0

# One left/right pair or landmark cell from each major CNS compartment.
SEED_BODY_IDS = [
    10001,  # DNp01 (Giant Fiber) R
    10010,  # DNp01 L
    10026,  # DNp18 R
    10030,  # pIP1 L
    10006,  # VS L
    10012,  # VS R
    10015,  # HSN R
    10002,  # OCG01d L
    10013,  # MBON01 R
    10005,  # AOTU019 R
    10017,  # AMMC-A1 L
    10018,  # LAL138 L
    10069,  # AN07B004 R
    800056,  # DVMn 1a-c R
    800061,  # Tergopleural/Pleural promotor MN L
    800146,  # TTMn R
]

CLASS_COLORS = {
    "descending_neuron": "#ef4444",
    "ascending_neuron": "#f59e0b",
    "visual_projection": "#22c55e",
    "cb_intrinsic": "#3b82f6",
    "vnc_motor": "#a855f7",
    "visual_centrifugal": "#14b8a6",
}


def download_swc(body_id: int) -> Path | None:
    SKEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = SKEL_DIR / f"{body_id}.swc"
    if dest.exists() and dest.stat().st_size > 200:
        return dest
    url = SWC_URL.format(body_id=body_id)
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        print(f"skip {body_id}: {exc}")
        if dest.exists():
            dest.unlink()
        return None
    if dest.stat().st_size < 200:
        dest.unlink(missing_ok=True)
        print(f"skip {body_id}: empty skeleton")
        return None
    print(f"downloaded {dest.name} ({dest.stat().st_size:,} bytes)")
    return dest


def parse_swc(path: Path) -> tuple[list[float], list[float], list[float]]:
    nodes: dict[int, tuple[float, float, float, int]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        node_id = int(float(parts[0]))
        x, y, z = (float(parts[i]) * UM_PER_VOXEL for i in (2, 3, 4))
        parent = int(float(parts[6]))
        nodes[node_id] = (x, y, z, parent)

    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for node_id, (x, y, z, parent) in nodes.items():
        if parent not in nodes:
            continue
        px, py, pz, _ = nodes[parent]
        xs.extend([px, x, None])
        ys.extend([py, y, None])
        zs.extend([pz, z, None])
    return xs, ys, zs


def neuron_meta(ann: pd.DataFrame, body_id: int) -> dict[str, str]:
    row = ann.loc[ann["bodyId"] == body_id]
    if row.empty:
        return {"label": str(body_id), "superclass": "unknown"}
    rec = row.iloc[0]
    label = rec.get("instance") or rec.get("type") or str(body_id)
    return {
        "label": str(label),
        "superclass": str(rec.get("superclass") or "unknown"),
        "type": str(rec.get("type") or ""),
    }


def build_figure(ann: pd.DataFrame, body_ids: list[int]) -> go.Figure:
    fig = go.Figure()
    plotted = 0
    for body_id in body_ids:
        path = download_swc(body_id)
        if path is None:
            continue
        xs, ys, zs = parse_swc(path)
        if not xs:
            continue
        meta = neuron_meta(ann, body_id)
        color = CLASS_COLORS.get(meta["superclass"], "#94a3b8")
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name=meta["label"],
                line={"color": color, "width": 3},
                hoverinfo="name",
            )
        )
        plotted += 1
    if plotted == 0:
        raise RuntimeError("No skeletons could be downloaded.")

    fig.update_layout(
        title="MaleCNS — 3D skeletons (brain + ventral nerve cord)",
        scene={
            "xaxis_title": "x (µm)",
            "yaxis_title": "y (µm)",
            "zaxis_title": "z (µm)",
            "aspectmode": "data",
            "bgcolor": "#0b1020",
            "xaxis": {"backgroundcolor": "#0b1020", "gridcolor": "#1e293b", "title": "x (µm)"},
            "yaxis": {"backgroundcolor": "#0b1020", "gridcolor": "#1e293b", "title": "y (µm)"},
            "zaxis": {"backgroundcolor": "#0b1020", "gridcolor": "#1e293b", "title": "z (µm)"},
        },
        paper_bgcolor="#0b1020",
        plot_bgcolor="#0b1020",
        font={"color": "#e2e8f0"},
        legend={"title": "neuron", "font": {"size": 11}},
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        height=860,
    )
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=FIG_DIR / "malecns_3d.html",
        help="Output HTML path",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the HTML in a browser after writing it",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ann = pd.read_feather(
        ANN_PATH,
        columns=["bodyId", "superclass", "type", "instance"],
    )
    fig = build_figure(ann, SEED_BODY_IDS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(args.out, include_plotlyjs="cdn", full_html=True)
    print(f"wrote {args.out}")
    if args.open:
        webbrowser.open(args.out.resolve().as_uri())


if __name__ == "__main__":
    main()
