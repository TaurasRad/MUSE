"""Initial visualizations for the downloaded Drosophila connectomes.

L1 (Winding 2023) is small enough to plot as a full type-level brain graph.
MaleCNS is ~166k neurons / 152M edges, so this script plots annotations plus
the strongest connections only.

Usage:
    py -3 scripts/visualize_connectome.py
    py -3 scripts/visualize_connectome.py --dataset l1
    py -3 scripts/visualize_connectome.py --dataset malecns
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
L1_DIR = ROOT / "data" / "l1" / "winding2023_s1" / "Supplementary-Data-S1"
MCNS_DIR = ROOT / "data" / "malecns"
DEFAULT_OUT = ROOT / "figures"

L1_TYPE_ORDER = [
    "sensory",
    "PN",
    "PN-somato",
    "LN",
    "KC",
    "MBIN",
    "MBON",
    "MB-FFN",
    "MB-FBN",
    "LHN",
    "CN",
    "pre-DN-SEZ",
    "DN-SEZ",
    "pre-DN-VNC",
    "DN-VNC",
    "ascending",
    "RGN",
]


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


def _ordered_types(types: pd.Index, preferred: list[str]) -> list[str]:
    preferred_present = [t for t in preferred if t in types]
    extras = sorted(t for t in types if t not in preferred_present)
    return preferred_present + extras


def load_l1_type_map(path: Path) -> pd.Series:
    ann = pd.read_csv(path)
    rows = []
    for _, row in ann.iterrows():
        for col in ("left_id", "right_id"):
            neuron_id = str(row[col]).strip()
            if neuron_id and neuron_id.lower() != "no pair":
                rows.append((neuron_id, row["celltype"]))
    return pd.Series(dict(rows), name="celltype")


def plot_l1(out_dir: Path) -> None:
    type_map = load_l1_type_map(L1_DIR / "annotations.csv")
    adj = pd.read_csv(L1_DIR / "all-all_connectivity_matrix.csv", index_col=0)
    adj.index = adj.index.astype(str)
    adj.columns = adj.columns.astype(str)

    row_types = adj.index.map(lambda i: type_map.get(i, "unannotated"))
    col_types = adj.columns.map(lambda i: type_map.get(i, "unannotated"))
    typed = adj.copy()
    typed.index = row_types
    typed.columns = col_types
    type_adj = typed.groupby(level=0).sum().T.groupby(level=0).sum().T
    type_order = _ordered_types(type_adj.index.union(type_adj.columns), L1_TYPE_ORDER)
    type_adj = type_adj.reindex(index=type_order, columns=type_order, fill_value=0)

    counts = type_map.value_counts().reindex(type_order).fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot(kind="bar", ax=ax, color="#3b6d9a", width=0.8)
    ax.set_title("L1 larval brain — neurons by cell type")
    ax.set_ylabel("neurons")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    _save(fig, out_dir, "l1_celltype_counts.png")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    log_adj = np.log1p(type_adj)
    sns.heatmap(
        log_adj,
        ax=ax,
        cmap="mako",
        square=True,
        cbar_kws={"label": "log1p(synapse count)"},
    )
    ax.set_title("L1 larval brain — type-to-type connectivity")
    ax.set_xlabel("postsynaptic type")
    ax.set_ylabel("presynaptic type")
    _save(fig, out_dir, "l1_type_heatmap.png")

    graph = nx.DiGraph()
    for src in type_adj.index:
        graph.add_node(src, count=int(counts.get(src, 0)))
    max_w = float(type_adj.to_numpy().max())
    for src in type_adj.index:
        for dst in type_adj.columns:
            weight = float(type_adj.loc[src, dst])
            if weight <= 0:
                continue
            graph.add_edge(src, dst, weight=weight)

    pos = nx.circular_layout(graph)
    node_sizes = [180 + 18 * graph.nodes[n]["count"] for n in graph.nodes]
    widths = [0.3 + 4.0 * (d["weight"] / max_w) for _, _, d in graph.edges(data=True)]
    palette = sns.color_palette("husl", n_colors=len(graph.nodes))
    node_color = {node: palette[i] for i, node in enumerate(graph.nodes)}

    fig, ax = plt.subplots(figsize=(8, 8))
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=[node_color[n] for n in graph.nodes],
        linewidths=0.5,
        edgecolors="white",
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        width=widths,
        alpha=0.45,
        arrows=True,
        arrowsize=8,
        connectionstyle="arc3,rad=0.08",
        edge_color="#334155",
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)
    ax.set_title("L1 larval brain — cell-type network")
    ax.set_axis_off()
    _save(fig, out_dir, "l1_type_network.png")


def _read_malecns_top_edges(path: Path, n: int) -> pd.DataFrame:
    try:
        import pyarrow.feather as feather

        table = feather.read_table(path, memory_map=True)
        return table.slice(0, n).to_pandas()
    except Exception:
        return pd.read_feather(path).head(n)


def plot_malecns(out_dir: Path, top_edges: int) -> None:
    ann_path = MCNS_DIR / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    weights_path = MCNS_DIR / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
    ann = pd.read_feather(ann_path, columns=["bodyId", "superclass", "statusLabel", "type"])

    counts = ann["superclass"].fillna("unannotated").value_counts().head(12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot(kind="barh", ax=ax, color="#7c3aed")
    ax.invert_yaxis()
    ax.set_title("MaleCNS — segments by superclass")
    ax.set_xlabel("segments")
    _save(fig, out_dir, "malecns_superclass_counts.png")

    print(f"loading top {top_edges:,} MaleCNS edges (file is sorted by weight)...")
    edges = _read_malecns_top_edges(weights_path, top_edges)
    meta = ann.set_index("bodyId")["superclass"]
    edges["pre_class"] = edges["body_pre"].map(meta)
    edges["post_class"] = edges["body_post"].map(meta)
    typed = edges.dropna(subset=["pre_class", "post_class"])
    type_adj = (
        typed.groupby(["pre_class", "post_class"], observed=True)["weight"]
        .sum()
        .unstack(fill_value=0)
    )
    keep = list(counts.index)
    type_adj = type_adj.reindex(index=keep, columns=keep, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        np.log1p(type_adj.astype(float)),
        ax=ax,
        cmap="rocket",
        square=True,
        cbar_kws={"label": "log1p(synapse count, strongest edges)"},
    )
    ax.set_title(f"MaleCNS — superclass connectivity (top {top_edges:,} edges)")
    ax.set_xlabel("postsynaptic superclass")
    ax.set_ylabel("presynaptic superclass")
    _save(fig, out_dir, "malecns_superclass_heatmap.png")

    graph = nx.DiGraph()
    for src in type_adj.index:
        graph.add_node(src, count=int(counts.get(src, 0)))
    max_w = max(float(type_adj.to_numpy().max()), 1.0)
    for src in type_adj.index:
        for dst in type_adj.columns:
            weight = float(type_adj.loc[src, dst])
            if weight <= 0:
                continue
            graph.add_edge(src, dst, weight=weight)

    pos = nx.circular_layout(graph)
    node_sizes = [300 + 0.004 * graph.nodes[n]["count"] for n in graph.nodes]
    widths = [0.4 + 5.0 * (d["weight"] / max_w) for _, _, d in graph.edges(data=True)]

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color="#c4b5fd",
        linewidths=0.6,
        edgecolors="#4c1d95",
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        width=widths,
        alpha=0.5,
        arrows=True,
        arrowsize=9,
        connectionstyle="arc3,rad=0.07",
        edge_color="#6b21a8",
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)
    ax.set_title("MaleCNS — superclass network (strongest edges)")
    ax.set_axis_off()
    _save(fig, out_dir, "malecns_superclass_network.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("l1", "malecns", "both"),
        default="both",
        help="Which downloaded connectome to plot (default: both)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Directory for PNG figures",
    )
    parser.add_argument(
        "--top-edges",
        type=int,
        default=50_000,
        help="MaleCNS: number of strongest edges to load",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open figures interactively instead of only saving PNGs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white"})
    if not args.show:
        plt.switch_backend("Agg")

    if args.dataset in {"l1", "both"}:
        plot_l1(args.out_dir)
    if args.dataset in {"malecns", "both"}:
        plot_malecns(args.out_dir, args.top_edges)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
