"""Draw return, flight length, altitude, and explained variance for one curriculum run."""

from __future__ import annotations

import json
from pathlib import Path

STAGES = (
    ("hover", "frozen", "Hover, frozen", "#1b4f72"),
    ("menotaxis", "type_scale", "Menotaxis, type scale", "#b9770e"),
    ("loom", "type_scale", "Loom, type scale", "#1e8449"),
)

# Full episode length in the task. A short curve means the body fell.
EPISODE_LIMIT = {"hover": 250, "menotaxis": 250, "loom": 180}

PANELS = (
    ("return", "Return", "mean reward over the checkpoint episodes"),
    ("length", "Episode length", "steps before a fall or the time limit"),
    ("altitude", "Altitude (m)", "mean height; the hover target is 1 m"),
    ("explained_variance", "Explained variance", "1 means the value network matches the return"),
)


def load_history(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def latest_run_id(rows: list[dict]) -> str:
    for row in reversed(rows):
        if row.get("run_id"):
            return str(row["run_id"])
    return ""


def plot_history(path: Path, figure: Path, run_id: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rows = load_history(path)
    chosen = run_id if run_id is not None else latest_run_id(rows)
    rows = [row for row in rows if str(row.get("run_id", "")) == chosen]
    if not rows:
        raise ValueError(f"no history rows for run {chosen!r} in {path}")

    figure = Path(figure)
    figure.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in rows if row.get("epoch") is not None]
    lo, hi = min(epochs), max(epochs)
    pad = 0.45 if lo == hi else 0.25
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    for ax, (key, title, ylabel) in zip(axes.ravel(), PANELS):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, axis="y", color="#e6e6e6", zorder=0)
        if key == "altitude":
            ax.axhline(1.0, color="#888888", lw=0.8, ls="--", zorder=1)
        if key == "explained_variance":
            ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
        if key == "return":
            ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
        final_labeled = False
        for task, mode, label, color in STAGES:
            epoch_rows = [
                row
                for row in rows
                if row.get("task") == task
                and row.get("weight_mode") == mode
                and row.get("kind") == "epoch"
                and row.get(key) is not None
            ]
            final_rows = [
                row
                for row in rows
                if row.get("task") == task
                and row.get("weight_mode") == mode
                and row.get("kind") == "final"
                and row.get(key) is not None
            ]
            if epoch_rows:
                epoch_rows.sort(key=lambda row: int(row["epoch"]))
                ax.plot(
                    [int(row["epoch"]) for row in epoch_rows],
                    [float(row[key]) for row in epoch_rows],
                    color=color,
                    marker="o",
                    lw=1.6,
                    ms=5,
                    label=label,
                    zorder=2,
                )
            if final_rows and key in {"return", "length", "altitude"}:
                final_rows.sort(key=lambda row: int(row["epoch"]))
                if epoch_rows:
                    diamond = "5-episode score" if not final_labeled else None
                    final_labeled = True
                else:
                    diamond = label
                ax.scatter(
                    [int(row["epoch"]) for row in final_rows],
                    [float(row[key]) for row in final_rows],
                    s=46,
                    marker="D",
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.4,
                    zorder=3,
                    label=diamond,
                )
        if key == "length":
            for task, _mode, _label, color in STAGES:
                ax.axhline(EPISODE_LIMIT[task], color=color, lw=0.6, ls=":", alpha=0.7, zorder=1)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, frameon=False, fontsize=8)

    fig.suptitle(f"Curriculum checkpoints  {chosen}", fontsize=13)
    fig.savefig(figure, dpi=140)
    plt.close(fig)
    return figure
