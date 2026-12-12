"""Draw checkpoint progress (and AvoidBench metrics when present) for one curriculum run."""

from __future__ import annotations

import json
from pathlib import Path

STAGES = (
    ("hover", "unlocked", "Hover, unlocked", "#1b4f72"),
    ("hover", "frozen", "Hover, frozen", "#1b4f72"),
    ("menotaxis", "unlocked", "Menotaxis, unlocked", "#b9770e"),
    ("menotaxis", "type_scale", "Menotaxis, type scale", "#b9770e"),
    ("loom", "unlocked", "Loom, unlocked", "#1e8449"),
    ("loom", "type_scale", "Loom, type scale", "#1e8449"),
    ("avoidbench", "unlocked", "AvoidBench, unlocked", "#7d3c98"),
    ("avoidbench", "type_scale", "AvoidBench, type scale", "#7d3c98"),
)

# Full episode length in each task. A short curve means the body fell or hit an obstacle.
EPISODE_LIMIT = {"hover": 250, "menotaxis": 250, "loom": 180, "avoidbench": 400}

BASE_PANELS = (
    ("return", "Return", "mean reward over the checkpoint episodes"),
    ("length", "Episode length", "steps before a finish, collision, or time limit"),
    ("altitude", "Altitude (m)", "mean height; the hover target is 1 m"),
    ("explained_variance", "Explained variance", "1 means the value network matches the return"),
)

AVOIDBENCH_PANELS = (
    ("success_rate", "AvoidBench success rate", "fraction of trials reaching the goal within 1 m"),
    ("relative_end_distance", "AvoidBench relative end distance", "0 at goal, 1 at start (lower is better)"),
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

    has_avoid = any(row.get("success_rate") is not None or row.get("relative_end_distance") is not None for row in rows)
    panels = BASE_PANELS + AVOIDBENCH_PANELS if has_avoid else BASE_PANELS
    nrows = 3 if has_avoid else 2
    height = 10.2 if has_avoid else 7.2

    present_tasks = {str(row.get("task")) for row in rows}
    stages = [stage for stage in STAGES if stage[0] in present_tasks]

    figure = Path(figure)
    figure.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in rows if row.get("epoch") is not None]
    lo, hi = min(epochs), max(epochs)
    pad = 0.45 if lo == hi else 0.25
    fig, axes = plt.subplots(nrows, 2, figsize=(10.5, height), constrained_layout=True)
    for ax, (key, title, ylabel) in zip(axes.ravel(), panels):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, axis="y", color="#e6e6e6", zorder=0)
        if key == "altitude":
            ax.axhline(1.0, color="#888888", lw=0.8, ls="--", zorder=1)
        elif key in {"explained_variance", "return"}:
            ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
        elif key == "success_rate":
            ax.set_ylim(-0.05, 1.05)
        elif key == "relative_end_distance":
            ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
            ax.axhline(1.0, color="#888888", lw=0.6, ls=":", zorder=1)

        final_labeled = False
        for task, mode, label, color in stages:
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
                    ms=4.5,
                    label=label,
                    zorder=2,
                )
            if final_rows and key != "explained_variance":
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
            for task, _mode, _label, color in stages:
                if task in EPISODE_LIMIT:
                    ax.axhline(EPISODE_LIMIT[task], color=color, lw=0.6, ls=":", alpha=0.7, zorder=1)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, frameon=False, fontsize=8)

    fig.suptitle(f"Curriculum checkpoints  {chosen}", fontsize=13)
    fig.savefig(figure, dpi=140)
    plt.close(fig)
    return figure
