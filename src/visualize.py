from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List

from data import get_machines
from evaluator import makespan, start_end_table


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_gantt(sequence: List[int], output_path: Path) -> bool:
    try:
        plt = _import_pyplot()
    except Exception:
        return False
    start, end = start_end_table(sequence)
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = plt.cm.tab20.colors
    for i, job in enumerate(sequence):
        for m in range(len(get_machines())):
            ax.barh(m, end[i][m] - start[i][m], left=start[i][m], height=0.72, color=colors[job % len(colors)], edgecolor="white", linewidth=0.4)
            if end[i][m] - start[i][m] >= 8:
                ax.text((start[i][m] + end[i][m]) / 2, m, f"J{job}", ha="center", va="center", fontsize=6)
    ax.set_yticks(range(len(get_machines())))
    ax.set_yticklabels([f"M{m}" for m in get_machines()])
    ax.set_xlabel("Time")
    ax.set_title(f"Gantt Chart, Cmax = {makespan(sequence)}")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def plot_convergence(histories: Dict[str, List[int]], output_path: Path) -> bool:
    try:
        plt = _import_pyplot()
    except Exception:
        return False
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, history in histories.items():
        ax.plot(range(len(history)), history, label=label, linewidth=1.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Cmax")
    ax.set_title("Convergence")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def plot_comparison(csv_path: Path, output_path: Path) -> bool:
    try:
        plt = _import_pyplot()
    except Exception:
        return False
    rows = []
    if not csv_path.exists():
        return False
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return False
    labels = [row["algorithm"] for row in rows]
    values = [int(row["best_cmax"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color="#4c78a8")
    ax.set_ylabel("Best Cmax")
    ax.set_title("Algorithm Comparison")
    ax.tick_params(axis="x", labelrotation=25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def write_convergence_csv(path: Path, histories: Dict[str, List[int]]) -> None:
    max_len = max(len(history) for history in histories.values())
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["iteration"] + list(histories)
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(max_len):
            row = {"iteration": i}
            for label, history in histories.items():
                row[label] = history[i] if i < len(history) else history[-1]
            writer.writerow(row)
