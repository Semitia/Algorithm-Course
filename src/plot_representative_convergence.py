from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from dl_policy import DeepLearningOperatorSelector
from ig_vns import VNSConfig, run_vns
from qlearning import QLearningOperatorSelector
from visualize import plot_convergence, write_convergence_csv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs"


def run_representative_convergence(output_dir: Path, time_limit: float) -> Dict[str, List[int]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = {
        "VNS seed 8": (8, None),
        "Q-VNS seed 0": (0, QLearningOperatorSelector(seed=0)),
        "DL-VNS seed 29": (29, DeepLearningOperatorSelector()),
    }
    histories: Dict[str, List[int]] = {}
    rows = []
    for label, (seed, selector) in runs.items():
        print(f"Running {label}", flush=True)
        result = run_vns(
            VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000, local_search_rounds=1),
            selector=selector,
        )
        histories[label] = result.best_history
        rows.append(
            {
                "label": label,
                "seed": seed,
                "best_cmax": result.best_cmax,
                "iterations": result.metadata.get("iterations", len(result.best_history) - 1),
                "elapsed_time": round(result.elapsed_time, 4),
                "best_sequence": "-".join(map(str, result.best_sequence)),
            }
        )
    write_convergence_csv(output_dir / "representative_convergence.csv", histories)
    plot_convergence(histories, output_dir / "representative_convergence.png")
    with (output_dir / "representative_convergence_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return histories


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot representative convergence curves for report figures.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--time-limit", type=float, default=12.0)
    args = parser.parse_args()
    run_representative_convergence(args.output_dir, args.time_limit)


if __name__ == "__main__":
    main()
