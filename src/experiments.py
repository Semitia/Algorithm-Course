from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path
from typing import Dict, List

from constraints import is_feasible
from dl_policy import DeepLearningOperatorSelector
from evaluator import makespan
from heuristics import baseline_results, random_feasible
from ig_vns import VNSConfig, run_vns
from qlearning import QLearningOperatorSelector


def run_experiments(
    output_dir: Path,
    random_runs: int = 10,
    vns_runs: int = 5,
    qvns_runs: int = 5,
    dlvns_runs: int = 0,
    time_limit: float = 10.0,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for name, cmax, seq, elapsed in baseline_results(random_runs=random_runs):
        rows.append(_row(name, None, cmax, seq, elapsed))
    for seed in range(random_runs):
        start = time.perf_counter()
        seq = random_feasible(seed)
        rows.append(_row("Random", seed, makespan(seq), seq, time.perf_counter() - start))
    for seed in range(vns_runs):
        result = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=4000))
        rows.append(_row("VNS", seed, result.best_cmax, result.best_sequence, result.elapsed_time))
    for seed in range(qvns_runs):
        selector = QLearningOperatorSelector(seed=seed)
        result = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=4000), selector=selector)
        rows.append(_row("Q-VNS", seed, result.best_cmax, result.best_sequence, result.elapsed_time))
    for seed in range(dlvns_runs):
        selector = DeepLearningOperatorSelector()
        result = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=4000), selector=selector)
        rows.append(_row("DL-VNS", seed, result.best_cmax, result.best_sequence, result.elapsed_time))
    write_experiment_csv(output_dir / "experiment_results.csv", rows)
    write_summary_csv(output_dir / "experiment_summary.csv", rows)
    return rows


def _row(algorithm: str, seed: int | None, cmax: int, sequence: List[int], elapsed: float) -> Dict[str, object]:
    return {
        "algorithm": algorithm,
        "seed": "" if seed is None else seed,
        "cmax": cmax,
        "sequence": "-".join(map(str, sequence)),
        "elapsed_time": round(elapsed, 4),
        "feasible": is_feasible(sequence),
    }


def write_experiment_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["algorithm", "seed", "cmax", "sequence", "elapsed_time", "feasible"])
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["algorithm"]), []).append(row)
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["algorithm", "best_cmax", "mean_cmax", "worst_cmax", "std_cmax", "mean_time", "best_sequence"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for algorithm, group in grouped.items():
            cmax_values = [int(row["cmax"]) for row in group]
            best_row = min(group, key=lambda row: int(row["cmax"]))
            writer.writerow(
                {
                    "algorithm": algorithm,
                    "best_cmax": min(cmax_values),
                    "mean_cmax": round(statistics.mean(cmax_values), 2),
                    "worst_cmax": max(cmax_values),
                    "std_cmax": round(statistics.pstdev(cmax_values), 2),
                    "mean_time": round(statistics.mean(float(row["elapsed_time"]) for row in group), 4),
                    "best_sequence": best_row["sequence"],
                }
            )
