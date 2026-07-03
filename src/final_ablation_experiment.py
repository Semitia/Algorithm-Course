from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, Iterable, List

from constraints import is_feasible
from dl_policy import DeepLearningOperatorSelector
from evaluator import simple_lower_bound
from experiments import _row, write_experiment_csv, write_summary_csv
from heuristics import baseline_results, random_feasible
from ig_vns import VNSConfig, run_vns
from qlearning import QLearningOperatorSelector


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "final_ablation"


def run_final_ablation(output_dir: Path, seeds: Iterable[int], time_limit: float) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_list = list(seeds)
    rows: List[Dict[str, object]] = []

    print("Running deterministic baselines", flush=True)
    for name, cmax, seq, elapsed in baseline_results(random_runs=len(seed_list)):
        rows.append(_row(name, None, cmax, seq, elapsed))

    for seed in seed_list:
        start = time.perf_counter()
        seq = random_feasible(seed)
        rows.append(_row("Random", seed, make_int_cmax(seq), seq, time.perf_counter() - start))

    algorithms = [
        ("VNS", lambda seed: None),
        ("Q-VNS", lambda seed: QLearningOperatorSelector(seed=seed)),
        ("DL-VNS", lambda seed: DeepLearningOperatorSelector()),
    ]
    total_runs = len(algorithms) * len(seed_list)
    completed = 0
    for algorithm, selector_factory in algorithms:
        for seed in seed_list:
            completed += 1
            print(f"[{completed}/{total_runs}] {algorithm} seed={seed}", flush=True)
            selector = selector_factory(seed)
            result = run_vns(
                VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000, local_search_rounds=1),
                selector=selector,
            )
            rows.append(_row(algorithm, seed, result.best_cmax, result.best_sequence, result.elapsed_time))

    write_experiment_csv(output_dir / "experiment_results.csv", rows)
    write_summary_csv(output_dir / "experiment_summary.csv", rows)
    write_analysis_csv(output_dir / "experiment_analysis_auto_bks.csv", rows)
    metadata = {
        "seeds": seed_list,
        "seed_count": len(seed_list),
        "time_limit": time_limit,
        "lower_bound": simple_lower_bound(),
        "best_observed_cmax": min(int(row["cmax"]) for row in rows),
        "algorithms": sorted({str(row["algorithm"]) for row in rows}),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results saved to: {output_dir}", flush=True)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    return rows


def make_int_cmax(sequence: List[int]) -> int:
    from evaluator import makespan

    return makespan(sequence)


def write_analysis_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    bks = min(int(row["cmax"]) for row in rows)
    lower_bound = simple_lower_bound()
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["algorithm"]), []).append(row)

    analysis_rows = []
    for algorithm, group in grouped.items():
        cmax_values = [int(row["cmax"]) for row in group]
        times = [float(row["elapsed_time"]) for row in group]
        best_row = min(group, key=lambda row: int(row["cmax"]))
        hit_bks = sum(1 for value in cmax_values if value == bks)
        hit_560 = sum(1 for value in cmax_values if value <= 560)
        rpd_values = [rpd(value, bks) for value in cmax_values]
        gap_lb_values = [rpd(value, lower_bound) for value in cmax_values]
        analysis_rows.append(
            {
                "algorithm": algorithm,
                "runs": len(group),
                "bks": bks,
                "lower_bound": lower_bound,
                "best_cmax": min(cmax_values),
                "mean_cmax": round(statistics.mean(cmax_values), 4),
                "worst_cmax": max(cmax_values),
                "std_cmax": round(statistics.pstdev(cmax_values) if len(cmax_values) > 1 else 0.0, 4),
                "mean_rpd_to_bks_percent": round(statistics.mean(rpd_values), 4),
                "best_gap_to_lb_percent": round(rpd(min(cmax_values), lower_bound), 4),
                "mean_gap_to_lb_percent": round(statistics.mean(gap_lb_values), 4),
                "hit_bks_count": hit_bks,
                "hit_bks_rate": round(hit_bks / len(group), 4),
                "hit_560_or_better_count": hit_560,
                "hit_560_or_better_rate": round(hit_560 / len(group), 4),
                "mean_time": round(statistics.mean(times), 4),
                "best_sequence": best_row["sequence"],
                "feasible_all": all(bool(row["feasible"]) for row in group),
            }
        )
    analysis_rows.sort(key=lambda row: (float(row["mean_rpd_to_bks_percent"]), float(row["mean_time"])))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(analysis_rows[0]))
        writer.writeheader()
        writer.writerows(analysis_rows)


def rpd(value: int | float, reference: int | float) -> float:
    return (float(value) - float(reference)) / float(reference) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the final ablation and multi-seed PFSP experiment.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=50)
    parser.add_argument("--time-limit", type=float, default=8.0)
    args = parser.parse_args()
    run_final_ablation(
        args.output_dir,
        seeds=range(args.seed_start, args.seed_start + args.seed_count),
        time_limit=args.time_limit,
    )


if __name__ == "__main__":
    main()
