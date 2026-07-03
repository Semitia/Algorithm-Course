from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Dict, Iterable, List

from dl_policy import DeepLearningOperatorSelector
from ig_vns import VNSConfig, run_vns
from qlearning import QLearningOperatorSelector


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "time_to_target"


def run_time_to_target(
    output_dir: Path,
    seeds: Iterable[int],
    time_limit: float,
    targets: List[int],
) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_list = list(seeds)
    algorithms = [
        ("VNS", lambda seed: None),
        ("Q-VNS", lambda seed: QLearningOperatorSelector(seed=seed)),
        ("DL-VNS", lambda seed: DeepLearningOperatorSelector()),
    ]
    rows: List[Dict[str, object]] = []
    total = len(seed_list) * len(algorithms)
    completed = 0
    for algorithm, selector_factory in algorithms:
        for seed in seed_list:
            completed += 1
            print(f"[{completed}/{total}] {algorithm} seed={seed}", flush=True)
            selector = selector_factory(seed)
            result = run_vns(
                VNSConfig(
                    seed=seed,
                    time_limit=time_limit,
                    max_iterations=6000,
                    local_search_rounds=1,
                    target_cmax_values=tuple(targets),
                ),
                selector=selector,
            )
            hit_times = result.metadata.get("target_hit_times", {})
            for target in targets:
                hit_time = hit_times.get(str(target), "")
                rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "target_cmax": target,
                        "hit": hit_time != "",
                        "hit_time": hit_time,
                        "final_cmax": result.best_cmax,
                        "elapsed_time": round(result.elapsed_time, 4),
                    }
                )
    write_csv(output_dir / "time_to_target_results.csv", rows)
    write_summary(output_dir / "time_to_target_summary.csv", rows)
    print(f"Results saved to: {output_dir}", flush=True)
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: List[Dict[str, object]]) -> None:
    grouped: Dict[tuple[str, int], List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["algorithm"]), int(row["target_cmax"])), []).append(row)
    summary_rows = []
    for (algorithm, target), group in sorted(grouped.items()):
        hit_rows = [row for row in group if str(row["hit"]) == "True" or row["hit"] is True]
        hit_times = [float(row["hit_time"]) for row in hit_rows]
        final_values = [int(row["final_cmax"]) for row in group]
        summary_rows.append(
            {
                "algorithm": algorithm,
                "target_cmax": target,
                "runs": len(group),
                "hit_count": len(hit_rows),
                "hit_rate": round(len(hit_rows) / len(group), 4),
                "mean_hit_time": round(statistics.mean(hit_times), 4) if hit_times else "",
                "median_hit_time": round(statistics.median(hit_times), 4) if hit_times else "",
                "best_hit_time": round(min(hit_times), 4) if hit_times else "",
                "mean_final_cmax": round(statistics.mean(final_values), 4),
                "best_final_cmax": min(final_values),
                "worst_final_cmax": max(final_values),
            }
        )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure time-to-target for VNS variants.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=30)
    parser.add_argument("--time-limit", type=float, default=12.0)
    parser.add_argument("--targets", nargs="+", type=int, default=[560, 559, 557])
    args = parser.parse_args()
    run_time_to_target(
        args.output_dir,
        seeds=range(args.seed_start, args.seed_start + args.seed_count),
        time_limit=args.time_limit,
        targets=args.targets,
    )


if __name__ == "__main__":
    main()
