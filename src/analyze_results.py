from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group_by(rows: Iterable[Dict[str, str]], key: str) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row[key], []).append(row)
    return grouped


def summarize_single_instance(results_path: Path, reference_cmax: int | None, output_path: Path) -> List[Dict[str, object]]:
    rows = read_csv(results_path)
    cmax_values = [int(row["cmax"]) for row in rows]
    bks = reference_cmax if reference_cmax is not None else min(cmax_values)
    grouped = group_by(rows, "algorithm")
    summary = []
    for algorithm, group in grouped.items():
        values = [int(row["cmax"]) for row in group]
        times = [float(row["elapsed_time"]) for row in group]
        best = min(values)
        mean = statistics.mean(values)
        std = statistics.pstdev(values) if len(values) > 1 else 0.0
        rpd_values = [relative_percentage_deviation(value, bks) for value in values]
        hit_count = sum(1 for value in values if value == bks)
        best_row = min(group, key=lambda row: int(row["cmax"]))
        summary.append(
            {
                "algorithm": algorithm,
                "runs": len(values),
                "reference_cmax": bks,
                "best_cmax": best,
                "mean_cmax": round(mean, 4),
                "worst_cmax": max(values),
                "std_cmax": round(std, 4),
                "best_gap_percent": round(relative_percentage_deviation(best, bks), 4),
                "mean_rpd_percent": round(statistics.mean(rpd_values), 4),
                "std_rpd_percent": round(statistics.pstdev(rpd_values) if len(rpd_values) > 1 else 0.0, 4),
                "hit_count": hit_count,
                "hit_rate": round(hit_count / len(values), 4),
                "mean_time": round(statistics.mean(times), 4),
                "best_sequence": best_row["sequence"],
            }
        )
    summary.sort(key=lambda row: (float(row["mean_rpd_percent"]), float(row["mean_time"]), str(row["algorithm"])))
    write_csv(output_path, summary)
    return summary


def summarize_small_benchmarks(results_path: Path, output_path: Path) -> List[Dict[str, object]]:
    rows = read_csv(results_path)
    algorithms = [
        ("VNS", "vns_cmax", "vns_time"),
        ("Q-VNS", "qvns_cmax", "qvns_time"),
        ("DL-VNS", "dlvns_cmax", "dlvns_time"),
    ]
    summary = []
    for algorithm, cmax_key, time_key in algorithms:
        values = []
        rpd_values = []
        times = []
        hit_count = 0
        for row in rows:
            value = int(row[cmax_key])
            reference = int(row["exact_cmax"] or row["best_heuristic_cmax"])
            values.append(value)
            rpd = relative_percentage_deviation(value, reference)
            rpd_values.append(rpd)
            times.append(float(row[time_key]))
            if value == reference:
                hit_count += 1
        summary.append(
            {
                "algorithm": algorithm,
                "instances": len(values),
                "best_instances": sum(1 for value, row in zip(values, rows) if value == int(row["best_heuristic_cmax"])),
                "hit_reference_count": hit_count,
                "hit_reference_rate": round(hit_count / max(1, len(values)), 4),
                "mean_rpd_percent": round(statistics.mean(rpd_values), 4),
                "max_rpd_percent": round(max(rpd_values), 4),
                "std_rpd_percent": round(statistics.pstdev(rpd_values) if len(rpd_values) > 1 else 0.0, 4),
                "mean_cmax": round(statistics.mean(values), 4),
                "std_cmax": round(statistics.pstdev(values) if len(values) > 1 else 0.0, 4),
                "mean_time": round(statistics.mean(times), 4),
            }
        )
    summary.sort(key=lambda row: (float(row["mean_rpd_percent"]), float(row["mean_time"]), str(row["algorithm"])))
    write_csv(output_path, summary)
    return summary


def relative_percentage_deviation(value: int | float, reference: int | float) -> float:
    if reference == 0:
        return math.inf
    return (float(value) - float(reference)) / float(reference) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PFSP experiment results with standard metaheuristic metrics.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-cmax", type=int, default=560)
    args = parser.parse_args()

    experiment_path = args.output_dir / "experiment_results.csv"
    small_path = args.output_dir / "small_benchmarks" / "summary.csv"
    if experiment_path.exists():
        summary = summarize_single_instance(
            experiment_path,
            reference_cmax=args.reference_cmax,
            output_path=args.output_dir / "experiment_analysis.csv",
        )
        print(f"Single-instance analysis saved to: {args.output_dir / 'experiment_analysis.csv'}")
        for row in summary:
            print(
                f"{row['algorithm']:22s} mean_rpd={row['mean_rpd_percent']:>8} "
                f"best={row['best_cmax']} hit={row['hit_count']}/{row['runs']}"
            )
    if small_path.exists():
        summary = summarize_small_benchmarks(small_path, args.output_dir / "small_benchmark_analysis.csv")
        print(f"Small-benchmark analysis saved to: {args.output_dir / 'small_benchmark_analysis.csv'}")
        for row in summary:
            print(
                f"{row['algorithm']:22s} mean_rpd={row['mean_rpd_percent']:>8} "
                f"hit={row['hit_reference_count']}/{row['instances']}"
            )


if __name__ == "__main__":
    main()
