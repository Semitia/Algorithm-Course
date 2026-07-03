from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List

import data
from dl_policy import DeepLearningOperatorSelector
from evaluator import makespan
from exact_solver import solve_exact_reference
from ig_vns import VNSConfig, run_vns
from qlearning import QLearningOperatorSelector


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "small_benchmarks"
DEFAULT_INSTANCE_DIR = ROOT / "docs" / "benchmarks" / "small_pfsp"


@dataclass
class BenchmarkInstance:
    name: str
    processing_times: data.ProcessingTimes
    precedence_a: set[int]
    precedence_b: set[int]


def generate_instance(job_count: int, machine_count: int, seed: int) -> BenchmarkInstance:
    rng = random.Random(seed)
    processing_times = {
        job: [rng.randint(1, 50) for _ in range(machine_count)]
        for job in range(1, job_count + 1)
    }
    a_size = max(1, job_count // 6)
    b_size = max(1, job_count // 5)
    precedence_a = set(range(1, a_size + 1))
    precedence_b = set(range(job_count - b_size + 1, job_count + 1))
    return BenchmarkInstance(
        name=f"n{job_count}_m{machine_count}_seed{seed}",
        processing_times=processing_times,
        precedence_a=precedence_a,
        precedence_b=precedence_b,
    )


def load_instance(path: Path) -> BenchmarkInstance:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkInstance(
        name=str(payload["name"]),
        processing_times={int(job): list(times) for job, times in payload["processing_times"].items()},
        precedence_a=set(payload["precedence_a"]),
        precedence_b=set(payload["precedence_b"]),
    )


def seed_from_name(name: str) -> int:
    match = re.search(r"_seed(\d+)$", name)
    return int(match.group(1)) if match else 0


@contextmanager
def use_instance(instance: BenchmarkInstance) -> Iterator[None]:
    original_processing_times = {job: times[:] for job, times in data.PROCESSING_TIMES.items()}
    original_a = set(data.PRECEDENCE_A)
    original_b = set(data.PRECEDENCE_B)
    data.PROCESSING_TIMES.clear()
    data.PROCESSING_TIMES.update({job: times[:] for job, times in instance.processing_times.items()})
    data.PRECEDENCE_A.clear()
    data.PRECEDENCE_A.update(instance.precedence_a)
    data.PRECEDENCE_B.clear()
    data.PRECEDENCE_B.update(instance.precedence_b)
    try:
        yield
    finally:
        data.PROCESSING_TIMES.clear()
        data.PROCESSING_TIMES.update(original_processing_times)
        data.PRECEDENCE_A.clear()
        data.PRECEDENCE_A.update(original_a)
        data.PRECEDENCE_B.clear()
        data.PRECEDENCE_B.update(original_b)


def run_benchmarks(
    job_counts: List[int],
    machine_count: int,
    seeds: List[int],
    vns_time_limit: float,
    exact_time_limit: float,
    workers: int,
    instance_dir: Path | None = None,
) -> List[dict]:
    rows = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    instances_dir = OUTPUT_DIR / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)

    instances = []
    if instance_dir and instance_dir.exists():
        instances = [load_instance(path) for path in sorted(instance_dir.glob("*.json"))]
    else:
        for job_count in job_counts:
            for seed in seeds:
                instances.append(generate_instance(job_count, machine_count, seed))

    for instance in instances:
        job_count = len(instance.processing_times)
        instance_machine_count = len(next(iter(instance.processing_times.values())))
        seed = seed_from_name(instance.name)
        instance_path = instances_dir / f"{instance.name}.json"
        instance_path.write_text(
            json.dumps(
                {
                    "name": instance.name,
                    "processing_times": instance.processing_times,
                    "precedence_a": sorted(instance.precedence_a),
                    "precedence_b": sorted(instance.precedence_b),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        with use_instance(instance):
            vns = run_vns(VNSConfig(seed=seed, time_limit=vns_time_limit, max_iterations=3000, local_search_rounds=1))
            selector = QLearningOperatorSelector(seed=seed)
            qvns = run_vns(VNSConfig(seed=seed, time_limit=vns_time_limit, max_iterations=3000, local_search_rounds=1), selector=selector)
            dl_selector = DeepLearningOperatorSelector()
            dlvns = run_vns(VNSConfig(seed=seed, time_limit=vns_time_limit, max_iterations=3000, local_search_rounds=1), selector=dl_selector)
            incumbent = min([vns.best_sequence, qvns.best_sequence, dlvns.best_sequence], key=makespan)
            start = time.perf_counter()
            exact = solve_exact_reference(time_limit=exact_time_limit, workers=workers, incumbent_sequence=incumbent)
            total_exact_time = time.perf_counter() - start
            best_heuristic = min(vns.best_cmax, qvns.best_cmax, dlvns.best_cmax)
            exact_value = exact.objective_value
            gap_to_ortools_incumbent = ""
            if exact_value:
                gap_to_ortools_incumbent = round((best_heuristic - exact_value) / exact_value * 100, 4)
            rows.append(
                {
                    "instance": instance.name,
                    "jobs": job_count,
                    "machines": instance_machine_count,
                    "seed": seed,
                    "vns_cmax": vns.best_cmax,
                    "qvns_cmax": qvns.best_cmax,
                    "dlvns_cmax": dlvns.best_cmax,
                    "best_heuristic_cmax": best_heuristic,
                    "dl_model_available": dl_selector.available,
                    "exact_status": exact.status,
                    "exact_cmax": "" if exact_value is None else exact_value,
                    "best_bound": "" if exact.best_bound is None else exact.best_bound,
                    "gap_to_ortools_incumbent_percent": gap_to_ortools_incumbent,
                    "ortools_gap_percent": "" if exact.gap_percent is None else exact.gap_percent,
                    "vns_time": round(vns.elapsed_time, 4),
                    "qvns_time": round(qvns.elapsed_time, 4),
                    "dlvns_time": round(dlvns.elapsed_time, 4),
                    "exact_time": round(total_exact_time, 4),
                    "best_heuristic_sequence": "-".join(map(str, incumbent)),
                    "exact_sequence": "-".join(map(str, exact.sequence)),
                }
            )
    write_csv(OUTPUT_DIR / "summary.csv", rows)
    return rows


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run small PFSP benchmarks with VNS and OR-Tools.")
    parser.add_argument("--jobs", nargs="+", type=int, default=[10, 12, 14])
    parser.add_argument("--machines", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--vns-time-limit", type=float, default=2.0)
    parser.add_argument("--exact-time-limit", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--instance-dir", type=Path, default=DEFAULT_INSTANCE_DIR)
    args = parser.parse_args()
    rows = run_benchmarks(
        args.jobs,
        args.machines,
        args.seeds,
        args.vns_time_limit,
        args.exact_time_limit,
        args.workers,
        args.instance_dir,
    )
    for row in rows:
        print(
            f"{row['instance']:14s} VNS={row['vns_cmax']} Q-VNS={row['qvns_cmax']} "
            f"DL-VNS={row['dlvns_cmax']} ortools={row['exact_cmax']} status={row['exact_status']} "
            f"heur_gap={row['gap_to_ortools_incumbent_percent']} solver_gap={row['ortools_gap_percent']}"
        )
    print(f"Summary saved to: {OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
