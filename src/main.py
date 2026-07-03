from __future__ import annotations

import argparse
import json
from pathlib import Path

from constraints import is_feasible
from dl_policy import DeepLearningOperatorSelector
from evaluator import simple_lower_bound, validate_solution
from exact_solver import load_incumbent_sequence, solve_exact_reference, write_exact_result
from experiments import run_experiments
from heuristics import baseline_results
from ig_vns import VNSConfig, run_vns
from qlearning import QLearningOperatorSelector
from visualize import plot_comparison, plot_convergence, plot_gantt, write_convergence_csv


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def run_baseline() -> None:
    for name, cmax, seq, elapsed in baseline_results(random_runs=30):
        print(f"{name:22s} Cmax={cmax:4d} feasible={is_feasible(seq)} time={elapsed:.3f}s")
        print("  " + "-".join(map(str, seq)))


def run_final(time_limit: float = 12.0, seed: int = 0) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vns = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000, local_search_rounds=1))
    selector = QLearningOperatorSelector(seed=seed)
    qvns = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000, local_search_rounds=1), selector=selector)
    dl_selector = DeepLearningOperatorSelector()
    dlvns = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000, local_search_rounds=1), selector=dl_selector)
    best_label, best_result = min([("VNS", vns), ("Q-VNS", qvns), ("DL-VNS", dlvns)], key=lambda item: item[1].best_cmax)
    validation = validate_solution(best_result.best_sequence)
    payload = {
        "algorithm": best_label,
        "best_cmax": best_result.best_cmax,
        "best_sequence": best_result.best_sequence,
        "feasible": validation["feasible"],
        "lower_bound": validation["lower_bound"],
        "gap_to_lower_bound_percent": round((best_result.best_cmax - simple_lower_bound()) / simple_lower_bound() * 100, 2),
        "machine_workloads": validation["machine_workloads"],
        "vns": {"best_cmax": vns.best_cmax, "elapsed_time": round(vns.elapsed_time, 4), "metadata": vns.metadata},
        "q_vns": {"best_cmax": qvns.best_cmax, "elapsed_time": round(qvns.elapsed_time, 4), "metadata": qvns.metadata},
        "dl_vns": {
            "best_cmax": dlvns.best_cmax,
            "elapsed_time": round(dlvns.elapsed_time, 4),
            "model_available": dl_selector.available,
            "operator_usage": dl_selector.usage_count,
            "metadata": dlvns.metadata,
        },
    }
    (OUTPUT_DIR / "best_solution.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_convergence_csv(OUTPUT_DIR / "convergence.csv", {"VNS": vns.best_history, "Q-VNS": qvns.best_history, "DL-VNS": dlvns.best_history})
    plot_gantt(best_result.best_sequence, OUTPUT_DIR / "gantt.png")
    plot_convergence({"VNS": vns.best_history, "Q-VNS": qvns.best_history, "DL-VNS": dlvns.best_history}, OUTPUT_DIR / "convergence.png")
    run_experiments(OUTPUT_DIR, random_runs=10, vns_runs=3, qvns_runs=3, dlvns_runs=3, time_limit=max(3.0, time_limit / 2))
    plot_comparison(OUTPUT_DIR / "experiment_summary.csv", OUTPUT_DIR / "comparison.png")
    print(f"Best algorithm: {best_label}")
    print(f"Best Cmax: {best_result.best_cmax}")
    print("Best sequence: " + "-".join(map(str, best_result.best_sequence)))
    print(f"Feasibility check passed: {validation['feasible']}")
    print(f"Lower bound: {validation['lower_bound']}, gap: {payload['gap_to_lower_bound_percent']}%")
    print(f"Output files saved to: {OUTPUT_DIR}")


def run_qlearning(time_limit: float = 12.0, seed: int = 0) -> None:
    selector = QLearningOperatorSelector(seed=seed)
    result = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000), selector=selector)
    print(f"Q-VNS Cmax={result.best_cmax} feasible={is_feasible(result.best_sequence)} time={result.elapsed_time:.3f}s")
    print("Sequence: " + "-".join(map(str, result.best_sequence)))
    print("Operator usage:", selector.usage_count)
    print("Operator improvement:", selector.improvement_count)


def run_deep_learning(time_limit: float = 12.0, seed: int = 0) -> None:
    selector = DeepLearningOperatorSelector()
    result = run_vns(VNSConfig(seed=seed, time_limit=time_limit, max_iterations=6000), selector=selector)
    print(f"DL-VNS Cmax={result.best_cmax} feasible={is_feasible(result.best_sequence)} time={result.elapsed_time:.3f}s")
    print("Sequence: " + "-".join(map(str, result.best_sequence)))
    print(f"Model available: {selector.available}")
    print("Operator usage:", selector.usage_count)


def run_exact(time_limit: float = 300.0, workers: int = 8) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    incumbent = load_incumbent_sequence(OUTPUT_DIR)
    result = solve_exact_reference(time_limit=time_limit, workers=workers, incumbent_sequence=incumbent)
    write_exact_result(OUTPUT_DIR / "exact_reference.json", result)
    data = result.to_dict()
    print(f"CP-SAT status: {data['status']}")
    print(f"Objective: {data['objective_value']}")
    print(f"Best bound: {data['best_bound']}")
    print(f"Gap: {data['gap_percent']}%")
    print(f"Feasible: {data['feasible']}")
    if result.sequence:
        print("Sequence: " + "-".join(map(str, result.sequence)))
    print(f"Elapsed time: {data['elapsed_time']}s")
    print(f"Result saved to: {OUTPUT_DIR / 'exact_reference.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Problem 2 PFSP solver")
    parser.add_argument("--mode", choices=["baseline", "final", "experiment", "qlearning", "dl", "exact"], default="final")
    parser.add_argument("--time-limit", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "baseline":
        run_baseline()
    elif args.mode == "experiment":
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        run_experiments(OUTPUT_DIR)
        plot_comparison(OUTPUT_DIR / "experiment_summary.csv", OUTPUT_DIR / "comparison.png")
        print(f"Experiment files saved to: {OUTPUT_DIR}")
    elif args.mode == "qlearning":
        run_qlearning(args.time_limit, args.seed)
    elif args.mode == "dl":
        run_deep_learning(args.time_limit, args.seed)
    elif args.mode == "exact":
        run_exact(args.time_limit, args.workers)
    else:
        run_final(args.time_limit, args.seed)


if __name__ == "__main__":
    main()
