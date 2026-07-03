from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import data
from dl_policy import DEFAULT_FEATURE_NAMES
from evaluator import makespan
from heuristics import neh_plus_insertion_local_search
from ig_vns import VNSConfig, _shake, _strong_shake, build_state_features
from neighborhoods import local_search
from qlearning import reward_from_result, state_from_delta
from small_benchmarks import BenchmarkInstance, generate_instance, load_instance, use_instance


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "dl_dataset"
DEFAULT_SMALL_DIR = ROOT / "docs" / "benchmarks" / "small_pfsp"


def original_instance() -> BenchmarkInstance:
    return BenchmarkInstance(
        name="problem2_full_28",
        processing_times=data.get_processing_times(),
        precedence_a=set(data.PRECEDENCE_A),
        precedence_b=set(data.PRECEDENCE_B),
    )


def collect_instances(
    small_dir: Path,
    random_seeds: Iterable[int],
    random_job_counts: Iterable[int],
    random_machine_counts: Iterable[int],
    include_full: bool,
) -> List[BenchmarkInstance]:
    instances: List[BenchmarkInstance] = []
    if small_dir.exists():
        instances.extend(load_instance(path) for path in sorted(small_dir.glob("*.json")))
    for n_jobs in random_job_counts:
        for n_machines in random_machine_counts:
            for seed in random_seeds:
                instances.append(generate_instance(n_jobs, n_machines, seed + n_jobs * 100 + n_machines * 1000))
    if include_full:
        instances.append(original_instance())
    return instances


def generate_rows(
    instances: List[BenchmarkInstance],
    samples_per_instance: int,
    repeat: int,
    seed: int,
    local_search_rounds: int,
    progress_every: int = 10,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    rng = random.Random(seed)
    config = VNSConfig(seed=seed, max_iterations=max(1, samples_per_instance), local_search_rounds=local_search_rounds)
    total_instances = len(instances)
    total_target_rows = total_instances * samples_per_instance
    for instance_index, instance in enumerate(instances):
        if progress_every > 0 and (instance_index == 0 or instance_index % progress_every == 0):
            print(
                f"Generating instance {instance_index + 1}/{total_instances}: "
                f"{instance.name}; rows={len(rows)}/{total_target_rows}",
                flush=True,
            )
        with use_instance(instance):
            instance_rng = random.Random(seed + instance_index * 9973)
            current = local_search(neh_plus_insertion_local_search(), max_rounds=local_search_rounds)
            current_cmax = makespan(current)
            best_cmax = current_cmax
            no_improve_count = 0
            state = 2
            success_count = {action: 1 for action in range(6)}
            usage_count = {action: 0 for action in range(6)}
            last_action = -1
            last_reward = 0.0
            for sample_id in range(samples_per_instance):
                features = build_state_features(
                    current_sequence=current,
                    current_cmax=current_cmax,
                    best_cmax=best_cmax,
                    no_improve_count=no_improve_count,
                    last_action=last_action,
                    last_reward=last_reward,
                    iteration=sample_id,
                    max_iterations=samples_per_instance,
                    success_count=success_count,
                    usage_count=usage_count,
                    strong_shake_available=no_improve_count >= config.stagnation_threshold,
                )
                label, scores, best_candidate_cmax = label_action(
                    current,
                    current_cmax,
                    config,
                    repeat,
                    instance_rng,
                    local_search_rounds,
                )
                row: Dict[str, object] = {
                    "instance_name": instance.name,
                    "sample_id": sample_id,
                    **{name: features.get(name, 0.0) for name in DEFAULT_FEATURE_NAMES},
                    "label_action": label,
                    **{f"action_score_{action}": round(scores[action], 6) for action in range(7)},
                    "best_candidate_cmax": best_candidate_cmax,
                    "current_cmax": current_cmax,
                    "best_cmax": best_cmax,
                }
                rows.append(row)

                action = rng.randrange(7)
                candidate = apply_action(current, action, config, instance_rng)
                candidate = local_search(candidate, max_rounds=local_search_rounds)
                candidate_cmax = makespan(candidate)
                accepted = candidate_cmax < current_cmax
                reward = reward_from_result(candidate_cmax, current_cmax, best_cmax, accepted)
                if action < 6:
                    usage_count[action] += 1
                if accepted:
                    current = candidate
                    current_cmax = candidate_cmax
                    if action < 6:
                        success_count[action] += 1
                if candidate_cmax < best_cmax:
                    best_cmax = candidate_cmax
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                state = state_from_delta(candidate_cmax, current_cmax, best_cmax, no_improve_count)
                last_action = action
                last_reward = reward
    if progress_every > 0:
        print(f"Generated rows={len(rows)}/{total_target_rows}", flush=True)
    return rows


def label_action(
    sequence: List[int],
    current_cmax: int,
    config: VNSConfig,
    repeat: int,
    rng: random.Random,
    local_search_rounds: int,
) -> Tuple[int, Dict[int, float], int]:
    scores: Dict[int, float] = {}
    best_candidate_by_action: Dict[int, int] = {}
    for action in range(7):
        trial_scores = []
        trial_cmax_values = []
        for _ in range(max(1, repeat)):
            candidate = apply_action(sequence, action, config, rng)
            candidate = local_search(candidate, max_rounds=local_search_rounds)
            candidate_cmax = makespan(candidate)
            trial_cmax_values.append(candidate_cmax)
            trial_scores.append(current_cmax - candidate_cmax)
        scores[action] = sum(trial_scores) / len(trial_scores)
        best_candidate_by_action[action] = min(trial_cmax_values)
    best_score = max(scores.values())
    if best_score > 0:
        label = min((action for action, score in scores.items() if score == best_score), key=lambda action: action)
    else:
        label = min(best_candidate_by_action, key=lambda action: (best_candidate_by_action[action], action))
    return label, scores, best_candidate_by_action[label]


def apply_action(sequence: List[int], action: int, config: VNSConfig, rng: random.Random) -> List[int]:
    if action == 6:
        return _strong_shake(sequence, config, rng)
    return _shake(sequence, action, config, rng)


def split_by_instance(rows: List[Dict[str, object]], seed: int) -> Dict[str, List[Dict[str, object]]]:
    rng = random.Random(seed)
    instance_names = sorted({str(row["instance_name"]) for row in rows})
    rng.shuffle(instance_names)
    n = len(instance_names)
    train_cut = max(1, int(n * 0.7))
    valid_cut = max(train_cut + 1, int(n * 0.85)) if n > 2 else train_cut
    split_names = {
        "train": set(instance_names[:train_cut]),
        "valid": set(instance_names[train_cut:valid_cut]),
        "test": set(instance_names[valid_cut:]),
    }
    if not split_names["valid"] and n > 1:
        split_names["valid"].add(instance_names[-1])
        split_names["train"].discard(instance_names[-1])
    if not split_names["test"] and n > 2:
        split_names["test"].add(instance_names[-2])
        split_names["train"].discard(instance_names[-2])
    return {
        split: [row for row in rows if str(row["instance_name"]) in names]
        for split, names in split_names.items()
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["instance_name", "sample_id"]
        + DEFAULT_FEATURE_NAMES
        + ["label_action"]
        + [f"action_score_{action}" for action in range(7)]
        + ["best_candidate_cmax", "current_cmax", "best_cmax"]
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate supervised samples for DL-VNS operator selection.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--small-dir", type=Path, default=DEFAULT_SMALL_DIR)
    parser.add_argument("--samples-per-instance", type=int, default=25)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, default=8)
    parser.add_argument("--include-full", action="store_true")
    parser.add_argument("--local-search-rounds", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()

    instances = collect_instances(
        args.small_dir,
        random_seeds=range(args.random_seeds),
        random_job_counts=[8, 10, 12, 14, 16],
        random_machine_counts=[4, 6, 8],
        include_full=args.include_full,
    )
    rows = generate_rows(
        instances,
        args.samples_per_instance,
        args.repeat,
        args.seed,
        args.local_search_rounds,
        progress_every=args.progress_every,
    )
    splits = split_by_instance(rows, args.seed)
    for split, split_rows in splits.items():
        write_csv(args.output_dir / f"{split}.csv", split_rows)
    metadata = {
        "seed": args.seed,
        "samples_per_instance": args.samples_per_instance,
        "repeat": args.repeat,
        "feature_names": DEFAULT_FEATURE_NAMES,
        "instances": [instance.name for instance in instances],
        "rows": {split: len(split_rows) for split, split_rows in splits.items()},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Dataset saved to: {args.output_dir}")
    print(f"Rows: {metadata['rows']}")


if __name__ == "__main__":
    main()
