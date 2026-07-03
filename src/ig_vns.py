from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from constraints import ensure_feasible
from data import PROCESSING_TIMES, get_machines
from evaluator import machine_workloads, makespan
from heuristics import neh_plus_insertion_local_search
from neighborhoods import block_destroy, greedy_reconstruct, random_destroy, swap_move, block_insertion_move, local_search
from qlearning import OperatorSelector, QLearningOperatorSelector, reward_from_result, state_from_delta


@dataclass
class VNSConfig:
    max_iterations: int = 5000
    time_limit: float = 20.0
    destroy_size: int = 3
    local_search_rounds: int = 1
    seed: int = 0
    stagnation_threshold: int = 10
    strong_shake_trials: int = 4
    target_cmax_values: Tuple[int, ...] = ()


@dataclass
class VNSResult:
    best_sequence: List[int]
    best_cmax: int
    best_history: List[int]
    current_history: List[int]
    elapsed_time: float
    metadata: Dict[str, object] = field(default_factory=dict)


def _shake(sequence: List[int], neighborhood: int, config: VNSConfig, rng: random.Random) -> List[int]:
    n = len(sequence)
    if neighborhood in (0, 1, 2):
        d = min(n - 1, neighborhood + 2)
        partial, removed = random_destroy(sequence, d, rng)
        return greedy_reconstruct(partial, removed)
    if neighborhood == 3:
        i, j = rng.sample(range(n), 2)
        return ensure_feasible(swap_move(sequence, i, j))
    if neighborhood == 4:
        length = min(config.destroy_size, rng.randint(2, 4), n - 1)
        start = rng.randrange(0, n - length + 1)
        pos = rng.randrange(0, n - length + 1)
        return ensure_feasible(block_insertion_move(sequence, start, length, pos))
    if rng.random() < 0.5:
        partial, removed = block_destroy(sequence, min(config.destroy_size + 1, n - 1), rng)
    else:
        partial, removed = random_destroy(sequence, min(config.destroy_size + 1, n - 1), rng)
    return greedy_reconstruct(partial, removed)


def _strong_shake(sequence: List[int], config: VNSConfig, rng: random.Random) -> List[int]:
    n = len(sequence)
    d_min = max(config.destroy_size + 1, n // 2)
    best = None
    for _ in range(max(1, config.strong_shake_trials)):
        d = rng.randint(min(d_min, n - 1), n - 1)
        if rng.random() < 0.5:
            partial, removed = random_destroy(sequence, d, rng)
        else:
            partial, removed = block_destroy(sequence, d, rng)
        candidate = greedy_reconstruct(partial, removed)
        value = makespan(candidate)
        if best is None or value < best[0]:
            best = (value, candidate)
    return best[1]


def build_state_features(
    *,
    current_sequence: List[int],
    current_cmax: int,
    best_cmax: int,
    no_improve_count: int,
    last_action: int,
    last_reward: float,
    iteration: int,
    max_iterations: int,
    success_count: Dict[int, int],
    usage_count: Dict[int, int],
    strong_shake_available: bool,
) -> Dict[str, float]:
    processing_values = [value for times in PROCESSING_TIMES.values() for value in times]
    workloads = machine_workloads()
    current_gap = current_cmax - best_cmax
    position_values = list(range(len(current_sequence)))
    machine_totals = get_machines()
    return {
        "n_jobs": float(len(current_sequence)),
        "n_machines": float(len(machine_totals)),
        "current_cmax": float(current_cmax),
        "best_cmax": float(best_cmax),
        "current_gap_to_best": float(current_gap),
        "no_improve_count": float(no_improve_count),
        "last_action": float(last_action),
        "last_reward": float(last_reward),
        "iteration_ratio": float(iteration / max(1, max_iterations)),
        "strong_shake_available": 1.0 if strong_shake_available else 0.0,
        "machine_workload_min": float(min(workloads) if workloads else 0),
        "machine_workload_max": float(max(workloads) if workloads else 0),
        "machine_workload_mean": float(sum(workloads) / len(workloads) if workloads else 0),
        "machine_workload_std": _std(workloads),
        "processing_time_min": float(min(processing_values) if processing_values else 0),
        "processing_time_max": float(max(processing_values) if processing_values else 0),
        "processing_time_mean": float(sum(processing_values) / len(processing_values) if processing_values else 0),
        "processing_time_std": _std(processing_values),
        "current_sequence_position_min": float(min(position_values) if position_values else 0),
        "current_sequence_position_max": float(max(position_values) if position_values else 0),
        "current_sequence_position_mean": float(sum(position_values) / len(position_values) if position_values else 0),
        "current_sequence_position_std": _std(position_values),
        **{f"shaking_success_count_{action}": float(success_count.get(action, 0)) for action in range(6)},
        **{f"shaking_usage_count_{action}": float(usage_count.get(action, 0)) for action in range(6)},
    }


def _std(values: List[int] | List[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return float((sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5)


def _choose_neighborhood(success_count: Dict[int, int], rng: random.Random) -> int:
    total = sum(success_count.values())
    pick = rng.uniform(0, total)
    cumulative = 0.0
    for neighborhood, count in success_count.items():
        cumulative += count
        if pick <= cumulative:
            return neighborhood
    return max(success_count)


def run_vns(config: VNSConfig, selector: Optional[OperatorSelector] = None) -> VNSResult:
    rng = random.Random(config.seed)
    start_time = time.perf_counter()
    current = local_search(neh_plus_insertion_local_search(), max_rounds=config.local_search_rounds)
    current_cmax = makespan(current)
    best = current[:]
    best_cmax = current_cmax
    best_history = [best_cmax]
    current_history = [current_cmax]
    no_improve_count = 0
    state = 2
    success_count = {neighborhood: 1 for neighborhood in range(6)}
    usage_count = {neighborhood: 0 for neighborhood in range(6)}
    strong_shake_count = 0
    last_action = -1
    last_reward = 0.0
    target_hit_times: Dict[int, float] = {}
    for target in config.target_cmax_values:
        if best_cmax <= target:
            target_hit_times[target] = 0.0

    for iteration in range(config.max_iterations):
        elapsed_now = time.perf_counter() - start_time
        if elapsed_now >= config.time_limit:
            break
        strong_shake_available = no_improve_count >= config.stagnation_threshold
        features = build_state_features(
            current_sequence=current,
            current_cmax=current_cmax,
            best_cmax=best_cmax,
            no_improve_count=no_improve_count,
            last_action=last_action,
            last_reward=last_reward,
            iteration=iteration,
            max_iterations=config.max_iterations,
            success_count=success_count,
            usage_count=usage_count,
            strong_shake_available=strong_shake_available,
        )
        neighborhood = selector.select_with_features(state, features) if selector else _choose_neighborhood(success_count, rng)
        neighborhood = max(0, min(6, int(neighborhood)))
        if neighborhood < 6:
            usage_count[neighborhood] += 1
        if neighborhood == 6 or strong_shake_available:
            candidate = _strong_shake(current, config, rng)
            strong_shake_count += 1
        else:
            candidate = _shake(current, neighborhood, config, rng)
        candidate = local_search(candidate, max_rounds=config.local_search_rounds)
        candidate_cmax = makespan(candidate)
        old_current = current_cmax
        old_best = best_cmax
        accepted = candidate_cmax < current_cmax
        if accepted:
            current, current_cmax = candidate, candidate_cmax
            if neighborhood < 6:
                success_count[neighborhood] += 1
        if candidate_cmax < best_cmax:
            best, best_cmax = candidate[:], candidate_cmax
            no_improve_count = 0
            elapsed_best = time.perf_counter() - start_time
            for target in config.target_cmax_values:
                if best_cmax <= target and target not in target_hit_times:
                    target_hit_times[target] = elapsed_best
        else:
            no_improve_count += 1
        next_state = state_from_delta(candidate_cmax, old_current, old_best, no_improve_count)
        reward = reward_from_result(candidate_cmax, old_current, old_best, accepted)
        if selector:
            selector.update(state, neighborhood, reward, next_state)
        state = next_state
        last_action = neighborhood
        last_reward = reward
        best_history.append(best_cmax)
        current_history.append(current_cmax)

    metadata: Dict[str, object] = {
        "iterations": len(best_history) - 1,
        "shaking_success_count": success_count,
        "shaking_usage_count": usage_count,
        "strong_shake_count": strong_shake_count,
        "target_hit_times": {str(target): round(value, 6) for target, value in sorted(target_hit_times.items())},
    }
    if isinstance(selector, QLearningOperatorSelector):
        metadata.update(
            {
                "q_table": selector.serializable_q_table(),
                "operator_usage": selector.usage_count,
                "operator_improvement": selector.improvement_count,
            }
        )
    return VNSResult(
        best_sequence=best,
        best_cmax=best_cmax,
        best_history=best_history,
        current_history=current_history,
        elapsed_time=time.perf_counter() - start_time,
        metadata=metadata,
    )
