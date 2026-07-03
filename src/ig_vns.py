from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from constraints import ensure_feasible
from evaluator import makespan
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

    for iteration in range(config.max_iterations):
        if time.perf_counter() - start_time >= config.time_limit:
            break
        neighborhood = selector.select(state) if selector else _choose_neighborhood(success_count, rng)
        usage_count[neighborhood] += 1
        if no_improve_count >= config.stagnation_threshold:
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
            success_count[neighborhood] += 1
        if candidate_cmax < best_cmax:
            best, best_cmax = candidate[:], candidate_cmax
            no_improve_count = 0
        else:
            no_improve_count += 1
        next_state = state_from_delta(candidate_cmax, old_current, old_best, no_improve_count)
        if selector:
            reward = reward_from_result(candidate_cmax, old_current, old_best, accepted)
            selector.update(state, neighborhood, reward, next_state)
        state = next_state
        best_history.append(best_cmax)
        current_history.append(current_cmax)

    metadata: Dict[str, object] = {
        "iterations": len(best_history) - 1,
        "shaking_success_count": success_count,
        "shaking_usage_count": usage_count,
        "strong_shake_count": strong_shake_count,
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
