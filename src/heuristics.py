from __future__ import annotations

import random
from typing import List, Tuple

from constraints import is_feasible, repair_sequence, feasible_insertions
from data import get_jobs, job_total_times
from evaluator import makespan


def original_order() -> List[int]:
    return get_jobs()


def spt_order() -> List[int]:
    totals = job_total_times()
    return repair_sequence(sorted(get_jobs(), key=lambda job: (totals[job], job)))


def lpt_order() -> List[int]:
    totals = job_total_times()
    return repair_sequence(sorted(get_jobs(), key=lambda job: (-totals[job], job)))


def random_feasible(seed: int | None = None) -> List[int]:
    rng = random.Random(seed)
    seq = get_jobs()
    rng.shuffle(seq)
    return repair_sequence(seq)


def constrained_neh() -> List[int]:
    totals = job_total_times()
    ordered = sorted(get_jobs(), key=lambda job: (-totals[job], job))
    partial: List[int] = []
    for job in ordered:
        candidates = feasible_insertions(partial, job)
        if not candidates:
            candidates = [repair_sequence(partial + [job])]
        partial = min(candidates, key=makespan)
    return partial


def insertion_local_search(sequence: List[int], max_rounds: int = 50, first_improvement: bool = False) -> List[int]:
    best = sequence[:]
    best_value = makespan(best)
    for _ in range(max_rounds):
        improved = False
        best_candidate = best
        best_candidate_value = best_value
        for i in range(len(best)):
            for j in range(len(best)):
                if i == j:
                    continue
                candidate = best[:]
                job = candidate.pop(i)
                candidate.insert(j, job)
                if candidate == best:
                    continue
                if not is_feasible(candidate):
                    continue
                value = makespan(candidate)
                if value < best_candidate_value:
                    best_candidate = candidate
                    best_candidate_value = value
                    improved = True
                    if first_improvement:
                        break
            if improved and first_improvement:
                break
        if not improved:
            break
        best, best_value = best_candidate, best_candidate_value
    return best


def neh_plus_insertion_local_search() -> List[int]:
    return insertion_local_search(constrained_neh(), max_rounds=80)


def baseline_results(random_runs: int = 30) -> List[Tuple[str, int, List[int], float]]:
    import time

    rows = []
    for name, builder in [
        ("Original", original_order),
        ("SPT", spt_order),
        ("LPT", lpt_order),
        ("Constrained NEH", constrained_neh),
        ("NEH + Local Search", neh_plus_insertion_local_search),
    ]:
        start = time.perf_counter()
        seq = builder()
        rows.append((name, makespan(seq), seq, time.perf_counter() - start))

    best_random = None
    start = time.perf_counter()
    for seed in range(random_runs):
        seq = random_feasible(seed)
        value = makespan(seq)
        if best_random is None or value < best_random[0]:
            best_random = (value, seq)
    rows.insert(3, ("Random best", best_random[0], best_random[1], time.perf_counter() - start))
    return rows
