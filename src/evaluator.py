from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from constraints import is_feasible
from data import PROCESSING_TIMES, get_jobs, get_machines


def completion_table(sequence: Iterable[int]) -> List[List[int]]:
    seq = list(sequence)
    machine_count = len(get_machines())
    completion = [[0] * machine_count for _ in seq]
    for i, job in enumerate(seq):
        for m in range(machine_count):
            left = completion[i][m - 1] if m > 0 else 0
            up = completion[i - 1][m] if i > 0 else 0
            completion[i][m] = max(left, up) + PROCESSING_TIMES[job][m]
    return completion


def start_end_table(sequence: Iterable[int]) -> Tuple[List[List[int]], List[List[int]]]:
    seq = list(sequence)
    end = completion_table(seq)
    start = []
    for i, job in enumerate(seq):
        row = []
        for m, p in enumerate(PROCESSING_TIMES[job]):
            row.append(end[i][m] - p)
        start.append(row)
    return start, end


def makespan(sequence: Iterable[int]) -> int:
    table = completion_table(sequence)
    return table[-1][-1] if table else 0


def machine_workloads() -> List[int]:
    return [sum(PROCESSING_TIMES[job][m] for job in get_jobs()) for m in range(len(get_machines()))]


def simple_lower_bound() -> int:
    return max(machine_workloads())


def validate_solution(sequence: Iterable[int]) -> Dict[str, object]:
    seq = list(sequence)
    return {
        "feasible": is_feasible(seq),
        "cmax": makespan(seq),
        "lower_bound": simple_lower_bound(),
        "machine_workloads": machine_workloads(),
    }
