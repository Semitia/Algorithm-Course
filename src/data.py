from __future__ import annotations

from typing import Dict, List, Tuple

ProcessingTimes = Dict[int, List[int]]


PROCESSING_TIMES: ProcessingTimes = {
    1: [22, 16, 15, 4, 15, 5, 17, 22],
    2: [9, 9, 15, 3, 21, 40, 16, 2],
    3: [15, 15, 19, 30, 22, 15, 17, 8],
    4: [40, 33, 16, 1, 21, 21, 7, 9],
    5: [14, 28, 3, 12, 12, 17, 8, 21],
    6: [7, 18, 39, 11, 10, 23, 13, 19],
    7: [18, 19, 20, 50, 29, 16, 9, 10],
    8: [8, 32, 32, 16, 1, 12, 8, 5],
    9: [23, 42, 14, 18, 43, 3, 27, 5],
    10: [9, 17, 27, 45, 12, 11, 8, 61],
    11: [21, 15, 2, 2, 2, 13, 17, 29],
    12: [8, 8, 12, 12, 12, 16, 16, 16],
    13: [7, 7, 27, 7, 71, 17, 19, 9],
    14: [11, 11, 11, 12, 33, 33, 11, 11],
    15: [19, 5, 5, 5, 7, 8, 21, 21],
    16: [21, 12, 11, 3, 3, 3, 5, 5],
    17: [7, 9, 4, 4, 12, 12, 16, 16],
    18: [8, 11, 11, 8, 8, 1, 1, 1],
    19: [11, 22, 22, 33, 33, 11, 11, 22],
    20: [11, 35, 33, 18, 6, 6, 6, 2],
    21: [2, 26, 33, 1, 15, 51, 22, 2],
    22: [15, 15, 15, 5, 5, 5, 5, 9],
    23: [4, 2, 19, 2, 2, 2, 19, 2],
    24: [18, 18, 17, 2, 2, 22, 38, 3],
    25: [8, 9, 9, 29, 1, 1, 1, 22],
    26: [50, 1, 19, 5, 2, 1, 44, 8],
    27: [35, 7, 7, 12, 12, 35, 1, 5],
    28: [22, 1, 1, 29, 11, 29, 41, 17],
}

PRECEDENCE_A = {1, 2, 3, 4, 5}
PRECEDENCE_B = {11, 22, 23, 24, 25, 28}


def get_processing_times() -> ProcessingTimes:
    return {job: times[:] for job, times in PROCESSING_TIMES.items()}


def get_jobs() -> List[int]:
    return sorted(PROCESSING_TIMES)


def get_machines() -> List[int]:
    if not PROCESSING_TIMES:
        return []
    machine_count = len(next(iter(PROCESSING_TIMES.values())))
    return list(range(1, machine_count + 1))


def get_precedence_sets() -> Tuple[set[int], set[int]]:
    return set(PRECEDENCE_A), set(PRECEDENCE_B)


def job_total_time(job: int) -> int:
    return sum(PROCESSING_TIMES[job])


def job_total_times() -> Dict[int, int]:
    return {job: job_total_time(job) for job in get_jobs()}
