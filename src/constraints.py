from __future__ import annotations

from typing import Iterable, List

from data import get_jobs, get_precedence_sets


def is_permutation(sequence: Iterable[int]) -> bool:
    seq = list(sequence)
    return len(seq) == len(get_jobs()) and set(seq) == set(get_jobs())


def is_precedence_feasible(sequence: Iterable[int]) -> bool:
    seq = list(sequence)
    a_set, b_set = get_precedence_sets()
    positions = {job: idx for idx, job in enumerate(seq)}
    present_a = [positions[job] for job in a_set if job in positions]
    present_b = [positions[job] for job in b_set if job in positions]
    if not present_a or not present_b:
        return True
    return max(present_a) < min(present_b)


def is_feasible(sequence: Iterable[int]) -> bool:
    return is_permutation(sequence) and is_precedence_feasible(sequence)


def repair_sequence(sequence: Iterable[int]) -> List[int]:
    seen = []
    used = set()
    for job in sequence:
        if job in get_jobs() and job not in used:
            seen.append(job)
            used.add(job)
    for job in get_jobs():
        if job not in used:
            seen.append(job)
    a_set, b_set = get_precedence_sets()
    a_part = [job for job in seen if job in a_set]
    mid_part = [job for job in seen if job not in a_set and job not in b_set]
    b_part = [job for job in seen if job in b_set]
    return a_part + mid_part + b_part


def repair_partial_sequence(sequence: Iterable[int]) -> List[int]:
    seen = []
    used = set()
    for job in sequence:
        if job in get_jobs() and job not in used:
            seen.append(job)
            used.add(job)
    a_set, b_set = get_precedence_sets()
    a_part = [job for job in seen if job in a_set]
    mid_part = [job for job in seen if job not in a_set and job not in b_set]
    b_part = [job for job in seen if job in b_set]
    return a_part + mid_part + b_part


def ensure_feasible(sequence: Iterable[int]) -> List[int]:
    seq = list(sequence)
    return seq if is_feasible(seq) else repair_sequence(seq)


def feasible_insertions(partial: List[int], job: int) -> List[List[int]]:
    candidates = []
    for pos in range(len(partial) + 1):
        seq = partial[:pos] + [job] + partial[pos:]
        if is_precedence_feasible(seq):
            candidates.append(seq)
    return candidates
