from __future__ import annotations

import random
from typing import Iterable, List, Tuple

from constraints import ensure_feasible, is_feasible, is_precedence_feasible, repair_partial_sequence
from data import get_jobs
from evaluator import makespan


def insertion_move(sequence: List[int], i: int, j: int) -> List[int]:
    seq = sequence[:]
    job = seq.pop(i)
    seq.insert(j, job)
    return seq


def swap_move(sequence: List[int], i: int, j: int) -> List[int]:
    seq = sequence[:]
    seq[i], seq[j] = seq[j], seq[i]
    return seq


def block_insertion_move(sequence: List[int], start: int, length: int, insert_pos: int) -> List[int]:
    seq = sequence[:]
    block = seq[start:start + length]
    rest = seq[:start] + seq[start + length:]
    insert_pos = min(insert_pos, len(rest))
    return rest[:insert_pos] + block + rest[insert_pos:]


def reverse_segment_move(sequence: List[int], i: int, j: int) -> List[int]:
    seq = sequence[:]
    seq[i:j + 1] = reversed(seq[i:j + 1])
    return seq


def random_destroy(sequence: List[int], d: int, rng: random.Random) -> Tuple[List[int], List[int]]:
    indices = sorted(rng.sample(range(len(sequence)), d), reverse=True)
    partial = sequence[:]
    removed = []
    for idx in indices:
        removed.append(partial.pop(idx))
    rng.shuffle(removed)
    return partial, removed


def block_destroy(sequence: List[int], d: int, rng: random.Random) -> Tuple[List[int], List[int]]:
    start = rng.randrange(0, len(sequence) - d + 1)
    removed = sequence[start:start + d]
    partial = sequence[:start] + sequence[start + d:]
    rng.shuffle(removed)
    return partial, removed


def greedy_reconstruct(partial_sequence: List[int], removed_jobs: Iterable[int]) -> List[int]:
    partial = partial_sequence[:]
    for job in removed_jobs:
        best = None
        for pos in range(len(partial) + 1):
            candidate = partial[:pos] + [job] + partial[pos:]
            if len(candidate) == len(get_jobs()) and not is_feasible(candidate):
                continue
            if not is_precedence_feasible(candidate):
                candidate = repair_partial_sequence(candidate)
            value = makespan(candidate)
            if best is None or value < best[0]:
                best = (value, candidate)
        partial = best[1]
    return ensure_feasible(partial)


def first_improvement_insertion(sequence: List[int]) -> List[int]:
    current = sequence[:]
    current_value = makespan(current)
    for i in range(len(current)):
        for j in range(len(current)):
            if i == j:
                continue
            candidate = ensure_feasible(insertion_move(current, i, j))
            value = makespan(candidate)
            if value < current_value:
                return candidate
    return current


def first_improvement_swap(sequence: List[int]) -> List[int]:
    current = sequence[:]
    current_value = makespan(current)
    for i in range(len(current)):
        for j in range(i + 1, len(current)):
            candidate = ensure_feasible(swap_move(current, i, j))
            value = makespan(candidate)
            if value < current_value:
                return candidate
    return current


def block_insertion_search(sequence: List[int], max_block: int = 3) -> List[int]:
    current = sequence[:]
    current_value = makespan(current)
    n = len(current)
    for length in range(2, max_block + 1):
        for start in range(n - length + 1):
            for pos in range(n - length + 1):
                if pos == start:
                    continue
                candidate = ensure_feasible(block_insertion_move(current, start, length, pos))
                value = makespan(candidate)
                if value < current_value:
                    return candidate
    return current


def local_search(sequence: List[int], max_rounds: int = 2) -> List[int]:
    current = ensure_feasible(sequence)
    neighborhoods = [first_improvement_insertion, first_improvement_swap, block_insertion_search]
    for _ in range(max_rounds):
        k = 0
        improved_any = False
        while k < len(neighborhoods):
            candidate = neighborhoods[k](current)
            if makespan(candidate) < makespan(current):
                current = candidate
                k = 0
                improved_any = True
            else:
                k += 1
        if not improved_any:
            break
    return current
