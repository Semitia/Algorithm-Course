from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from constraints import is_feasible
from data import PROCESSING_TIMES, get_jobs, get_machines, get_precedence_sets
from evaluator import completion_table, makespan


@dataclass
class ExactSolverResult:
    status: str
    objective_value: Optional[int]
    best_bound: Optional[int]
    gap_percent: Optional[float]
    sequence: List[int]
    elapsed_time: float
    conflicts: int
    branches: int
    note: str

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "objective_value": self.objective_value,
            "best_bound": self.best_bound,
            "gap_percent": self.gap_percent,
            "sequence": self.sequence,
            "feasible": is_feasible(self.sequence) if self.sequence else False,
            "elapsed_time": round(self.elapsed_time, 4),
            "conflicts": self.conflicts,
            "branches": self.branches,
            "note": self.note,
        }


def solve_exact_reference(
    time_limit: float = 300.0,
    workers: int = 8,
    incumbent_sequence: Optional[List[int]] = None,
) -> ExactSolverResult:
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise RuntimeError("OR-Tools is not installed. Run: python -m pip install ortools==9.5.2237") from exc

    model = cp_model.CpModel()
    jobs = get_jobs()
    machines = get_machines()
    n = len(jobs)
    m_count = len(machines)
    horizon = sum(sum(PROCESSING_TIMES[job]) for job in jobs)
    max_processing_time = max(max(times) for times in PROCESSING_TIMES.values())

    # Internal job ids are 0..n-1. Output keeps the assignment's 1-based job ids.
    job_at_pos = [model.NewIntVar(0, n - 1, f"job_at_pos_{i}") for i in range(n)]
    pos_of_job = [model.NewIntVar(0, n - 1, f"pos_of_job_{j}") for j in range(n)]
    model.AddInverse(job_at_pos, pos_of_job)

    a_set, b_set = get_precedence_sets()
    for a in a_set:
        for b in b_set:
            model.Add(pos_of_job[a - 1] < pos_of_job[b - 1])

    processing_at_pos = []
    for i in range(n):
        row = []
        for machine_idx in range(m_count):
            p_var = model.NewIntVar(0, max_processing_time, f"p_{i}_{machine_idx}")
            values_by_job = [PROCESSING_TIMES[job][machine_idx] for job in jobs]
            model.AddElement(job_at_pos[i], values_by_job, p_var)
            row.append(p_var)
        processing_at_pos.append(row)

    completion = [[model.NewIntVar(0, horizon, f"c_{i}_{k}") for k in range(m_count)] for i in range(n)]
    for i in range(n):
        for k in range(m_count):
            p_var = processing_at_pos[i][k]
            if i == 0 and k == 0:
                model.Add(completion[i][k] == p_var)
            elif i == 0:
                model.Add(completion[i][k] >= completion[i][k - 1] + p_var)
            elif k == 0:
                model.Add(completion[i][k] >= completion[i - 1][k] + p_var)
            else:
                model.Add(completion[i][k] >= completion[i - 1][k] + p_var)
                model.Add(completion[i][k] >= completion[i][k - 1] + p_var)

    cmax = completion[-1][-1]
    if incumbent_sequence and is_feasible(incumbent_sequence):
        model.Add(cmax <= makespan(incumbent_sequence))
        _add_solution_hint(model, job_at_pos, pos_of_job, completion, incumbent_sequence)

    model.Minimize(cmax)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.log_search_progress = False

    start = time.perf_counter()
    status_code = solver.Solve(model)
    elapsed = time.perf_counter() - start
    status = solver.StatusName(status_code)

    sequence: List[int] = []
    objective_value = None
    best_bound = None
    gap_percent = None
    note = "No feasible solution found within the time limit."
    if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sequence = [solver.Value(var) + 1 for var in job_at_pos]
        objective_value = int(round(solver.ObjectiveValue()))
        best_bound = int(round(solver.BestObjectiveBound()))
        if objective_value:
            gap_percent = round((objective_value - best_bound) / objective_value * 100, 4)
        if status_code == cp_model.OPTIMAL:
            note = "CP-SAT proved optimality under the model."
        else:
            note = "CP-SAT found a feasible reference solution but did not prove optimality."
    elif status_code in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        note = f"Solver ended with status {status}; check model assumptions."

    return ExactSolverResult(
        status=status,
        objective_value=objective_value,
        best_bound=best_bound,
        gap_percent=gap_percent,
        sequence=sequence,
        elapsed_time=elapsed,
        conflicts=solver.NumConflicts(),
        branches=solver.NumBranches(),
        note=note,
    )


def load_incumbent_sequence(output_dir: Path) -> Optional[List[int]]:
    path = output_dir / "best_solution.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    sequence = data.get("best_sequence")
    if isinstance(sequence, list) and all(isinstance(job, int) for job in sequence):
        return sequence
    return None


def write_exact_result(path: Path, result: ExactSolverResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def _add_solution_hint(model, job_at_pos, pos_of_job, completion, sequence: List[int]) -> None:
    for pos, job in enumerate(sequence):
        model.AddHint(job_at_pos[pos], job - 1)
        model.AddHint(pos_of_job[job - 1], pos)
    for i, row in enumerate(completion_table(sequence)):
        for k, value in enumerate(row):
            model.AddHint(completion[i][k], value)
