# Algorithm Course Project

This repository contains code and notes for an algorithm course project. The main implementation focuses on Problem 2: a constrained permutation flow shop scheduling problem (PFSP) solved with constructive heuristics, VNS, Q-learning-guided VNS, deep-learning-guided VNS, and OR-Tools CP-SAT references.

## Environment

The project is developed in the `DeepLearning` conda environment.

```bash
conda activate DeepLearning
pip install -r requirements.txt
```

Core dependencies:

- NumPy and pandas for data handling
- matplotlib for visualization
- OR-Tools for exact CP-SAT references
- PyTorch for the learned operator policy

## Project Structure

```text
src/
  main.py                         Command-line entry point
  ig_vns.py                       Iterated-greedy VNS solver
  qlearning.py                    Q-learning operator selector
  dl_policy.py                    Deep-learning operator selector
  exact_solver.py                 OR-Tools CP-SAT reference solver
  experiments.py                  Batch experiment runner
  visualize.py                    Plot and CSV output helpers

docs/
  Problems.md                     Problem statement notes
  Problem2_*.md                   Problem 2 plans, records, and report drafts
  benchmarks/small_pfsp/          Fixed small PFSP validation instances

models/
  dl_operator_policy.pt           Trained operator policy weights
  dl_operator_policy_meta.json    Policy metadata
```

Generated experiment files are written to `outputs/`.

## Usage

Run the final comparison workflow:

```bash
python src/main.py --mode final --time-limit 12 --seed 0
```

Run baseline heuristics:

```bash
python src/main.py --mode baseline
```

Run batch experiments:

```bash
python src/main.py --mode experiment
```

Run Q-learning-guided VNS:

```bash
python src/main.py --mode qlearning --time-limit 12 --seed 0
```

Run deep-learning-guided VNS:

```bash
python src/main.py --mode dl --time-limit 12 --seed 0
```

Run the CP-SAT reference solver:

```bash
python src/main.py --mode exact --time-limit 300 --workers 8
```

## Small Benchmark Reproduction

Fixed small PFSP instances are stored under `docs/benchmarks/small_pfsp/`.

```bash
python src/small_benchmarks.py --instance-dir docs/benchmarks/small_pfsp --vns-time-limit 3 --exact-time-limit 120 --workers 8
```

The recorded benchmark results are saved in `docs/benchmarks/small_pfsp/results_ortools_120s.csv`.

## Notes

- `outputs/` is used for generated JSON, CSV, and plot artifacts.
- The trained deep-learning policy is optional at runtime; the solver reports whether the model file is available.
- For reproducible comparisons, pass an explicit `--seed`.
