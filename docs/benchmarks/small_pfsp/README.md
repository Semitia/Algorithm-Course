# Small PFSP Benchmarks

This folder stores fixed small-scale PFSP benchmark instances for validating the VNS implementation against OR-Tools CP-SAT.

The instances were generated with deterministic seeds and then saved as JSON files, so later runs do not depend on temporary random generation.

## Instances

- `n10_m6_seed0.json`
- `n10_m6_seed1.json`
- `n12_m6_seed0.json`
- `n12_m6_seed1.json`
- `n14_m6_seed0.json`
- `n14_m6_seed1.json`

Each instance contains:

- `processing_times`: job processing times on each machine.
- `precedence_a`: jobs that must appear before all jobs in `precedence_b`.
- `precedence_b`: jobs that must appear after all jobs in `precedence_a`.

## Reproduction

```bash
conda activate DeepLearning
python src/small_benchmarks.py --instance-dir docs/benchmarks/small_pfsp --vns-time-limit 3 --exact-time-limit 120 --workers 8
```

OR-Tools exits early once it proves optimality. The `120s` value is only an upper bound per instance.

The recorded 120-second-limit results are saved in:

```text
docs/benchmarks/small_pfsp/results_ortools_120s.csv
```
