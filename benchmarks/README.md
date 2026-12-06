# Benchmarks

Tools used to validate and measure the memory-efficient implementation against the original one. Run them from the root
of the repository; their outputs go to `benchmarks/output/` (ignored by git), unless `BENCH_OUT` says otherwise.

| Script | Purpose |
|---|---|
| `compare_full.py` | Runs every experiment of `src/experiments.py` (300 s time limit) with the original implementation (extracted from git) and the current one, each in its own process, recording the solution, the runtime and the peak memory (physical footprint, sampled every second, and the process' own peak RSS). With `--graceful`, a run reaching the memory limit is stopped as at the time limit and reports the best tree found so far (otherwise it is killed). Shows a progress bar. |
| `run_experiment.py` | Runs one experiment for `compare_full.py`; `--memory_limit_gb` stops the search at a memory limit, between two iterations, and reports the best tree found so far. |
| `comparison_csv.py`, `comparison_table.py` | Build `results/memory_efficiency_comparison.csv` from the output of `compare_full.py` (records of a rerun replace those of the same runs), and the Markdown tables of the main README from it. |
| `report_full.py` | Text report of `compare_full.py`: validity (same solutions when both complete), runtime and memory ratios. |
| `stepwise.py`, `stepwise_table.py` | Runtime of `solve()` after each step of the memory-efficiency work (one commit per step) on the heaviest experiments, with a progress bar; table of memory and runtime per step for the main README. |
| `validate.sh` | Validates a change against the original implementation and a baseline commit: identity of the whole final search graph on 32 experiments in both bit vector modes, memory on the heaviest experiments, runtime on mid-sized and large runs. macOS (zsh). |
| `summarize.py` | Summary of a `validate.sh` run. |
| `identity.py` | Fingerprint of the result and of every node of the final search graph, for a given source directory. |
| `memory.py`, `runtime.py`, `runtime_teardown.py` | Memory of the search graph and peak RSS; best-of-k runtime of `solve()`; runtime of `solve()` and of the teardown of the search graph. |

Examples:
```
uv run python benchmarks/compare_full.py --out benchmarks/output/full_compare.jsonl
uv run python benchmarks/report_full.py benchmarks/output/full_compare.jsonl
uv run python benchmarks/comparison_csv.py benchmarks/output/full_compare.jsonl && uv run python benchmarks/comparison_table.py
uv run python benchmarks/stepwise.py --out benchmarks/output/stepwise.jsonl && uv run python benchmarks/stepwise_table.py benchmarks/output/stepwise.jsonl
benchmarks/validate.sh my-change HEAD && uv run python benchmarks/summarize.py my-change
```
The memory readings of `compare_full.py` and `run_experiment.py` (physical footprint) use macOS' `proc_pid_rusage`.
