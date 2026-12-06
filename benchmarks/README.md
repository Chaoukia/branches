# Benchmarks

Tools used to validate and measure the memory-efficient implementation against the original one. Run them from the root
of the repository; their outputs go to `benchmarks/output/` (ignored by git), unless `BENCH_OUT` says otherwise.

| Script | Purpose |
|---|---|
| `compare_full.py` | Runs every experiment of `src/experiments.py` (300 s time limit) with the original implementation (extracted from git) and the current one, each in its own process, recording the solution, the runtime and the peak memory (physical footprint, sampled every second, and the process' own peak RSS); a run exceeding the memory limit (16 GB by default) is stopped. |
| `report_full.py` | Report of `compare_full.py`: validity (same solutions when both complete), runtime and memory ratios, iterations per GB for the runs that did not complete. |
| `validate.sh` | Validates a change against the original implementation and a baseline commit: identity of the whole final search graph on 32 experiments in both bit vector modes, memory on the heaviest experiments, runtime on mid-sized and large runs. macOS (zsh). |
| `summarize.py` | Summary of a `validate.sh` run. |
| `identity.py` | Fingerprint of the result and of every node of the final search graph, for a given source directory. |
| `memory.py`, `runtime.py`, `runtime_teardown.py` | Memory of the search graph and peak RSS; best-of-k runtime of `solve()`; runtime of `solve()` and of the teardown of the search graph. |

Examples:
```
uv run python benchmarks/compare_full.py --out benchmarks/output/full_compare.jsonl
uv run python benchmarks/report_full.py benchmarks/output/full_compare.jsonl
benchmarks/validate.sh my-change HEAD && uv run python benchmarks/summarize.py my-change
```
The peak-memory sampling of `compare_full.py` reads the physical footprint of the processes with macOS' `proc_pid_rusage`.
