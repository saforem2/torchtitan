# Archived: 2026-04..07 scaling and benchmark studies

Moved here on 2026-12-04 (batch B4 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They ran on torch 2.10/2.13 with old batch flags
(`--training.local_batch_size`-style, no token units) and no pinned worktree,
so they do not run against HEAD, and they are not maintained. The LR sweeps are
superseded by `scripts/run_lr_finder.sh`.

| Script | Study |
|---|---|
| `run_scaling_study.sh`, `run_scaling_study_aurora.sh`, `submit_scaling_study.sh`, `submit_scaling_study_aurora.sh`, `submit_2b_scaling_aurora.sh`, `submit_remaining_scaling.sh` | Per-model node-count scaling, Apr-Jul 2026 |
| `run_benchmarks.sh`, `benchmark_80b.sh` | Benchmark sweeps, Apr 2026 (`submit/{aurora,sunspot}/submit_benchmark_80b.sh` exec `benchmark_80b.sh` from here) |
| `run_lr_finder_sweep.sh`, `aurora_sweep.sh` | Early LR-finder sweeps |
| `yeet_env_scaling_test.sh` | `ezpz yeet-env` broadcast scaling |
| `plot_2b_100step_prod.py` | One-off 2B 100-step production chart |

Records: [`docs/scaling/README.md`](../../../docs/scaling/README.md),
[`docs/scaling/yeet_env/README.md`](../../../docs/scaling/yeet_env/README.md),
[`docs/experiments/agpt/sunspot/20260415-benchmark-n2.md`](../../../docs/experiments/agpt/sunspot/20260415-benchmark-n2.md),
[`docs/experiments/lr-finder/README.md`](../../../docs/experiments/lr-finder/README.md).
