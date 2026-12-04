# Umbrella on the merged `ezpz` tree (2026-12-04)

Goal: run the next AuroraGPT production umbrella from one merged-tree SHA
instead of three pinned worktrees (`dc6c150` for 20B-512 and the `step-3000`
fork, `151f305` for 20B-256 and 2B, `e106d3aac` for 4B/10B), and show on a
small allocation that every seat resumes its latest production checkpoint on
that tree. No production job is submitted or changed here. Umbrella `9155162`
stays queued on `umbrella-20261130.pbs`.

Status: in progress. Sections are appended as results come in.

## 1. Latest persisted checkpoints (read-only, 2026-12-04)

Heads under `torchtitan-ezpz/outputs/checkpoints/` (newest `step-*` with
`.metadata`; `ls` + `stat` on the Aurora login node):

| seat | dir | head | `.metadata` mtime | shard files | size |
|---|---|---|---|---:|---:|
| 0 20B-512 | `agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000-fixedpos` | `step-12000` | 2026-12-02 17:17 | 3072 | -- |
| 1 20B-256 | `agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos` | `step-24300` | 2026-12-02 21:18 | 3072 | 239 GB |
| 2 2B | `agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200-REAL-fixedpos` | `step-45900` | 2026-12-02 21:41 | 6144 | 24 GB |
| 3 4B v2 | `agpt-v2-4b-4k-olmo-mix-n512-20261109` | `step-43500` | 2026-12-02 04:31 | 6144 | 54 GB |
| 4 10B v2 | `agpt-v2-10b-4k-olmo-mix-n512-20261111` | `step-27100` | 2026-12-02 23:23 | 6144 | 108 GB |
| 5 20B fork from `step-3000` | `agpt-20b-sophiag-olmo-mix-1124-n256-gbs12288-from3000-fixedpos` | `step-4000` | 2026-12-02 18:06 | 3072 | -- |

All six heads were written by umbrella `9146603` on the pinned trees in
`umbrella-20261130.pbs`: seats 0 and 5 by `dc6c150`, seats 1 and 2 by
`151f305`, seats 3 and 4 by `e106d3aac`. The 20B checkpoints are 12 bytes per
parameter (fp32 weights + SophiaG `exp_avg` + `hessian`), 239 GB for ~19.9B
params; the 4B/10B ones are fp32 weights + AdamW `exp_avg` + `exp_avg_sq`.
