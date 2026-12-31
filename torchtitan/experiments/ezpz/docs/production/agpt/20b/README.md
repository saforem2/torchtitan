# Production Training — agpt 20B

> Last updated: 2026-12-31 (v2 20B seats in `9238740` made 280 / 507 steps then hung in a oneCCL collective until the walltime kill; resubmit `9295826` queued with `RUN_TAG=20261231`; [write-up](../../../experiments/agpt/aurora/2026-12-31-umbrella-9238740-and-resubmit-9295826.md))
>
> **2026-12-31 — v2 fresh-init 20B seats did not train.** In `9238740`, seats 5/6 (`agpt_v2_20b_4k_olmo_mix`, 256N, GBS 6144, `LR=5e-5`, `RUN_TAG=20261219`) reached `step-280` (loss 6.446) and `step-507` (loss 5.676) in ~24h — roughly 27-29 s/step (~25x slower than 2B/10B). Not slow-but-progressing: both seats hung in a oneCCL collective after their last step line (02:03 / 04:17 local) and never emitted another; the logs are full of `PMPI_Wait` stack dumps until PBS killed the job. Same signature as the 2026-11-17 oneCCL hang. Not root-caused. Resubmit `9295826` does not address this; treat the 20B seats as unproven.

> **2026-12-03: all three 20B seats idle after umbrella `9146603` (Dec 1-3, 24h
> walltime); relaunch `9155162` queued** ([journal](../../../journal.md) 2026-12-03,
> [production README](../../README.md#umbrella-chronology-nov-dec-2026)):
>
> | Chain | Resumable head | Logged tip / loss | Tokens at head | Nodes |
> |---|---|---|---|---|
> | [20B 256N](n256/README.md) | `step-24300` (fixedpos) | 24,393 / 2.388 | 1.223T (26.2%) | 256N, GBS 6144 |
> | [20B 512N](n512/README.md) | `step-12000` (fixedpos) | 12,075 / 2.418 | 1.208T (25.8%) | 256N since `9107532`, GBS 12288 |
> | 20B fork from `step-3000` | `step-4000` | not recorded | 0.403T | 256N, GBS 12288 |
>
> Tokens = step x GBS x 8192 over 4.674T. Losses: the 2026-12-03
> [metrics store](../../metrics/README.md) tips.
>
> **2026-11-30 (history): both 20B chains trained in umbrella [`9143762`](../../2026-11-30-umbrella-9143762.md)**,
> each on 256N, plus a third 20B seat forked from the 512N chain's `step-3000`.
> PBS ended it at 16:58 UTC (`Exit_status=-14`) when node `x4405c7s1b0n0` in seat 2's slice went down. Next: umbrella `9144388` (queued, same seats). Heads at the end of `9143762`:
>
> | Chain | Resumable head | Tokens | Job | State |
> |---|---|---|---|---|
> | [20B 256N](n256/README.md) | `step-22800` (fixedpos) | 1,147.6B (24.6%) | `9143762` seat 1, 260 nodes | ended at 22,807, loss 2.406. New finite `step-22800`; the old NaN one stays quarantined |
> | [20B 512N](n512/README.md) | `step-11400` (fixedpos) | 1,147.6B (24.6%) | `9143762` seat 0, 260 nodes | ended at 11,465, loss 2.435; no new save |
> | 20B fork from `step-3000` | `step-3400` | -- | `9143762` seat 5, 260 nodes | ended at 3,451, loss 2.646 (3 attempts); no new save |
>
> Previous umbrellas: [`9146603`](../../README.md#umbrella-9146603-2026-12-01---2026-12-03-2346n-24h-walltime) (Dec 1-3),
> [`9144388`](../../2026-12-01-umbrella-9144388.md) (Nov 30-Dec 1),
> [`9107532`](../../2026-11-22-umbrella-9107532.md) (Nov 22-23),
> [`9094039`](../../2026-11-16-umbrella-9094039.md) (Nov 16-17).
>
> Since the September snapshot: umbrella `8938159` (Oct 18-19) took the 256N to
> `step-20900` and sent the 512N NaN from step 11,101. Both chains moved to
> `-fixedpos` forks that restore the data position (PR #66,
> [resume-position analysis](../../../guides/blendcorpus-resume-position.md)),
> which put the 512N back at `step-10800`. Umbrella `9053470` (Nov 9-11) then
> took the 256N to `step-21100` and logged the 512N 10,801 -> 10,882 without a
> new checkpoint ([write-up](../../2026-11-11-umbrella-2088n.md)).
>
> Current v2 production runs on `--training.dtype=float32`.
> Historical v1 (bf16-tainted) runs are archived at
> [`../historical/v1-bf16/`](../historical/v1-bf16/README.md) along
> with the diagnosis link.

## 20B chains overlaid

![all 20B trajectories](../../figures/production_20b_training.svg)

Every 20B trajectory (TT v2 256N + TT v2 512N sync) overlaid on shared
axes vs tokens consumed. Three panels: training loss / TPS-per-GPU /
MFU. Refreshed via `python3 -m
torchtitan.experiments.ezpz.utils.plot_production_combined`.

For the cross-model view (2B + 20B together) with per-token efficiency
comparison, see [`../README.md`](../README.md).

## 🏁 Headline (2026-07-24, historical -- step counts below are as of that date)

**20B 512N chain beats 2B 256N async on every benchmark per token.**
Advanced to step **6,050** / ~609.0B tokens (13.0%) after the native
auto-retry relaunch (8638793 + 8638795) broke the long sync-chain stall on
2026-07-05..07 (was stuck at step-4,400 since 2026-05-29). The eval headline
below is the step-100 → step-4,400 window (35+ ckpts); the modern-eval
ladder (mmlu/gsm8k/arc_challenge) was backfilled across the full chain on 2026-07-24:

- ARC-Easy `acc` 0.463 → **0.664** (+20pp)
- HellaSwag `acc_norm` 0.296 → **0.635** (+34pp)
- ARC-C `acc_norm` 0.224 → **0.380** (+16pp)
- Winogrande `acc` 0.493 → **0.586** (+9pp)

Monotonic lift across 35+ consecutive ckpts. See
[`evals/agpt/20b/`](../../../evals/agpt/20b/README.md) for the full
per-task table.

## Snapshot

| Trajectory | Status | Cumulative steps | Loss | Tokens |
|------------|--------|-----------------:|-----:|-------:|
| [**v2 512N**](n512/README.md) (`constlr-from9000-fixedpos` fork) | **Idle since 2026-12-14** (umbrella `9176668` walltime). Runs on 256N since `9107532`. | **13,300** (disk, 2026-12-17) | **2.3873** (step 13,314) | **1.339T (28.6%)** |
| [v2 256N](n256/README.md) (`fixedpos`) | **Idle since 2026-12-14** (umbrella `9176668` walltime). Per-token comparator to the 512N chain. | **26,800** (disk, 2026-12-17) | **2.3643** (step 26,899) | **1.349T (28.9%)** |
| [v2 1024N](n1024/README.md) | First attempt 8463183 crashed at startup (SIGSEGV at 12,288 ranks); not retried | — | — | — |

**Canonical 512N chain (sync-mode)**: 8505258 (🏁 sync-mode
breakthrough, +6) → 8505259 (+6) → 8507197 (+6) → 8507200 (+6,
walltime, ended step 3,270) → 8508214 (walltime, +5 ckpts, ended step
3,806) → [**8509393**](n512/README.md#log-8509393) (walltime exit
2026-05-29 12:01, +6 ckpts, ended step 4,400). Then: 8513546 / 8514610
(retries, no new ckpts), 8516701 (PBS killed mid-save → empty
`step-4500/` placeholder), 8521624 / 8521625 (trained in-RAM past
4,400 but blocked by stale placeholder), placeholder
renamed `.bak-empty-20260606-170503/` on 2026-06-06 to unblock resume,
cont (8521628) Q, cont (8521632) H. From 2026-07 on the chain moved to
native auto-retry and then to the ~2,098N umbrellas; see
[n512/](n512/README.md) and the [dispatch log](../../dispatch-log.md).

## Per-trajectory detail

- [n512/](n512/README.md) -- **current v2 512N constant-LR fixedpos fork** (idle since
  2026-12-03; persisted step 12,000)
- [n256/](n256/README.md) -- v2 256N fixedpos (idle since 2026-12-03; persisted
  step 24,300, last logged loss 2.388)
- [n1024/](n1024/README.md) — v2 1024N (8463183 crashed at startup,
  std::bad_alloc / SIGSEGV — needs 768N/896N bracket before retry)

## Eval scores

See [`docs/evals/agpt/20b/`](../../../evals/agpt/20b/README.md) for the
current 20B lm-eval tables and the **🏁 headline** finding above. The latest
production-tail backfills finished successfully on 2026-09-21 at **step
16,000** for 256N (`8846651`) and **step 10,900** for the 512N constant-LR
fork (`8846649`). Their HellaSwag `acc_norm` scores are 0.6809 and 0.6804;
ARC-Easy `acc` is 0.7054 and 0.6965, respectively. The eval page records all
seven tasks and keeps the new 25-shot ARC-Challenge values separate from the
0-shot trajectory curves.
