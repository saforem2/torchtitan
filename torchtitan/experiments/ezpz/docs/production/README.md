# Production Training Runs — Aurora

> **Living document** — updated as jobs complete and new runs are submitted.
> Run `scripts/refresh_all.sh` to regenerate the tables/charts below from
> disk + W&B.
>
> Last updated: 2026-12-03. Heads/losses below are from the 2026-12-03 metrics re-export plus on-disk checkpoint inspection that day; the `2026-11-19` per-chain job table further down is kept as history.

> [!IMPORTANT]
> **2026-12-03 status, verified against logs and `qstat` that day:**
> - `ezpz` merged upstream sync PRs #125 (`71be5f9f4`) and #126 (`39474cff7`) on 2026-12-03.
> - Umbrella `9146603` (2346N, `large`, 24h) finished at walltime. Latest valid steps: 20B-512 `12000`, 20B-256 `24300`, 2B `45900`, 20B step-3000 fork `4000`, 4B `43500`, 10B `27100`. Losses were in the 2.38-2.68 band. The 4B seat died repeatedly on CXI/`cxi0` I/O errors (`OFI poll failed` / rank aborts), not a training divergence; its last valid checkpoint is `step-43500`.
> - Two cut-off checkpoint dirs were quarantined, not resumed: 4B `step-43522` and 10B `step-27173` (both empty, no `.metadata`).
> - Umbrella relaunch `9155162` (2346N, `large`) is queued behind the `large` queue; resume position is taken from each checkpoint's stored `consumed_samples`, not the stale `RESUME_SAMPLES_*` constants.
> - Smoke at the merged tree `b830fc453`/`09c1caea0`: **Sunspot** 2N matrix `12486354` all six rows `VERDICT: ok`, `max_abs_diff=0`, resume bit-exact; 8N 20B `12486357` also `VERDICT: ok` (exit 0). **Polaris** `7911685` (2B, `debug` queue) `VERDICT: ok`, resume bit-exact. **Aurora** `9155212`: 2B ok, TP2/MoE-EP exited `rc=137` after training completed (resume comparison still bit-exact). **Aurora** `9155226`: 4B resume leg crashed in torch.compile (`OSError: [Errno 9] Bad file descriptor`, rank killed), 10B resume is **not bit-exact** (`max_abs_diff=0.21546`, `RESUME_MISMATCH`) though losses are close (`10.33390` vs `10.54936`); CP2 ok. Treat the 4B/10B rows as unproven on Aurora, not as passing. Polaris TP2 `7911713` (`debug-scaling`) finished `VERDICT: ok` (`max_abs_diff=0`); Polaris CP2 `7911714`, MoE-EP `7911715`, 4B `7911951` and the 10B row remain queued/blocked (`preemptable` capacity; `debug-scaling` admits one queued job per user). Sirius remained unreachable from Aurora, Sunspot, and mbph.
> - Smoke at the merged tree `b830fc453`/`09c1caea0`: **Sunspot** 2N matrix `12486354` all six rows `VERDICT: ok`, `max_abs_diff=0`, resume bit-exact; 8N 20B `12486357` also `VERDICT: ok` (exit 0). **Polaris** `7911685` (2B, `debug` queue) `VERDICT: ok`, resume bit-exact. Polaris CP2 `7911714` and MoE-EP `7911715` finished 2026-12-04 with `VERDICT: ok`, resume bit-exact (`max_abs_diff=0`). **Aurora** `9155212`: 2B ok, TP2/MoE-EP exited `rc=137` after training completed (resume comparison still bit-exact). **Aurora** `9155226`: 4B resume leg crashed in torch.compile (`OSError: [Errno 9] Bad file descriptor`, rank killed), 10B resume is **not bit-exact** (`max_abs_diff=0.21546`, `RESUME_MISMATCH`) though losses are close (`10.33390` vs `10.54936`); CP2 ok. Treat the 4B/10B rows as unproven on Aurora, not as passing. Polaris TP2 `7911713` (`debug-scaling`) finished `VERDICT: ok` (`max_abs_diff=0`); Polaris CP2 `7911714`, MoE-EP `7911715`, 4B `7911951` and the 10B row remain queued/blocked (`preemptable` capacity; `debug-scaling` admits one queued job per user). Sirius remained unreachable from Aurora, Sunspot, and mbph.
> - The metrics store was re-exported 2026-12-03T14:51Z (`manifest.json` `exported_at`): 16 chains, 331,509 rows. The tables and rosters below were re-derived from that export and Aurora checkpoint heads on 2026-12-03. The charts were regenerated the same day by `refresh_all.sh` on Aurora (2026-12-03 ~15:11 UTC): all `production_*`, `tokens_vs_time_*`, `training_diagnostics_*` and `all_production_training.*` figures now reflect the re-exported store. Four plotters had no local source and were left at their committed figures: SFT/MDS loss curves, 20B eval overview, and GRPO ceiling (they need cluster-side data).

> **Polaris (A100) production** is tracked separately (different hardware,
> `dolma` dataset, `72xxxxx` job IDs): see
> [**production/polaris/README.md**](polaris/README.md). This page is
> Aurora/Sunspot (Intel XPU) only.

> [!NOTE]
> **The per-step metrics behind these tables and charts are stored locally:**
> [**production/metrics/**](metrics/README.md). Committed summaries (all
> `.o`-recovered rows plus a ~2,000-point backbone per chain) read offline with
> no W&B credentials; the full-fidelity store lives on flare outside git.
> Regenerated 2026-12-03 (`exported_at` 2026-12-03T14:51Z): 16 chains, 16,857
rows for 20B-256 (tip 24,393), 11,410 for 20B-512 (tip 12,075). Regenerate with
`utils/export_ground_truth.py` **on Aurora** -- the `.o`-log fallbacks exist
only there.

> [!NOTE]
> **Post-training (SFT + RL) for the 2B model has its own status page:**
> [**POST-TRAINING-2B.md**](POST-TRAINING-2B.md). This page covers
> *pre-training* trajectories. Headline from that page: accuracy lives in SFT
> **structure** (two-stage 0.205 GSM8K-CoT vs 0.02-0.065 for every single-stage
> rebuild); GRPO perfects format but moved accuracy only 0.205 -> 0.215 (noise).

**Jump to:** [Umbrella 9146603 (Dec 2026)](#umbrella-9146603-2026-12-01---2026-12-03-2346n-24h-walltime) ·
[Status at a glance](#status-at-a-glance) · [Active runs](#active-runs) · [Known issues](#known-issues) ·
[Overview](#overview)

## Umbrella `9146603` (2026-12-01 -> 2026-12-03, 2346N, 24h, walltime)

Six seats, all `-r y` with tolerate_node_failures=all. Every trainer was resumed from the
last checkpoint dir containing `.metadata`, never from a partially-written one
(`step-43522` / `step-27173`, which lacked `.metadata`, were quarantined at
`outputs/checkpoints-quarantine-20261203/`).

| Seat | Chain | End state | Head (`.metadata` on disk) | Loss at head |
|---|---|---|---|---|
| 0 | 20B `n512-gbs12288-constlr-from9000-fixedpos` | walltime | `step-12000` | 2.418 (step 12,075) |
| 1 | 20B `n256-gbs6144-fixedpos` | walltime | `step-24300` | 2.388 (step 24,393) |
| 2 | 2B `REAL-fixedpos` | walltime | `step-45900` | 2.683 (step 45,953) |
| 3 | 4B v2 512N | seat died (CXI/OFI `cxi0` I/O errors, rank 6132 aborted; retries 2-4 crashed in `torch.compile`/DCP load) | `step-43500` | 2.496 (step 43,500, per W&B; `step-43522` is an empty quarantined dir) |
| 4 | 10B v2 512N | walltime | `step-27100` | 2.455 (step 27,173) |
| 5 | 20B `from3000` fork | walltime | (fork seed) | n/a |

The 4B seat's deaths were node/interconnect failures, not numerics; the seat was
restarted 3 times and never got past startup. The 2B/4B/10B losses above are
the last W&B-logged steps, not necessarily the checkpoint head.

Relaunch as umbrella `9155162` (2346N, `large`) was submitted 2026-12-03T05:25Z
and is **queued** behind the `large` queue (`Not enough free nodes available` as of
2026-12-03 ~14:00Z). Resume order per seat is from each dir's `.metadata`, not the
stale `RESUME_SAMPLES_*` constants in the pbs script.

## Prior — per-chain jobs after umbrella `9094039` (2026-11-19)

Umbrella `9094039` hit its 24h walltime on 2026-11-17 18:15 UTC. The per-chain
512N/256N continuations started 2026-11-18 20:10-20:37 UTC; three ran to the
12h walltime, the 10B ended after 3h32m, and the 2B is still queued. They moved
the chains very little:

| Chain | Job | Exit | Head (`.metadata`) | What happened |
|---|---|---|---|---|
| 20B 256N | `9092662` | walltime (`-29`) | `step-22800` | trained; attempt 1 stopped by the idle watchdog after step 22723 (`rc=124`); attempt 2 reached 22863 and saved `step-22800` |
| 20B 512N | `9093715` | walltime (`-29`) | `step-10800` | 5 attempts, each `signal 11` in `dcp_save` writing `step-10810` |
| 4B v2 512N | `9091877` | walltime (`-29`) | `step-20700` | 10 attempts, no training step logged: all stalled loading `step-20700`; 6 hit the idle watchdog (`rc=124`, ~5000 s), 3 ended `rc=143` (~2600 s), the 10th was cut by walltime |
| 10B v2 512N | `9091888` | `-14` after 3h32m | `step-4900` | 5 attempts, no training step: hung loading `step-4900` (`rc=124`/`127`/`143`) |
| 2B 512N fork | `9101108` | queued | `step-42200` | `-REAL-fixedpos` chain; validator off |

The 4B and 10B reload stall now reproduces with the chain running alone, so
it is not only contention between concurrent 6144-rank loads. Logs:
`torchtitan-ezpz/logs/multi-autoretry-<job>/`.

### Umbrella `9094039` (2026-11-16, 2346N, 24h)

Started 2026-11-16 18:12 UTC with five seats. As of 2026-11-17 03:40 UTC:
20B-256 at `step-22000`, 2B const-LR fork at `step-40700`, 4B at `step-11700`.
The 20B-512 trains but its `step-10900` save segfaults ~40 min in every time
(head stays `step-10800`); it is left looping. The 10B was stopped after three
checkpoint reloads hit the 60-min idle watchdog. See the
[umbrella write-up](2026-11-16-umbrella-9094039.md).

> [!IMPORTANT]
> **Historical dispatch snapshot — 2026-09-21.** Umbrella `8828612` used its full 12-hour
> allocation on 2,098 nodes and finished at walltime (`Exit_status=-29`) on
> 2026-09-20. Its verified 20B-256 seat advanced from step 15,201 through
> 16,035. Continuation `8834528` is queued for the next allocation; it has not
> started and has no trainer logs yet.
>
> Latest verified dispatch evidence: `8828612` ran from 2026-09-19 22:48 UTC
> for 12:00:23. The scheduler's finished state records termination, while the
> trainer log independently establishes the 20B-256 progress above.
>
> **What happened to the 08-26 stall.** The `8784460` scheduling problem this
> callout used to describe resolved itself: a later submission (`8828611`)
> scheduled normally once the machine drained. The chain did sit idle a long
> time -- no checkpoint advanced between 2026-09-13 and 2026-09-17, 93 hours,
> because a 2,098-node request cannot place on a full machine (9,976 nodes
> job-exclusive at the low point). That is capacity, not a queue defect, and
> the drafted ALCF ticket was never sent.
>
> The tables below describe each chain's last *persisted* state and are
> **behind the live numbers above**. A "Trend" cell describing an advance
> refers to the job that made it.

## Previous — 2026-11-11 per-seat jobs

They ran 2026-11-14..15 after the outage: `9076330` (20B-512) died four times
in the `step-10900` save; `9076346` (20B-256) went 21101 -> 21750 (`step-21700`); `9076358`
(4B) went 2601 -> 8989 (`step-8900`); `9076371` (10B, 512N) went 1 -> 5000
(`step-4900`). See [journal 2026-11-15](../journal.md).

2088N umbrella `9053470` ran 4h26m, then PBS killed it when one 10B node hit a
GPU fatal error. Saved: 20B-256 `step-21100`, 4B `step-2600`; 20B-512 still at
`step-10800`; 10B at 768N never trained (step-1 loss 17788+). Resubmitted as
one PBS job per seat: `9076330` (20B-512), `9076346` (20B-256), `9076358` (4B),
`9076371` (10B, now 512N). See the
[umbrella post-mortem and resubmission](2026-11-11-umbrella-2088n.md).

Before that, umbrella `8938159` (Oct 18-19) took the 20B-256 to `step-20900` and
sent the 20B-512 NaN from step 11,101. Both 20B chains now resume from
`-fixedpos` forks that restore the BlendCorpus data position (PR #66,
[resume-position analysis](../guides/blendcorpus-resume-position.md)); the
20B-512's head moved back to `step-10800` as a result. Per-chain detail:
[20B 512N](agpt/20b/n512/README.md), [20B 256N](agpt/20b/n256/README.md).

## Restart gate — 2026-10-29

Monday umbrella `8951415` failed before training. The corrected two-seat 20B
restart is blocked by terminal canary failures: **8984401** exposed the reduced
smoke horizon; **8984481** segfaulted at native XPU communicator initialization
before testing the corrected horizon. A narrow communication control is next. Canonical checkpoint heads remain 11100 (larger-batch lineage)
and 20900 (smaller batch); the planned larger-batch seed is the previously
selected rollback 10800. Superseded: umbrella `9053470` (2026-11-09), the
per-seat jobs (2026-11-14) and umbrella `9094039` (2026-11-16) ran after it. See the [verified incident, frozen inputs and acceptance gates](2026-10-29-20b-restart.md).

## Status at a glance

### Pre-training

One row per trajectory; `% target` is against the 4.67T olmo-mix budget.
Heads are the metrics-store tip as of the 2026-12-03 re-export; disk heads
match (checkpoint saves persist `.metadata`). All loss values are the
store's last sampled `loss_metrics/global_avg_loss`; `4b_v2_512`'s 4b step
43522 row is a logged 0.000276 (the 945 steps 41,101-43,522 came from the
9146603 console-log fallback) and should be read as a resuming-leg artifact,
not a converged model.

| Trajectory | State | Persisted step | Loss | % target | Notes |
|------------|-------|---------------:|-----:|---------:|-------|
| [**2B 256N**](agpt/2b/n256/README.md) async | **COMPLETE** ✅ | **92,859** | 2.652 | **100.0%** | Finished 2026-06-29 (umbrella 8558531). Chain done; stage-2 continues below. |
| [2B 512N](agpt/2b/n512/README.md) sync | **COMPLETE** | 46,429 | **2.687** | **100.0%** | Finished 2026-08-13 19:11 UTC (umbrella 8744247 t0). Full 4.674T budget. |
| [20B 256N](agpt/20b/n256/README.md) | **idle** (walltime 9146603) | **24,400** (ckpt `step-24300`) | 2.388 | 26.3% (1.228T) | Umbrella 9094039 seat 1 spent 2026-11; 9146603 reached 24,393 (loss 2.388). Queued-not-running since 12-03. |
| [20B 512N](agpt/20b/n512/README.md) | **idle** (walltime 9146603) | **12,075** (ckpt `step-12000`) | 2.418 | 26.0% (1.216T) | `fixedpos` fork. `step-10900` DCP-save segfault is worked around by the fork (resume from `step-10800`); `9146603` ended at 12,075 (loss 2.418). |
| [2B 512N `-REAL-fixedpos` fork](agpt/2b/n512/README.md) | **idle** (walltime 9146603) | **45,953** | 2.683 | n/a (fork) | Branched from step-39,900 after the `-REAL` NaN; 45,953 reached under `9146603` seat 2. |
| [2B 512N `from9200` fork](agpt/2b/n512/README.md) | **idle** | **38,363** | 2.693 | n/a (fork) | Constant-LR branch at LR 2.28e-5. |
| [agpt 4B, OLMo-3, 4K](agpt/4b/README.md) | **idle** (9146603 seat 3) | **43,522** (ckpt `step-43500`) | see note | 23.5% (1.095T) | `9146603` wrote `step-43522` (empty, quarantined); loader resumed from `step-43500`. Resume row's logged loss 0.000276 is not meaningful. |
| [agpt 10B, OLMo-3, 4K](agpt/10b/README.md) | **idle** (walltime 9146603) | **27,173** (ckpt `step-27100`) | 2.455 | 14.6% (0.684T) | `step-27173` empty dir quarantined; resumes from `step-27100`. |
| [**80B**](agpt/80b/README.md) | **blocked** (dp wall) | — | nan | — | 🔴 optimizer-independent grad-path overflow at dp>~186; not a SophiaG bug |
| [2B 512N stage-2 dolmino](cpt/README.md) | **idle** since 08-26 | **22,384**[^head] | 2.481 | 94.3% of 2.39T stage-2 | Seeded from 2B-512 `step-46429`. |
| [2B 256N stage-2 dolmino](cpt/README.md) | **idle** since 08-26 | **28,032** | 2.469 | n/a | Seeded from 2B-256 `step-92859`. |

### Post-training stages (CPT / SFT / RL)

Continued-pretraining, supervised fine-tuning, and RL-GRPO runs that build ON
a pre-trained base. No `% target` (they don't consume the 4.67T budget); each
has its own token/step goal in the linked page.

| Stage | Model | Data / recipe | Status | Progress | Notes |
|-------|-------|---------------|--------|----------|-------|
| CPT | 2b-256n (plateaued) | [olmo×dolmino sweep](cpt/README.md) | **pilot complete** ✅ | step 5,960, loss **2.49** | 🟢 dolmino CPT beats olmo plateau (2.49 vs 2.80); more dolmino = lower loss |
| SFT | [2b-mds](sft/agpt/2b-mds/tulu_math_uc_mix/README.md) | tulu_math_uc_mix (metamathqa-swap, ~4.5B tok) | **complete** ✅ | 729 steps, loss **0.77** | 🏁 the reused SFT deliverable (checkpoint-729-hf); input to GRPO |
| SFT | [2b-mds](sft/agpt/2b-mds/tulu_math_uc_mix_full/README.md) | tulu_math_uc_mix_full (FULL OpenMathInstruct-2, ~54B tok) | **complete** ✅ | **deliverable=ckpt-900** (8672 overfit) | 🏁 8672 reached epoch 1.0 but forgot (base-LM->chance, IFEval flat); ckpt-900 = IFEval 0.253 >= metamathqa + base-LM intact + GRPO 0.31->0.74 |
| SFT | **2b-mds B2v2** | [ckpt-900 → gsm8k-r1cot 3/6ep](sft/README.md) ([POST-TRAINING-2B](POST-TRAINING-2B.md#b2v2----stronger-stage-2-sft-on-ckpt-900-2026-11-04), [journal](../journal.md)) | **complete, eval 0.09/0.105 vs B2 0.205 — worse** | 6/12 steps, loss 0.8069, acc 0.8198 | 🔴 2N Sunspot 12482423/12482485 Exit 0; eval 12482572/73 (frameworks 2026.1.0 vLLM 0.26 XPU) 0.09 (0.86/416) / 0.105 (0.91/378) — more narrow epochs hurt, same as B3/B4 |
| CPT | 2b-mds (`gs138650/step-0`) | 60% FineWeb-Edu / 40% open-web-math, `cpt_fineweb_edu_4n.sh` (`agpt_2b_mds_mix_owm_edu_6040`, Grain, `PPN=8 GBS=64 seq=8192`) | **running** (`12484193`, Sunspot 4N, 12h chain) | step **143,200** / 190,734 (75.1% of 100B), 2026-11-17 03:45 UTC | MFU 15.8%, tps 4,625 ([POST-TRAINING-2B](POST-TRAINING-2B.md)). The MMLU kind-shift lever: SmolLM2 reached 33.6% at 38B tokens; olmo-mix is 94.8% DCLM |
| SFT | 2b-mds distill mix | 50% OpenThoughts-114k-decontam + 50% gsm8k-r1cot, `_pretokenize_distill_cot_mix_1n.sh` | **pretokenized** (`12483443`) | 91,481 rows -> 36,934 packed seqs @8192 (3.4G) | Feeds `sft_distill_cot_4n.sh`; broad SFT waits for the CPT 50k checkpoint |
| RL | B2 ckpt-93 (0.205) | `rl_grpo_b2_2n.sh`: GRPO, `gs=8 lr=5e-6`, 100 steps, Monarch + TorchStore + XPU vLLM ([monarch.md](rl/monarch.md)) | **launched 2026-11-11** (`12483252`, 3 nodes) | no result recorded | Same pattern as the validated `12479177` (40/40, exit 0) |
| SFT | [2b-v2-256n](sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) | tulu_math_uc_mix | **blocked** | — | 🔴 v2-base 384-rank oneCCL scale crash at 32N |
| RL | B2 ckpt-93 (0.205) | Monarch+XPU GRPO — [monarch.md](rl/monarch.md), [journal](../journal.md) | **Sunspot validated** ✅ | 40/40 v0-3, 4 pushes/pulls, 3 finite grads | 🟢 job 12479177 auto→Gloo Exit 0 (Sunspot 2-host); Aurora `prod` gate still required |
| RL | 2b-mds-sft-729 | [sum_digits arithmetic (GRPO)](rl/grpo/aurora2b/sft_arithmetic/README.md) | **complete** ✅ | 1000 steps, acc **0.76** | 🏁 8N GRPO on the SFT'd model; 8× over baseline |
> Full SFT index: [production/sft/README.md](sft/README.md) · GRPO index:
> [production/rl/grpo/README.md](rl/grpo/README.md) · CPT: [production/cpt/README.md](cpt/README.md).

[^head]: Chain positions audited on disk 2026-12-03 (checkpoint dirs and
    `.metadata` on Aurora): 20B-256 `step-24300`, 20B-512 `step-12000`,
    2B-512-REAL-fixedpos `step-45900`, fork `from9200` is at `step-38300` on
    disk but its logged tip is 38,363, 4B `step-43500` (`step-43522` empty,
    quarantined), 10B `step-27100` (`step-27173` empty, quarantined). The
    metrics store was re-exported 2026-12-03 14:51 UTC (16 chains, 331,509
    rows). Earlier exports: 2026-08-17 (store stopped at 10,380/9,694),
    2026-11-17 04:11 UTC (14 chains).
    The [dispatch log](dispatch-log.md) records higher *logged* steps for the
    20B chains (`8764675`: 20B-512 to 10,699, 20B-256 to 11,800) -- logged is
    not persisted, checkpoints save on an interval, and the log's own reading
    rules say to take the resumable head from disk. Losses are the tips of the
    committed [metrics store](metrics/README.md) (as exported 2026-12-03), whose
    tips for the live chains are 24,393 / 12,075 / 38,363 / 45,953.
    Seat-to-chain attribution for `8773440` is by node count plus the seat's
    reported loss: its two 2B-512 seats logged 0 and 504 steps, and the 504
    seat's 2.74535 matches the constlr tip. Its 2B-256 seat (+782 steps,
    2.56449 -> 2.54807) is **not** attributed to a row here -- the canonical
    2B-256 chain finished at 4.674T and loss 2.652, so that seat is something
    else. Per-seat detail: [dispatch log](dispatch-log.md).

<details>
<summary><strong>Queue starvation</strong> -- the recurring blocker; now <code>8784460</code> at 101h+ eligible (details)</summary>

> **Current instance (2026-08-30).** `8784460`, the 2,098-node umbrella that
> owns every chain above, has been `Q` since 2026-08-26 13:22 UTC with 101h+
> eligible time and `score_boost = 0`. Ruled out locally: reservations total
> 134 nodes, `AuroraGPT` has +1.27M node-hours, `large` allows `max_queued=10`
> against our 2, 2,098 is inside the queue's 2000-10624 range, `Hold_Types=n`,
> and the `depend` is our own chain successor. A *larger* job (`8791192`,
> 2,304 nodes, another project) with the same zero boost and 22 minutes
> eligible started ahead of it on 08-29. Ticket drafted, **not sent**:
> [`ops/alcf-ticket-8784460-not-scheduling-20260830.md`](../ops/alcf-ticket-8784460-not-scheduling-20260830.md).
>
> **Earlier instance (June 2026).** Both 512N chains sat ~20 days in `small`
> on pure node contention, not a hold or bad request -- and re-submitting
> would have *reset* their accrued priority. That lesson applies again here:
> re-`qsub` is what cost this pair its score boost.
> Full diagnosis + data: [queue-wait-analysis.md](queue-wait-analysis.md).

</details>

<details>
<summary><strong>80B: the 2026-07-06 SophiaG-NaN analysis</strong> — SUPERSEDED by the dp-wall finding (kept for the LR-finder data)</summary>

> [!WARNING]
> This block predates the current reading. The 80B blocker is now understood as
> an **optimizer-independent grad-path overflow at `dp > ~186`**, not a SophiaG
> Hessian bug -- see the `80B` row in the glance table. The "TEAM DECISION OPEN:
> SophiaG vs mano" below is therefore answered differently than it poses: the
> choice of optimizer is not what unblocks 80B. The LR-finder numbers and the
> job history remain accurate.

> The 512N head (8574385) finally placed and ran a full 12h window (2026-07-03),
> but **diverged to NaN at step 14** (SophiaG LR=1e-6, warmup=4650, constant):
> grad_norm -> inf while loss was flat (LR ~3e-9 mid-warmup), then NaN for the
> rest of 12h (~6,100 node-h wasted). A **long warmup (already 4650) and
> grad-clip (already max_norm=1.0) do NOT fix it** -- the overflow is inside
> SophiaG's Hessian term at dim=9216, not the update magnitude. This matches the
> [80B convergence run](../experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md)
> (all 3 optimizers NaN at constant finder LRs). **Next: mano @ LR=1e-6** (below
> its step-5-death 3e-6), being **probed at 32N/GBS=6144 first** (job 8647404)
> before any 512N relaunch. Full analysis:
> [20260703-80b-512n-sophiag-nan.md](../experiments/agpt/aurora/20260703-80b-512n-sophiag-nan.md).
> (Earlier: the 2048N bracket SIGSEGV'd in set_determinism at 24,864 ranks --
> the init-crash ceiling; 1024N untested.) The old AdamW step-2 NaN was a
> production-batch LR problem (LR-finder: AdamW NaN-cliff at GBS=6144; mano ~3e-6
> / sophiag ~1e-6 clean). TEAM DECISION OPEN: SophiaG vs mano. Full plan +
> launch log:
> [20260628-80b-sophiag-constant-lr-512-1024-2048.md](../experiments/agpt/aurora/20260628-80b-sophiag-constant-lr-512-1024-2048.md);
> LR-finder: [lr-finder/agpt/80b](../experiments/lr-finder/agpt/80b/README.md).

</details>

## All production trajectories — overlay vs tokens

All canonical chains overlaid on shared axes (Loss / TPS-per-GPU / MFU)
against tokens consumed (loss y-axis cropped to the post-warmup band).
Direct cross-GBS comparison.

![All-production training overlay](figures/all_production_training.svg)

Companion eval-side chart (HellaSwag / ARC / Winogrande vs tokens):
[`../evals/figures/all_production_evals.svg`](../evals/figures/all_production_evals.svg).
Per-model overlays: [2B](agpt/2b/README.md) · [20B](agpt/20b/README.md).
Reproduce: `python3 -m torchtitan.experiments.ezpz.utils.plot_production_combined`.

## Active Runs

> **Nothing is running right now.** Umbrella `9146603` (2346N) hit its 24h walltime on 2026-12-03. Its relaunch, `9155162`, is queued behind the `large` queue (`Not enough free nodes available` as of 2026-12-03 14:00 UTC). `2b` and all 20B/4b/10b seats resume from their last persisted `step-*` dirs via `consumed_samples`.
>
> Aurora jobs `9156526` (2b) and `9156527` (4b) are eval runs in the `capacity` queue, not training.
>
> Polaris (`preemptable`): `7911714` (CP2), `7911715` (MoE-EP), `7911951` (4B) are queued behind per-user `queue_tags` capacity; evals `7910536`/`7910537` likewise queued. Polaris 2B (`7911685`) and TP2 (`7911713`) smokes finished OK.
> Polaris (`preemptable`): `7911714` (CP2, XPU 2-node) and `7911715` (MoE-EP) ran and finished `VERDICT: ok` (resume bit-exact, `max_abs_diff=0`) on 2026-12-04; logs at `/eagle/AuroraGPT/foremans/scratch/prod-smoke-20261203/s02-cp2.out` and `s02-moeep.out`. `7911951` (4B) and evals `7910536`/`7910537` are still queued (preemptable: `7911951` shows `Not Running: Job would conflict with reservation or top job`; the evals are waiting on exclusive nodes). Polaris 2B (`7911685`) and TP2 (`7911713`) smokes finished OK earlier.
>
> Sirius is unreachable from Aurora/Sunspot/Polaris and mbph (ProxyJump refused).

> **Failover wrapper production-validated 2026-05-23**: [`8505298`](agpt/2b/n256/README.md) (2B 8N smoke) caught a real silent hang at step 37, watchdog tripped, blind-swapped the bad node, attempt-2 recovered cleanly + persisted DCP checkpoints. **First end-to-end real-world validation of the swap-and-retry path on a true silent-hang failure.** See [incident report](../experiments/agpt/aurora/20260523-failover-silent-hang-recovery-8505298.md).

### Canonical chains (one per model)

| Model | Nodes | Persisted step | Loss | Tokens | Latest job | Status |
|-------|------:|---------------:|-----:|-------:|-----------|--------|
| 2B  | 512 | **46,429** (FINAL) | **2.687** | **4.67T** (100.0%) | — chain complete | ✅ **COMPLETE 2026-08-13.** Post-training and stage-2 seed from step-46429. |
| 20B | 512 | **12,075** | **2.418** | **1.216T** (26.0%) | `9146603` t0; `9155162` queued | ⏸️ walltime; `step-12000` on disk. |
| 80B | 512 | — (NaN'd) | nan | — | [`8574385`](agpt/80b/README.md) F | **SophiaG production config NaN'd 2026-07-03.** 512N head diverged at step-14; not a SophiaG bug. |

### 256N / forks

| Model | Nodes | Persisted step | Loss | Tokens | Latest job | Status |
|-------|------:|---------------:|-----:|-------:|-----------|--------|
| 2B  | 256 | **92,859** (persisted) | **2.652** | **4.674T** (**100.0%**) | [`8558531`](agpt/2b/n256/README.md) (cont12) | **COMPLETE.** |
| 20B | 256 | **24,393** (ckpt `step-24300`) | 2.388 | **1.228T** (26.3%) | `9146603` t1; `9155162` queued | ⏸️ walltime. |
| 20B | 3000-fork | 4,000 (per `9146603` t5) | n/a | — | `9146603` t5 | New seat from the `-from3000` fork (step-3000); see `journal.md` 2026-12-03. |
| 2B stage-2 | 256 | **28,032** | 2.469 | — | umbrella 8756070/8756957 (Aug) | Idle. |
| 2B stage-2 | 512 | **22,384** | 2.481 | 2.253T (94.3% of 2.39T) | umbrella 8756070/8756957 (Aug) | Idle. |
| 2B constlr | 512 | **38,363** (`from9200`) / **45,953** (`-REAL`) | 2.693 / 2.683 | 3.86T / 4.63T | `9146603` t2 | Idle (walltime). |

### v2 (OLMo-mix-1124, 4K seq, OLMo-3 tokenizer)

| Model | Nodes | Persisted step | Loss | Tokens | Latest job | Status |
|-------|------:|---------------:|-----:|-------:|-----------|--------|
| 4B | 512 | **43,522** (ckpt `step-43500`) | 2.496 (step 43,500) | 1.095T (23.5%) | `9146603` t3 | ⏸️ walltime. Empty `step-43522` quarantined; resume from 43,500. |
| 10B | 512 | **27,173** (ckpt `step-27100`) | 2.455 | 0.684T (14.6%) | `9146603` t4 | ⏸️ walltime. Empty `step-27173` quarantined; resume from 27,100. |

### Every dispatch (individual + umbrella)

[**dispatch-log.md**](dispatch-log.md) -- one table per umbrella showing what
each of the five trainer slots actually did, plus the individual chain jobs and
the eval jobs. The per-chain READMEs below only record jobs that advanced THEIR
chain, so umbrella slots that failed were invisible everywhere until now; the
umbrella's own `failed: N/5` banner is exit-code-based and calls a trainer that
ran for hours "failed" if it was later SIGTERM'd.

### Other jobs

<details>
<summary>Six one-off / crashed jobs from 2026-05 (1024N init crashes, gloo timeouts, the sqrt2-LR fork)</summary>

| Job ID | Date | Model | Nodes | Walltime | Status |
|--------|------|-------|------:|---------:|--------|
| [`8463182`](agpt/2b/n1024/README.md#log-8463182) | 2026-05-04 | 2B | 1024 | 12h | **Crashed @ startup (211s, std::bad_alloc)** |
| [`8463183`](agpt/20b/n1024/README.md#log-8463183) | 2026-05-04 | 20B | 1024 | 12h | **Crashed @ startup (211s, SIGSEGV)** |
| [`8463659`](agpt/20b/n256/README.md#log-8463659) | 2026-05-04 | 20B | 256 | 12h | **NODE_FAIL** after step 364 (loss 4.61); step-300 ckpt saved |
| [`8466848`](agpt/20b/n512/README.md#log-8466848) | 2026-05-07 | 20B | 512 | — | **Crashed @ startup** (`set_determinism` `std::bad_alloc`); didn't reproduce on 8479579 retry |
| [`8467141`](agpt/2b/n512/README.md#log-8467141)/[`8467142`](agpt/2b/n512/README.md#log-8467142) | 2026-05-07/11 | 2B | 512 | 12h | √2-LR fork — chain1 ran 4h, chain2 ran 1h53m; both done. Tests `LR=3.22e-5` at GBS=12,288 (separate ckpt dir `gbs12288-lr3.22e-5`) |
| [`8470102`](agpt/20b/n256/README.md#log-8470102)/[`8470103`](agpt/20b/n256/README.md#log-8470103) | 2026-05-08 | 20B | 256 | — | Both **crashed** with gloo TCP timeouts at ~3h elapsed |

</details>

### Dense (agpt) — bf16-tainted (superseded, kept for record)

See per-model READMEs (`agpt/2b/`, `agpt/20b/`, `agpt/80b/`).

### MoE

| Run | Model | Nodes | Status |
|-----|-------|------:|--------|
| [10B_2B EP=12](moe/10b_2b_sdpa_ep/) | 10B_2B_sdpa | TBD | Planned |

### 20B 512N history (May/June 2026)

<details>
<summary>How this chain got unstuck after being frozen at step-4400 for a month</summary>

Frozen at step-4400 since 05-29. Its last advance was as trainer-1 in umbrella
`8568429`, which died at init on bad node `x4410`; the legacy `failover_lib.sh`
blind-swapped the wrong nodes (the scraper cannot parse a hostname out of
`signal 11`) and exhausted its retries.

Relaunched via `submit_agpt_20b_autoretry.sh` from the pinned
`runs/agpt-20b-v2` clone, with ezpz upgraded 0.16 -> 0.21.3 for `--auto-retry`.
Resume from step-4400 was confirmed by 2N smoke `8638756`
(`Training starts at step 4401`).

`step-4500` is an empty/aborted save and is NOT resumable; step-4400 was the
last valid checkpoint. Legacy sync jobs `8521632` / `8534295` were qdel'd to
avoid a checkpoint-dir collision. Head `8638793` + continuation `8638795`
(`afterany`).

</details>

### 20B 256N history (June 2026)

<details>
<summary>Clone relocation and the step-1,100 -> 3,100 leg</summary>

Carried step-1,100 -> 3,100 via the relocated `agpt-20b-n256/` clone chain
(`8558548` + cont1 `8558549`). Relocated 2026-06-12; `spmd_types` fixed
2026-06-16.

</details>

## Known Issues

1. **bf16-master RMSNorm freeze (RESOLVED 2026-04-30):** Default
   `training.dtype` flipped from `bfloat16` to `float32` after we
   discovered RMSNorm.weight was frozen at 1.0 by sub-ULP updates at
   bf16. v2 runs fix this; checkpoints from before the fix are
   tainted. See [bf16-norm-freeze guide](../guides/training-dtype-bf16-norm-freeze.md).
2. **NODE_FAIL at end-of-walltime is common** — both v2 2B runs hit
   NODE_FAIL after 6 hours of clean training, with TPS dragging from
   ~5K → ~30 in the final few hundred steps before kill. Single bad
   node taking down the whole job. Mitigation: keep_latest_k=0 (keep
   all ckpts) so `step-N00` snapshots survive the failure.
3. **torch.compile OOM at 512N** — 2B OOMs on GPU, 80B OOMs on CPU.
   Use `--compile.no-enable` for 512+ node jobs.
4. **Muon is broken at 80B** — bf16 overflow in Newton-Schulz at dim=9216
   (NaN from step 7 at any LR). SophiaG is NOT broken at 80B in general: it
   NaN'd at GBS=192 but runs clean at the production GBS=6144, where larger
   batch smooths the Hessian estimate below the overflow threshold.
   **Do NOT "use AdamW only at 80B"** -- that earlier guidance is reversed.
   At GBS~6144 the measured ranking is mano (safest, broad U-min, ~3e-6) or
   sophiag (lowest loss, narrower band, ~1e-6); **AdamW is the worst of the
   three**. See
   [lr-finder/agpt](../experiments/lr-finder/agpt/README.md#2026-06-27----80b-at-the-production-batch-gbs6144-sunspot).
5. **80B AdamW sits on a NaN cliff at production batch** — at GBS=6144 the
   usable LR ceiling is only ~7e-7 and NaN onset is 1.36e-6, so the once-
   recommended **LR=1e-6 is PAST the last stable point**. If staying on AdamW
   use ~5e-7; prefer mano/sophiag. The small-batch "AdamW 1.1e-5" finder number
   does not transfer -- the ceiling is ~14x lower at production batch.
6. **yeet-env saturates flare at 512N (RESOLVED via tarball mode)** —
   the per-file rsync mode used to take hours and saturate Lustre. The
   tarball mode (`ezpz yeet-env --src .venv.tar.gz`, default in v2
   submit scripts) does the same broadcast in 70-420 seconds at
   8-2048N. See [yeet_env scaling](../scaling/yeet_env/README.md).
7. **Async checkpoint save is being killed mid-write by bad-node
   crashes** (discovered 2026-05-22 during eval refresh). Every recent
   20B run *logs* progress past the latest persisted ckpt (e.g. 8481645
   logged step 1000 but step-900 ckpt dir is empty; 8481646 logged
   step 500 but no ckpt past step-300 has finalized in 3 weeks). The
   `--checkpoint.async-mode=async` flag lets training continue while
   the save streams to flare in the background; if the bad-node crash
   fires during that window, the partially-written `step-N00/` dir
   stays in place but lacks `.metadata` and `__*_0.distcp` shards,
   making it unloadable. **Mitigation:** consider switching to
   `--checkpoint.async-mode=sync` for at least one save per chain
   continuation, OR detect and `mv` the orphaned ckpt dir before next
   training start (the resume code falls back to the previous step).

## Overview

Full-scale production training of AuroraGPT models on the
[olmo-mix-1124](https://huggingface.co/datasets/allenai/olmo-mix-1124) dataset
(4.67T tokens) across Aurora compute nodes.

**Restarted on 2026-04-30 (v2)** after discovering the bf16-master
RMSNorm-freeze bug. All current production runs use `dtype=float32`
master weights, plain CrossEntropyLoss, LBS=2 with the torch 2.13 venv
(yeet-env tarball mode). See
[`docs/guides/training-dtype-bf16-norm-freeze.md`](../guides/training-dtype-bf16-norm-freeze.md)
for the diagnosis.

## Scaling Performance

- [`scaling-performance.md`](scaling-performance.md) — detailed
  experiment log from Apr 18-21 (compile scaling, 80B at 4-512N,
  interactive workflow validation).
- [`docs/scaling/`](../scaling/README.md) — per-model weak-scaling
  tables (2B / 20B / MoE, 1-512N).
- [`docs/scaling/yeet_env/`](../scaling/yeet_env/README.md) —
  yeet-env tarball broadcast scaling (8N to 4096N) on Aurora.
