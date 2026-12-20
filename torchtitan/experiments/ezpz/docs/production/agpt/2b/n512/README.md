# Production Training — agpt 2B @ 512 nodes

> **Last updated: 2026-12-17.** The constant-LR fork below resumed from
> `step-39900` as `...-REAL-fixedpos` after NaN'ing at 39,943. As of 2026-12-03
> its head is **`step-45900`** (logged 45,953, loss 2.683), after umbrella
> `9146603` seat 2 ended at walltime; it is in queued relaunch `9155162`. Leg
> table: [below](#constant-lr-fork--real-fixedpos-from-step-39900-umbrella-9094039).
> (Superseded 2026-12-04: "umbrella `9094039` took it to `step-42200`; its own
> 512N job `9101108` is queued" was the 2026-11-19 state.)
>
> **This is the canonical 2B production chain.**
>
> **Status: COMPLETE.** The chain finished its full olmo-mix-1124
> budget on **2026-08-13 19:11 UTC** at step **46,429 / 46,429**
> (**4.6737T** tokens, **100%** of the 4.67T target), final loss
> **2.68687**. It exited cleanly -- `FAILOVER STOP: success`,
> rc=0 -- as trainer 0 of the ~2098-node multi-chain umbrella
> `8744247`, having entered that job at step 43,800. The final
> checkpoint `step-46429` is on disk with all 6,144 shards plus
> `.metadata`.
>
> Getting here took the whole v1 recovery arc: the old
> step-30,400/30,500 `small`-queue stall cleared through the
> autoretry continuation chain, plus a HEAD-migration dress
> rehearsal (`8686135` -> `8686136`) that exercised resuming the
> on-disk checkpoint frontier on current `HEAD` before handing back
> to the production venv. The ~10-day gap around 2026-05-30 was
> queue saturation on Aurora `small`, not a model, venv, or
> failover-wrapper fault. Sync mode remained the operational
> workaround for the async-save cascade; the async-mode runs
> (`8505176` and earlier) had been pinned at step-13,300 for two
> weeks before the sync-mode pivot.
>
> **Next up:** nothing -- the chain has no budget left. Do NOT
> submit continuations against this checkpoint dir; a resume would
> either no-op or need an explicitly raised `TRAIN_TOKENS`, which
> would no longer be the 4.67T olmo-mix-1124 run this page
> documents. Post-training work (eval, SFT, forks) should start
> from `step-46429`.
>
> **What took the 512N slot after it.** The slot
> this chain vacated did not stay free: umbrella seat `t0` became the
> **2B-512 stage-2 dolmino CPT** arm, seeded model-only from
> `step-46429`, and seat `t3` carries the **512N constant-LR fork**
> branched at step-9,200. Both are separate checkpoint dirs and
> neither adds tokens here. The stage-2 arm is now persisted at **step 23,746**.
> Tail evaluation `8880872` completed with PBS exit 0 and seven finite
> measurements; HellaSwag `acc_norm=0.5446`, ARC-Easy `acc=0.6789`, and
> ARC-Challenge 25-shot `acc_norm=0.4053`. Historical context: under
> umbrella `8773440`,
> where `t3` advanced the constant-LR fork **+504 steps
> (2.74535 -> 2.73836)** and `t0` logged **0 steps**. `8773440` used
> only 5h13m of a 12h slot (`Exit_status=-14`) -- `ezpz` 0.21's
> progress regex matched `step=` while `torchtitan` prints `step: `,
> so training seats scored zero progress and were filed
> `stuck_pre_training`; `t3` was killed right after checkpointing
> step 21,800. Fixed in `ezpz` 0.27.3. The successor umbrella
> `8784460` (2,098 nodes, `large`) has been `Q` since 2026-08-26
> 13:22 UTC with 101h+ eligible time and `score_boost = 0`, with
> `8784462` held behind it; ALCF ticket drafted but **NOT sent**
> ([`ops/alcf-ticket-8784460-not-scheduling-20260830.md`](../../../../ops/alcf-ticket-8784460-not-scheduling-20260830.md)).
> Stage-2 detail: [`production/cpt/`](../../../cpt/README.md); fork
> writeup:
> [`20260817-2b-512-constant-lr-fork.md`](../../../../experiments/agpt/aurora/20260817-2b-512-constant-lr-fork.md).
>
> **Eval scores (final, job `8754664`, 2026-08-14):** the last 6,800
> steps were unevaluated (coverage had stopped at 39,600), so the tail
> plus the endpoint were run on the full modern ladder:
>
> | step | tokens | mmlu | arc_c | hellaswag | arc_e | wino | piqa | obqa | boolq | gsm8k |
> |------|--------|------|-------|-----------|-------|------|------|------|-------|-------|
> | 41,000 | 4.13T | 0.2501 | 0.2474 | 0.4785 | 0.6048 | 0.5359 | 0.7018 | 0.3160 | 0.5560 | 0.0000 |
> | 43,000 | 4.33T | 0.2516 | 0.2389 | 0.4775 | 0.5993 | 0.5193 | 0.7024 | 0.3240 | 0.5630 | 0.0000 |
> | 45,000 | 4.53T | 0.2498 | 0.2398 | 0.4764 | 0.5985 | 0.5288 | 0.6980 | 0.3260 | 0.5489 | 0.0000 |
> | **46,429** | **4.674T** | **0.2511** | **0.2381** | **0.4753** | **0.6006** | **0.5233** | **0.6997** | **0.3220** | **0.5538** | **0.0000** |
>
> Two things to take from this. **The final 500B tokens bought nothing
> measurable** -- every metric is flat within noise from 41,000 on, which
> is what a run that has saturated its data mix looks like, and is worth
> weighing when sizing the next chain's budget.
>
> And **MMLU finished at chance (0.2511)**. A COMPLETED full-budget run at
> the 4-way floor is the strongest version of a result that now spans a
> dozen configurations, 0.42T->7.771T tokens, two model scales and five
> data treatments -- against a harness validated on the same code path
> (Llama-3.2-1B 0.3121, Llama-3.1-8B 0.6530). The chance-floor is
> **data-limited, not token-limited**: more olmo-mix-1124 will not move
> it. See [`docs/evals/agpt/2b/`](../../../../evals/agpt/2b/README.md) and
> the 2026-08-05 journal entry.
>
> Earlier coverage (mmlu 5-shot, gsm8k 5-shot, arc_challenge 25-shot) was
> backfilled across the chain on 2026-07-24.

<a id="v2--2b--512n--sophiag-lr228e-5-fp32-master"></a>

## v1 — 2B @ 512N — SophiaG LR=2.28e-5 (fp32 master)

> [!NOTE]
> **Tooling has moved on since this chain last ran.** The rows below record
> what these jobs actually used, which was the bash `failover_lib.sh` wrapper
> (`submit_agpt_2b_aurora_venv_failover.sh`). Production has since migrated to
> ezpz-native `--auto-retry`
> ([`scripts/submit_agpt_2b_autoretry.sh`](../../../../../scripts/submit_agpt_2b_autoretry.sh),
> added 2026-06-24 in `8c5856f2d`). Note the overlap: the native script existed
> before the last run here, so these jobs kept the old wrapper by inertia rather
> than by choice. **Relaunch this chain with the autoretry script**, not the one
> named below. The old wrapper is retained but is no longer the default -- see
> [bad-node-failover.md](../../../../guides/bad-node-failover.md).

| Field | Value |
|-------|-------|
| Clone | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/` |
| Submit script | [`scripts/legacy/failover-bash-2026-06/submit_agpt_2b_aurora_venv_failover.sh`](../../../../../scripts/legacy/failover-bash-2026-06/submit_agpt_2b_aurora_venv_failover.sh) (failover wrapper: bad-node preflight + spare-swap retry; one script handles all node counts via env vars) |
| Stack | torch 2.13 venv (yeet-env tarball mode) |
| Compile | on |
| GBS | 12,288 (LBS=2) |
| Total steps | 46,429 |
| Total tokens | 4.67T |
| Checkpoint dir | `outputs/checkpoints/agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288` |
| W&B chain | [i252kps9](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/i252kps9) → [d4hlr8qe](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/d4hlr8qe) |

### Loss / Throughput / MFU

![2B v1 512N Training](figures/production_2b_v2_512n.svg)

### Diagnostics

![2B v1 512N Diagnostics](figures/training_diagnostics_2b_v2_512n.svg)

### Tokens vs Wall Clock

![2B v1 512N Tokens vs Time](figures/tokens_vs_time_2b_v2_512n.svg)

### Constant-LR fork `-REAL-fixedpos` (from `step-39900`, umbrella `9094039`)

W&B `vl3xaxrn`, regenerated 2026-11-17 (steps 39,901 -> ~40,790). The
2026-12-03 store (`2b_v2_512_constlr_real_fixedpos`) reaches 45,953; the
`9146603` rows were backfilled from console logs (W&B `frxoqrsl`/`lrzbyw6u`/`lii8l1yh`,
[journal](../../../../journal.md) 2026-12-03).

| Job | Dates | Steps | Loss | Outcome |
|---|---|---|---|---|
| umbrella `9094039` seat 2 | 2026-11-16/17 | 39,901 -> ~42.2k | -> 2.693 (40,744) | Walltime; head `step-42200`. Two collective hangs recovered by auto-retry ([write-up](../../../2026-11-16-umbrella-9094039.md)). |
| `9101108` (512N, validator off) | 2026-11-19 | 42,201 -> ~42.8k | -- | Head `step-42800` (inferred: `9107532` resumed from it; [journal](../../../../journal.md) 2026-11-19). |
| umbrella `9107532` seat 2 | 2026-11-22/23 | 42,801 -> 43,096 | 2.70490 at 43,070, NaN from 43,071 | NaN-stopped after 6130 s; head `step-43000` ([write-up](../../../2026-11-22-umbrella-9107532.md#seat-2-2b-fork-nan-at-43071)). |
| umbrella `9143762` seat 2 | 2026-11-30 | 43,001 -> 43,353 | -> 2.690 | Passed 43,071 finite; PBS `-14`; head `step-43300` ([write-up](../../../2026-11-30-umbrella-9143762.md)). |
| umbrella `9144388` seat 2 | 2026-11-30/12-01 | -> 43,324 | nan | NaN from the first step after loading `step-43300`; the checkpoint is clean (scan `9144819`; `9145356` continues at 2.692 on other nodes) ([write-up](../../../2026-12-01-umbrella-9144388.md)). |
| umbrella `9146603` seat 2 | 2026-12-01/03 | 43,301 -> 45,953 | -> 2.683 | Walltime; head `step-45900` ([journal](../../../../journal.md) 2026-12-03). |

Open: the two non-reproducing NaNs at 43,071 and after 43,300
([nan-not-reproduced-on-resume](../../../../guides/known-bugs/nan-not-reproduced-on-resume.md)).

![2B 512N const-LR -REAL-fixedpos](figures/production_2b_v2_512_constlr_real_fixedposn.svg)

![2B 512N const-LR -REAL-fixedpos diagnostics](figures/training_diagnostics_2b_v2_512_constlr_real_fixedposn.svg)

### Progress (chain)

| Job ID | Date | Walltime | Steps | Loss (start → end) | TPS/GPU | MFU | Status |
|--------|------|---------:|------:|-------------------:|--------:|----:|--------|
| [`8460301`](#log-8460301) | 2026-05-01 | 6h | 1–1387 | 12.65 → 3.59 | ~2,700 | ~10% | NODE_FAIL after step 1387. 13 ckpts saved. |
| [`8463626`](#log-8463626) | 2026-05-03 | 12h | 1300–5073 | 3.59 → 2.97 | ~2,700 | ~10% | Walltime hit (NODE_FAIL at end). **50 ckpts saved (every 100 steps).** |
| [`8463627`](#log-8463627) | 2026-05-07 | 12h | 5000–6955 | 2.97 → 2.90 | varies | varies | Done (walltime, 12h00m18s). |
| [`8466847`](#log-8466847) | 2026-05-11 | 12h | 6900–13279 | 2.90 → **2.79** | ~2,800 | ~10% | Done (walltime, 12h00m13s). step-13200 ckpt saved. |
| [`8479988`](#log-8479988) | 2026-05-11 | 12h | 13200+ | — | — | — | **Queued** (resubmit, 2026-05-11 evening) — auto-resumes from step-13200 |
| [`8479989`](#log-8479989) | 2026-05-11 | 12h | (cont.) | — | — | — | Held (`afterany:8479988`) |
| [`8505176`](#log-8505176) | 2026-05-23 | 12h | 13,300 → ~13,400 | — | — | — | **All 3 wrapper attempts failed in async-save cluster cascade @ step 13400** (same regression first observed at 20B 512N). Wrapper exhausted retries, exit 143. Only ckpt persisted across the dispatch was step-13300 from attempt 1's brief progress. **Async mode pinned at step-13300.** |
| [`8506215`](#log-8506215) | 2026-05-24 | — | (qsub fail) | — | — | — | **Sync-mode resubmit aborted in preflight.** All 3 wrapper attempts tripped the 120s preflight DDP-init watchdog (timeout doesn't scale with N at 6,144 ranks). Exit 1. **Bug fix:** bumped default to 600s + added `--train-iters 5` to cap preflight length. |
| [`8506221`](#log-8506221) | 2026-05-24 | 12h | 13,300 → **16,676** | 2.79 → **2.76** | ~2,700 | ~10% | **SYNC mode (async disabled).** 21 ckpts step-14600..step-16600 persisted. Preflight attempt 1 hung at iter 111 (real silent hang, 49 min of silence); wrapper SIGTERM'd and blind-swapped bad node `x4305c0s7b0n0` for spare `x4602c3s3b0n0`. Preflight attempt 2 succeeded ~75 min total; main training started 00:17 and ran to walltime exit -29. **First sustained 512N progress in two weeks.** |
| [`8507196`](#log-8507196) | 2026-05-25 → 2026-05-26 | 11h+ | 13,300 → ~**20,989** | 2.76 → **2.74** | ~2,700 | ~10% | **SYNC mode.** Resumed from step-13,300, ran through 21:12 → 08:17. Trained cleanly to step **20,989** in-memory, persisted **+76 ckpts** before all 3 wrapper attempts tripped an **Aurora pals-RPC infra failure** (exit 127 in launch phase, 3 different "bad" nodes swapped — pals failures the wrapper cannot recover from). See `memory/project_aurora_pals_rpc_launch_failure.md`. |
| [`8507199`](#log-8507199) | 2026-05-26 | 12h | 20,900 → **25,967** | 2.74 → **2.72** | ~2,700 | ~10% | Done (walltime, exit -29). **SYNC mode.** `afterany` continuation, ran 09:24 → 21:26. Persisted **~50 ckpts** step-21000..step-25900. |
| [`8508753`](#log-8508753) | 2026-05-27 → 2026-05-28 | 12h | 25,900 → **30,484** | 2.72 → **2.71** | ~2,700 | ~10% | Done (walltime exit -29). **SYNC mode.** `afterany` continuation of 8507199, ran 09:19 → 21:19. +80 ckpts step-22600..step-30400 persisted. |
| (~5–9 day Q wait — Aurora `small` queue saturated) | 2026-05-30 → 2026-06-07 | — | — | — | — | — | **No R events.** Chain pinned at step-30,500 since 2026-05-30 07:53. |
| [`8521627`](#log-8521627) | 2026-06-07 | ~8 min | (none) | (none) | — | — | **Failed in yeet-env preflight, no training.** `afterany` cont9. R 21:12 → E 21:20. 1 of 522 nodes (`x4112c1s7b0n0`) tripped a 120s rsync timeout with `Connection reset by 10.112.164.235 port 22`; the other 521 nodes finished the tarball copy in ~20s each. yeet-env reported `1/522 node(s) failed`, the failover wrapper bailed (exit 1), and no checkpoints were written past step-30,500. See **Recent issues** below. |

**Latest checkpoint:** step-46429 -- FINAL (umbrella `8744247` trainer 0, 6,144 shards + `.metadata`)

**Cumulative steps:** 46,429 / 46,429 -- **target reached 2026-08-13 19:11 UTC**

**Tokens consumed:** 46,429 × 12,288 × 8,192 = **4.67T tokens** (100.0% of 4.67T target)

**Loss:** 2.6869 (final, step-46,429 -- umbrella 8744247 trainer 0)

### Recovery

Async checkpoint saves cluster-cascaded at 6,144 ranks: every
dispatch from 2026-05-11 → 2026-05-23 cleanly trained ~100 steps
to the next save then died the same way, pinning the chain at
step-13,300 for two weeks. Same pattern hit the 20B 512N chain.

`8506221` (2026-05-24) ran with `CHECKPOINT_ASYNC_MODE=disabled`
and advanced the chain by 3,376 steps (+21 ckpts persisted) in
12h. Sync mode is the operational workaround for both 2B and 20B
512N trajectories. The follow-on chain (`8507199` + `8508753`)
has continued the pattern, taking the chain from step-16,676 to
**27,106+** across two more sustained dispatches.

`8507196` (2026-05-25) was the one stumble in this stretch: trained
cleanly to step **20,989** in-memory (+76 persisted ckpts), then all
three wrapper attempts hit an **Aurora pals-RPC infrastructure
failure** (exit 127 during launch). The wrapper correctly identified
the failures as node-related and swapped three different nodes before
exhausting retries — but pals-RPC failures are upstream of anything
the wrapper can repair. The chain still benefited (76 persisted ckpts
from step-13,400..step-20,900 advanced the on-disk frontier
significantly), and `8507199` resumed cleanly from step-20900.

Note the preflight gotcha discovered in `8506215`: the wrapper's
default 120s smoke-test timeout doesn't scale to 6,144-rank DDP
init, so all three attempts watchdog-tripped before any real
training. Default is now 600s + `--train-iters 5`.

### Recent issues

- **Aurora `small` queue stall (2026-05-30 -> 2026-06-07), since
  cleared.** The chain spent ~10 days without a sustained 512N
  slot on the saturated `small` queue -- not a model, venv, or
  failover-wrapper fault. It resumed via the autoretry continuation
  chain and a HEAD-migration dress rehearsal
  (`8686135` -> `8686136`), reached step-39,600, and went on to
  finish the budget at step-46,429 on 2026-08-13. Aurora queue
  contention outlived the chain: as of 2026-08-30 the successor
  umbrella `8784460` has been queued 101h+, so nothing seeded from
  this checkpoint has run since 2026-08-26.
- **yeet-env single-bad-node rsync transient (2026-06-07, job
  `8521627`).** One node out of 522 dropped its incoming rsync
  connection (`Connection reset by 10.112.164.235 port 22`) and
  hit the 120s per-target timeout. The other 521 nodes finished
  in ~20s each, so the venv tarball was effectively broadcast,
  but yeet-env's exit code reflects the single failure and the
  failover wrapper bails before training starts. Same failure
  mode the user's
  [ezpz PR #160](https://github.com/saforem2/ezpz/pull/160)
  (`yeet-retry-on-rsync-failure`) is intended to fix: it adds
  per-target rsync retries controlled by
  `EZPZ_YEET_RSYNC_RETRIES` (default 2). Not yet deployed to the
  v2 prod venv pending PR review.

### Logs

| Job ID | Path |
|--------|------|
| <a id="log-8460301"></a>`8460301` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512.o8460301` |
| <a id="log-8463626"></a>`8463626` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain1.o8463626` |
| <a id="log-8463627"></a>`8463627` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain2.o8463627` |
| <a id="log-8466847"></a>`8466847` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain3.o8466847` |
| <a id="log-8479988"></a>`8479988` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain4.o8479988` |
| <a id="log-8479989"></a>`8479989` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain5.o8479989` |
| <a id="log-8485509"></a>`8485509` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain6.o8485509` (ran 1h19m, walltime; pinned at step-13400) |
| <a id="log-8485511"></a>`8485511` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain7.o8485511` (ran 1h23m, walltime; also pinned at step-13400 — same ckpt as 8485509 resume) |
| <a id="log-8505176"></a>`8505176` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-chain8.o8505176` |
| <a id="log-8506215"></a>`8506215` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-sync-chain1.o8506215` |
| <a id="log-8506221"></a>`8506221` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-sync-chain2.o8506221` |
| <a id="log-8507196"></a>`8507196` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-failover-sync-cont.o8507196` |
| <a id="log-8507199"></a>`8507199` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-failover-sync-cont2.o8507199` |
| <a id="log-8508753"></a>`8508753` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-failover-sync-cont3.o8508753` |
| <a id="log-8521627"></a>`8521627` | `/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/agpt-2b-n512-v2-failover-sync-cont9.o8521627` (yeet-env transient — 1/522 nodes failed rsync, training never started) |
