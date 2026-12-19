# Production Training — Dense (agpt) Models

> Last updated: 2026-12-12 (heads re-audited on Aurora 2026-12-12, after umbrella `9176336`)
>
> **Prior 2B and 20B chains restarted on 2026-04-30** after the bf16-master
> RMSNorm-freeze regression. All current production training is on
> `dtype=float32` master weights. Historical bf16-tainted runs:
> [`historical/v1-bf16/`](historical/v1-bf16/README.md).

**AGPT model generations.** **v1** denotes the previous 2B and 20B configs.
**v2** denotes the OLMo-3 tokenizer and 4,096-token configs. The 4B and 10B
v2 chains have production results. The 2B and 20B v2 configs are pending.
Historical records and run identifiers may use the earlier naming convention.

## Combined dense training overlay

![Combined dense training overlay](../figures/all_production_training.svg)

The December 17 rebuild overlays the 2B MDS reference, TorchTitan 2B base
and stage-2 runs, the 20B lineages and step-3000 fork, and the 4B and 10B
v2 baselines. The panels show loss, throughput per GPU, and MFU versus
tokens consumed. See the [production index](../README.md#active-runs)
for persisted checkpoint heads and the [eval overlay](../../evals/README.md#all-production-overlay-vs-tokens)
for benchmark results.

## 2026-11-14: Sirius hedge, 5B and 10B on the OLMo-3 tokenizer

On November 14, while Polaris `7832130` waited for nodes, Sirius trained `5b_olmo3_polaris` (`2N`, step
`7454` at `15:44 UTC` Nov 14) and `10b_olmo3_polaris` (`8N`, `32` GPUs, fresh restart).
The 10B ran `200` steps on `32` GPUs without the FSDP uneven-sharding error. Jobs,
losses and failures: [sirius-olmo3-5b-10b.md](sirius-olmo3-5b-10b.md).

Per-model pages for these OLMo-3 tokenizer, 4K runs on every machine (Aurora
olmo-mix seats, Sirius and Polaris Dolma runs): [agpt 4B](4b/README.md),
[agpt 10B](10b/README.md).

## Headline (2026-12-12): umbrella `9176336` ended at walltime 2026-12-10; `9176668` still queued

> **Later:** continuation `9176668` ran and ended at walltime on 2026-12-14. The current heads
> (read from Aurora disk 2026-12-17) are in the [production README](../README.md).

Umbrella `9176336` (`umbrella-20261206.pbs`, 2346N, `large`) ran 2026-12-10 00:30 -> 2026-12-11 00:30 UTC and exited on walltime (`Exit_status=-29`, `resources_used.walltime=24:00:27`). Seat 2 (4B v2 cooldown fork) completed and exited rc 0; seats 0, 1, 3 and 5 trained until the walltime kill; seat 4 (10B) stalled after a NaN-grad skip at 32,554. Continuation `9176668` (`umbrella-20261207.pbs`, 20B seats on the token-count backport clones) is still `Q` on `large` as of 2026-12-12. Heads (`.metadata` on disk, 2026-12-12):

| Seat | Chain | Head | Logged tip | Loss | End |
|---|---|---|---:|---:|---|
| 0 | 20B 512N fixedpos (on 256N) | `step-12900` | 12,938 | 2.397 | walltime |
| 1 | 20B 256N fixedpos | `step-25800` | 25,882 | 2.377 | walltime |
| 2 | 4B v2 cooldown fork (from `step-56100`) | `step-66100` | 66,100 | 2.427 | **complete**, rc 0, 2026-12-10 14:02 UTC |
| 3 | 4B v2 512N | `step-70000` | 70,100 | 2.464 | walltime; `step-70100` empty |
| 4 | 10B v2 512N | `step-32500` | 32,555 | 2.422 (32500) / 0.00034 (32555, post-NaN skip) | stalled ~19:47 UTC 2026-12-10 after one non-finite grad at 32,554 |
| 5 | 20B fork from `step-3000` | `step-4700` | 4,736 | 2.530 | walltime |

Prior umbrellas: [`9155162`](../2026-12-06-umbrella-9155162.md) (Dec 5-6, walltime; 2B fork `step-46429` complete; three seats lost mid-run), [`9146603`](../README.md#umbrella-9146603-2026-12-01---2026-12-03-2346n-24h-walltime) (Dec 1-3, walltime; CXI `cxi0` seat-3 crash), [`9144388`](../2026-12-01-umbrella-9144388.md), [`9143762`](../2026-11-30-umbrella-9143762.md), [`9107532`](../2026-11-22-umbrella-9107532.md), [`9094039`](../2026-11-16-umbrella-9094039.md). Table in the [production README](../README.md#umbrella-chronology-nov-dec-2026).

## Headline (2026-11-17, history): five-seat umbrella `9094039` running

Umbrella `9094039` (2346N, 24h) started 2026-11-16 18:12 UTC. As of
2026-11-17 03:40 UTC:

| Seat | Chain | Latest checkpoint | Live step | Loss | State |
|---|---|---|---:|---:|---|
| 0 | 20B 512N fixedpos | `step-10800` | 10,863 | 2.464 | trains; `step-10900` save segfaults (6x across two jobs) |
| 1 | 20B 256N fixedpos | `step-22000` | 22,100 | 2.422 | training, 18.3% MFU |
| 2 | 2B 512N const-LR `-REAL-fixedpos` | `step-40700` | 40,744 | 2.693 | training; re-forked from `step-39900` after the 39,943 NaN |
| 3 | 4B v2 512N | `step-11700` | 11,800 | 2.672 | training |
| 4 | 10B v2 512N | `step-4900` | -- | -- | stopped (reloads exceeded the idle watchdog) |

Detail: [umbrella `9094039` write-up](../2026-11-16-umbrella-9094039.md).

## Headline (2026-08-31) -- historical snapshot: production was idle

**Nothing has trained on Aurora since 2026-08-26**, and the blocker is the
queue rather than the code.

- **Last umbrella to seat: `8773440`**, started Wed 08-26 04:14 UTC, used
  **5h13m of a 12h slot** (`Exit_status=-14`). Three of five seats trained:

  | seat | chain | steps | loss |
  |---|---|---:|---|
  | `t0` | 2B 512N | 0 | never started |
  | `t1` | 20B 512N | 0 | never started |
  | `t2` | 20B 256N | **201** | 2.31488 -> 2.24577 |
  | `t3` | 2B 512N | **504** | 2.74535 -> 2.73836 |
  | `t4` | 2B 256N | **782** | 2.56449 -> 2.54807 |

  (Seats are listed by the node count each was configured for. Which *chain*
  a 2B seat was writing is not settled by the seat table alone -- t3's
  2.74535 matches the constant-LR fork's tip, and t4's 2.56449 does not match
  the canonical 2B-256 chain, which finished at 4.674T / loss 2.652. See the
  [dispatch log](../dispatch-log.md).)

- **`8775285`** (the 30B LR-finder umbrella) ran 1h32m and exited **0** with
  all four seats at `rc=143` and no suggested LR in any log -- a clean exit
  that produced nothing. Exit code 0 is not evidence a job did anything.
- **`8784460`** (2,098 nodes, `large`, project `AuroraGPT`) has been `Q` since
  Wed Aug 26 13:22 UTC -- **~120h eligible as of 2026-08-31** -- with
  `score_boost = 0`. `8784462` is held behind it on `afterany`. The previous incarnation of this
  chain pair carried a ~10M boost and started within a day; this pair lost it
  on resubmit, and a fresh `qsub` starts at 0. Reservations, allocation, queue
  limits, holds and node pinning were all ruled out locally. ALCF ticket
  **drafted but NOT SENT**:
  [`ops/alcf-ticket-8784460-not-scheduling-20260830.md`](../../ops/alcf-ticket-8784460-not-scheduling-20260830.md).
- **Full-machine maintenance takes the machine 2026-08-31 14:00 UTC to Tue
  04:00** (`M8787441`, 10,624 nodes), so nothing seats across that window
  either.
- **The 30B is a Sunspot experiment, not Aurora production.** It is not one of
  the chains above and does not compete for these nodes. It **COMPLETED**
  2000/2000 steps -- see [30b-exp/](30b-exp/README.md).

Per-slot detail for every umbrella: [dispatch log](../dispatch-log.md).

## Headline (2026-07-24) -- historical snapshot

> Superseded by the 2026-08-30 headline above. Kept as the record of where
> each chain stood that day; the "LIVE" and step figures below are **not**
> current.

- **2B 256N async chain COMPLETE -- step 92,859 = 4.674T tokens (100.0%**
  of target), final loss **2.652**. The full 2B v1 base pre-training run is
  done. Modern eval suite (mmlu 5-shot ~8 steps + gsm8k 5-shot) backfilled
  across the chain 2026-07-24. [8558531](2b/n256/README.md).
- **2B 512N sync chain at step 39,600** (loss **~2.71**, ~3.99T tokens,
  85.3%). No longer stalled: the chain advanced well past the old
  30,400/30,500 pin on the native-autoretry umbrella and cleared a
  HEAD-migration dress rehearsal (8686135 -> 8686136). Modern-eval backfill
  landed mmlu (~10 steps) + gsm8k here. cont [8521631](2b/n512/README.md).
- **20B 512N sync chain at step 6,050** (loss **~2.44**, ~609B tokens,
  13.0%). Advanced from the old step-4,400 finalized ckpt; full modern-eval
  ladder (mmlu / gsm8k / arc_challenge) backfilled 2026-07-24. cont
  [8521632](20b/n512/README.md).
- **20B 256N chain LIVE** -- job [8681340](20b/n256/README.md) running
  (agpt-20b-n256 clone), ~step 5,900, loss **~2.51**, modern-eval ladder
  backfilled. This is a live chain, not the old one-shot that ended at
  step 1,125.
- **80B: no live production, blocked by two walls.** (1) A bf16
  forward-activation overflow at scale, root-caused 2026-07-14 and shown to
  be **optimizer-independent** -- not a SophiaG Hessian bug: SophiaG @ 512N
  and mano @ 62N NaN identically. An fp32-residual-stream prototype trains
  clean at 4N but STILL NaNs at dp=192 (necessary but not sufficient), so
  that work is dormant. (2) A separate, still-open 256N init segfault. There
  is no pending "SophiaG vs mano" team decision -- the optimizer is not the
  cause. See [80b/](80b/README.md).

## Headline (2026-06-10)

- **🏁 2B 256N async chain advanced to step 74,300** (loss ~2.67, **~3.740T tokens, 80.1%** of target — first time past 80%). [8521626](2b/n256/README.md#log-8521626) cont9 ran 2026-06-10 06:35 → 18:37 (12h walltime exit clean) and **persisted +44 ckpts** (step-70,000 → step-74,300). **+4,400 step advance since 2026-06-06.** Chain now idle pending the next 256N slot for 8521630 cont10.
- **2B 512N sync chain** still stalled at step **30,500** (loss **2.71**, ~3.07T tokens, **65.7%** of target) — no advance since 2026-05-30. Cont10 [8521631](2b/n512/README.md) still Q in `small`; cont11 [8534294](2b/n512/README.md) H'd behind it.
- **🏁 20B 512N sync chain ADVANCED to step 4,500** (loss ~2.51, ~453.0B tokens, **9.7%** of target). [8521628](20b/n512/README.md#log-8521628) ran 2026-06-10 01:27 → 05:32 (4h04m, exit 143) and **persisted the first new ckpt in 12 days** (since 2026-05-29 step-4,400). The renamed `step-4500.bak-empty-20260606-170503/` placeholder no longer blocked the save. After step-4,500 the failover wrapper hit the documented intermittent `MemoryError: std::bad_alloc` at `set_determinism` rank 3,195 (same mode as 8466848, 8514610) and exhausted 3 retries. Cont12 (8521632) Q'd to resume from step-4,500; cont13 (8534295) H'd behind it.
- **🏁 20B 512N still leads 2B 256N per token** (step-4,500 ARC-Easy 0.6641, HellaSwag `acc_norm` 0.6346 with only ~453B tokens, vs 2B 256N at step-69,900 with 3.52T tokens scoring HellaSwag 0.5552 — 20B's per-token efficiency advantage is dramatic at this token count).
- **80B 4N production stack validated end-to-end on Aurora on 2026-06-08** — [interactive smoke r7](80b/n4/README.md) hit step-10 sync ckpt save cleanly (904 GB, 48 distcp shards, .metadata — matches Sunspot 12468197 reference exactly). **256N attempt 8530891** trained but **loss went NaN at step 2** — open hypotheses on bf16 overflow / TP=2 loss-reduction / fp32 second-moment. LR=1e-7 retry (8531721) hit `std::bad_alloc` at model construction. **256N validation still pending.**
- **🏁 Eval backfill COMPLETE** — added piqa, openbookqa, boolq to the default 7-task set. Final state: 2B 512N **27/27 ✓**, 2B 256N **32 fresh 7-task + 23 4-task-only (`no DCP`) = 55/55 ✓** (early ckpts permanently 4-task-only since their DCPs were destroyed by 2026-05-25 keep-latest-k bug), **20B 512N 36/36 ✓**. All eval tables + the `eval_overview.svg` chart now show complete 7-task data across every production trajectory.

## Single canonical chain per model

Per-model production training is consolidated on **one** chain to
avoid divergent trajectories. Other queued jobs at different node
counts share the model but write to *different* checkpoint dirs (keyed
on `gbs`), so they're independent trajectories — they're not joining
the canonical chain. Treat them as scaling experiments, not as
extensions.

### 2B canonical chain (512N, sync-mode)

| Job ID | Date | Walltime | Steps | Loss | Status |
|--------|------|---------:|------:|-----:|--------|
| [`8460301`](2b/n512/README.md#log-8460301) | 2026-05-01 | 6h | 1–1387 | 12.65 → 3.59 | Done (NODE_FAIL @ end) |
| [`8463626`](2b/n512/README.md#log-8463626) | 2026-05-03 | 12h | 1300–5073 | 3.59 → 2.97 | Done (NODE_FAIL @ end). 50 ckpts saved. |
| [`8463627`](2b/n512/README.md#log-8463627) | 2026-05-07 | 12h | 5000–6955 | 2.97 → 2.90 | Done (walltime). |
| [`8466847`](2b/n512/README.md#log-8466847) | 2026-05-11 | 12h | 6900–13279 | 2.90 → 2.79 | Done (walltime). step-13200 ckpt saved. |
| [`8479988`](2b/n512/README.md#log-8479988) | 2026-05-11 | 12h | 13200+ | — | Done. |
| `8505121` | 2026-05-23 | 12h | — | — | **Failed** (pre-fix, async-cascade regression). |
| [`8505176`](2b/n512/README.md#log-8505176) | 2026-05-23 | 12h | — | — | **Failed** (async-cascade regression). |
| [`8506215`](2b/n512/README.md#log-8506215) | 2026-05-24 | 12h | — | — | **Failed** (preflight bug). |
| **[`8506221`](2b/n512/README.md#log-8506221)** | 2026-05-24 | 12h | 13200–~14000 | 2.79 → ~2.77 | **🏁 sync-mode breakthrough** (CHECKPOINT_ASYNC_MODE=disabled). +21 ckpts. |
| [`8507196`](2b/n512/README.md#log-8507196) | 2026-05-25 | 12h | ~14000–~17500 | ~2.77 → ~2.75 | Aurora pals-RPC launcher infra fail mid-run (exit 127), +76 ckpts still persisted. See [pals-RPC writeup](../../experiments/agpt/aurora/). |
| **[`8507199`](2b/n512/README.md#log-8507199)** | 2026-05-25 | 12h | ~17500–~22500 | ~2.75 → ~2.73 | Sync-mode, +50 ckpts. |
| **[`8508753`](2b/n512/README.md#log-8508753)** | 2026-05-26 → 2026-05-27 | 12h | ~22500–**30,484** | ~2.73 → **2.71** | Done (walltime exit -29). +80 ckpts step-22600..step-30400 persisted. |
| `8509042` | 2026-05-27 | 12h | — | — | **Crashed** in `set_determinism std::bad_alloc` at 6,144 ranks (documented intermittent). |
| `8513545` | 2026-05-28 | 12h | (cont.) | — | **Queued** then ran briefly; handed off down the chain. |
| (chain stalled in queue 2026-05-30 → 2026-06-06) | — | — | — | — | — |
| [`8521627`](2b/n512/README.md#log-8521627) | 2026-06-07 | 12h | — | — | **Failed** @ 8 min — 1 of 522 nodes failed yeet-env rsync (`x4112c1s7b0n0` Connection reset). Mitigation: ezpz [PR #160](https://github.com/saforem2/ezpz/pull/160). |
| `8521631` | 2026-06-07 | 12h | (cont10) | — | **Queued** in `small` (`afterany:8521627`). |

**As far as the table above goes**: step **30,500** · loss **2.71** ·
**~3.07T tokens** (65.7% of target). **This chain is now COMPLETE** at step
**46,429 / 46,429**, loss **2.68687**, **4.674T tokens (100%)**, finished
2026-08-13 19:11 UTC as trainer 0 of umbrella `8744247` (rc=0). The rows
between step 30,500 and the finish are in
[2b/n512/README.md](2b/n512/README.md). Do not submit continuations against
this ckpt dir -- there is no budget left.

### 2B per-token comparator chain (256N, async-mode)

| Job ID | Date | Walltime | Steps | Loss | Status |
|--------|------|---------:|------:|-----:|--------|
| `8505118` / `8505119` | 2026-05-23 | 12h | (post-fix dispatches) | — | Done. |
| **[`8505175`](2b/n256/README.md#log-8505175)** | 2026-05-23 | 12h | (cont.) | — | Done. +57 ckpts. |
| **[`8505252`](2b/n256/README.md#log-8505252)** | 2026-05-24 | 12h | (cont.) | — | Done. +57 ckpts. |
| **[`8507195`](2b/n256/README.md#log-8507195)** | 2026-05-25 | 12h | (cont.) | — | Done. +57 ckpts. |
| **[`8507198`](2b/n256/README.md#log-8507198)** | 2026-05-26 | 12h | (cont.) | — | Done. +57 ckpts. |
| **[`8508020`](2b/n256/README.md#log-8508020)** | 2026-05-26 → 2026-05-27 | 12h | ~48,300–**~52,500** | ~2.69 → **2.68** | Done (walltime exit 2026-05-27 21:33). |
| [`8508977`](2b/n256/README.md#log-8508977) | 2026-05-27 | 12h | (cont.) | — | **Failed** (Aurora pals-RPC infra exit 127, not failover-recoverable). |
| [`8513544`](2b/n256/README.md#log-8513544) | 2026-05-28 | 12h | ~52,500–~59,700 | ~2.68 → ~2.67 | Done (walltime). +71 ckpts. |
| [`8516364`](2b/n256/README.md#log-8516364) | 2026-05-30 | 12h | ~59,700–~64,900 | ~2.67 → ~2.67 | Done (walltime). |
| [`8516365`](2b/n256/README.md#log-8516365) | 2026-06-01 | 12h | — | — | **Failed** (pals-RPC init fail, no ckpts). |
| **[`8519833`](2b/n256/README.md#log-8519833)** | 2026-06-06 | 12h | 69,300 → **69,900** | ~2.67 | Done (walltime exit -29). +6 ckpts. |
| **[`8521626`](2b/n256/README.md#log-8521626)** | 2026-06-10 | 12h | 69,900 → **74,300** | ~2.67 | **🏁 Done (walltime exit 18:37).** +44 ckpts persisted (step-70,000 → step-74,300). |
| `8521630` | 2026-06-06 | 12h | (cont10) | — | Held (`afterany:8521626`). |
| `8534293` | 2026-06-10 | 12h | (cont11) | — | Held (`afterany:8521630`). |

**As far as the table above goes (256N)**: step **74,300** · loss **2.67** ·
**~3.740T tokens** (80.1% of target). **This chain is now COMPLETE** at step
**92,859**, loss **2.652**, **4.674T tokens (100%)**, finished 2026-06-29.
Step-69900 evals:
HSn **0.5552**, ARC-E **0.5939**, ARC-C **0.3294**, **Wino 0.5627 (best yet)**. Per-task plateau on HSn/ARC since step-64K
(~+1pp swings); Wino has the clearest monotonic trend.

### 20B canonical chain (512N, sync-mode)

| Job ID | Date | Walltime | Steps | Loss | Status |
|--------|------|---------:|------:|-----:|--------|
| [`8460302`](20b/n512/README.md#log-8460302) | 2026-05-01 | 6h | 1–300 | 12.94 → 4.95 | Done (NODE_FAIL @ end). 3 ckpts saved. |
| [`8463628`](20b/n512/README.md#log-8463628) | 2026-05-03 | 12h | 200–863 | 5.62 → 3.46 | Done (walltime hit). step-100..800 ckpts saved. |
| [`8466848`](20b/n512/README.md#log-8466848) | 2026-05-07 | — | — | — | **Crashed @ startup** (127s) — `set_determinism` `std::bad_alloc`. Intermittent. |
| [`8479579`](20b/n512/README.md#log-8479579) | 2026-05-11 | 12h | 800–803 | 3.46 → 3.53 | Killed by qdel @ 5h56m — silent hang after step 803. See [hang report](../../experiments/agpt/aurora/20260511-20b-n512-hang-8479579.md). |
| [`8479580`](20b/n512/README.md#log-8479580) | 2026-05-11 | 12h | 800+ | — | Done. |
| `8505124` | 2026-05-23 | 12h | — | — | **Failed** (pre-fix, async-cascade regression). |
| `8505256` | 2026-05-24 | 12h | — | — | qdel-dup. |
| **[`8505258`](20b/n512/README.md#log-8505258)** | 2026-05-24 | 12h | (cont.) | — | **🏁 sync-mode breakthrough**. +6 ckpts. |
| **[`8505259`](20b/n512/README.md#log-8505259)** | 2026-05-24 | 12h | (cont.) | — | Sync-mode, +6 ckpts. |
| **[`8507197`](20b/n512/README.md#log-8507197)** | 2026-05-25 | 12h | (cont.) | — | Sync-mode, +6 ckpts. |
| **[`8507200`](20b/n512/README.md#log-8507200)** | 2026-05-26 | 12h | ~2700–**3,270** | ~2.70 → **2.65** | Done (12h walltime end at 2026-05-27 03:43). +6 ckpts. |
| **[`8508214`](20b/n512/README.md#log-8508214)** | 2026-05-28 | 12h | 3,270–~3,800 | 2.65 → **2.60** | Done (walltime). Sync-mode, ~5 ckpts. |
| **[`8509393`](20b/n512/README.md#log-8509393)** | 2026-05-29 | 12h | 3,800–**4,419** | 2.60 → **2.51** | Done (walltime exit at 12:01). +6 ckpts (step-3,900..step-4,400). |
| [`8513546`](20b/n512/README.md#log-8513546) | 2026-05-29 | 12h | (cont.) | — | Handed off down chain. |
| [`8514610`](20b/n512/README.md#log-8514610) | 2026-05-29 | 12h | (cont.) | — | Handed off. |
| [`8516701`](20b/n512/README.md#log-8516701) | 2026-06-02 | — | 4,400+ | — | **Killed mid-save 22:38** — `step-4500/` placeholder dir created (4 KB, 0 .distcp shards). Renamed to `.bak-empty-20260606-170503/` on 2026-06-06 to unblock resume. |
| [`8521624`](20b/n512/README.md#log-8521624) | 2026-06-04 | 5h | — | — | **Failed** (Exit 143 mid-run). |
| [`8521625`](20b/n512/README.md#log-8521625) | 2026-06-06 | 11h | 4,400 → 4,600 (in-RAM) | 2.51 → 2.50 | **Trained to step 4,600 in-RAM but step-4500 placeholder blocked persistence; no new ckpt past step-4,400.** |
| (chain stalled in queue 2026-06-06 → 2026-06-10) | — | — | — | — | — |
| **[`8521628`](20b/n512/README.md#log-8521628)** | 2026-06-10 | 4h | 4,400 → **4,500** | ~2.51 | **🏁 +1 ckpt persisted (first new in 12 days).** Ran 01:27 → 05:32, exit 143. After step-4,500 save, failover wrapper hit intermittent `set_determinism std::bad_alloc` and exhausted 3 retries. |
| `8521632` | 2026-06-10 | 12h | (cont12) | — | **Queued** (`afterany:8521628`). |
| `8534295` | 2026-06-10 | 12h | (cont13) | — | Held (`afterany:8521632`). |

**As far as the table above goes**: step **4,500** · loss **~2.51** ·
**~453.0B tokens** (9.7% of target). The chain has since advanced to a
disk-audited head of step **10,600** (loss **~2.40**, **~1,067.0B tokens**,
22.8%) and is **IDLE since 2026-08-20** -- its last real advance was
`8764675`, and its seat in the 08-26 umbrella `8773440` never started.
Intervening dispatches are in the [dispatch log](../dispatch-log.md).

> **Corrected 2026-08-31.** This paragraph read "step 9,690 ... 975.4B
> tokens, 20.9% ... IDLE since 2026-08-26". Both halves were wrong. 9,690
> was the 2026-08-26 sync census figure, superseded by the 2026-08-30 disk
> audit (126 checkpoint dirs, head `step-10600`); the committed
> [metrics store](../metrics/README.md) also stops short at 9,694 because it
> was exported 2026-08-17. And 08-26 is the date the *machine* went idle --
> this particular chain stopped on 08-20, since its 08-26 seat logged zero
> steps.

**🏁 Eval headline (35+ ckpts, step-900 → step-4,400)**: ARC-Easy `acc` 0.463 → **0.664** (+20pp), HellaSwag `acc_norm`
0.296 → **0.635** (+34pp), ARC-C `acc_norm` 0.224 → **0.380** (+16pp), Winogrande 0.493 → 0.586 (+9pp).
**20B 512N sync now beats 2B 256N async on every benchmark per token.** Monotonic across 35+ consecutive ckpts. See
[`evals/agpt/20b/`](../../evals/agpt/20b/README.md).

## Other jobs (independent ckpt trajectories)

| Job ID | Date | Model | Nodes | Walltime | Status | Notes |
|--------|------|-------|------:|---------:|--------|-------|
| [`8463182`](2b/n1024/README.md#log-8463182) | 2026-05-04 | 2B | 1024 | 12h | **Crashed @ startup (211s, std::bad_alloc)** | Fresh start, separate ckpt dir (`n1024-gbs24576`) |
| [`8463183`](20b/n1024/README.md#log-8463183) | 2026-05-04 | 20B | 1024 | 12h | **Crashed @ startup (211s, SIGSEGV)** | Fresh start, separate ckpt dir (`n1024-gbs24576`) |
| [`8463659`](20b/n256/README.md#log-8463659) | 2026-05-04 | 20B | 256 | 12h | **NODE_FAIL** after step 364 (loss 4.61) | Fresh start, separate ckpt dir (`n256-gbs6144`). step-300 ckpt saved. |
| [`8470100`](2b/n256/README.md#log-8470100) | 2026-05-08 | 2B  | 256 | 12h | Done | Resumed from step-2000 → step ~10000 in 12h. |
| [`8470101`](2b/n256/README.md#log-8470101) | 2026-05-11 | 2B  | 256 | 12h | Done (12h00m20s; 12,889/2.81) | step **12,889**, loss **2.81** — caught up to canonical 512N per-step. |
| [`8470102`](20b/n256/README.md#log-8470102) | 2026-05-08 | 20B | 256 | 12h | **Crashed** (gloo TCP timeout @ 3h15m) | Resumed step-300 → step-400 saved before crash |
| [`8470103`](20b/n256/README.md#log-8470103) | 2026-05-08 | 20B | 256 | 12h | **Crashed** (gloo TCP timeout @ 2h59m) | Chained continuation, also bad-node |
| [`8467141`](../../evals/agpt/2b/README.md#log-8467141) | 2026-05-07 | 2B  | 512 | 12h | Done | √2-LR fork (LR=3.22e-5) chain1, separate ckpt dir |
| [`8467142`](../../evals/agpt/2b/README.md#log-8467142) | 2026-05-11 | 2B  | 512 | 12h | Done | √2-LR fork chain2 |
| [`8479581`](20b/n256/README.md#log-8479581) | 2026-05-11 | 20B | 256 | 12h | **Crashed** (gloo TCP timeout @ 3h39m) — step-500 ckpt saved | step **500**, loss **4.08** |
| [`8479582`](20b/n256/README.md#log-8479582) | 2026-05-11 | 20B | 256 | 12h | Done | resumed from step-500 |
| **`8505255`** | 2026-05-24 | 20B | 256 | 12h | Done (12h walltime end on 2026-05-26 20:35) — step **1,125** | 256N is per-token comparator; canonical 20B chain is 512N. **No chain continuation queued.** |

### 80B 256N production status (2026-05-27)

**Still completely blocked.** 11+ dispatches since 2026-05-11; zero ckpts persisted. Latest dispatch `8505222`
(2026-05-24) failed after **5 wrapper retries** — every attempt hit SIGSEGV on a different bad node, 3 of them from
the x4101c5/c6 rack cluster. Canonical writeup:
[`20260524-80b-256n-sigsegv-cascade-8505222.md`](../../experiments/agpt/aurora/20260524-80b-256n-sigsegv-cascade-8505222.md).
Distinct from the 80B 8N smoke (8505326), which surfaced a separate `blendcorpus` EOFError race documented in
[`blendcorpus-eoferror-race.md`](../../guides/known-bugs/blendcorpus-eoferror-race.md). The 4N smoke 12466025
(2026-05-05) remains the only successful 80B training to date (20 steps). See [`80b/`](80b/README.md) for full
status + next steps.

## Reference: pre-torchtitan MDS run (2B SophiaG, ~7.77T tokens)

The Megatron-DeepSpeed AuroraGPT-2B SophiaG continuation predates the
torchtitan migration but is the natural "what does a healthy 2B
SophiaG trajectory look like?" baseline. Training curves (loss /
grad_norm / TFLOPS / TPS) and eval scores live at:

- [`production/agpt/2b-mds/`](2b-mds/README.md) — training curves
- [`evals/agpt/2b-mds/`](../../evals/agpt/2b-mds/README.md) — lm-eval scores

## Historical v1 (bf16-tainted) runs

All pre-2026-04-30 production runs used `--training.dtype=bfloat16`,
which silently froze RMSNorm.weight at its 1.0 init. The v1 fp32-master restart is the clean
restart on `--training.dtype=float32`. v1 archive (training curves,
v1-vs-v2 overlays, job tables, log paths):
[`historical/v1-bf16/`](historical/v1-bf16/README.md). Root-cause
diagnosis: [`guides/training-dtype-bf16-norm-freeze.md`](../../guides/training-dtype-bf16-norm-freeze.md).

## Canonical chain dashboards (v2)

### 2B 512N — Loss / Throughput / MFU

![2B v1 512N Training](2b/n512/figures/production_2b_v2_512n.svg)

### 2B 512N — Diagnostics

![2B v1 512N Diagnostics](2b/n512/figures/training_diagnostics_2b_v2_512n.svg)

### 2B 512N — Tokens vs Wall Clock

![2B v1 512N Tokens vs Time](2b/n512/figures/tokens_vs_time_2b_v2_512n.svg)

### 20B 512N — Loss / Throughput / MFU

![20B v1 512N Training](20b/n512/figures/production_20b_v2_512n.svg)

### 20B 512N — Diagnostics

![20B v1 512N Diagnostics](20b/n512/figures/training_diagnostics_20b_v2_512n.svg)

### 20B 512N — Tokens vs Wall Clock

![20B v1 512N Tokens vs Time](20b/n512/figures/tokens_vs_time_20b_v2_512n.svg)

<details>
<summary><strong>2B 256N v1 (async chain COMPLETE at step 92,859) — click to expand</strong></summary>

Separate ckpt trajectory at 256 nodes (`gbs6144`, independent from
the canonical 512N `gbs12288` chain). Was the **per-token comparator** for the 20B 512N sync chain; that chain is
now COMPLETE at step **92,859, loss 2.652, ~4.674T tokens (100.0% of
target)**. Eval plateau: ARC-Easy ~0.645,
HellaSwag acc_norm ~0.547 — now beaten by 20B 512N sync on every benchmark
per token.

![2B v1 256N Diagnostics](2b/n256/figures/training_diagnostics_2b_v2_256n.svg)

</details>

<details>
<summary><strong>20B 256N v1 (historical August snapshot) -- click to expand</strong></summary>

Separate ckpt trajectory at 256 nodes (`gbs6144`, independent from
the canonical 512N `gbs12288` chain). History: 8463659 (NODE_FAIL after
step 364), 8470102 + 8470103 (gloo TCP timeouts ~3h), 8479581 + 8479582,
and 8505255 (ran out the 12h walltime ending 2026-05-26 20:35 at step
**1,125**); then a run of umbrella seats carried it into five figures, the
last being job [8681340](20b/n256/README.md) at ~step 5,900 (loss ~2.51,
modern-eval ladder backfilled 2026-07-24).

**Current state: step 10,369, loss ~2.37, IDLE since 2026-08-26.** It was the
only pre-training chain the last umbrella to seat (`8773440`) actually
advanced -- seat `t2`, +201 steps, loss 2.31488 -> 2.24577 -- and nothing has
run since.

![20B v1 256N Diagnostics](20b/n256/figures/training_diagnostics_20b_v2_256n.svg)

</details>

<details>
<summary><strong>2B 512N √2-LR fork (LR=3.22e-5, 200 steps) — click to expand</strong></summary>

Experimental fork that scaled LR by √2 (3.22e-5 vs canonical
2.28e-5) at the doubled GBS=12,288 — tests whether closing the
per-token gap to 256N is achievable with LR scaling. Two short runs:
8467141 (4h) and 8467142 (1h53m). Writes to its own ckpt dir
`gbs12288-lr3.22e-5`.

![2B v1 512N LR=3.22e-5 Training](2b/n512/figures/production_2b_v2_512_lr3.22e-5n.svg)

</details>
