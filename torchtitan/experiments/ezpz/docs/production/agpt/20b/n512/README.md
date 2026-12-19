# Production Training — agpt 20B @ 512 nodes

> **Last updated:** 2026-12-17
>
> **This is the canonical 20B production chain.**
>
> **Status as of 2026-12-12 (historical; the current head is `step-13300`, above): idle, head `step-12900`** (logged 12,938, loss
> 2.397; 1.299T tokens, 27.8%). Umbrella `9146603` seat 0 ended at walltime; `9155162` then
> took it to `step-12300`, and `9176336` (2026-12-10 00:30 -> 2026-12-11 00:30 UTC, walltime) took it to `step-12900` (logged 12,938, loss 2.397). `9176668` (20B seats on the token-count backport clones) is queued. Since umbrella `9107532` the seat runs on **256N**
> (3072 ranks) at the same GBS 12288, and at 256N it saves: `step-10900`..`step-11400`
> (`9107532`), `step-11600` (`9144388`), `step-12000` (`9146603`). That move,
> not the `fixedpos` fork, is the workaround for the 6144-rank save segfault
> (#115, still unfixed at 512N;
> [guide](../../../../guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md)).
> Chronology: [production README](../../../README.md#umbrella-chronology-nov-dec-2026).
>
> **Status 2026-11-19 (history): trains, cannot save; head `step-10800`.**
> Per-chain `9093715` (Nov 18-19, 12h) ran 5 attempts; each reached step 10810
> and died with `signal 11` in `dcp_save` writing `step-10810`.
>
> Earlier, seat 0 of
> umbrella [`9094039`](../../../2026-11-16-umbrella-9094039.md). Every save of
> `step-10900` dies ~40 min after `Saving the checkpoint`, inside DCP save
> planning: mass `Fatal Python error: Segmentation fault` through MPICH
> `PMPI_Wait` / oneCCL at 6144 ranks. Nothing is written and the head stays
> `step-10800`. Seen 4x in `9076330` (Nov 14-15) and 2x so far in `9094039`
> (23:15:54 UTC, then supervisor attempt 1 ended at 02:07:17 UTC). The seat is
> left looping (decision 2026-11-17). Fix idea, untested: `dcp.save` on a gloo
> process group; the `.metadata` is 1.25 GB, and the September stack saved the
> same plan.
>
> - **Oct 18-19, umbrella `8938159`:** the constant-LR chain went NaN on every
>   step from 11,101 through 11,148 (`loss=nan grad_norm=nan`, ~20% MFU), with
>   the optimizer state corrupted rather than an infrastructure fault. Its
>   step-11,200 save is empty (no shards, no `.metadata`). The last good
>   checkpoint on that chain stays `step-11100`.
> - **Oct 20, fixedpos fork (PR #66):** every 20B checkpoint had stored
>   `consumed_samples=0`, so each restart replayed the data stream from sample 0
>   ([resume-position analysis](../../../../guides/blendcorpus-resume-position.md)). The chain was forked from `step-10800`
>   into `...-constlr-from9000-fixedpos` with the data position restored
>   ([journal](../../../../journal.md#2026-10-20-aurora----umbrella-nan-fixedpos-fork-boost-queued)). The head is behind 11,100 on purpose.
> - **Nov 9-11, umbrella `9053470`:** trained 10,801 -> 10,882 on
>   `frameworks/2026.1.0` (loss 2.538 -> 2.462, 278 TPS/GPU, 13.9% MFU), hung
>   once after 10,854, and saved nothing new ([write-up](../../../2026-11-11-umbrella-2088n.md)).
>
> The charts below include the NaN leg, so their "step 11,147" is the last logged
> step, not the resumable head.
>
> **Previous status (2026-09-30): NOT RUNNING.** Umbrella `8870515` advanced the constant-LR fork to
> a disk-verified **step 11,100** (**1,117.4B tokens**). It logged through step
> 11,190, but step 11,200 is an empty placeholder and is not resumable. Tail
> eval `8880564` finished with PBS exit 0 and a fresh seven-measurement result:
> HellaSwag `acc_norm=0.6875`, ARC-Easy `acc=0.7050`, Winogrande `acc=0.5983`,
> PIQA `acc_norm=0.7682`, OpenBookQA `acc_norm=0.3740`, BoolQ `acc=0.6303`, and
> ARC-Challenge 25-shot `acc_norm=0.4437`.
> a disk-verified **step 11,100**. It logged through step 11,190, but the
> step-11,200 directory is an empty 4-KiB placeholder and is not resumable.
> The seat then exhausted seven supervised launches: five longer attempts
> ended 143, followed by two 27--28 second PALS RPC launch failures against
> `x4418c3s1b0n0` and a `stuck_pre_training`/127 stop. The parent finished
> `Exit_status=143` after that node requested job termination.
> Tail eval retry `8880289` for step 11,100 failed closed during DCP conversion:
> the current fused-QKV model expected
> `layers.0.attention.qkv_linear.wqkv.weight`, which the historical checkpoint
> schema does not contain. No fresh `results.json` was produced.
> Historical-schema canary `8880334` finished with PBS `Exit_status=143` while
> loading the DCP and produced no HF safetensors or `results.json`. Follow-up
> source `2f2787faf7` pins large eval outputs to Flare. Canary `8880485` then
> produced a 38.6-GiB HF shard but finished `Exit_status=1`: its config and
> lm-eval overlay paths resolved under the output root, leaving no `config.json`
> and no `results.json`. Eval-only control `8880551` reused the shard and reached
> lm-eval, but finished after 44 seconds with `Exit_status=1` because the HF
> directory still lacked `config.json`; no result was written. Asset-repair
> retry `8880564` finished after 01:20:11 with PBS `Exit_status=0` and produced
> a fresh nonempty `results.json`. All seven measurements were finite, including
> HellaSwag `acc_norm=0.6875`, ARC-Easy `acc_norm=0.6814`, and ARC-Challenge
> 25-shot `acc_norm=0.4437`. This accepted result cleared the sibling gate;
> 20B-256 step-17,500 eval `8880658` started in `capacity` at 09:14 CDT.
>
> The progress table below is detailed only through step-5,400 (2026-07-07);
> everything from step-5,400 to the current head was carried by the ~2,098N
> 5-chain umbrellas in seat t1 and is recorded per-dispatch in the
> [dispatch log](../../../dispatch-log.md), not here.
>
> **History.** **Advanced 2026-07-03** onward via the
> native `ezpz --auto-retry` relaunch (`8638793`, resumed step-4,400 ->
> step-5,109) and its `afterany` continuation `8638795`, which carried
> the head from step-5,100 through step-5,400; a 16N `capacity`-queue
> bridge (`cap_20b512_16n.sh`, GAS=32 -> GBS=12288 bit-identical) then
> crept it 6,000 -> step-6,100 during prod-queue starvation (ckpts
> persisted every 25-100). This ended the long stall:
> the chain had been stuck at step-4,400 since 2026-05-29 under
> `small`-queue contention, and its legacy `failover_lib.sh`
> continuations kept dying to bad-node blind-swap (see the
> [20B 512N relaunch report](../../../../experiments/agpt/aurora/20260701-20b-512n-relaunch-autoretry.md)).
> Continuation `8647383` (cont2) was Q'd behind the head at the time; the
> stale legacy conts (8521631/8534294) were superseded by the autoretry
> chain, which was in turn superseded by the umbrellas.
>
> **Latest eval:** step 11,100 (`8880564`, accepted 2026-09-30). See the eval
> page for all seven metrics and the shot-count distinction.
> **Latest eval:** the production-tail backfill at step 10,900 (`8846649`)
> finished successfully on 2026-09-21: HellaSwag `acc_norm` 0.6804,
> ARC-Easy `acc` 0.6965, ARC-Challenge 25-shot `acc_norm` 0.4334, and
> Winogrande `acc` 0.5777. See the eval page for all seven tasks and the
> shot-count distinction.

### 2026-09-29 isolated step-3,000 fork gate

The canonical production chain was not modified. One-node target-runtime
control `8878862` finished with PBS `Exit_status=25` (`Stageout_status=1`,
walltime 00:02:15). It successfully staged immutable archive SHA-256
`b8e12eecc5eb67cbe6a20e05f7f23bac322f18f58d09e243af9aa04775725e55` to
`/tmp/.venv-20b-s3000-spmd025-20260927` on allocated host
`x4415c7s7b0n0` in 48.2 seconds. The staged `bin/python` was an absolute
symlink to a login/runtime-specific `/opt/aurora/26.26.0/spack/.../python3`
that did not exist on the compute node; `bin/python3 -> python` was therefore
also non-executable. The artifact recorded
`TARGET_NODE_IMPORT_FAILED rc=25`; imports, restore, optimizer updates, and
checkpoint output were never reached. The fork remains blocked pending a
separately named compute-portable runtime archive, an allocated-node exact
import pass, and then a restore smoke with multiple finite optimizer updates
and a fresh nonempty checkpoint. A rebuilt compute-portable archive then passed
one-node staging smoke `8879160`: PBS finished with `Exit_status=0`, and the
job emitted `20B_PRODUCTION_STAGING_VALIDATED` for archive SHA-256
`3ccf3faaf8f33d9fe6dc19257a49aeb54f03d93918cf6478e35ede2e7902142e`.
Active-chat-owned two-node restore/update control `8879231` staged that archive
but failed during model parallelization before restore or training. All 24
ranks raised `ValueError: When dp_mesh_dims is provided, all parameters must be
DTensors on the full SPMD mesh ... Got plain tensor for parameter 'weight'`.
PBS finished after 00:08:27 with `Exit_status=143`; the artifact recorded
`20B_S3000_UPDATE_FAILED rc=143`, no restore or step marker, and zero checkpoint
files. The restore/update gate remains open pending a corrected SPMD/FSDP
topology control.

Corrected control `8880302` then cleared that plain-tensor defect and reached
the step-3,000 DCP load with a 24-rank pure-FSDP model, but SophiaG lazy-state
initialization exhausted XPU memory before restore completed: 62.70 GiB was
allocated per 63.98-GiB tile, 698.38 MiB reserved, and only 97.73 MiB free when
a 280-MiB allocation failed. PBS finished after 00:11:00 with
`Exit_status=143` and `Stageout_status=1`; the artifact recorded
`20B_S3000_UPDATE_FAILED rc=143`, with no training step or fresh checkpoint.
The two-node topology is below the full-state memory floor. Four-node
replacement `8880383` then ran from immutable source `f4e678c023` with TP=2,
DP-replicate=1, and DP-shard=24 across 48 ranks. It cleared the earlier memory
limit, but all ranks failed during DCP load on
`layers.0.attention.qkv_linear.wqkv.weight`, which is absent from the
historical checkpoint schema. PBS finished after 00:09:20 with
`Exit_status=143` and `Stageout_status=1`; the artifact recorded
`20B_S3000_UPDATE_FAILED rc=143`, with no step 3,001 and no fresh checkpoint.
The fork is now blocked on historical-schema-compatible restore before any
optimizer-update or checkpoint acceptance gate can run.
>
> **Eval scores:** see [`docs/evals/agpt/20b/`](../../../../evals/agpt/20b/README.md).
> **🏁 The 20B 512N sync chain is now beating 2B 256N async per token
> on every benchmark** — ARC-Easy 0.665, HellaSwag norm 0.574 at
> step-3200 (vs 2B 256N async ~0.646 / ~0.547 at step-45,500). First
> time the bigger model has outperformed the smaller one at matched
> token counts in this entire v1 experiment.

<a id="v2--20b--512n--sophiag-lr228e-5-fp32-master"></a>

## v1 — 20B @ 512N — SophiaG LR=2.28e-5 (fp32 master)

| Field | Value |
|-------|-------|
| Clone | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/` |
| Submit script | [`scripts/legacy/failover-bash-2026-06/submit_agpt_20b_aurora_venv_failover.sh`](../../../../../scripts/legacy/failover-bash-2026-06/submit_agpt_20b_aurora_venv_failover.sh) (failover wrapper: bad-node preflight + spare-swap retry; one script handles all node counts via env vars) |
| Stack | torch 2.13 venv (yeet-env tarball mode) |
| Optimizer | SophiaG, LR=2.28e-5 |
| Compile | on |
| GBS | 12,288 (LBS=2) |
| Total steps | 46,429 |
| Total tokens | 4.67T |
| Checkpoint dir | `outputs/checkpoints/agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000` (current fork; pre-fork chain remains in the path without the suffix) |
| W&B | [9tsyx5us](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/9tsyx5us) |

### Loss / Throughput / MFU

The dashboard covers W&B training through step 13,347. The Aurora
checkpoint head checked on December 17 is step 13,300.

![20B v1 512N Training](figures/production_20b_v2_512n.svg)

### Diagnostics

![20B v1 512N Diagnostics](figures/training_diagnostics_20b_v2_512n.svg)

### Tokens vs Wall Clock

![20B v1 512N Tokens vs Time](figures/tokens_vs_time_20b_v2_512n.svg)

### Progress (chain)

| Job ID | Date | Walltime | Steps | Loss (start → end) | TPS/GPU | MFU | Status |
|--------|------|---------:|------:|-------------------:|--------:|----:|--------|
| [`8460302`](#log-8460302) | 2026-05-01 | 6h | 1–300 | 12.94 → 4.95 | ~355 | ~17.7% | Walltime hit (NODE_FAIL at end). 3 ckpts saved. |
| [`8463628`](#log-8463628) | 2026-05-03 | 12h | 200–863 | 5.62 → **3.46** | ~355 | ~17.8% | Done (walltime, step-100..800 ckpts saved). |
| [`8466848`](#log-8466848) | 2026-05-07 | — | — | — | — | — | **Crashed @ startup** (127s) — `MemoryError: std::bad_alloc` in `torch.distributed.broadcast` during `set_determinism`. Intermittent: didn't reproduce on retry. |
| [`8479579`](#log-8479579) | 2026-05-11 | 12h | 800–803 | 3.46 → 3.53 | ~340 then 0 | ~17.6% then 0 | **Killed by qdel @ 5h56m** — silent hang after step 803 (logged 13:30, no further training output through 18:23). W&B heartbeat continued unchanged for 5h. New failure mode (no exit, no crash, no traceback). See [`docs/experiments/agpt/aurora/20260511-20b-n512-hang-8479579.md`](../../../../experiments/agpt/aurora/20260511-20b-n512-hang-8479579.md). |
| [`8479580`](#log-8479580) | 2026-05-12 | 12h | — | — | — | — | **Crashed @ 9min** — `rank 3220 died from signal 11` (SIGSEGV) early in init. Same `signal 9/11` Aurora NODE_FAIL pattern. No checkpoint advanced. |
| [`8481645`](#log-8481645) | 2026-05-14 | 12h | 800-1000 (logged) | 3.53 → **3.34** | ~358 (steady) | **~17.5%** | **200 fresh training steps logged**, MFU back at baseline, loss dropped 0.19 in-RAM. Killed @ 3h26m by bad node `10.115.76.36` (gloo `Connection closed by peer`). **`step-900` ckpt dir is empty on disk** — async save never finalized before the crash, so no persisted progress. Latest usable ckpt remains `step-800`. Failover wrapper had a then-undiscovered "zombie success" bug — see [failover writeup](../../../../experiments/agpt/aurora/20260521-failover-validated-8481646.md). |
| [`8505258`](#log-8505258) | 2026-05-23 | 12h | 800 → **1,414** | 3.34 → **3.09** | ~355 | ~17.8% | **SYNC mode (async disabled).** 6 ckpts step-900..step-1400 persisted. Resumed from step-800 (last persisted, from May 3 era). Walltime exit -29. **First sustained 20B 512N trajectory past step-800 since 2026-05-03 — sync-mode workaround for async-cascade fully validated.** |
| [`8505259`](#log-8505259) | 2026-05-24 | 12h | 1,414 → **2,043** | 3.09 → **2.86** | ~355 | ~17.8% | **SYNC mode.** `afterany` continuation of 8505258. 6 ckpts step-1500..step-2000 persisted. Walltime exit -29. |
| [`8507197`](#log-8507197) | 2026-05-25 → 2026-05-26 | 12h | 2,043 → **2,686** | 2.86 → **2.72** | ~355 | ~17.8% | Done (walltime, exit -29). **SYNC mode.** `afterany` continuation, ran 21:12 → 09:01. 6 ckpts step-2100..step-2600 persisted. |
| [`8507200`](#log-8507200) | 2026-05-26 → 2026-05-27 | 12h | 2,600 → **3,270** | 2.72 → **2.65** | ~355 | ~17.8% | Done (walltime, exit -29). **SYNC mode.** `afterany` continuation of 8507197, ran 21:01 → 03:43. 6 ckpts step-2700..step-3200 persisted. |
| [`8508214`](#log-8508214) | 2026-05-27 → 2026-05-28 | 12h | 3,270 → **3,806** | 2.71 → **2.60** | ~340 | ~17% | Done (walltime exit -29). **SYNC mode.** `afterany` continuation of 8507200; ~14h Q delay in `small` queue, started 21:26. 6 ckpts step-3300..step-3800 persisted. |
| [`8509393`](#log-8509393) | 2026-05-28 → 2026-05-29 | 12h | 3,806 → **4,419** | 2.60 → **2.51** | ~336 | ~16.8% | Done (walltime exit -29). **SYNC mode.** `afterany` continuation; ran until 12:01. 6 ckpts step-3900..step-4400 persisted. 19 in-memory steps past last ckpt save wasted. |
| [`8513546`](#log-8513546) | 2026-05-30 → 2026-05-31 | 12h | 4,400 → — | — | — | — | **SYNC mode.** `afterany` continuation. Failover wrapper retried multiple attempts, all exited 143. **No new ckpt persisted past step-4,400.** |
| [`8514610`](#log-8514610) | 2026-05-31 → 2026-06-01 | 12h | 4,400 → — | — | — | — | **SYNC mode.** `afterany` continuation. Hit `MemoryError: std::bad_alloc` in `torch.distributed` (same intermittent 6,144-rank init failure as 8466848). Failover retries also failed. **No new ckpt persisted past step-4,400.** |
| [`8516701`](#log-8516701) | 2026-06-02 | 12h | 4,400 → **4,501** (in-RAM) | 2.51 → 2.51 | ~330 | ~16.5% | **SYNC mode.** `afterany` continuation. Trainer advanced to step 4,501 by 22:39, then PBS killed mid-checkpoint-save at 22:38:49 → left **empty 4-KB `step-4500/` dir** (no `.distcp` shards). Failover wrapper retried (exit 127) without recovery. **No new ckpt persisted past step-4,400.** See [Recovery](#recovery). |
| [`8521624`](#log-8521624) | 2026-06-04 | 12h | 4,400 → **4,520** (in-RAM) | 2.51 → 2.51 | ~225 | ~11.2% | **SYNC mode.** `afterany` continuation. Ran 11:04 → 15:58 (4h54m), Exit_status 143 (SIGTERM). Trainer advanced to step 4,520 in-RAM but the only ckpt-dir candidate (step-4,500) was the empty placeholder from 8516701 — no shards landed in this run either. **No new ckpt persisted past step-4,400.** |
| [`8521625`](#log-8521625) | 2026-06-06 | 12h | 4,400 → **4,600** (in-RAM) | 2.51 → 2.50 | ~341 | ~17.0% | **SYNC mode.** `afterany` continuation, ran 02:39 → 13:14 (10h34m), Exit_status 143. Trainer reached step 4,600 in-RAM. No new persisted ckpt — empty `step-4500/` placeholder still in the way. **No new ckpt persisted past step-4,400.** |
| **<a id="log-8521628"></a>`8521628`** | 2026-06-10 | 4h | 4,400 → **4,500** | 2.51 → ~2.51 | — | — | **🏁 SYNC mode.** `afterany` continuation, ran 01:27 → 05:32 (4h04m), Exit_status 143. **step-4,500 persisted cleanly** (the renamed `step-4500.bak-empty-20260606-170503/` placeholder no longer blocked the save). **First new persisted ckpt in 12 days** (since 2026-05-29's step-4,400). After the step-4,500 save, failover attempt 4 hit the same intermittent `MemoryError: std::bad_alloc` at `set_determinism` rank 3,195 — wrapper exhausted 3 retries (exit 143). +1 ckpt persisted. 8521632 (cont12) Q'd to resume from step-4,500. |
| [`8638793`](#log-8638793) | 2026-07-05 | 12h | 4,400 -> **5,109** | (reload blip 6.03) -> **2.54** | ~365 | ~18.2% | **Native `ezpz launch --auto-retry` relaunch** (torch 2.13 venv, ezpz 0.21.3). Resumed cleanly from step-4,400 after the legacy sync chain stalled; ran to step-5,109. step-4,500..5,100 persisted every 100. First forward progress in ~25 days. |
| [`8638795`](#log-8638795) | 2026-07-07 | 12h | 5,100 -> **5,400** | 2.52 -> **2.47** | ~376 | ~18.7% | **`afterany` continuation** of 8638793 (native auto-retry). step-5,200..5,400 persisted. Advanced during the multi-umbrella queue wait (umbrella 8648363 never won a slot; this standalone carried the chain). |
| `8731758` | 2026-08-04 | -- | -> **7,251** | -- | -- | -- | Individual 516N dispatch; ran before umbrella 8744245 and carried the chain to step-7,251. |
| umbrellas `8714502`..`8764675` seat t1 | 2026-08-05..08-20 | 12h-24h | 6,801 -> **10,699** | 2.33289 -> **2.41076** | ~332 (mean) | ~16.6% (mean) | Carried by the ~2,098N 5-chain umbrella in seat t1 across eight dispatches. TPS/MFU are means over the committed metric store, which covers 6,801-9,694 of this range. Per-dispatch ranges: 8714502 6,801->7,149; 8714503 7,251->7,654; 8744245 7,601->8,000+; 8744247 idle-watchdog kill during a silent DCP load; 8756070 8,701->9,109; 8756957 9,101->9,695; 8760249 9,601->10,200; 8764675 10,101->10,699. Ckpt head **10,600**. See the [dispatch log](../../../dispatch-log.md). |
| `8773440` t1 | 2026-08-26 | 12h | **0 steps** | -- | -- | -- | **Never started.** Both 512N seats in this umbrella failed to launch; the reason was not established at the time. The 20B-256 seat in the same job did train. |
| umbrellas `8784462`..`8812215` t1 | 2026-09-05..12 | -- | 9,001 -> **10,593** | 2.26709 -> **2.41296** | -- | -- | Constant-LR fork legs. `8784462`, `8808931`, and `8812215` advanced the persisted head through step 10,500; `8784460` and `8808932` made no progress after startup failures. |
| `8828611` t1 | 2026-09-16/17 | -- | 10,501 -> **10,905** | 2.26607 -> **2.31773** | -- | -- | Three attempts; the first two logged 10 and 41 steps without a save, and attempt 3 persisted step 10,900. |
| `8828612` t1 | 2026-09-19/20 | -- | **0 steps** | -- | -- | -- | Both attempts died during startup with `std::bad_alloc`; the checkpoint head remained 10,900. The sibling 20B-256 seat advanced to persisted step 16,000. |
| `8870515` t1 | to 2026-09-25 | -- | 10,901 -> 11,190 | -- | -- | -- | Persisted step-11,100 (Sep 25); the step-11,200 save was interrupted. |
| `8938159` | 2026-10-18/19 | 24h | 11,101 -> 11,148 | **nan** | -- | ~20% | NaN every step, optimizer corrupted; step-11,200 empty. Led to the fixedpos fork from step-10,800 ([journal](../../../../journal.md#2026-10-20-aurora----umbrella-nan-fixedpos-fork-boost-queued)). |
| `9053470` t0 | 2026-11-09/11 | 4h26m (umbrella) | 10,801 -> 10,882 (fixedpos) | 2.538 -> 2.462 | 278 | 13.9% | Hung once after 10,854; watchdog restart from step-10,800; no new checkpoint ([write-up](../../../2026-11-11-umbrella-2088n.md)). |
| `9076330` | 2026-11-14/15 | 12h | 10,801 -> 10,900 (x4) | -> 2.461 | -- | -- | Every run died in the `step-10900` save; head unchanged at step-10,800 ([journal](../../../../journal.md)). |
| `9094039` seat 0 | 2026-11-16- | 24h (umbrella) | 10,801 -> 10,900 (x2), then 10,801 -> 10,863+ | 2.538 -> 2.461 | -- | 1-15% | **Running, cannot save.** `step-10900` save segfaults ~40 min in (DCP save planning, `PMPI_Wait`); ezpz auto-retry, then supervisor attempt 2. Left looping ([write-up](../../../2026-11-16-umbrella-9094039.md)). |
| `9093715` (per-chain) | 2026-11-18/19 | 12h | 10,801 -> 10,810 (x5) | -- | -- | -- | Walltime. Every attempt `signal 11` in `dcp_save` at `step-10810`; head stays `step-10800`. |
| `9107532` seat 0 | 2026-11-22/23 | 24h (umbrella) | 10,801 -> 11,470 (**256N**) | -> 2.43503 | -- | -- | Walltime. First saves since September: `step-10900`..`step-11400`, 907-941 s each ([write-up](../../../2026-11-22-umbrella-9107532.md#seat-0-20b-512-saves-at-256n)). |
| `9143762` seat 0 | 2026-11-30 | 2h42m (umbrella) | 11,401 -> 11,465 | -> 2.435 | -- | -- | PBS `-14` (node down in seat 2's slice); no new save ([write-up](../../../2026-11-30-umbrella-9143762.md)). |
| `9144388` seat 0 | 2026-11-30/12-01 | 9h12m (umbrella) | -> 11,639 | -> 2.426 | -- | -- | PBS `-14` (node power failure in seat 5's slice); head `step-11600` ([write-up](../../../2026-12-01-umbrella-9144388.md)). |
| `9146603` seat 0 | 2026-12-01/03 | 24h (umbrella) | 11,601 -> 12,075 | -> 2.418 | -- | -- | Walltime; head `step-12000` ([journal](../../../../journal.md) 2026-12-03). W&B `5g8u24y4`/`9gzw7mhy`/`4xyrivzo`. |
| `9155162` seat 0 | 2026-12-05/06 | 24h (umbrella) | 12,001 -> 12,320 | -> 2.411 | -- | -- | Died mid-run (XPU OOM on restart); head `step-12300` |
| `9176336` seat 0 | 2026-12-10/11 | 24h (umbrella) | 12,301 -> 12,938 | -> 2.397 | -- | -- | Walltime; head `step-12900`. Single attempt, no retries. Console log not yet in W&B |

**Latest checkpoint:** step-13,300 in the fixedpos fork, written by umbrella
`9176668` on 2026-12-14 (disk-audited on Aurora 2026-12-17). (Corrected
2026-12-04: this line used to date the audit 2026-11-17, before `step-12000`
existed.) The previous constant-LR chain's last good
checkpoint is step-11,100; its step-11,200 is an empty interrupted save.

**Cumulative steps:** 13,300 resumable (disk-confirmed); 13,347 logged (W&B `pfkukwqe`)

**Tokens consumed:** 13,300 x 12,288 x 8,192 = 1.339T tokens (28.6% of 4.674T target)

**Loss:** 2.3873 at step 13,314, the last row of the newest W&B run
(`jryaexwg`, 2026-12-14; one step, unsmoothed). The
[metrics store](../../../metrics/README.md) (`20b_v2_512`) was last exported
2026-12-03 and stops at 12,075.

### Recovery

From 2026-05-03 (after `8463628`) through 2026-05-22, every 20B
512N dispatch failed in the same async-save cluster cascade: a
fresh dispatch resumed from step-800, ran ~100 steps cleanly,
and died at the first checkpoint save. Multiple wrapper attempts
inside each dispatch hit the same failure. Across three+ weeks
and a dozen+ dispatches, **zero new ckpts persisted past step-800.**

`8505258` (2026-05-23) ran with `CHECKPOINT_ASYNC_MODE=disabled`
and advanced the chain by 614 steps, persisting 6 ckpts. `8505259`
(`afterany` continuation) added another 629 steps and 6 more ckpts.
`8507197` (2026-05-25 → 05-26) added 643 more steps + 6 more ckpts;
`8507200` (2026-05-26 → 05-27) added another 670 steps + 6 more ckpts.
The chain now sits at step **3,270, loss 2.65**, with **24 ckpts
persisted** across four consecutive sync-mode dispatches. **Loss
descended 2.86 → 2.65 in 1,227 steps** — the v1 fp32 master chain
is converging cleanly.

`8508214` (next continuation) was **Q in `small`** since 03:44 and
had not started -- Aurora capacity for the `small` queue was exhausted at
the time. Capacity (not async-cascade or any other bug) was the bottleneck
for the 20B 512N trajectory, and as of 2026-08-30 it still is: the chain is
idle behind `8784460`.

The same sync-mode fix is now validated for the 2B 512N chain (see
[`8506221` on the 2B 512N page](../../2b/n512/README.md#recovery)).
Note the preflight gotcha from that 2B work: the wrapper's default
120s smoke-test timeout doesn't scale to 6,144-rank DDP init.
Default is now 600s + `--train-iters 5`.

#### Issues in the 2026-05-29 -> 2026-06-09 window (historical)

- **2026-05-29 -> 2026-06-09 (~10 days): chain stalled in queue.** Aurora
  `small` queue has been heavily contended. Six continuations
  (`8513546`, `8514610`, `8516701`, `8521624`, `8521625`, `8521628`)
  have been Q'd over this window; the first five ran (the last,
  `8521628`, is still Q at the time of writing) and **none of
  those five persisted a new checkpoint past step-4,400.**
- **2026-06-02 22:38:49: empty `step-4500/` placeholder created.**
  `8516701` advanced to step 4,500 in-RAM and entered the
  checkpoint-save path; PBS killed the job mid-save before any
  `.distcp` shard landed. The resulting `step-4500/` directory was
  4 KB with zero shards — a non-resumable placeholder. Subsequent
  continuations (`8521624`, `8521625`) saw the empty dir, never
  successfully replaced it, and so could not save fresh ckpts past
  step-4,400 either.
- **2026-06-06: empty placeholder renamed to unblock chain resume.**
  `step-4500/` was renamed to
  `step-4500.bak-empty-20260606-170503/` (preserved per the
  `backup`-instead-of-`rm` rule) so the next dispatched continuation
  resumes cleanly from step-4,400 without the half-written `step-4500/`
  in the way.
- **Walltime is the proximate killer.** All five dispatches that ran
  in this window exited 143 (SIGTERM). At ~340 TPS/GPU sync mode the
  20B 512N config has very little margin: a 12h slot covers ~600
  steps of training but checkpoint saves cost ~21min each, so a
  late-arrival start that crosses a 100-step boundary inside the save
  window is at high risk of losing the save to walltime SIGTERM.
  This is the same "in-RAM steps past last ckpt save wasted" pattern
  that cost 8509393 19 steps on 2026-05-29.

### Logs

| Job ID | Path |
|--------|------|
| <a id="log-8460302"></a>`8460302` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512.o8460302` |
| <a id="log-8463628"></a>`8463628` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-chain1.o8463628` |
| <a id="log-8466848"></a>`8466848` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-chain2.o8466848` (startup crash) |
| <a id="log-8479579"></a>`8479579` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-chain2.o8479579` |
| <a id="log-8479580"></a>`8479580` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-chain3.o8479580` |
| <a id="log-8481645"></a>`8481645` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-chain1.o8481645` |
| <a id="log-8505258"></a>`8505258` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-sync-chain1.o8505258` |
| <a id="log-8505259"></a>`8505259` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-sync-chain2.o8505259` |
| <a id="log-8507197"></a>`8507197` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont.o8507197` |
| <a id="log-8507200"></a>`8507200` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont2.o8507200` |
| <a id="log-8508214"></a>`8508214` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont3.o8508214` |
| <a id="log-8509393"></a>`8509393` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont4.o8509393` |
| <a id="log-8513546"></a>`8513546` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont5.o8513546` |
| <a id="log-8514610"></a>`8514610` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont6.o8514610` |
| <a id="log-8516701"></a>`8516701` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont7.o8516701` |
| <a id="log-8521624"></a>`8521624` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont8.o8521624` |
| <a id="log-8521625"></a>`8521625` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-v2-failover-sync-cont9.o8521625` |
| <a id="log-8638793"></a>`8638793` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-autoretry-resume.o8638793` |
| <a id="log-8638795"></a>`8638795` | `/flare/AuroraGPT/foremans/runs/agpt-20b-v2/torchtitan-ezpz/agpt-20b-n512-autoretry-cont.o8638795` |

> **Note on 8466848 crash:** `set_determinism` calls `torch.distributed.broadcast(seed_tensor, src=0)` and one rank hit `std::bad_alloc`. This is the same failure mode that killed both 1024N attempts (8463182, 8463183) on 2026-05-04 — but at 6,144 ranks (512N) instead of 12,288 (1024N). The previous 20B 512N run (8463628, 4 days earlier) succeeded at the same scale and same script, and so does the resubmit (8479579), so it's intermittent. See [`memory/project_1024n_init_crash.md`](.) — that memory's "1024N only" claim is stale; the bug fires unpredictably at 512N+ but is not reliably triggered.
