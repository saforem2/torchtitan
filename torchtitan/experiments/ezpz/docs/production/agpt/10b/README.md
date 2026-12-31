# Production Training — agpt 10B (9.48B), OLMo-3 tokenizer, 4K

> **Last updated:** 2026-12-31 (fresh-init 10B pair in `9238740` logged `step-5693` / `step-5804` (last checkpoints `step-5600` / `step-5800`), both clean; resubmit `9295826` queued with fresh `RUN_TAG=20261231`). Earlier: 2026-12-17. Aurora status row read from disk and W&B
> 2026-12-17; job rows from the umbrella write-ups and
> [journal](../../../journal.md) 2026-12-03;
> Sirius/Polaris rows re-read on both machines (checkpoint dirs, job logs,
> `qstat`) 2026-12-17; no `foremans` jobs are queued on either.

The agpt-v2 9.48B model: `10b_olmo2tok` geometry (dim 4096, 48 layers, 32 heads,
8 KV heads, vocab 100352), OLMo-3 tokenizer (byte-identical to OLMo-2-1124-7B),
4096-token sequences, text tokenized on the fly by Grain. Its 4.64B twin is
[agpt 4B](../4b/README.md).

> **2026-12-31 — fresh v2 10B pair.** `9238740` seats 3/4 (`agpt-v2-10b-4k-olmo-mix`, 256N, GBS 6144, `LR=7e-5`, fresh init, `RUN_TAG=20261219`) ran cleanly to 2026-12-23 04:45 UTC when PBS killed the job at the 24h walltime. Steps: seat 3 logged `step-5693` (loss 2.783, resumable checkpoint `step-5600`); seat 4 logged `step-5804` (loss 2.796, resumable checkpoint `step-5800`). No NaN, no allreduce errors. This pair is the only clean datapoint for the fresh v2 recipe at GBS 6144. `9295826` resubmits both under `RUN_TAG=20261231`. A separate 10B in the same run family was rolled back to `step-32400` on 2026-12-14 (see above); the `20261219` checkpoints are not related to that roll-back.

## Status

| Machine | Config | Shape | Head | Now |
|---|---|---|---|---|
| Aurora | `agpt_v2_10b_4k_olmo_mix` | 512N, GBS 6144 | `step-32400` | idle: loss 2.436 at 32,400 (W&B `rzdnx8ju`); 0.815T (17.4%). Two later relaunches did not advance it: `7ys8bzdk` (Dec 10) trained 32,501-32,555, and `sd109633` (Dec 13) logged NaN at every step 32,501-32,534. `step-32500` and `step-32534` were set aside as `*.pre-rollback-20261214`. |
| Sirius | `agpt_10b_olmo3_polaris` | 8N (32 GPUs), GBS 32 | none complete (`step-100` has 32/32 shards, no `.metadata`) | idle: last job `33537` trained 1 -> 200 (loss 6.294), then Gloo `Connection closed by peer` and `FAILOVER STOP: exhausted` (rc=143) |
| Polaris | `agpt_10b_olmo3_polaris` | 16N / 32N | -- | failed before step 1 on 2026-11-24: `7832132` / `7832133` (`torch.distributed` has no `set_timeout`, `FAILOVER STOP: stuck_pre_training`); nothing queued |

Aurora `9076371` trained 1 -> 5000 at 512N and saved `step-4900` (loss 2.837). The 6144-rank reload of `step-4900` then stalled until the replica-aware load (#114, pin `e106d3aac`) went into umbrella `9107532`; since then the seat loads on its first attempt. Sirius has no complete checkpoint: `step-100` holds all 32 shards (written 2026-11-14 18:05 and 18:44 UTC) but no `.metadata`.

## Aurora: 512N

| | |
|---|---|
| Config | `agpt_v2_10b_4k_olmo_mix` (`10b_olmo2tok_dp12`: hidden 11520 for even FSDP sharding) |
| Data | raw olmo-mix-1124 JSON; 512N reads `olmo-mix-dp6144.txt` (sorted), see below |
| Optimizer | AdamW `7e-5`, 2000 warmup. Scaled from the LR finder, not validated at a fixed LR. |
| Checkpoints | `agpt-v2-10b-4k-olmo-mix-n768-20261109/` is empty; 512N writes `agpt-v2-10b-4k-olmo-mix-n512-20261111/` (head `step-27100`) |
| W&B | `12fv8yur`, `8qp5o62y`, `uzp907ru`, `znmzohyl` (the failed 768N attempts); `9146603`: `tygtm2rs` ([journal](../../../journal.md) 2026-12-03) |
| Pin | `6ad208b` through Nov 19; `e106d3aac` (replica-aware load backport) from `9107532` on |

| Job | Dates | Shape | Outcome |
|---|---|---|---|
| `9055264` | -- | 2N | step-1 loss 11.99, the expected value |
| `9053470` seat 4 (umbrella) | Nov 9-11 | 768N, 9216 ranks, GBS 9216 | step-1 loss **17788**, **24202**, **38478** on three fresh attempts, then a oneCCL scale-out allreduce failure (`atl_comm->wait fails`) and `FAILOVER STOP: deterministic_failure`; two more attempts stuck before training |
| `9076371` | Nov 14-15 | 512N, 6144 ranks, GBS 6144 | fresh start, `1 -> 5000`, loss `-> 2.837`; 12h walltime. Saved `step-4900`. Step-1 loss normal. |
| `9094039` seat 4 (umbrella) | Nov 16 | 512N, 6144 ranks, GBS 6144 | three `step-4900` reloads, each killed by the 3600 s idle watchdog mid-load (`rc=143` after 4819 s, 4723 s, 4656 s); seat stopped with `trainer-4.nan-stop` at 21:52 UTC. [Write-up](../../2026-11-16-umbrella-9094039.md). |
| `9091888` (per-chain) | Nov 18 | 512N, 6144 ranks, GBS 6144 | 5 attempts, no training step logged: each stalled loading `step-4900` (`rc=124`/`127`/`143`); PBS ended the job after 3h32m (`Exit_status=-14`) |
| `9107532` seat 4 (umbrella) | Nov 22-23 | 512N, GBS 6144, pin `e106d3aac` | `4901 -> 14200`, loss `-> 2.55434`; 24h walltime; head `step-14100` (`step-14200` empty, quarantined) ([write-up](../../2026-11-22-umbrella-9107532.md)) |
| `9143762` seat 4 (umbrella) | Nov 30 | same | `14101 -> 14815`, loss `-> 2.551`; PBS `-14` after 2h42m; head `step-14800` ([write-up](../../2026-11-30-umbrella-9143762.md)) |
| `9144388` seat 4 (umbrella) | Nov 30-Dec 1 | same | `-> 18300`, loss `-> 2.509`; PBS `-14` after 9h12m; head `step-18200` (`step-18300` empty) ([write-up](../../2026-12-01-umbrella-9144388.md)) |
| `9146603` seat 4 (umbrella) | Dec 1-3 | same | `18201 -> 27173`, loss `-> 2.455`, 9.4% MFU (store); 24h walltime; head `step-27100`; empty `step-27173` quarantined to `outputs/checkpoints-quarantine-20261203/` ([journal](../../../journal.md) 2026-12-03) |

- Unverified inference from the umbrella write-up: oneCCL scale-out allreduce is
  broken at 9216 ranks on this stack. The 4B trained normally at 6144 ranks, so
  the 10B moved to 512N.
- At 768N every attempt spent ~53 min on one `/home` HF datasets lock before
  step 1. The resubmission uses a per-node `/tmp` cache.
- `9076371` was submitted before the manifest shuffle fix and still reads the
  sorted manifest. (Superseded 2026-12-04: the umbrella scripts default
  `MANIFEST_V2_10B` to the sorted `olmo-mix-dp6144.txt`, `umbrella-20261130.pbs` at `422adebb36`,
  L183, so the chain stays on the sorted order unless overridden; the instruction
  below applied only before `9076371` started.) To start on the shuffled order, resubmit with
  `-v MULTI_ONLY=4,MANIFEST_V2_10B=/flare/AuroraGPT/foremans/scratch/umbrella-v2-manifests/olmo-mix-dp6144-shuf0.txt`
  before it starts
  ([umbrella write-up](../../2026-11-11-umbrella-2088n.md#resubmission-2026-11-11)).

Charts from W&B (`21detr4f`, `9076371`, steps 1-5000; regenerated 2026-11-17). The 2026-12-03 store reaches 27,173 but has no rows 5,000 -> 18,201 ([metrics README](../../metrics/README.md)):

![Aurora 512N: loss, throughput, MFU](n512/figures/production_10b_v2_512n.svg)

![Aurora 512N: grad norm, learning rate, max loss](n512/figures/training_diagnostics_10b_v2_512n.svg)

![Aurora 512N: tokens vs time](n512/figures/tokens_vs_time_10b_v2_512n.svg)

## Sirius: 8N hedge on Dolma

Full detail: [Sirius hedge report](../sirius-olmo3-5b-10b.md).

| | |
|---|---|
| Config | `agpt_10b_olmo3_polaris` (Dolma raw JSON via Grain) |
| Optimizer | AdamW `4.64e-4` (GBS=6144 finder basin) |
| Batch | 32 GPUs, GBS 32 x 4096 = 131K tokens/step |
| FSDP | FFN 11264, `% 32 == 0` |

| Job | Steps | Loss | Outcome |
|---|---|---|---|
| `33469` | `1 -> 200` | `12.00 -> 6.38` | `E 143`, no spare node (`FAILOVER STOP exhausted`); `step-100` saved |
| `33488` | `200` steps | `12.00 -> 6.19` | Gloo crash on `x3200c0s13b0` at step 200; resubmit rejected (allocation spent) |
| `33526` | fresh `1 -> 2` | `12.01 -> 11.86` | stopped |
| `33527` | fresh `1 -> 200` | `12.03 -> 6.33` | died at step 200 |
| `33528` | fresh `1 -> 19` | `12.02 -> 8.64` | stopped |
| `33529` | fresh `1 -> 200` | `12.01 -> 6.30` | died at step 200 |
| `33537` | fresh `1 -> 200` | `12.02 -> 6.294` | died after step 200: Gloo `Connection closed by peer` and 1800 s timeouts, `FAILOVER STOP: exhausted (no spare nodes left, rc=143)` |

**Every attempt dies at step 200.** `33469`, `33488`, `33527`, `33529` and `33537` each reached
exactly step 200 and stopped with `FAILOVER STOP`. In `33529` the traceback is in
the async checkpoint path (`_wait_for_saving` -> DCP `save` -> `all_reduce("write")`
-> Gloo `gather_object`): `Connection closed by peer`, then other ranks exit 1 or die
on signal 15. Each restart begins at step 1 because the earlier `step-100` was left
corrupt, so the run never gets past 200. Cause not established; one candidate is
host memory while staging the ~100 GB checkpoint. A synchronous-checkpoint run would
show whether the async path is the trigger.

Throughput 182-186 TPS/GPU, MFU 3.8%. The run shows FSDP2 at 32 GPUs trains this
geometry without the uneven-sharding error, which the Polaris 32N job needs.

Charts (Sirius 8N, current attempt `e4ejewmg`, from W&B via `plot_production_wandb.py`):

![Sirius 8N, current attempt `e4ejewmg`: loss, throughput, MFU](n8/figures/production_10b_sirius_8n.svg)

![Sirius 8N, current attempt `e4ejewmg`: grad norm, learning rate, max loss](n8/figures/training_diagnostics_10b_sirius_8n.svg)

![Sirius 8N, current attempt `e4ejewmg`: tokens vs time](n8/figures/tokens_vs_time_10b_sirius_8n.svg)

## Polaris: 16N and 32N on Dolma

Same config as Sirius; GBS 64 at 16N, 128 at 32N. Both jobs waited from
Nov 9, started 2026-11-24, and failed before step 1 with
`AttributeError: module 'torch.distributed' has no attribute 'set_timeout'`
and `FAILOVER STOP: stuck_pre_training`. Nothing is queued.

## Links

- [Umbrella `9053470` and per-seat resubmission](../../2026-11-11-umbrella-2088n.md)
- [Sirius hedge report](../sirius-olmo3-5b-10b.md)
- [LR finder, 10B](../../../experiments/lr-finder/agpt/10b/README.md)
- [`submit_agpt_olmo3_polaris.sh`](../../../../scripts/submit_agpt_olmo3_polaris.sh),
  [`seat-autoretry-20261111.pbs`](../../../../submit/aurora/seat-autoretry-20261111.pbs)
