# Umbrella on the merged `ezpz` tree (2026-12-04)

Goal: run the next AuroraGPT production umbrella from one merged-tree SHA
instead of three pinned worktrees (`dc6c150` for 20B-512 and the `step-3000`
fork, `151f305` for 20B-256 and 2B, `e106d3aac` for 4B/10B), and show on a
small allocation that every seat resumes its latest production checkpoint on
that tree. No production job is submitted or changed here. Umbrella `9155162`
stays queued on `umbrella-20261130.pbs`.

Status: 2B, 4B, 10B resume on the merged tree (with `6ca38fcef`). 20B (seats 0, 1, 5)
is not proven: the 4-node load fails in DCP's end-of-read `all_gather_object`
(section 4). The draft umbrella is committed and not submitted.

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

## 2. What each head contains (DCP metadata, read-only)

`workspace/umbrella-merged-20261204/inspect_ckpt.py` (untracked helper) read
`FileSystemReader(step).read_metadata()` for each head on the Aurora login
node, plus the small byte entries (`train_state`, `lr_scheduler`,
`dataloader.consumed_samples`). No tensor was read.

| seat | head key | attention keys | FFN | optimizer layout | `lr_scheduler` | dataloader state | `train_state.step` |
|---|---|---|---|---|---|---|---|
| 0 20B-512 `step-12000` | `lm_head.weight` | `qkv_linear.{wq,wk,wv}` | unfused `w1/w2/w3` | 5,790 keys, no `.fused`/`.foreach` (SophiaG: `betas, capturable, initial_lr, lr, maximize, rho, weight_decay`) | 6 keys | `consumed_samples = 30,228,480` (global) | 12000 |
| 1 20B-256 `step-24300` | same | same | same | same | 6 keys | `consumed_samples = 30,892,032` | 24300 |
| 2 2B `step-45900` | same | same | same | 1,110 keys, no `.fused`/`.foreach` | 6 keys | `consumed_samples = 174,170,112` | 45900 |
| 3 4B `step-43500` | same | fused `qkv_linear.wqkv` | fused `w13` | 3,402 keys, with `.fused`/`.foreach` (AdamW) | 1 key | Grain, per rank: `dataloader.dp_rank_{0..6143}.*` (61,442 keys) | 43500 |
| 4 10B `step-27100` | same | fused `qkv_linear.wqkv` | fused `w13` | 4,074 keys, with `.fused`/`.foreach` | 1 key | Grain, per rank, 6,144 ranks | 27100 |
| 5 20B fork `step-4000` | same | `qkv_linear.{wq,wk,wv}` | unfused | 5,790 keys, no `.fused`/`.foreach` | 6 keys | `consumed_samples = 22,941,696` | 4000 |

Each stored `consumed_samples` equals the umbrella's `RESUME_SAMPLES_*` plus
(steps since the fork) x GBS, e.g. 2B: 100,442,112 + 6,000 x 12,288 =
174,170,112. So the blendcorpus seats carry their own data position, and the
`BLENDCORPUS_RESUME_CONSUMED_SAMPLES` env value is ignored on load
(`blendcorpus_builder.py` `load_state_dict`, same logic on the merged tree).

Two memory notes are stale for these heads:

- "Every production 2B/20B checkpoint spells the head `output.weight`": not
  these. All six heads spell `lm_head.weight` and nested `qkv_linear`, so the
  key shim (`ckpt_key_compat.py`, auto-installed by `trainer.py`) has nothing
  to rename. It still covers older seeds (e.g. `step-10800`, `step-3000`) if a
  fork is ever reseeded.
- "Pre-#3623 checkpoints need the optimizer-format converter": the 2B/20B heads
  are in the old layout (1,110 keys for 2B, the count the July converter note
  gives for "old"), but the merged tree loads it through
  `prepare_legacy_native_load` (`components/checkpointer/legacy_native_dcp.py`,
  called from `ReplicaAwareCheckpointManager` when the model has a state dict
  adapter), which also maps unfused `w1/w3` to fused `w13` for both weights and
  optimizer state. The 2026-11-16 "latest" arm loaded the old-layout 2B
  `step-39900` with full optimizer state the same way (journal 2026-11-16). The
  smokes below are the check for these exact heads.

RoPE flavor per head. The checkpoint stores no flavor, so it comes from the
argv of the runs that wrote the steps:

- Seats 0, 1, 2: every leg since their forks (`step-10800`, `step-20900`,
  `step-39900`) ran `--config=agpt_{20b,2b}_real` (`umbrella-2026111{6,20}`,
  `-20261130.pbs` hardcode `config_suffix="_real"`); the 20B forks start past
  the registry switch steps (20B-512 >= 4401, 20B-256 >= 3101). cos_sin.
- Seat 5: its seed `step-3000` is complex-trained (20B-512 registry: complex
  <= 4400). Its first leg (`9107532`, trainer 5) ran `agpt_20b_real`, and step
  3001 logged loss `6.02834`, grad_norm `19.5153`, the same signature as the
  registry's measured switch on the parent chain (`6.0298` / `19.95` at 4401),
  recovering to `3.909` by step 3005. So `step-3100` .. `step-4000` are cos_sin
  and `_real` is right for the head. The fork's first ~hundred steps are a
  RoPE-switch recovery, not a clean continuation of `step-3000`.
- Seats 3, 4: `agpt_v2_*_4k_olmo_mix` use the builder default `complex`; no
  flavor variant exists.

## 3. Per-seat compatibility with the merged tree

What the merged tree (`6ca38fcef`, branch `ezpz-followups-20261204`, contains
`269f12d37`) needs to resume each head. Sources: section 2 metadata, the code
paths named, and the smokes in section 4.

| seat | head | writer tree | key renames | optimizer format | RoPE / config | dataloader state | DP layout on HEAD | other |
|---|---|---|---|---|---|---|---|---|
| 0 20B-512 | `step-12000` | `dc6c150` | none (already `lm_head`, nested `qkv_linear`) | old layout, unfused `w1/w3`; loaded by `prepare_legacy_native_load` | `agpt_20b_real` | blendcorpus `consumed_samples`, global; restored, must divide by `LBS x dp`; no exclude needed | padded `Shard(0)` on 14336-row fused `w13` unless the shard degree is a power of 2: `replicate 3 x shard 1024` at 256N | needs `6ca38fcef` (SophiaG kwarg) |
| 1 20B-256 | `step-24300` | `151f305` | none | same as seat 0 | `agpt_20b_real` | same | same | same |
| 2 2B | `step-45900` | `151f305` | none | old layout, 1,110 keys; same loader | `agpt_2b_real` | same | 11008 = 2^8 x 43 rows: `replicate 24 x shard 256` at 512N | same |
| 3 4B v2 | `step-43500` | `e106d3aac` | none | current (`.fused`/`.foreach`), loads directly | `agpt_v2_4b_4k_olmo_mix` (complex) | Grain per-rank state at dp 6144; same DP on HEAD loads it, a different DP must pass `--checkpoint.exclude-from-loading dataloader` | HSDP `shard 12 x replicate nnodes` as before | bare `--optimizer adamw`; `--optimizer=adamw` is rejected by HEAD's `train.py` |
| 4 10B v2 | `step-27100` | `e106d3aac` | none | current | `agpt_v2_10b_4k_olmo_mix` (complex) | same as seat 3 | same | same |
| 5 20B fork | `step-4000` | `dc6c150` | none | same as seat 0 | `agpt_20b_real` (cos_sin since its first leg, section 2) | blendcorpus, global | same as seat 0 | needs `6ca38fcef` |

Common to every seat:

- Token-unit batch flags (`--training.num-tokens-per-microbatch-per-dp-rank`,
  `--training.num-tokens-per-train-step`, `--training.max-context-length`)
  and `--optim.lr-scheduler.*`. The `lr_scheduler` state (6 keys for 2B/20B,
  1 for v2) restores `last_epoch`, so warmup does not restart.
- torch >= 2.16. Production has no node-local 2.16 runtime; the draft umbrella
  yeets `xpu-torch216-sync-5a7a622f16.tar.gz` to `/tmp` (section 5).
- On torch `2.16.0.dev20261015` there is no
  `torch.optim.preserve_state_dtype_on_load`; HEAD logs that optimizer state is
  cast to the parameter dtype. Parameters are fp32 on every seat, so the
  cast is a no-op here.

## 4. Load-and-continue smokes (Aurora, merged tree, read-only)

Driver: `scripts/oneoff/umbrella_merged_resume_smoke.sh`, submitted through the
`alcf-job-preflight` `submit.sh` gate (PREFLIGHT PASS each time). Venv
`xpu-torch216-sync-5a7a622f16` (torch `2.16.0.dev20261015+xpu`) from Lustre.
Each seat gets a scratch `checkpoint.folder` holding one symlink to the
production `step-N`, with `--checkpoint.load-only`; after every run the scratch
dir holds only that symlink, so nothing was written next to the production
checkpoints. W&B on. Each run is killed a few steps after the resumed step.

Small batch on purpose: 2B/20B run GBS 48 (`replicate 3 x shard NPROC/3`),
v2 runs GBS = NPROC (24) with `--checkpoint.exclude-from-loading dataloader`
(the Grain state is per rank at dp 6144). Step-1 loss is the forward pass on
the loaded weights before any update, so it is the number to compare.
Later steps run production LR on a batch 256-512x smaller and are noisier.

| seat | job | tree | ranks | load time | step-1 loss (smoke) | production loss at that step (`9146603`) | grad_norm step 1 smoke / prod | peak mem | verdict |
|---|---|---|---:|---:|---|---|---|---|---|
| 2 2B `step-45900` | `9162218` | `60b5fcb9c` | 24 | -- | -- | 2.68401 | -- | -- | FAIL: `TypeError: SophiaGOptimizer.__init__() got an unexpected keyword argument 'parallelism_context'` |
| 0 20B-512 `step-12000` | `9162222` | `60b5fcb9c` | 48 | -- | -- | 2.42427 | -- | -- | FAIL: same `TypeError` |
| 1 20B-256 `step-24300` | `9162222` | `60b5fcb9c` | 48 | -- | -- | 2.38707 | -- | -- | FAIL: same `TypeError` |
| 3 4B `step-43500` | `9162218` | `60b5fcb9c` | 24 | 165.78 s | **1.75902** (step 43501) | 2.49484 | 0.8748 / 0.1666 | 29.58 GiB (46%) | PASS (loads, trained weights; data differs, see below) |
| 4 10B `step-27100` | `9162218` | `60b5fcb9c` | 24 | 236.94 s | **1.72269** (step 27101) | 2.45116 | 1.1173 / 0.1699 | 50.10 GiB (78%) | PASS (same caveat) |
| 2 2B `step-45900` | `9162694` | `6ca38fcef` | 24 | 539.54 s | **2.67957** (step 45901) | 2.68401 | 0.6756 / 0.4191 | 52.84 GiB (83%) | PASS |
| 1 20B-256 `step-24300` | `9162715` | `6ca38fcef` | 48 | > 1,290 s, not finished | -- | 2.38707 | -- | -- | INCONCLUSIVE: still in DCP load at the 1,500 s cap |
| 0 20B-512 `step-12000` | `9162715` | `6ca38fcef` | 48 | > 1,290 s, not finished | -- | 2.42427 | -- | -- | INCONCLUSIVE: same |

Reading the rows:

- The `TypeError` is a merged-tree bug, not a checkpoint problem. Core
  `OptimizersContainer.__init__` (`components/optim/optimizer.py`) calls
  `optimizer_config.build(params=..., parallelism_context=...)` since
  `6def70fd6`; the seven wrappers in `ezpz/optimizer/containers.py` took only
  `params`. `origin/ezpz` (`cbb1cd664`) has the same code, so every
  SophiaG/Mano/Muon/SPAM/ADOPT run on the merged tree dies in
  `_initialize_optim`. Fixed in `6ca38fcef` (accept and drop the argument);
  a login-node build of `SophiaGOptimizer` with `parallelism_context=None`
  passes on the pinned checkout.
- 2B: step-1 loss 2.67957 vs 2.68401 in production (-0.0044). Steps
  45902-45907 stay in 2.64-2.77 and grad_norm in 0.55-0.60, so the SophiaG
  `exp_avg`/`hessian` state loaded through `prepare_legacy_native_load` is
  usable (a zeroed Hessian would blow the first update up). No
  `Traceback`. The log does not print the restored `consumed_samples`; the
  matching step-1 loss is the evidence that the data position carried over
  (**unverified inference**). `--dataloader.resume-consumed-samples` was null,
  so any restored position came from the checkpoint.
- 4B/10B: step-1 losses are 0.73 below production. The dataloader was
  excluded (dp 24 vs 6144), so these batches are the start of the
  `olmo-mix-dp24` manifest, not the production position; a 1.7 loss on fresh
  init would be ~10.8. The rise to ~2.0 by step 3-5 with grad_norm 4-8 is
  production LR (`1e-4`, `7e-5`, past warmup because `last_epoch` restored)
  on a 24-sample batch. These rows show the weights and the AdamW state
  load; they do not test Grain dataloader restore at dp 6144.
- 20B: model build and `replica-aware load: 1737 tensors replicated over
  dp_replicate` print ~30 s after `Loading the checkpoint`, then nothing until
  the cap. 239 GB at the 2B load rate (24 GB / 540 s on 24 ranks) is ~45 min on
  48 ranks, so the cap was too short, not evidence of a hang. Rerun with a
  6,600 s cap: below.
| 1 20B-256 `step-24300` | `9165204` | `6ca38fcef` | 48 | -- | -- | 2.38707 | -- | 23.1 GiB at failure | FAIL: ranks 24-47 `torch.OutOfMemoryError ... Tried to allocate 6155306277.47 GiB` in DCP `_load_state_dict` -> `all_gather("read")` -> `all_gather_object`, ~27 min after `Loading the checkpoint`; ranks 0-23 sit on `2 pending requests in pool 0` |
| 1 20B-256 `step-24300` | `9167096` | `696225a8a` | 48 | -- | -- | 2.38707 | -- | -- | FAIL: same frame on ranks 24-47, now `EOFError: Ran out of input`, ~38 min after `Loading the checkpoint`, with `set_pg_timeouts ... 1:00:00` in effect |

20B, continued. `9165204` ran with the PG timeout at 300 s, so the first
guess was a timeout: under the replica-aware load only `dp_replicate` rank 0
(ranks 0-15 here) reads, and the other replicas wait in DCP's end-of-read
gather. `696225a8a` passes `--comm.init-timeout-seconds=3600` (smoke driver and
draft umbrella) and `9167096` confirmed the 1 h timeout was applied. It failed
the same way, earlier than the timeout. So the timeout is ruled out. What is
left:

- The failing set is exactly ranks 24-47, nodes 2 and 3, in both runs; it is
  not a replicate group (those are ranks 0-15, 16-31, 32-47). A corrupted
  `all_gather_object` payload (bogus size, then truncated pickle) on the
  second pair of nodes fits an XCCL object-gather problem on this venv at 4
  nodes (**unverified inference**). Every passing smoke ran on 2 nodes.
- Not tested: 20B on 2 nodes (does not fit, 12 bytes/param x 19.9B / 8 =
  30 GB of fp32 state per rank before activations), replicate 1 on 4 nodes
  (shard 48 is not a power of 2, padded `Shard(0)`), or the merged tree on
  the `frameworks/2026.1.0` torch (it needs >= 2.16).
- The cheapest next test: the same 4-node job with
  `--parallelism.data-parallel-replicate-degree=1 --parallelism.data-parallel-shard-degree=48`
  only to see whether the gather survives without the replica-aware plan (it
  may OOM after the load instead), and an 8-node rep-3 run to see whether the
  failure follows "nodes past the first two".

The 20B fork (seat 5) was not run; it uses the same model, optimizer and
load path as seat 0, so it would hit the same failure.

### 20B load bisect (2026-12-04 evening)

Driver knobs from `af157a50d`: `REP_BC` (replicate degree for 2B/20B), GBS =
one sample per rank above 48 ranks, and `PROBE=1`, which first runs
`scripts/oneoff/xccl_gather_probe.py` on the same ranks: it gathers each
rank's `CCL_*`/`FI_*`/`ZE_*`/`MPICH_*`/`UR_*`/`SYCL_*`/`TORCH_*`/`PALS_*` env
after `ezpz.setup_torch()` and runs `all_gather_object` three times each at
8 B, 1 KiB, 1 MiB and 64 MiB per rank, checking every payload.
`9167314` and `9167394` ran at `af157a50d` (queued before `b31863343`
landed); `9167595` ran at `a8edc694c` (contains `b31863343`).

| job | nodes / ranks | layout | probe: 8 B - 1 MiB | probe: 64 MiB | 20B-256 load |
|---|---|---|---|---|---|
| `9167595` | 2 / 24 | (2B seat) rep 3 x 8 | pass | **pass** | n/a; 2B step 45901 loss 2.67957, same as `9162694`, load 785 s |
| `9167314` (a) | 4 / 48 | rep 1 x 48 | pass | **fail**: `UnpicklingError: invalid load key, ''` on ranks 0, 4, 8, ..., 44 | OOM in `init_optim_state` (SophiaG dummy step, 63.18 GiB used): padded `Shard(0)` at shard 48, as in the 2026-11-16 note. Never reached the gather |
| `9167394` (b) | 8 / 96 | rep 3 x 32 | pass | **fail**: same error on ranks 0, 4, ..., 92 | **fail**: `EOFError: Ran out of input` in DCP `all_gather_object` on ranks **24-95**; ranks 0-23 (nodes 0-1) did not fail |

Verdict: **node count, not layout.** At 4N (`9165204`, `9167096`) the load
failed on ranks 24-47, at 8N on ranks 24-95: every rank past the first two
nodes, independent of replicate groups (rep 3 x 16 and rep 3 x 32 split the
ranks differently). Layout (a) could not be tested past its own OOM, so
"rep 1 also fails" is not shown; the replica-aware plan is not required to
explain the failure.

The probe isolates it from the checkpoint: on the same venv
(`xpu-torch216-sync-5a7a622f16`, torch `2.16.0.dev20261015+xpu`, XCCL),
`all_gather_object` of 64 MiB per rank is intact at 2 nodes and corrupt at 4
and 8 nodes. Small payloads pass everywhere. The corrupted ranks differ
between the probe (local ranks 0/4/8 on every node) and the DCP load (all
ranks on nodes 2+), so the exact pattern depends on the call, but the class
is the same: the size header or payload of a large object gather arrives
wrong.

- The bad size. `6155306277.47 GiB` = 6,609,209,789,649,288,192 bytes =
  `0x5bb8a1495e147c00`. `all_gather_object` first all-gathers one int64 size
  per rank and allocates `max(size)`; this value is not a plausible object
  size, so the size header itself arrived as garbage on the failing ranks.
  The `EOFError`/`UnpicklingError` runs are the same failure with a header
  small enough to allocate. Ranks 0-23 meanwhile sit on oneCCL `2 pending
  requests in pool 0`, consistent with the ranks having left the collective
  out of step.
- Env. In-process env is identical on every rank and node in all three
  probe jobs (38 keys); only `PALS_LOCAL_RANKID`, `PALS_NODEID` and
  `PALS_RANKID` differ. `mpiexec --envall` propagates the launch node's env,
  and `ezpz.setup_torch()` sets no node-dependent CCL/FI variable. So there is
  no per-node env difference to point at between failing and passing ranks.
- Why 20B and not 2B/4B/10B: the passing smokes all ran at 2 nodes, where
  the probe passes too. DCP load also exchanges per-rank plans through object
  collectives, and 20B's are the largest (**unverified inference** for which
  exchange first goes wrong).

Next tests (not run): the probe with `CCL_OP_SYNC=0`, with a different
`CCL_ALLGATHERV` algorithm, and on `frameworks/2026.1.0` torch at 4N to see
whether the bug is this torch 2.16 / oneCCL build. Production 20B loads at
256N succeed on the pinned trees under `frameworks/2026.1.0`, so the
merged-tree 20B seats should not move to the torch216 runtime until the probe
passes at >= 4 nodes there.

### Root cause: oneCCL allgather, >= 32 MiB per rank, not 4-byte aligned (2026-12-05)

Probe matrix jobs (`scripts/oneoff/xccl_gather_probe_matrix.sh`, 4N, no
checkpoint, preflight-gated): `9167674`, `9167704`, `9167766`, `9171227`.
Ticket-ready repro and full tables:
`scripts/oneoff/XCCL_UNALIGNED_ALLGATHER_REPRO.md` (not filed).

**Verdict.** On Aurora, an XCCL `all_gather_into_tensor` corrupts data when
the per-rank byte count is >= 32 MiB **and** not a multiple of 4, on more
than 2 nodes. Chunks at unaligned output offsets (`src * bytes`, every
`src % 4 != 0`) arrive wrong on local ranks 0, 4 and 8 of every node. 31.9
MiB passes; 32 MiB + 4 or + 8 bytes passes; 32 MiB + 1, + 2 or + 47 fails. 1
node passes; 2 nodes passed the ragged 64 MiB object probe (`9167595`). It is
the system oneCCL (`/opt/aurora/26.181.0/oneapi/ccl/2022.1/lib/libccl.so.1.0`),
loaded by both runtimes.

`all_gather_object` hits it because both torch versions pad every rank to
the largest pickle and all-gather `max_object_size` bytes per rank, an
arbitrary (usually unaligned) length:

- torch 2.13 (`frameworks/2026.1.0`, `distributed_c10d.py`
  `all_gather_object` at L3439): `input_tensor.resize_(max_object_size)`
  (L3516), then `all_gather(output_tensors, input_tensor)` into views at
  `max_object_size * i` (L3521-3525).
- torch 2.16 (venv, `all_gather_object` at L4441):
  `input_tensor.resize_(max_object_size)` (L4527), then
  `all_gather_single(coalesced_output_tensor, input_tensor)` (L4532).

So 2.13 does **not** pad differently from 2.16, and the production runtime is
not immune: the old-shape object probe failed at 32 MiB on
`frameworks/2026.1.0` too (`9167704` `fw2026-old`, `FAIL bad_reports=12`), as
did the torch-only repro (`9167766`, `9171227` `fw2026-repro`). The equal-size
object probes (`9167674`) passed only because their pickles happened to be
4-byte multiples.

| test (4N, 32 MiB) | default | `CCL_OP_SYNC=0` | `CCL_ALLGATHERV`(+`_SCALEOUT`)=`direct` / `naive` / `ring` / `multi_bcast` |
|---|---|---|---|
| ragged object-gather shape (B, C) | FAIL | FAIL | PASS (all four) |
| equal, n + 1 / + 2 / + 47 (E) | FAIL | FAIL | PASS (all four) |
| equal, n + 4 / + 8, n = 2^25 | PASS | PASS | PASS |

Versions (same in both runtimes unless noted): Level Zero loader 1.24.0,
`libze_intel_gpu` 1.6.33578 (driver `1.6.33578+77`), libfabric 2.3.1, MPICH
5.0.0 (`aurora_test.87e2045`), oneCCL 2022.1 (system); torch `2.13.0a0+gitcf30153`
vs `2.16.0.dev20261015+xpu` (+ pip `oneccl` 2022.1.2 shim). Env differs only
in `CCL_OP_SYNC=1` and `FI_MR_CACHE_MONITOR=userfaultfd` on the 2.16 side;
`CCL_OP_SYNC` was ruled out.

How this connects to the 20B load (**partly inference**): the load failed in
DCP's `all_gather_object` with the same signatures (truncated pickle, garbage
size header), only past 2 nodes, and only for 20B, whose per-rank planning
objects at 16-32 ranks per replica are the largest of any seat. The DCP
collective whose payload first crossed 32 MiB unaligned was not measured.

**Is the live umbrella `9155162` exposed?** It runs on the same oneCCL, so the
bug is present in its runtime. In practice it has not been hit: all six seats
finished their DCP loads on 2026-12-05 (20B-512 2308 s, 20B-256 2427 s, 2B 625
s then 286 s after a relaunch, 4B 1798 s, 10B 2164 s, fork 2214 s) and are
training on their curves (e.g. 20B-256 step 24439 loss 2.38525, 2B 46353
2.68211, 10B 28100 2.44806). At 256N/512N each rank's DCP objects are small,
and FSDP all-gathers are far below 32 MiB per rank (20B shard 1024, 2B 256,
v2 shard 12 = intra-node). Any new path that all-gathers >= 32 MiB per rank
with a non-4-byte-aligned count across > 2 nodes would be corrupted on
production too, and a raw tensor all-gather corrupts **silently**.

Small-allocation runs are the exposed case: a 4N/8N merged-tree 20B smoke
with shard 16-32 would all-gather multi-10s-of-MiB FSDP shards per rank; bf16
shards with an odd element count are only 2-byte aligned. Treat any
multi-node (> 2N) smoke with large shards as suspect until the workaround is
in.

Proposed workarounds (none applied):

1. Env, for the draft umbrella and smokes: `CCL_ALLGATHERV=ring` (or
   `direct`) with `CCL_ALLGATHERV_SCALEOUT` set the same. It fixes every case
   in the repro, but it also changes the algorithm for every FSDP all-gather
   in training. Needs a throughput A/B at production scale before use, and a
   run with only one of the two variables set to learn which matters.
   Not proposed for production `9155162` (not hit, and it would change the
   training collective).
   **Superseded:** on `frameworks/2026.1.0` `CCL_ALLGATHERV*` does not fix
   the repro; `CCL_ALLGATHER` does, at ~2x step time. See "Sunspot A/B"
   below.
2. Code, narrowest, in `experiments/ezpz` only: give DCP a gloo process group
   for its coordination collectives in `replica_aware_load.py`
   (`dcp.load(..., process_group=<gloo pg>)`), so plan and result object
   gathers never go through XCCL. It leaves training collectives untouched.
   Cost: a gloo PG over the world, created once at checkpoint-manager init.
   Alternative: wrap DCP's object gathers to pad `max_object_size` up to a
   multiple of 4 -- smaller blast radius per call but requires patching DCP's
   `_DistWrapper`, which is shared core code. Not implemented yet.

### Workaround 2 at 4N (2026-12-05)

`48aa946e8` passes a gloo group to `dcp.load(process_group=...)` in
`replica_aware_load.py`, created once on the first load. In torch 2.16 every
DCP coordination collective goes through that group (`_DistWrapper` at
`state_dict_loader.py` L213: plan `reduce_scatter` L295, `all_gather("read")`
L314, `barrier` L317; `utils._all_gather_keys` uses the same group). The read
path itself (`filesystem.py`, `default_planner.py`) has no collectives;
metadata is read per rank. The replica broadcast after the load stays on XCCL.

`9171318` (4N capacity, 20B-256 `step-24300`, rep 3 x shard 16, 48 ranks,
read-only):

- Planning passed on gloo: `Loading the checkpoint` 10:34:14, plan of 1737
  replicated tensors 10:34:48. (The XCCL runs passed planning too.)
- It then failed in `all_gather("read")` (L314): ranks 16-47 (the two
  non-reading replicas) hit gloo's 30 min default timeout (`Timed out waiting
  1800000ms for send/recv`). Ranks 0-15, the reading replica, never errored
  and were still reading when the driver stopped the seat at 2,687 s. No
  steps, nothing saved.
- Both repro controls hung: the driver took `MASTER_ADDR` from a sorted
  hostfile but launched on the unsorted `$PBS_NODEFILE`, so rank 0 was not on
  that host (client connect timeouts to port 29511 in `repro-*.log`).

This breaks the root-cause link to the 20B load. All three XCCL failures
(`9165204`, `9167096`, `9167394`) were in this same `all_gather("read")`,
27-38 min after `Loading the checkpoint`, and its payload is `read_data()`'s
return value, `None` (L302-311): a few bytes, never >= 32 MiB. The oneCCL
unaligned-allgather bug is real (repro above) but does not explain these
failures. More likely the non-reading ranks
sat in an XCCL collective for ~27 min waiting for the readers, which oneCCL
did not survive (**unverified inference**). The read phase is the slow part
at small allocations: 20B-256 loads took 2,427 s even at 256N on production.

`7ed0d88bd` gives the gloo group a 2 h timeout and fixes the repro hostfile.
Rerun: `9171491` (4N, `ARM_MAX=6000`, repro controls with default and ring).

### Sunspot A/B (2026-12-05)

**Sunspot default FAILS and `CCL_ALLGATHERV=ring` also FAILS.** The variable
that fixes the repro on `frameworks/2026.1.0` is **`CCL_ALLGATHER`** (not
`CCL_ALLGATHERV`). Every value that fixes it costs ~2x training step time.

Runtime: Sunspot, `frameworks/2026.1.0` (torch `2.13.0a0+gitcf30153`, the
same build as Aurora), loading the system
`/opt/aurora/26.181.0/oneapi/ccl/2022.1/lib/libccl.so.1.0` (sha256
`5407b07a00dd230c...`), libfabric 2.3.1, Level Zero loader 1.24.0,
`libze_intel_gpu` 1.6.33578. Training overlay venv
`/lus/tegu/projects/datascience/foremans/venvs/fw20-overlay-20261205`, rebuilt
`--no-deps` from the exact pins of Aurora's `FW20_VENV` (no torch). Source:
seat SHA `151f305`. Scripts: `scripts/oneoff/ccl_allgatherv_ab_sunspot.pbs`,
`ccl_sycl_serialize_repro_sunspot.pbs`, `ccl_allgather_knobs_repro_sunspot.pbs`,
`xccl_allgather_bench.py`; summary `ccl_allgatherv_ab_summarize.py`. Logs:
`/lus/tegu/projects/datascience/foremans/scratch/ccl-allgatherv-ab-ss-20261205/`.

#### Repro (4N, 48 ranks, 28 cases, `xccl_ragged_allgather_repro.py`)

Jobs `12486701`, `12486702`, `12486715`, `12486718`. Every FAIL row fails the
same 5 cases at 32 MiB with the same bad-pair counts as Aurora: `B`, `C`,
`E_pad1`, `E_pad47` (432 each), `E_pad2` (576).

| env | result | oneCCL read it? |
|---|---|---|
| default | 23 PASS / 5 FAIL | -- |
| `CCL_ALLGATHERV=ring` + `CCL_ALLGATHERV_SCALEOUT=ring` | 23 / 5 FAIL | yes: `CCL_ALLGATHERV: ring`, `CCL_ALLGATHERV_SCALEOUT: ring` |
| `CCL_OP_SYCL_SERIALIZE=1` (suggested on #203) | 23 / 5 FAIL | yes: `changed to be 1 (default:0)` |
| `CCL_ALLGATHER_SCALEOUT=ring` | 23 / 5 FAIL | yes |
| `CCL_SYCL_ALLGATHERV_MEDIUM_THRESHOLD=67108864` | 23 / 5 FAIL | yes |
| `CCL_SYCL_ALLGATHERV_CHUNKING_THRESHOLD=16777216` | 23 / 5 FAIL | yes |
| `CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=16777216` | 23 / 5 FAIL | yes |
| `CCL_SYCL_ALLGATHERV_LL_ENABLE=0` | 23 / 5 FAIL | yes |
| `CCL_ALLGATHER=ring` | **28 / 0 PASS** | yes |
| `CCL_ALLGATHER=direct` / `naive` / `multi_bcast` | **28 / 0 PASS** | yes |
| `CCL_ALLGATHER=ring` + both `CCL_ALLGATHERV*=ring` | 28 / 0 PASS | yes |
| `CCL_OP_SYCL_SERIALIZE=1` + `CCL_ALLGATHER=ring` | 28 / 0 PASS | yes |

At `CCL_LOG_LEVEL=info` oneCCL prints only the "changed to be" lines, never
the `allgatherv selects ... kernel` line, so the logs do not show which path
ran. Candidate knobs from `strings libccl.so.1.0`:
`serialize-12486715/libccl-knobs.txt` (50 names).

Why Aurora's repro passed with `CCL_ALLGATHERV=ring`: its `-agv-*` rows
(`9171227`, `9167766`) ran only on the torch 2.16 venv
(`xpu-torch216-sync-5a7a622f16`), which loads its own `venv/lib/libccl.so.2`
from pip `oneccl` 2022.1.2. `CCL_ALLGATHER` was not set (per-rank env in
`probe-9167674/probe-t216-agv-ring.json`). The production runtime
(`fw2026-repro`) was only ever run with the default env on Aurora, where it
FAILED. So the 2.16 venv's all-gather reaches allgatherv, while torch 2.13 in
`frameworks/2026.1.0` uses the allgather collective (**inference**).

#### Microbenchmark (`all_gather_into_tensor`, 4N, `12486718`)

Median ms over 20 iterations, max over ranks per iteration.

| env | 32 MiB/rank | 32 MiB + 2 B/rank | 128 MiB/rank |
|---|---:|---:|---:|
| default | 27.5 | 26.3 | 66.2 |
| `CCL_ALLGATHER=ring` | 703 | 704 | abort |
| `CCL_ALLGATHER=direct` | 1,283 | 1,283 | abort |
| `CCL_ALLGATHER=naive` | 346 | 353 | abort |
| `CCL_ALLGATHER=multi_bcast` | 372 | 376 | abort |

Every `CCL_ALLGATHER` value aborted at 128 MiB per rank in MPICH
(`process_vm_readv failed (errno 3)` in `MPIDI_CMA_copy_data`;
`xpmem_attach failed ... size=134217728`). Setting `CCL_ALLGATHER` appears to
move allgather off the SYCL kernels onto oneCCL's host/MPI path
(**inference**).

#### Training A/B (8N, 96 ranks, compiled)

8N, not 16N: only 8 nodes were free for each job. Production 2B/20B flags
(`agpt_{2b,20b}_real`, SophiaG 2.28e-5, LBS 2, seq 8192, GBS 192, seed 42,
compile on, HSDP config default, no checkpoint, no validator), books data,
`SYCL_UR_USE_LEVEL_ZERO_V2=1`. Step time = 16,384 tokens per rank / tps
(log timestamps have 1 s resolution). Steps > 10 only; `r0` warm-up runs
excluded.

| model | arm | env | runs | median tps | MFU % | step s | p10-p90 step s | delta tps vs D |
|---|---|---|---:|---:|---:|---:|---|---:|
| 2B | D | default | 2+2 | 7,683 / 7,615 | 28.82 / 28.57 | 2.13 / 2.15 | 2.13-2.23 / 2.15-2.21 | -- |
| 2B | R | `CCL_ALLGATHERV=ring` + `_SCALEOUT=ring` | 2 | 7,345 | 27.56 | 2.23 | 2.13-2.73 | -4.4% |
| 2B | T | `CCL_ALLGATHERV=direct` + `_SCALEOUT=direct` | 2 | 7,260 | 27.24 | 2.26 | 2.19-2.58 | -5.5% |
| 2B | A | `CCL_ALLGATHERV=ring` | 2 | 7,110 | 26.67 | 2.30 | 2.20-2.51 | -7.5% |
| 2B | S | `CCL_ALLGATHERV_SCALEOUT=ring` | 2 | 7,502 | 28.15 | 2.18 | 2.13-2.24 | -2.4% |
| 2B | G | `CCL_ALLGATHER=ring` | 2 | 3,289 | 12.34 | 4.98 | 4.86-5.35 | **-56.8%** |
| 2B | B | G + both `CCL_ALLGATHERV*=ring` | 2 | 3,266 | 12.25 | 5.02 | 4.86-5.44 | -57.1% |
| 20B | D | default | 2+2 | 512 / 514 | 25.56 / 25.65 | 31.97 / 31.88 | 31.5-32.8 / 31.5-32.4 | -- |
| 20B | R | `CCL_ALLGATHERV=ring` + `_SCALEOUT=ring` | 2 | 513 | 25.61 | 31.94 | 31.5-32.2 | +0.1% |
| 20B | G | `CCL_ALLGATHER=ring` | 2 | 259 | 12.95 | 63.26 | 62.8-63.5 | **-49.6%** |
| 20B | B | G + both `CCL_ALLGATHERV*=ring` | 1 | 259 | 12.93 | 63.26 | 62.8-68.6 | -49.6% |

D columns are `12486703` / `12486704`. R/T/A/S are from `12486703` and are
deltas against its D. G/B are from `12486704` and are deltas against its D.

- The `CCL_ALLGATHERV*` rows do not exercise the FSDP all-gather
  (**inference**: they leave the repro unchanged, and 20B R is +0.1%). Their
  2B deltas come from one slow run per arm (R-r2 6,272, T-r1 6,764, A-r1
  6,810 tps against 7,500-7,700 for the other runs). That is node noise,
  not an algorithm cost.
- `CCL_ALLGATHER=ring` halves throughput on both models (2B 2.15 -> 4.98 s
  per step, 20B 31.9 -> 63.3 s).
- Loss check: the deterministic D-vs-R and D-vs-G runs OOMed in every job
  (`torch.OutOfMemoryError` on an 8 GiB allocation under
  `--debug.deterministic` at 8N), so there is no bit-exact comparison.
  Non-deterministic 2B runs agree to within 2.8e-4 over 50 steps across all
  arms, including G and B (D vs D: 2.4e-4). 20B is not bit-stable run to run
  (D vs D 0.029-0.060 by step 40, after a grad_norm spike to 79 at step 6),
  and G/B land 0.14-0.25 off: inside that chaos, not a verdict.
- Other runtimes did not work: eager (`--compile.no-enable`, `12486702`)
  OOMed before step 1 on all 17 runs. Compiled without
  `SYCL_UR_USE_LEVEL_ZERO_V2=1` (`12486701`) segfaulted in an inductor
  kernel during step-1 backward on 3/3 runs.

#### Recommendation

Do not adopt an env workaround in production. `CCL_ALLGATHERV*` does
nothing on `frameworks/2026.1.0`. `CCL_ALLGATHER=<any>` fixes the repro but
halves training throughput and aborts a 128 MiB/rank all-gather. Keep the
code-level path (`48aa946e8`, gloo for DCP coordination), which does not
touch training collectives. Ask Intel for a fixed oneCCL. Aurora `9171393`
runs only `CCL_ALLGATHERV*` arms on `frameworks/2026.1.0`, so on this
evidence it measures env knobs that do not change the collective.

Caveats: Sunspot is not Aurora (different fabric scale and node
population). 8N is not 512N, so ~2x is a measurement at small scale, not a
production estimate; the host-path algorithms likely scale worse. Two
runs per arm. The overlay venv was rebuilt from Aurora's pins, not copied.

### Aurora A/B (2026-12-05/06)

**Same verdict as Sunspot, on the production runtime at 16N.**
`CCL_OP_SYCL_SERIALIZE=1` does not fix the repro. `CCL_ALLGATHER=ring` does,
and it costs **-49% 20B throughput** (512 -> 261 tps, MFU 25.6% -> 13.0%).

Runtime: Aurora, `frameworks/2026.1.0` (torch `2.13.0a0+gitcf30153`) plus
the production 20B overlay `FW20_VENV`
(`/flare/AuroraGPT/foremans/venvs/torchtitan-20b-frameworks-2026.1.0`), set
up by a copy of `umbrella-20261130.pbs` `setup_frameworks_env`. Source: a
fresh clean clone at the 2B/20B seat SHA `151f305`
(`torchtitan-cclab-151f305`), not the shared clone. Every rank maps
`/opt/aurora/26.181.0/oneapi/ccl/2022.1/lib/libccl.so.1.0` (and
`libccl.so.2.0` from the same dir), libfabric 2.3.1, Level Zero loader
1.24.0, `libze_intel_gpu` 1.6.33578. Scripts:
`scripts/oneoff/ccl_allgatherv_ab.pbs`, `ccl_serialize_repro.pbs`,
`ccl_allgatherv_ab_summarize.py`. Both jobs went through the
`alcf-job-preflight` `submit.sh` gate. Logs:
`/flare/AuroraGPT/foremans/scratch/ccl-allgather-ab-20261205b/ab-9174309/`
and `/flare/AuroraGPT/foremans/scratch/ccl-serialize-repro-20261205/repro-9171553/`.

#### Repro (4N, 48 ranks, 28 cases, bare `frameworks/2026.1.0`)

`9171553` (`debug-scaling`, 4 min 46 s) and phase 0 of `9174309`. The FAIL
rows fail the same 5 cases at 32 MiB as Sunspot: `B_ragged_resize`,
`C_ragged_copy`, `E_pad1`, `E_pad47` (432 bad reports each), `E_pad2` (576).

| arm | env | `9171553` | `9174309` |
|---|---|---|---|
| D | default | 23 PASS / 5 FAIL | 23 / 5 FAIL |
| S | `CCL_OP_SYCL_SERIALIZE=1` | 23 / 5 FAIL | -- |
| SL | S + `CCL_LOG_LEVEL=info` | 23 / 5 FAIL | -- |
| G | `CCL_ALLGATHER=ring` | **28 / 0 PASS** | **28 / 0 PASS** |
| B | G + `CCL_ALLGATHERV=ring` + `CCL_ALLGATHERV_SCALEOUT=ring` | -- | 28 / 0 PASS |

SL confirms oneCCL read the variable: `CCL_WARN| value of
CCL_OP_SYCL_SERIALIZE changed to be 1 (default:0)` and `CCL_INFO|
CCL_OP_SYCL_SERIALIZE: 1` (with `CCL_ZE_SERIALIZE: 0`). S fails the same 5
cases with the same counts as D.

#### Training A/B (16N, 192 ranks, compiled, `9174309`)

`capacity`, 16N is the largest allocation without `prod`. Production 20B
flags (`agpt_20b_real`, SophiaG 2.28e-5, LBS 2, seq 8192, GBS 384, seed 42,
compile on, FSDP `dp_shard=192`, constant LR after 20 warm-up steps), no
checkpoint, no validator, books data list (scratch index cache), W&B group
`ccl-ag-ab-9174309`. Runs ABBA-interleaved on the same 16 nodes. 40 steps;
medians over steps 11-40. Step time is the gap between log timestamps
(1 s resolution).

| model | arm | env | runs | median tps | MFU % | step s | p10-p90 step s | delta tps vs D |
|---|---|---|---:|---:|---:|---:|---|---:|
| 20B | D | default | 2 | 512 / 516 | 25.54 / 25.74 | 32.0 / 32.0 | 31.1-33.0 / 31.0-70.1 | -- |
| 20B | G | `CCL_ALLGATHER=ring` | 2 | 261 / 262 | 13.01 / 13.09 | 63.0 / 63.0 | 62.0-65.8 / 62.0-63.0 | **-49.0%** |

Wall time per 40-step run: D 1,441 s and 1,727 s, G 2,632 s and 2,631 s.
Peak memory is the same in every run (40.47 GiB, 63.25%). The D-r2 p90 of
70 s is one slow step, not a trend (its median is 32.0 s). The Sunspot 8N
numbers agree: 20B D 512 tps, G 259 tps (-49.6%).

Loss check (non-deterministic runs, same seed): steps 1-4 are bit-identical
in all four runs (12.91228, 12.67913, 12.19080, 11.68833), as is grad_norm
(5.2795 ... 7.3994). From step 5 the runs drift at the 1e-5 level, and D vs
G drift no more than D vs D: step 12 loss D 10.54672 / 10.54680, G
10.54667 / 10.54680. By step 40 (after a grad_norm spike to 75 at step 6)
D vs D is 6.698 vs 6.776 and G is 6.799 / 6.826, inside the run-to-run
spread. So `CCL_ALLGATHER=ring` does not change the numbers beyond the
existing non-determinism. No bit-exact check: the deterministic 2B runs
(`--debug.deterministic`) OOMed on an 8 GiB allocation, as on Sunspot.

2B gave no data. Every 2B run in the job, D as well as G and B, segfaulted
in an inductor-compiled kernel during step-1 backward (`Training starts at
step 1`, then `Fatal Python error: Segmentation fault` in
`_compiled_backward`), including the one retry each run got. This is the
same failure Sunspot hit without `SYCL_UR_USE_LEVEL_ZERO_V2=1` (`12486701`),
so it is not caused by the CCL arms. With G/B 30-53 ranks per run
segfault, with D 1-5 (count of `Fatal Python error` lines; **unverified**
whether that difference means anything). The Sunspot 8N 2B numbers (run with
`SYCL_UR_USE_LEVEL_ZERO_V2=1`) stand in: G -56.8%. 2B is the cheapest model
per step, so its comms share, and its G cost, is the highest.

`9171489` (the first submission of this plan) died at phase 0: node
`x4617c1s3b0n0` gave `No reply from shepherd after 108s`, so the job exited
on the 15/16-node gate before any repro or training. `9171393` (the
`CCL_ALLGATHERV*`-only plan) was deleted before it ran, after Sunspot
showed those variables do not change the collective on this runtime.

#### Recommendation

Do not put an env workaround into production. On the production runtime:

- `CCL_ALLGATHERV` / `CCL_ALLGATHERV_SCALEOUT`: read by oneCCL, no effect on
  the repro (Sunspot `12486702`).
- `CCL_OP_SYCL_SERIALIZE=1`: read by oneCCL, no effect on the repro
  (`9171553`, Sunspot `12486715`).
- `CCL_ALLGATHER=ring`: fixes the repro (28/28), leaves the loss within
  run-to-run noise, and halves 20B throughput at 16N (-49%). It would cost
  production about half its 2B/20B throughput.

Production seats do not hit the bug today (per-rank FSDP shards and DCP
objects are far below 32 MiB at 256N/512N; see "Is the live umbrella
exposed?" above). Keep the code path (`48aa946e8`, gloo for DCP load
coordination), which leaves training collectives alone, and ask Intel for
a fixed oneCCL on #203. If some run must all-gather >= 32 MiB unaligned
across > 2 nodes before then, the env lines that make it correct are:

```bash
export CCL_ALLGATHER=ring
```

set in the seat's launch subshell after `setup_frameworks_env` (which
unsets `CCL_*`), so `ezpz launch` / `mpiexec --envall` carries it to every
rank. That line is a proposal. It is not in `umbrella-20261130.pbs`.

Caveats: 16N is not 512N. The FSDP all-gather share of the step grows with
DP degree, so -49% is a lower bound on the production cost, and the
host-path algorithm Sunspot's microbenchmark points to likely scales worse.
Two runs per arm, one model with data on Aurora (20B); 2B came from
Sunspot. Books data, not `olmo-mix`; throughput depends on tokens per step,
not content.

### 20B loads at 4N, then segfaults at step 1 (2026-12-05)

| job | SHA | env | load | step 1 |
|---|---|---|---|---|
| `9171491` | `7ed0d88bd` | default oneCCL | **`Finished loading the checkpoint in 4065.41 seconds`**, then `Training starts at step 24301` | `Fatal Python error: Segmentation fault` on 24 ranks, then rank 33 signal 11; seat rc=143, no step |
| `9171801` | `7ed0d88bd` | `CCL_ALLGATHERV=ring`, `CCL_ALLGATHERV_SCALEOUT=ring`, `CCL_ALLGATHER=ring` | 3990.28 s | segfault on 13 ranks, rank 34 signal 11; seat rc=139, no step |

- The gloo group with a 2 h timeout fixes the load: the first 20B load on
  the merged tree to finish at any node count. It takes 66-68 min at 4N with
  one replica of 16 ranks reading.
- Both segfaults are in the same frame: the pre-forward FSDP unshard
  (`_fsdp_param_group.unshard` -> `foreach_all_gather`,
  `_fsdp_collectives.py:390` -> `all_gather_single`, from `decoder.py:390`).
- The ring overrides did not change it. Caveat: `CCL_LOG_LEVEL=error` hides
  oneCCL's "changed to be" lines, so it is not confirmed that oneCCL used
  them.
- `9171491`'s repro controls ran with the fixed hostfile: default 5 pass / 3 fail, ring
  8/8 PASS (the unaligned-allgather bug, reproduced in the same allocation).
- The unaligned bug does not fit the step-1 frame. Per-rank FSDP all-gather
  sizes for the 20B flavor at shard 16, computed from a meta-device model
  (`agpt_configs["20b_real"]`, bf16 gather; not logged at runtime): each of
  the 64 blocks 35,390,720 B, `tok_embeddings` and `lm_head` 163,921,920 B
  each, final norm 640 B. All are >= 32 MiB except the norm, and all are
  4-byte aligned. `w13` (`[2, 14336, 5120]`) is sharded on a non-padded dim
  (`agpt/parallelize.py` L394), so it is not inflated.

Bisect (`988863d08`, default oneCCL env, 4N capacity, read-only):

- (a) FRESH, `9172765`: the same seat from an empty checkpoint dir, 5 steps.
  If it trains, the segfault needs the load or the idle time; if it
  segfaults, it is the 20B FSDP all-gather on this tree at 4N (compare
  Sunspot 8N `12486357`, which passed).
- (b) WARM-COMM, `9172766`: the resume run with
  `EZPZ_WARM_COMM_BEFORE_LOAD=1`, one all_reduce on the world and on each
  model-mesh axis before the load starts, so the XCCL communicators exist
  before the ~66 min gloo wait.

Results:

- (a) FRESH `9172765` **trains**: steps 1-5 loss 12.93217, 12.78688, 12.48666, 11.97006, 11.33904 (grad_norm 3.20 -> 6.56, 47.77 GiB / 74.65% peak), seat stopped by the driver at step 5 (rc=143, 936 s). The 20B FSDP all-gather at 4N works from init on this tree, so the step-1 segfault needs the checkpoint load or the ~66 min idle wait before step 1.
- (b) WARM-COMM `9172766`: inconclusive. Comms warmed at 18:08:26 and the replica-aware plan logged at 18:09:12, but there was no `Finished loading` line. The seat was SIGTERMed (rc=143) at 6,625 s seat time, so it never reached step 1.
- (c) POSTLOAD-DIAG `9173081` (`2e0192831`, `EZPZ_POSTLOAD_DIAG=1`):
  - The load ran 19:54:12 -> 21:29:05 (5,658 s).
  - Right after it, device memory is fine: allocated 20.24 GiB; reserved 30.88 GiB, or 22.67 after `empty_cache`; max used over ranks 32.22 of 63.98 GiB.
  - Two world-group `all_reduce`s (the memory report) completed.
  - Then a **2,048 B/rank** `all_gather_into_tensor` on `dp_shard` segfaulted on 26 ranks.
  - So the step-1 crash is not FSDP, device memory or message size. It is the first `dp_shard` XCCL collective after the load.

### Standalone repro: XCCL after a gloo-only idle (2026-12-06)

`scripts/oneoff/xccl_idle_comm_repro.{py,pbs}` reproduces the conditions of `9173081` without the checkpoint:
- 4N x 12 ranks, torch 2.16 venv, mesh `dp_replicate 3 x dp_shard 16`.
- 5,700 s with only gloo traffic (a barrier plus a 1-element `all_reduce` every 60 s).
- Then 2 KB `all_gather_into_tensor`s.

Each arm runs in its own launch:

| arm | before the idle | after the idle | `9174906` |
|---|---|---|---|
| `warm` (idle communicator breaks) | tiny gathers on world, `dp_replicate`, `dp_shard` | 2 KB on `dp_shard`, then world | 48/48 ranks pass, 0 segfaults |
| `newgroup` (communicator created after the idle crashes) | world only | new `dp_shard` subgroup first, then the mesh `dp_shard`, then world | 48/48 pass, 0 segfaults |
| `prod` (`9173081`'s order) | world only | two world `all_reduce`s, then 2 KB on `dp_shard`, then world | 48/48 pass, 0 segfaults |

- The 60 s control phase passed in every arm. Idle 22:35 -> 00:10 (5,702-5,704 s).
- **A gloo-only idle does not reproduce the segfault**, whether the communicators exist before the idle or are created after it.
- So something the 20B DCP load itself does breaks the next `dp_shard` XCCL collective. Candidates, all untested:
  - the replica broadcast (`planner.broadcast_replicas()`, which runs on the default XCCL group after `dcp.load`);
  - the large device and host allocations during the read;
  - the read I/O itself.
- The first attempt, `9174829`, is void. A repro-script bug (gloo group built while `bound_device_id` was set) killed every arm in the 60 s control, before any XCCL collective. It was fixed in `e8bfb1fed`.
- Run dir: `/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/xccl-idle-repro-20261205/run-9174906/` (`driver.log`, `{control,main}-<arm>.log`).

### Load-phase probes: `dcp.load` breaks `dp_shard`, not the broadcast (2026-12-06)

Aurora 4N `capacity` `9175992`, scratch branch `ezpz-20b-xccl-diag` at
`eaff5e64a` (not for merge), fresh worktree `tt-20b-xccl-diag` with the SHA
asserted (`source OK`), torch 2.16 venv, mesh `dp_replicate 3 x dp_shard 16`,
20B-256 `step-24300`, default oneCCL env. `EZPZ_LOAD_PROBES=1` runs a 2 KB
`all_gather_into_tensor` on the world group and then on `dp_shard` after each
load phase, with a log line on every rank. There is also a world-only probe
before the load, so `dp_shard` is still first used after `dcp.load`.

| arm | replica broadcast | `dcp.load` | world probe after `dcp.load` | `dp_shard` probe after `dcp.load` |
|---|---|---|---|---|
| `20b256` | XCCL (as `9173081`) | 09:47:31 -> 10:27:04, 2,373 s | 48/48 ok | 16/48 done (ranks 16-31, 0.169 s); rank 13 signal 11 |
| `20b256gloo` | gloo `dp_replicate` groups over `hsn0` | 10:30:14 -> 10:41:54, 700 s | 48/48 ok | 16/48 done (ranks 16-31); rank 34 signal 11 |

- **The first probe that fails is the `dp_shard` gather right after
  `dcp.load` returns.** That is before `broadcast_replicas()`, so the XCCL
  replica broadcast is ruled out: it never ran in either arm (16 ranks logged
  `broadcast start`, then the launcher stopped the seat).
- The segfault stack is `all_gather_single` <- `_load_probe` <-
  `replica_aware_dcp_load` (`replica_aware_load.py` line 313, the
  after-`dcp.load` probe). That is the same crash as `9173081`, one phase
  earlier.
- The same `dp_shard` group passes in both arms: ranks 16-31 (`dp_replicate`
  index 1). The reading replica (ranks 0-15) and index 2 (ranks 32-47) do not
  complete. The first signal 11 came from group 0-15 in one arm and from group
  32-47 in the other, so the readers are not the only ranks that fail.
- The second load took 700 s, against 2,373 s for the first and 5,658 s for
  `9173081` (warm Lustre cache, inference). A 700 s load still breaks
  `dp_shard`, so the gap without XCCL traffic is not the variable either,
  in line with `9174906`.
- The gloo-broadcast arm could not test the fix: it fails at the same probe,
  before its broadcast.
- What is left is `dcp.load` itself: the read, the device copies on the
  reading ranks, the host allocations, or something DCP does on the default
  group even though `process_group` is gloo. None of these has been tested
  separately.
- Run dir: `/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/umbrella-merged-20261204/run-9175992/`
  (`driver.log`, `20b256.train.log`, `20b256gloo.train.log`; grep `XPROBE`).
  PBS output `umbm-20b256-xdiag.out` in the parent. Job exit 0, 1:02 walltime.

## 5. Draft umbrella `submit/aurora/umbrella-20261204-merged.pbs`

Committed, not submitted. Copied from `umbrella-20261130.pbs`; changes:

- One `MERGED_SHA` (default `b31863343` on `ezpz-followups-20261204`;
  contains `269f12d37`, `29fadfb0f`, `6ca38fcef`, `696225a8a`, and
  `b31863343`, which fixes the intermittent `OSError: [Errno 9]` in
  `build_code_hash` that hit ~7% of torch-2.16 legs, e.g. 4B `9155226`,
  10B `9163437`; `docs/guides/known-bugs/inductor-ebadf-build-code-hash.md`)
  for every seat; one worktree per
  seat at `torchtitan-merged-<sha9>-seat{0..5}` (not created yet). The pin
  check compares each seat's `HEAD` to `MERGED_SHA`.
- Runtime: `xpu-torch216-sync-5a7a622f16`, yeeted as
  `<venv>.tar.gz` to `/tmp` on the healthy nodes after the host probe
  (`ezpz yeet --src ... --hostfile healthy.nodefile`), `ezpz_setup` on the
  node copy, pinned `utils.sh` (`f7deda79`, sha256-checked), launches via
  `python3 -c 'from ezpz.cli import main; main()'` because the yeeted
  `bin/ezpz` shebang points back at Lustre. The host probe also checks
  `/tmp` has > 20 GiB free.
- Flags: token-unit batch flags for every seat, `--optim.lr-scheduler.*`,
  bare `--optimizer adamw` for v2, `--config=agpt_{20b,2b}_real` for 2B/20B,
  `--hf-assets-path` for v2 from the `e106d3aac` worktree's OLMo-2 assets.
- Layout: 20B `replicate ${REPLICATE_20B:-3} x shard nproc/3`, 2B
  `replicate ${REPLICATE_2B:-24} x shard nproc/24` (power-of-2 shard for the
  fused FFN rows); v2 unchanged HSDP.
- Timeouts: `IDLE_TIMEOUT=3600`, `PG_INIT_TIMEOUT=3600`
  (`--comm.init-timeout-seconds`). `TORCH_DDP_TIMEOUT=300` and `CCL_OP_SYNC=1`
  are smoke-only; `CCL_OP_SYNC=1` is also exported in `setup_runtime_env`.
  `TORCH_DDP_TIMEOUT` is not set in the umbrella because 256N 20B loads run
  ~1,800 s.
- Requeue log dir (`-runN`), NaN stop file, spare-budget logic: unchanged.
- Gates: `bash -n` clean; `shellcheck` shows only the SC2034 warnings that
  `umbrella-20261130.pbs` already has; `DRY_RUN=1` on the login node passes
  for `MULTI_ONLY=1` and `MULTI_ONLY=3` (v2: 24,576 manifest files, 4 per
  rank, dp 6144); `preflight.sh` job-script gates PASS (`--login` shebang, no
  top-level `set -u`).

Likely next pin: `ezpz-upstream-sync-20261204` (32 upstream commits merged on
top of the followups branch; its gate passed on Aurora). Not reviewed or
merged yet, so the draft does not pin it.

## 6. Blockers before production uses the merged tree

1. **20B resume unproven** (seats 0, 1, 5). The load now finishes on the gloo
   DCP group (`9171491`, `9171801`, `9173081`). The first `dp_shard` XCCL
   collective after it segfaults, even a 2 KB one, and a gloo-only idle alone
   does not reproduce it (`9174906`). Next: test whether the replica broadcast
   or the read itself breaks XCCL (section 4, "Standalone repro").
2. No node-local torch 2.16. The draft yeets a ~GB tarball from flare; the
   tarball (`ezpz tar-env` of `xpu-torch216-sync-5a7a622f16`) does not exist
   yet and the yeet path is untested at 2346N. Without it, every rank imports
   from Lustre (96 ranks took 26.5 min in `9095656`).
3. 2B production layout `replicate 24 x shard 256` is untested; the smoke ran
   `3 x 8`.
4. Grain dataloader restore at dp 6144 on the merged tree is untested; the
   v2 smokes excluded it.
5. `--optimizer=adamw` is rejected by HEAD's `train.py`
   (`_extract_optimizer_args` only takes bare `--optimizer <name>`):
   `umbrella-20261130.pbs`'s v2 line and
   `scripts/submit_agpt_*_autoretry.sh` use the `=` form. Fixed in the draft
   only.
6. ~~Resume is not bit-exact on Aurora~~ **resolved**: `29fadfb0f` (one
   sync after the first microbatch fetch, on top of `269f12d37`) makes 10B
   resume bit-exact on Aurora at float32 (`9163078`, `9163398`, and the
   sync-gate 10B row `9163893`). The draft's `MERGED_SHA`
   (`b31863343`) contains it; the earlier pin `6ca38fcef` did not.
7. ~~Quota~~ **resolved** after the 2026-12-04 cleanup: flare at 1.945P of a
   1.953P soft limit, ~8 TB headroom. Keep the seat worktrees and the
   tarball small.
8. `ezpz` optimizer wrappers needed `6ca38fcef`; it is on
   `ezpz-followups-20261204` only, not on `origin/ezpz`.

Artifacts: Aurora work dir
`/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/umbrella-merged-20261204/`
(`run-<job>/driver.log`, `<seat>.train.log`, `umbm-*.out`); pinned checkout
`tt-umbrella-merged` at `696225a8a` (clean). W&B runs:
`m0hl0b7k`, `sh2p6azo`, `b2f32932` (2B/4B/10B), `3kaotsqr`, `3fi2p2pk` (20B
failures), project `aurora_gpt/torchtitan.ezpz.train`.

## Proposed journal text (for `docs/journal.md`, not applied)

```
## 2026-12-04 -- merged-tree umbrella: resume smokes and draft

- Draft `submit/aurora/umbrella-20261204-merged.pbs` (not submitted): one
  MERGED_SHA (b31863343, has 29fadfb0f) for all six seats, torch216 tarball yeeted to /tmp,
  token-unit flags, bare --optimizer, _real 2B/20B, replicate 3/24,
  IDLE_TIMEOUT and PG_INIT_TIMEOUT 3600. Doc:
  docs/production/2026-12-04-umbrella-on-merged-tree.md.
- Merged tree broke every ezpz optimizer: core passes parallelism_context=
  to optimizer builds (6def70fd6); fixed in 6ca38fcef (9162218/9162222 died
  with TypeError before it).
- Read-only load-and-continue, Aurora 2N: 2B step-45900 9162694 loss
  2.67957 vs prod 2.68401, load 540 s; 4B step-43500 / 10B step-27100
  9162218 load 166 s / 237 s, trained weights (dataloader excluded, data
  differs from prod).
- 20B-256 step-24300 fails in DCP all_gather_object on every rank past
  node 1 (4N 9165204/9167096, 8N 9167394). xccl_gather_probe.py: 64 MiB
  all_gather_object is corrupt at 4N/8N (9167314/9167394), intact at 2N
  (9167595). Root cause (9167674/9167704/9167766/9171227): system oneCCL
  2022.1 allgather corrupts per-rank counts >= 32 MiB not 4-byte aligned
  across > 2 nodes, on BOTH torch 2.13 frameworks and torch 2.16;
  CCL_ALLGATHERV=direct/naive/ring/multi_bcast avoids it, CCL_OP_SYNC does
  not. Live 9155162 runs on the same oneCCL but its loads finished and it
  trains on-curve. Repro: scripts/oneoff/XCCL_UNALIGNED_ALLGATHER_REPRO.md.
```
