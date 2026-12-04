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
