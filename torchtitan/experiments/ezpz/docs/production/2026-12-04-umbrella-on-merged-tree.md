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
