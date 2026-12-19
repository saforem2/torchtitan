# Upstream Sync Log

## 2026-12-06: upstream `67069600`, 21 commits

Merge of `pytorch/torchtitan` `main` at `6706960065` onto `ezpz-followups-20261204`
`587f2e4ad` (PR #128, merged into `ezpz` as `2e5f5edeb` while this sync ran), on branch
`ezpz-upstream-sync-20261206`; merge commit `ceb743072`. Merge base `a6a82b012`, the head
of the last sync. `git diff --shortstat a6a82b012..6706960065`: 53 files, +1,340/-443.
No conflicts. Most of it is `qwen3_8_flash_next`, `muse_spark`, Qwen4-MoE, RL test
updates and CI goldens.

No commit touches `llama3/` or `deepseek_v3/` code (only `deepseek_v3/MTP.md` and the A10G
llama3 goldens), so there is nothing to replay onto `ezpz/agpt/` or `ezpz/moe/`. No ezpz
file changes in this sync beyond docs. The fork's core patches are untouched: `git diff
upstream/main HEAD -- . ':!torchtitan/experiments/ezpz'` lists the same files as before
the merge.

### What the 21 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| XPU device checks (#6561, `c5133351f`): `_init_real_pp_fake_spmd` takes the device's default backend instead of hardcoded `"nccl"`; new `tools.utils.flash_attention_accepts_num_splits()` (CUDA and not HIP) gates `num_splits=1` in `VarlenInnerAttention` and `DeterministicVarlenInnerAttention`, and the RL `batch_invariant` guard | No ezpz workaround becomes redundant: nothing under `experiments/ezpz/` sets `num_splits`, checks `torch.version.hip`, or uses the `real_pp_fake_spmd` backend. ezpz runs SDPA on XPU (`agpt/__init__.py`: XPU has no Varlen kernel), so it never reached the `num_splits=1` call that #6561 fixes; `debugmodel_varlen_attn` is CUDA-only and still needs intel/torch-xpu-ops#6022 on XPU |
| `combo_kernels` on `CosSinRoPE.forward` (#6565, `670696006`), off on ROCm | Applies only when the `"rope"` `@local_compile` region is enabled. ezpz never enables it: `compile.components` defaults to `["loss"]`, `ALLOWED_COMPONENTS` does not include `"rope"`, and the moe model's default regions are `loss`, `fused_binary_activation`, `fp32_to_bf16_split`, `moe_aux_loss`. `EZPZ_AGPT_COMPILE_BLOCKS` compiles whole blocks with `torch.compile`, which traces the uncompiled reference and ignores the region's `options`. So the `_real` (cos_sin) seats compile exactly as before; the 2B `_real` smoke row is bit-identical. XPU Inductor with `combo_kernels` is untested here |
| `MTPCrossEntropyLoss` -> `MTPLossWrapper` (#6518) | ezpz has no MTP; no references |
| Dist-MoE `output_postprocess` passed as the module (#6537); `to_dist_moe_postprocess` hook and its `TypeError` checks removed | ezpz moe does not use Dist-MoE. `EzpzRoutedExperts` subclasses `RoutedExperts`, not `DistMoeRoutedExperts`; `test_moe_expert_backends.py` (which covers `output_postprocess`) passes |
| deepseek_v4/kimi_k3 `InnerIndexer` gather (#6549) | Not used by ezpz moe (DeepSeek-V3 MLA + MoE, no indexer) |
| `fp32_to_bf16_split` gets a `cols % 16 == 0` guard (#6563) | ezpz moe enables this region (router gate `HiMidLoLinear`). The guard adds a Dynamo branch; the math is unchanged. moeep loss identical on Sunspot |
| `combo_kernels` on `gdn_gate` (#6564), `muse_spark_attention_qk` (#6562); `qwen3_8_flash_next` / `muse_spark` perf (#6544-#6548, #6554, #6555); Qwen4-MoE (#6542); RL vLLM 0.34 test and `max_logprobs` (#6592, #6531); CI goldens and tests (#6543, #6593, #6594) | Not used by ezpz |

### Smoke results

Tree `ceb743072` (the merge commit itself; no ezpz edits on top).

Sunspot 2N `12486774` (`workq`, 28 min, exit 0): fresh worktree
`/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan-smoke-ceb743072`, SHA asserted in
the job (`source OK` on every row). Same `smoke_matrix.sh` / `prod_smoke.sh` /
`sunspot-2n.txt`, venv `xpu-torch216-sync-5a7a622f16` and harness (`sync_smoke_alcf.sh`
sha256 `4a9e736a...`) as `12486771`; compile on, W&B on. Submitted through
`alcf-job-preflight/submit.sh` (PREFLIGHT PASS) via `scratch/prod-smoke-20261205/sub-ceb.sh`.

| row | steps 1-10 vs `12486771` | resume |
|---|---|---|
| `tp2` | identical (10.86006 -> 9.02420) | bit-exact, 5/5 |
| `cp2` | identical (10.88189 -> 9.09735) | bit-exact, 5/5 |
| `moeep` | identical (12.93532 -> 10.48273) | bit-exact, 5/5 |
| `2b` (`agpt_2b_real`, cos_sin RoPE) | identical (12.88247 -> 12.45318) | bit-exact, 5/5 |
| `4b` | identical (12.01617 -> 10.14911) | bit-exact, 5/5 |
| `10b` | identical (11.99998 -> 10.48621) | bit-exact, 5/5 |

All six rows `VERDICT: ok`, `max_abs_diff=0`, `loaded_step_5=1`. W&B project
`aurora_gpt/torchtitan.ezpz.train`, 18 runs (3 per row).

Polaris smoke at `ceb743072` (A100 40 GB, venv
`cuda-torch215-cu132-attngym755691f`, torch `2.15.0+cu132`, `SMOKE_WANDB=1`, fresh tree
`/eagle/AuroraGPT/foremans/projects/saforem2/torchtitan-smoke-ceb743072`, logs in
`/eagle/AuroraGPT/foremans/scratch/prod-smoke-20261205-polaris/s06-<row>.out`). Baseline:
2026-12-05 `s05-*.out` (tree `2cf5f180c`, `7954055`/`7954388` cp2 rerun), whose losses match the
2026-12-03 rows (`7911713` tp2, `7911714` cp2). all four rows finished; cp2 `7956877` completed after the earlier queue block cleared.

| row | job | queue | steps 1 -> 10 | vs 2026-12-05 | resume |
|---|---|---|---|---|---|
| `2b` (`agpt_2b_real`) | `7956150` | debug | 12.94489 -> 9.57615 | identical (`7953991`) | `max_abs_diff=0`, 7/7 |
| `moeep` | `7956172` | debug-scaling | 12.98223 -> 10.54844 | identical (`7953998`) | `max_abs_diff=0`, 7/7 |
| `tp2` | `7956271` | debug | 10.86842 -> 9.50705 | identical (`7954022`) | `max_abs_diff=0`, 7/7 |
| `cp2` | `7956877` | debug | 10.85987 -> 9.51827 | identical (`7954388`) | `max_abs_diff=0`, 7/7 |

All four rows `VERDICT: ok`, `max_abs_diff=0`, `loaded_step_3=1`. cp2's
2026-12-05 baseline is `10.85987 -> 9.51827` (`7954388`, after `7954055` lost its resume leg to
`EADDRINUSE`). Walltimes: 2b 00:11:07, moeep 00:08:00, tp2 00:17:48.

Unit tests (Aurora login node, worktree `tt-sync-20261206-ceb743072`, venv
`xpu-torch216-sync-5a7a622f16`): the 15 files moved in `75055b135`, 87 passed, 2 skipped
(same as the base); `tests/moe/test_moe_expert_backends.py` and
`test_agpt_compile_blocks.py`, 12 passed.

### Not run

RL (`rl/alphabet_sort_agpt`, `rl/reason_agpt`); Aurora and Sirius smokes; 20B.

## 2026-12-04: upstream `11d5e404`, 32 commits

Merge of `pytorch/torchtitan` `main` at `11d5e404e` onto `ezpz-followups-20261204`
`065e67cb7` (draft PR #128; includes the item-2 first-fetch sync `29fadfb0f`), on
branch `ezpz-upstream-sync-20261204`; merge commit `9402fd4a`. Merge base `2c4f6eed2`:
the head of the last sync. `git diff --shortstat 2c4f6eed2..11d5e404e`: 221 files,
+8,518/-3,893. Most of it is RL (vLLM 0.33/0.34 and its V2 model runner, Verifiers
0.4.1, score centering, Flash-Next generation) and new attention kernels ezpz does not
use.

Later, `ezpz-followups-20261204` was merged in again at `a5a9844b4` (`7dcfe6f12`, no
conflicts: the Inductor EBADF fix `b31863343`, the gloo DCP-coordination group
`48aa946e8`, XCCL repro scripts, docs). The CP=2 smoke below ran on that tree.

On 2026-12-05 upstream `main` at `a6a82b012` (3 more commits) and `ezpz-followups-20261204`
at `b6279935c` were merged in (`7fde02f3b`, `793e86229`), with no conflicts. Two of the commits are RL:
#6560 and #6559. #6560 moves `stop_token_ids`, `num_topk_logprobs` and `seed` from
`SamplingConfig` to a new controller-filled `RequestSampling`. The ezpz RL recipes
(`rl/reason_agpt`, `rl/alphabet_sort_agpt`) set only `temperature` and `max_tokens`,
so they need no change. The third is #6453, CPU-offload prefetch for flex_shard
`DistMuon`, which ezpz does not use. None touch `llama3/` or `deepseek_v3/`, so
there is nothing to replay. No smoke was rerun for these three.

One conflict, a fork patch outside `experiments/ezpz/`:

| File | Fork side | Upstream side | Resolution |
|---|---|---|---|
| `rl/generator/vllm/worker.py` | `TorchTitanGPUWorker` subclasses vLLM's `XPUWorker` on XPU (`current_platform.is_xpu()`), skips the CUDA runner swap and CuMem pool there | rewritten for vLLM's V2 model runner (#5956): `TorchTitanCudaGraphManager`, runner built by `_make_model_runner()`; `init_device`/`_maybe_get_memory_pool_context` overrides gone | upstream's file verbatim (the merge first re-applied the fork hunk; a follow-up commit dropped it, below) |

The fork hunk is dropped: `worker.py` is byte-identical to upstream `11d5e404e`, so it
leaves the list of core files the fork patches. Its XPU branch was unreachable. Since
upstream #5402 (`a75b09a7d`, in an earlier sync), `rl/generator/vllm/registry.py` sets
`TORCHTITAN_WORKER_CLS = "auto"` on XPU, so vLLM builds its own `XPUWorker` and
`TorchTitanGPUWorker` is never instantiated there; `engine.py::_validate_platform`
also rejects CUDA graphs off CUDA. Nothing under `experiments/ezpz/` imports the
`VLLMWorker` alias or `TorchTitanGPUWorker`. Keeping the hunk would have cost a conflict
on every sync that touches the worker (this one and the `076f2e88` one).

Two upstream changes need ezpz edits (`be02987c`, `ca804438`); one more is a comment.

### What the 32 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| `Batcher` -> `TrainingBatchBuilder`, `TrainerStepBatch` -> `TrainingBatch`, `rl/trainer/batcher.py` -> `training_batch_builder.py`, `async_loop.batcher` -> `async_loop.training_batch_builder`, `MonarchActorSystem._batcher_mesh` -> `_training_batch_builder_mesh` (#6423) | **`rl/reason_agpt` failed to import**; `rl/train_upstream.py` provisioned the old mesh attribute, so spawning the builder would assert; 10 GRPO launchers passed `--async-loop.batcher.*`. Replay below |
| Shared microbatch assembly: `pack_microbatch_fields` in `components/data/padding.py`; `TextCollator` calls it; `get_mtp_token_counts` returns a scalar loss count without MTP (#6427) | See "First-fetch sync" below. No ezpz call site: BlendCorpus has its own collate, and ezpz builds `_DictTrainingMicrobatch` counts itself (scalar loss count, `[1]` routing count, as before) |
| M-RoPE positions from the model: `build_mrope_positions` on `GrainDataLoader`, `DatasetBuildContext`, `Validator` (#6429) | Defaults to `False`; agpt/moe are not multimodal, so ezpz's `_build_dataloader` and validator build do not pass it. BlendCorpus takes `**kwargs` |
| `global_max_loss` is the max of DP-local average losses: sum over CP, max over the dp mesh (#6497) | `EzpzTrainingEngine` reduced over the loss mesh. Replay below |
| Checkpointer: HF save index trim removed (`BaseStateDictAdapter.fqn_to_index_mapping_for_save` deleted; needs torch `>= 2.16.0.dev20261111`) (#6534); `torch_checkpointing` loads/saves quantized FSDP weights and runs under a fake PG (#6179, #6446) | `CheckpointManager._load_checkpoint` and `_native_storage_reader` did not change, so the `replica_aware_load.py` copy still matches (re-diffed, below). ezpz never called `fqn_to_index_mapping_for_save`. Our XPU torch is `2.16.0.dev20261015`, older than #6534's floor: an HF export (`last_save_in_hf`) with a non-trivial index map may write the `{"shape": [], "dtype": ""}` headers again. No ezpz recipe saves in HF format during training; `eval/convert_to_hf.py` passes `fqn_to_index_mapping` itself, unchanged |
| RL: vLLM 0.33 then 0.34 V2 model runner (#5498, #5967, #5956, #5972, #5971, #6511), Verifiers 0.4.1 and in-worker env (#6118, #6119, env server deleted), top-k/top-p replay and score centering (#6380, #6385, #6406, #6507, #6379), Flash-Next generation (#6202, #6203, #6308, #6443) | `rl/` imports resolve after the replay; RL not run. `rl/generator/vllm/worker.py` is upstream's again (above) |
| nvfp4 gradients (#6319), varlen vision attention (#6360), SDC sparse grads (#6412), CI goldens, scripts (#6505, #6540), skills (#6538), EMA tests (#6510) | Not used by ezpz |

### Required replays

`be02987c` (#6423): `reason_agpt/config_registry.py` imports
`TrainingBatchBuilder` and sets `training_batch_builder=`; `train_upstream.py`'s
`EzpzMonarchActorSystem.provision` sets `_training_batch_builder_mesh`; GRPO launchers
(`rl/scripts/grpo/*.{sh,pbs}`, `scripts/rl_grpo_b2_2n.sh`) and three docstrings pass
`--async-loop.training-batch-builder.*`. `rl/scripts/legacy/` is left alone.

`ca804438` (#6497): `EzpzTrainingEngine.train_step` takes `global_max_loss` as upstream
and the torchft sibling do: `dist_sum_tensor(accumulated_loss, cp mesh)` times
`global_valid_tokens / local_valid_tokens`, max over the dp mesh plus the FT replica
group. Without CP the cp sum is a no-op and dp equals the loss mesh, so every non-CP
run logs the same `global_max_loss` as before. Under CP the old value
used one CP rank's partial loss.

### `replica_aware_load.py` re-diff

`ReplicaAwareCheckpointManager._load_checkpoint` copies the non-HF branch of core
`CheckpointManager._load_checkpoint`, and `_storage_reader` copies
`_native_storage_reader`. Neither core function changed in `2c4f6eed2..11d5e404e` (the
only `dcp.py` hunk is in `_save`'s HF post-processing). The copy is unchanged;
`tests/test_replica_aware_load.py` passes (7 passed with `test_grain_checkpoint.py`).

### First-fetch sync after #6427

`29fadfb0f` syncs once after the first `next()` in
`FaultTolerantTrainer.microbatch_generator`; the merge did not touch that file, and the
sync still sits between the first fetch and the first `train_step`. #6427 changed the
Grain `TextCollator`: it used to allocate four pinned buffers and `torch.cat(...,
out=...)` into them, then build the target mask; it now calls `pack_microbatch_fields`,
which allocates each pinned buffer with `torch.full(fill_value)` (was
`torch.zeros`/`torch.ones`/`torch.full`) and concatenates into it once. Upstream reports
bitwise-equal loss before/after on CUDA. Still pinned host memory written by the CPU;
no device work. The 10B v2 olmo-mix configs use this collator; BlendCorpus (2B, 20B)
pins through torch's `DataLoader(pin_memory=...)` and does not. The TODO in
`trainer.py` now names both paths.

### Static checks

AST check of every `from torchtitan.X import name` under `experiments/ezpz/` and
`tests/unit_tests/ezpz/` against the tree: 17 unresolved after the merge, 16 after the
replay, the same 16 as on `065e67cb7` (pre-existing, e.g. `RouterGateLinear`,
`torchtitan.models.utils`). A second pass lists every top-level def/method deleted in
the upstream range; the only ezpz hits were the `Batcher` names above.

Laptop venv (torch `2.14.1`, no `torchstore`/`monarch`): 93 non-script ezpz
modules import, the same 6 failures as on `065e67cb7` (missing `torchstore`/`monarch`,
`torchtitan.models.utils`). `pytest tests/unit_tests/ezpz torchtitan/experiments/ezpz/tests`:
459 passed, 20 failed, 10 collection errors on the merged tree vs 458 / 21 / 10 on
`065e67cb7`. Every failure and error is in both runs (cluster checkpoint paths,
`torchtitan.models.utils`, MoE configs); the one fewer failure is
`test_non_moe_non_rl_ezpz_python_has_no_model_spec_references`, which now passes.

### Smoke results

Tree `ca804438f`, pinned clean clone
`/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-upstream-sync-20261204`,
Aurora `debug-scaling`, 2N/24 ranks, venv `xpu-torch216-sync-5a7a622f16` (torch
`2.16.0.dev20261015+xpu`). Harness: `smoke_matrix.sh` + `prod_smoke.sh` copied unchanged
from `tt-item2-work/` into `tt-sync-20261204-work/`, which run `scripts/sync_smoke_alcf.sh`
per row: 10 seeded deterministic steps, checkpoint at 5, resume compare on steps 6-10,
W&B on. 10B uses Aurora's 96-file olmo-mix manifest (`olmo-mix-dp24.txt`), the
configuration that failed resume before `29fadfb0f`. Submitted through
`alcf-job-preflight/submit.sh` (PREFLIGHT PASS).

| Row | Job | Steps 1 / 10 loss | Resume | W&B |
|---|---|---|---|---|
| `agpt_2b_real` | `9163893` | `12.88247` / `12.45318` | ok, `max_abs_diff=0`, 5/5 | `t45qd3r6`, `8dqvvea0`, `y1o3rh6e` |
| `agpt_debugmodel` TP=2 | `9163437` | `10.86006` / `9.02420` | ok, `max_abs_diff=0`, 5/5 | `45y7z5i6`, `4ss2560m`, `cfvxncxs` |
| `agpt_v2_10b_4k_olmo_mix` (96 files) | `9163893` | `12.00498` / `10.90381` | **ok, `max_abs_diff=0`, 5/5** | `4hllwms6`, `kmbcyzye`, `nr8c6klf` |
| same, two uninterrupted ckpt-on runs A/B (run-to-run probe) | `9163437` | `12.00498` / `10.90381`, both | n/a; A == B at every printed step | `2u0cgueo`, `rnqqvgb0` |

Steps 1 and 10 match earlier trees: 2B prints `12.88247 -> 12.45318`, the value
of cc020983, 078bdc6a and the `attn_gym`-stub run `9144065`, and 10B matches the `269f12d37` fresh runs in
`9161703` and `9163078` step for step. The 10B row is the first harness resume of
`29fadfb0f` itself: the item-2 bisect (`9162564`) used an env-gated hook, and
`9163078` (rverify) ran fresh rows only. With the first-fetch sync, the 96-file 10B
resume is bit-exact; `9161703` (pre-loop sync only) gave `max_abs_diff=0.24128`.

The first attempt, `9163437`, also ran 2b and 10b and lost both resume legs to
infrastructure: 2b `cont` exited 127 on `start failed on x4316c5s3b0n0: No reply from
shepherd after 108s` (PALS launch); 10b `[1]` and `cont` exited 137 when inductor's
`torch_key()` hit `OSError: [Errno 9] Bad file descriptor` opening a torch source file
in the Lustre venv (the same error that killed the 4B row in `9155226`). Neither run
reached a training step. `9163893` reran those two rows with no changes.

Checkpoint directories from both jobs were deleted after these results were recorded;
logs are kept under `logs/ezpz-sync-smoke-aurora-916{3437,3893}-*` in the clone.

### CP=2 smoke of `ca804438`

Tree `fdc1b0795`, fresh pinned clean clone
`/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-upstream-sync-cp2-20261205`,
Aurora `debug`, 2N/24 ranks, same venv. Job `9171391`, submitted through
`alcf-job-preflight/submit.sh` (PREFLIGHT PASS), exit 0, 11 min. Harness:
`tt-cp2-20261205-work/cp2_smoke.sh`, a copy of the gate's `prod_smoke.sh` with 20
steps, no resume, and three phase-2 rows of `agpt_debugmodel` (seed 42,
deterministic, seq 512, checkpointing off, W&B and TensorBoard on). Mesh lines from
each log; loss values from TensorBoard:

| Row | Mesh | Step 1 avg / max | Step 20 avg / max | W&B |
|---|---|---|---|---|
| CP=1 | `dp_shard=24` | `10.87856` / `11.05084` | `8.07574` / `8.46038` | `61ek40rg` |
| TP=2 | `dp_shard=12, tp=2` | `10.84621` / `10.92036` | `8.18523` / `9.00584` | `idn2ghin` |
| **CP=2** | `dp_shard=12, cp=2` | `10.83351` / `10.90784` | `8.28509` / `9.24907` | `g4ft6ofw` |

All 60 `global_avg_loss` and `global_max_loss` values are finite, and
`global_max_loss >= global_avg_loss` at every step of every row. TP=2 is in the job
because it has CP=2's dp layout (12 DP ranks, 2 ranks per DP group) without CP: at
step 1 the max-minus-avg gap is `0.07432` under CP=2 and `0.07414` under TP=2, the
same spread over the same 12 DP groups.

This is not a bit-exact check. CP=1 runs 24 DP ranks, so each rank sees different data
from the CP=2 run; TP=2 initializes sharded weights differently. All three curves fall
from about `10.85` to `8.1`-`8.3` over 20 steps, and CP=2 ends `0.21` above CP=1.

### Not run

RL (`rl/alphabet_sort_agpt`, `rl/reason_agpt`), so the #6423 replay is import-checked
only. MoE-EP, 4B and 20B rows: not in this
gate. Sunspot, Polaris, Sirius: not run.

## 2026-12-02: upstream `2c4f6eed`, 15 commits

Merge of `pytorch/torchtitan` `main` at `2c4f6eed2c` onto `sync/upstream-076f2e88b`
(`6314d451f`, PR #125, still open), on branch `sync/upstream-2c4f6eed2`; merge commit
`e8b01c02`. Merge base `6314d451f`. `git diff --shortstat 6314d451f..HEAD` (merge plus our replay
commits): 111 files, +2,939/-825. `git diff --shortstat 2492504af..2c4f6eed2` (upstream
range only): 108 files, +2,844/-785. The 15 commits are RL loss rework, the async metrics
rewrite, MoE score routing (#5976), Dist-MoE dense-mesh fix (#6133), CI and model additions.

No conflicts. Two ezpz call sites had to move; both are committed as `ae50d2c1` and
`5e0592ec`.

### What the 15 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| Train/metrics logging no longer waits on the device: `MetricsProcessor.log_async(...)` takes tensors and queues them; a new `MetricsProcessor.flush()` emits them; `Trainer.train` flushes after `forward_backward`, before each validation, and at exit (#6132, #6468, #6391) | **`metrics_processor.log(...)` no longer exists** and `time_last_log` is gone. ezpz called the old signature and read `time_last_log` for the FLOPs window. Replay below |
| FLOP `sum`/`max` on the loss/token counts now return tensors (`dist_sum_tensor`/`dist_max_tensor` in `distributed/utils.py`); `dist_mean` renamed `dist_mean_tensor` and returns a tensor | ezpz conversions to float drop out; `float(...)` at the call sites is gone |
| RL policy-gradient losses rewritten: `PolicyGradientLoss`, `DAPOLoss`, `GRPOLoss` (= DAPO clip_low == clip_high), `IcePopLoss`, `CISPOLoss`, `DPPOLoss`, `ScoreCentering`; `compute_topk_logprobs` in `components/loss.py`; `TrainingSampleBuilder` carries `generator_topk_*` (#6376, #6378) | `GRPOLoss(clip_eps=..., global_vocab_size=...)` still exists, so ezpz RL configs parse and the clip math is unchanged; the loss stack was rewritten upstream and ezpz RL has not been run on this tree. Score centering is opt-in (`score_centering=ScoreCentering.Config()`); ezpz does not enable it |
| MoE router scores move with the tokens, not the combine op: `EPDispatchMetadata` merges the old `DeepEPDispatchMetadata`, HybridEP returns `scores_R` from `dispatch_tokens`, and `RoutedExperts`/`GroupedLinear(scores_R=...)` apply them before W2 (#5976) | `ezpz/moe/routed_experts.py` imported the removed `DeepEPDispatchMetadata` (import-time `ImportError`). Replay below |
| Dist-MoE postprocess weights kept on the dense FSDP mesh (`dist_moe.py`, `fsdp.py`, `config/validation.py`) (#6133) | No ezpz call site changes; ezpz does not use the Dist-MoE flavor |
| ChunkedLossWrapper no longer re-gathers the head group (`fsdp_lifecycle.py`) (#6454) | No ezpz call site changes |
| Structured-logger writes move off the emitting thread; `log_trace_scalar` gains `step=`/`relative_step=` (#6391) | `log_async` uses it for `global_valid_tokens`; no ezpz call site changes |
| CI Python dependency resolution in one pip install (#6490), ROCm 10.1 (#5660), torchft metrics (#6468), graph_trainer test removals (#6470), SP registered in async-linear numerics tests (#6472), `qwen3_8_flash_next` local_compile (#6397), silence spurious warnings (#6338) | Not used by ezpz |

### Required replay

`ae50d2c1` (`trainer.py`): `EzpzTrainingEngine` metrics path now matches upstream `Trainer`.
`train_step` calls `flush()` after `forward_backward` so the previous step's values overlap
the current step's device work; `flush()` before `validate()` and at the end of `train()`;
the token-count `.to(device)` is non-blocking; `global_avg_loss`/`global_max_loss` stay
tensors into `log_async`; the loss-mesh/ft_pg replica reduce uses `dist_sum_tensor`/`dist_max_tensor`;
the FLOPs window is a plain per-instance counter reset with the metrics window
(`step_last_log == num_completed_steps`), which is what upstream's `Trainer` does; the
`time_last_log`-based helper is deleted. `global_valid_tokens` is newly emitted as
a `trace_scalars` entry (it was not logged before).

`5e0592ec` (`moe/routed_experts.py`): import `EPDispatchMetadata` instead of the deleted
`DeepEPDispatchMetadata`. The score multiply now runs only once per row and stays on the
expert output, matching upstream's post-W2 path; `recompute_needs_tensor(counts_e)` was
dropped because dispatch returns `num_global_tokens_per_local_expert_e`, which the expert
kernels read with bare ops. No arithmetic change.

### Not run

RL (`rl/alphabet_sort_agpt`, `rl/reason_agpt`), MoE MoE-EP smoke (`moe_debugmodel_ep`),
and `scripts/benchmark_agpt_replicated_tt{,_aurora}.sh`, which now fail fast with the
`BENCH_PROFILE`/`BENCH_MEMORY_SNAPSHOT` guard added in 14b717ef7. Local checks: `pytest tests/unit_tests/cpu/observability`
(153 passed), `tests/unit_tests/cpu/test_train_main.py` (2 passed), and a stubbed
`MetricsProcessor.log_async`/`flush` round trip. `tests/unit_tests/cpu/test_trainer.py`
cannot be collected on this machine: `torch.distributed.pipelining.PipelineStageInfo` is
missing from the installed torch. `tests/unit_tests/cpu/test_upstream_sync_contracts.py`
has one pre-existing failure (`ezpz ... import PrecisionConfig from torchtitan.config`)
that is also failing on `sync/upstream-076f2e88b`; it wants a repo allowlist that has not
been updated for the ezpz import style. `tests/unit_tests/cpu/config` does not collect
for the same `PipelineStageInfo` reason.

## 2026-11-30: upstream `076f2e88`, 77 commits

Merge of `pytorch/torchtitan` `main` at `076f2e88b2` into `ezpz` `af46f8a2` (#123), on
branch `sync/upstream-076f2e88b` (merge commit `a6e063d6`). Merge base `078bdc6a`: the
head of the last sync. Upstream is linear over the range, 373 files, +23,235/-5,212.
Most of it is RL, CI, and new models ezpz does not use (`qwen3_8_flash_next`,
`kimi_k3_1`, DeepSeek-V4 indexer work).

Three conflicts, all fork patches outside `experiments/ezpz/` meeting new upstream code.
Each resolution keeps both sides:

| File | Fork side | Upstream side |
|---|---|---|
| `models/common/attention/cp_linear_attention.py` | EOF alias `prepare_linear_attention_cp_metadata` for `cp_gdn`/`cp_kda` | head-chunk helpers `check_num_head_chunks`, `chunk_heads` (#6340); alias moved after them |
| `rl/actors/monarch/system.py` | `torchstore_compat` import for `_torchstore_strategy_from_env` | `ModelStateDictTransport`, `shared_rank_layouts` import (#5413) |
| `rl/generator/vllm/worker.py` | `current_platform` import for the XPU worker selection | `VllmConfig`, `set_forward_context` imports |

Follow-up: the `cp_linear_attention.py` alias had no importers left (`cp_gdn.py` and
`cp_kda.py` match upstream and use the new name), so it was removed.

Three upstream changes break ezpz code and are replayed below: #6164 at import time,
#6325 at step 1 of every BlendCorpus run, and #5881 at every checkpoint resume on our
torch builds. A fourth, #6172, needs a newer `attn_gym` in the Aurora and Sirius venvs.

### What the 77 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| `ModelConfigConverter`, `validate_converter_compatibility` and the `converters` argument of every `build_model_config` deleted; converters become `ModelConfigTransform`s applied with `apply_transforms` (#6164, #6314, #6316) | **Breaks import of `agpt` and `moe`.** Replay below |
| Attention FLOPs counted per query position: `Attention.Config.flops(positions)` replaces `flops_per_token(seq_len)`; the `Decoder` estimator reads `input_dict["positions"]` and `input_dict["padding_mask"]` (#6325, #6363, #6372) | **`KeyError` at step 1 for BlendCorpus**, which never yields `padding_mask`. Replay below. Reported MFU drops: a causal query at position `p` now counts `p+1` keys instead of `seq_len`, so the attention term is about half what it was |
| MTP: shared `MTPDecoder` for DeepSeek-V3/V4 (#6289), remat policy on MTP layers (#6246), V3 double RMSNorm with MTP>1 (#6408) | None: the ezpz MoE is DeepSeek-V3 without MTP |
| `ActivationRematConfig.apply(model_part, *, block_container_fqns=("layers",))` replaces `apply(module, *, module_fqn)`; activation offload (#6246) | `agpt/parallelize.py` calls `apply(model)`; agpt blocks live in `layers`, so the default covers it |
| `Profiler.Config` split into per-tool configs `trace`, `memory_snapshot`, `kernel_spans` (#5871, #5792, #6390, #6395) | `trainer.py` builds the profiler with the same keyword arguments and uses `engine.step_profiler`/`close_profiler`: no change. `scripts/benchmark_agpt_replicated_tt{,_aurora}.sh` exit 2 with a clear message (`BENCH_PROFILE`/`BENCH_MEMORY_SNAPSHOT` unsupported since #5871; profiling set in the recipe), added in `14b717ef7` || Checkpointer: fsspec storage (#6169), `model_key_location` keeps frozen base weights out of step checkpoints (#6058), purge skips directories at or past the saving step (#6373) | `GrainStreamingCheckpointManager._load_checkpoint` keeps its signature and its base hooks (`_flattened_model_states_sd`, `_parse_step`, `_ft_load`). #6058 is opt-in. #6373 changes resume-from-an-earlier-step: later `step-N` directories are no longer queued for deletion or counted toward `keep_latest_k` |
| `Trainer.Config.to_dict` moves to `Configurable.Config`; startup prints `format_config` (#6290, #6315) | `train.py` and `trainer.py` call `config.to_dict()`, now inherited: no change. Startup config log is compact |
| Data: per-window microbatch balancing, `GlobalBalancer` over gloo (#5992, #6337); `dataloader.build(..., dp_ranks=)`; multimodal document cap (#6426) | `dp_ranks` defaults to `None`; balancing is opt-in. BlendCorpus unaffected |
| Optim: Adam moments in pinned host memory (#5881); FSDP CPU-offload init without the DTensor RNG tracker (#6161) | Offload is opt-in and ezpz does not use it. But #5881 also wraps every optimizer load in `torch.optim.preserve_state_dtype_on_load()`, which our torch builds lack: **every resume fails**. Replay below |
| `attn_gym` loader imports the `warpdrive` GDN/KDA kernels (#6172) | A missing `attn_gym` is deferred, but an installed `0.0.17` raises `ModuleNotFoundError` at config parse. Venv fix below |
| Ulysses CP with CP larger than the KV head count (#6285); parallel-axes validation skipped for configs without layouts (#6359) | agpt CP=2 smoke below |
| RL: PBS launcher (#5403), stock-path GRPO on XPU (#5402), Monarch RDMA microbatches by default (#5413), failed-rollout accounting (#6116, #6182, #6183, #6204), fp32 master weights in RL recipes (#6344), state-dict pull deadlines (#6124, #6189), SGLang/vLLM/Mooncake KV offload (#5727, #5847, #6172, #6261, #6375, #6389 and its revert #6428), worker metrics (#6174), provisioning (#6112, #6333, #6399), temperature check (#6356) | `build_rl_model_configs` now applies `LMHeadFP32OutputTransform` itself, which is why the agpt `converters` argument can go. RL not exercised; torchmonarch `>=0.8.0` still applies from the last sync |
| New models and recipes: `qwen3_8_flash_next` (#6046-#6054), Kimi K3.1 (#6007), Kimi K3 Dist-MoE/PP/MXFP8 (#5684, #6049, #5793), DeepSeek-V4 `InnerIndexer` (#6216), qwen3_5 fused gating (#6321), gpt_oss varlen sinks (#6400), fused SwiGLU (#6348), quantized FSDP order (#6259) | Not used by ezpz |
| CI, review skills, `py.typed`, transformers backend `trust_remote_code` (#6292, #6092, #6330, #6354, #6345, #6358, #6383, #6398, #6405, #6407, #6422, #6431, #6306), torchelastic error file (#6336) | Not used by ezpz |

### Required replays

`5baef8d1` (#6164): drop the `converters` argument from `agpt.model_registry` and
`agpt.build_model_config`, and the `quantization` argument from `moe.model_registry`,
as upstream did in `llama3` and `deepseek_v3`. No ezpz caller passed either. The RL path
that used to pass `converters=[LMHeadFP32OutputConverter]` into `build_model_config`
(upstream `build_rl_model_configs`) now applies `LMHeadFP32OutputTransform` afterwards.

`53e8e2e3` (#6325): `EzpzTrainingEngine` wraps the FLOPs estimator. When a dict
microbatch lacks `positions` or `padding_mask`, counting sees no padding and, without
`positions`, one causal document per `max_context_length` row; that is how the model
attends when BlendCorpus yields no positions. Model inputs are unchanged. Checked on
CPU against a stub with the upstream indexing: rows without positions count
`[0..L-1]` per row, given document positions are kept, and a full core dict passes
through with padding excluded.

`15efc8b7` (#5881): `load_flat_optim_state_dict` now calls
`torch.optim.preserve_state_dtype_on_load()`, which `2.16.0.dev20261015+xpu` (Sunspot,
Aurora) and `2.15.0+cu132` (Sirius) do not have. Every resume failed with
`AttributeError: module 'torch.optim' has no attribute 'preserve_state_dtype_on_load'`.
`optim_load_dtype_workaround.py` installs `contextlib.nullcontext` under that name
when torch lacks it, at package import
(`experiments/ezpz/__init__.py`), so RL overlays that never build EzpzTrainingEngine also
get it. Without the context manager, `load_state_dict` casts state to the parameter dtype,
which is what every load did before #5881. The two differ only for optimizer state kept in a dtype other
than its parameter's, and ezpz enables none. Drop it once our torch has the API.

### Venv fix: `attn_gym` (#6172)

The Aurora venv `xpu-torch216-sync-5a7a622f16` and the Sirius venv had `attn_gym
0.0.17`, which has no `attn_gym.linear.gdn.impl.warpdrive`. Both now have the repo pin
`755691f3` (`0.0.21.dev83+g755691f3f`), installed with `--no-deps`; torch is
unchanged. The old packages are backed up as `attn_gym-0.0.17-backup-20261130` next to
each venv. A compute-node check on each (Aurora `9143835`, Sirius `34047`) imported both
`warpdrive` modules and the torchtitan loader, and built `agpt_debugmodel`. The Sunspot
venv has no `attn_gym`, which the loader defers, so it needed nothing.

### Static checks

An AST check of every `from torchtitan.X import name` under `experiments/ezpz/` against
the merged tree finds 10 unresolved names after the merge and 8 after the replay. The 8
are the same set as on `af46f8a2` (pre-existing, e.g. `RouterGateLinear` in
`tests/moe`). A second AST pass diffs method signatures between `078bdc6a` and
`076f2e88` and matches them against ezpz call sites; that pass found the FLOPs and
profiler-script issues above. Neither replaces a run, and the laptop venv is too old
(torch `2.14.1`) for meta builds.

### Smoke results

Tree `15efc8b7`, pinned clean clones, same harness and settings as the 078bdc6a section
(10 seeded steps, resume from step 3, steps 4-10 compared; Sunspot 2B with
`SYCL_UR_USE_LEVEL_ZERO_V2=1`; Sirius 20B with both comm timeouts at 1800 s). Polaris
was not run.

| Config | Sunspot | Aurora | Sirius (H100) |
|---|---|---|---|
| `agpt_2b_real` | ok `12485812` | ok `9143868` | ok `34048` |
| `agpt_v2_4b_4k_olmo_mix` | ok `12485812` | ok `9143904` | ok `34049` (4N) |
| `agpt_v2_10b_4k_olmo_mix` | ok `12485812` | ok `9143904` | ok `34049` (4N) |
| `agpt_20b_real` (8N) | ok `12485813` | ok `9143869` | ok `34050` |
| `agpt_debugmodel` TP=2 | ok `12485812` | ok `9143868` | ok `34048` |
| `agpt_debugmodel` CP=2 | ok `12485812` | ok `9143904` | ok `34048` |
| `moe_debugmodel_ep` EP=2 | ok `12485812` | ok `9143868` | ok `34048` |

All 21 arms pass, and on every one the resumed run matched the uninterrupted run
exactly (max abs diff `0`, 7/7 steps). Step 1 and step 10 losses of the first run match
the cc020983 table on every machine and config except:

- 10B on XPU, which is not run-to-run deterministic there: Sunspot `11.99994 -> 10.49171`
  (was `11.99995 -> 10.48947`), Aurora `12.00499 -> 10.36692` (was `12.00496 -> 11.15326`).
  Sirius 10B matches exactly (`12.02447 -> 11.21457`).
- Aurora 2B: `12.88253 -> 12.46375`, where cc020983 and 078bdc6a both printed
  `12.88247 -> 12.45318`. Same venv path, utils pin and row settings as `9109576`.
  Sunspot 2B on the same tree is bit-identical to before, and the Sunspot venv has no
  `attn_gym`. The cause is the `attn_gym` upgrade, not the sync. In `9144065`, the same
  tree, venv and nodes with `attn_gym` hidden behind a stub that raises
  `ModuleNotFoundError` printed `12.88247 -> 12.45318` at every step and resumed exactly.
  The arm with `attn_gym` visible crashed at step 1 in both launches with the Level Zero
  `ur_die: urEventWait must not be called for an internal event`, which no earlier
  Aurora 2B run hit. The pre-sync tree cannot be used as a control on this venv: its
  loader imports `attn_gym.linear.gdn.impl.cudnn`, which the new `attn_gym` dropped
  (`9144037`). The stub's marker shows the 2B run imports `attn_gym` even though 2B
  calls none of its kernels, so the import changes something globally; the mechanism is
  not identified. Open: agpt does not need `attn_gym`, and with it absent (Sunspot, the
  stub) 2B matches the pre-sync numerics, so the Aurora and Sirius agpt venvs may be
  better off without it.

MFU from this tree is not comparable with earlier syncs: #6325 counts about half the
attention FLOPs. Compare tokens/s instead. Neither was measured here.

The first round, on `53e8e2e3`, failed everywhere and found the last two fixes above:
every Sunspot resume hit the `preserve_state_dtype_on_load` `AttributeError`
(`12485808`, `12485809`), and every Aurora and Sirius run stopped at config parse on the
`attn_gym` import (Aurora `9143768`, `9143770`, `9143777`; Sirius `34044`, `34045`,
`34046`).

Not run: RL (`rl/alphabet_sort_agpt`, `rl/reason_agpt`). The
`scripts/benchmark_agpt_replicated_tt{,_aurora}.sh` scripts now exit 2 with a clear
message (`BENCH_PROFILE`/`BENCH_MEMORY_SNAPSHOT` unsupported since #5871; profiling set
in the recipe); that guard was added in `14b717ef7`.

### Smoke results (re-run at 6314d451f, 2026-12-02)

HEAD is `6314d451f`, a second upstream merge (`57de56867` of `2492504af3`) plus fixes
`b4d27b591`/`7213ff236`/`14b717ef7`/`6314d451f`, landed after the `15efc8b7` doc
commit. The `15efc8b7` section above covers the pre-second-merge tree only; the
HEAD tree was verified only by the runs listed here. This re-run covers only the
configs listed below: RL was not run, the Polaris full matrix was not run (one
canary only), and Sirius was not run.

| Config | Sunspot | Aurora | Sirius (H100) | Polaris |
|---|---|---|---|---|
| `agpt_2b_real` | ok `12486089` | ok `9149467` (2B/TP=2/MoE-EP) | queued (`34069`) | ok `7910229` (debug-scaling, 10:33 wall, new venv) |
| `agpt_v2_4b_4k_olmo_mix` | ok `12486090` | ok `9149480` (CP=2) | queued (`34070`) | not run |
| `agpt_v2_10b_4k_olmo_mix` | ok `12486090` | ok `9149480` (CP=2) | queued (`34071`, held) | not run |
| `agpt_20b_real` (8N) | not run | ok `9152040` (capacity queue, `PS_TIMEOUT=3600`, 47 min) | not run | not run |

Sunspot resume 7/7 steps max_abs_diff=0, bit-identical to the `12485812` baseline
except the 10B row (not run-to-run deterministic on XPU).
## 2026-11-20: upstream `078bdc6a`, 10 commits (merged as #123, `af46f8a2`)

Merge of `pytorch/torchtitan` `main` at `078bdc6acb` into `ezpz` `6e786a7a` (#120), on
branch `sync/upstream-078bdc6ac` (merge commit `7f90823f`). Merge base `cc020983`: the
head of the last sync. Upstream is linear over the range, 51 files, +2,982/-355.

No conflicts, and no upstream commit touches `experiments/ezpz/`, `models/llama3/` or
`models/deepseek_v3/`, so the agpt and MoE models need no replay. One RL commit breaks
both `reason_agpt` rubrics.

### What the 10 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| `Rubric.Config.truncation_reward` deleted, `truncation_penalty` (default `0`) added (#5451) | **Breaks `rl/reason_agpt`**: both rubrics set `truncation_reward=0.0` and now raise `TypeError`. Replay below |
| torchmonarch `0.8.0` (`requirements-rl.txt` `torchmonarch>=0.8.0`); `monarch/actor.py` imports `InvalidReferenceReason`, `UndeliverableMessageEnvelope`; `rdma_microbatch.py` log workaround removed (#6199) | ezpz RL venvs pin torchmonarch `0.6`/`0.7` and must be rebuilt before the next RL run. No ezpz code imports the changed names |
| Activation offload on `torch_remat` saved-tensor hooks; `BlockRematPolicy`; `Module` gains `_remat_block_fqn` (#6020, #6137) | Additive. `agpt/parallelize.py` keeps its existing AC modes; offload is opt-in and no ezpz config enables it. Smoke losses below are unchanged |
| RL: weight push finishes before forward/backward (#5235), validation at temperature 1 with optional best-of-n (#6266), batcher token budget need not divide the context (#6264), SGLang Mooncake master on the controller (#6254) | Core RL loop. ezpz RL is not exercised by this sync's smokes |
| CI B200 Dist-MoE with EP and PP (#6263), 1M context for `@claude` (#6260) | Not used by ezpz |

### Required replay (#5451)

Committed as `8deb2d3a`: delete `truncation_reward=0.0,` from
`rl/reason_agpt/config_registry.py` and `rl/reason_agpt/rollouter.py`, as upstream did in
`torchtitan_recipes/rl/search_r1.py`.

This changes behavior. A truncated rollout used to score a flat `0.0`; it now keeps
its weighted reward-fn score (`ThinkFormatReward`, `AnswerExtractableReward`,
`AnswerCloseReward`, `AnswerCorrectReward`), less a `truncation_penalty` of `0`. Upstream has
no way to restore the flat score; a positive `truncation_penalty` is the replacement
knob, and we have not picked a value.

### Harness fix: `SMOKE_LOG_TAG`

Committed as `5015a21c`. `scripts/sync_smoke_alcf.sh` named its log directory after the
PBS job only, so every launch in one allocation shared one directory: later runs
overwrote earlier logs, and a resume run could load an earlier run's checkpoint. This is why only the first-launch
counts from the cc020983 `ur_die` trials survived (see below). The optional
`SMOKE_LOG_TAG` now suffixes the directory name. Without the variable, nothing changes.

### Laptop checks

Not run. The existing `mbph` venv has an older `spmd_types` (`no attribute 'rules'`), so
it fails before reaching ezpz code, and a rebuild was not done for this sync. With no
model or config changes upstream, the hardware smokes below exercise more of the
changed surface than meta builds would have.

### Smoke results

Tree `5015a21c`, pinned clean clones, same harness and settings as the cc020983 section
(10 seeded steps, resume from step 3, steps 4-10 compared). Configs that share a node
count run in one allocation, one `SMOKE_LOG_TAG` per config. Sunspot 2B sets
`SYCL_UR_USE_LEVEL_ZERO_V2=1`. Polaris was not run.

| Config | Sunspot | Aurora | Sirius (H100) |
|---|---|---|---|
| `agpt_2b_real` | ok `12484996` | ok `9109576` | ok `33893` |
| `agpt_v2_4b_4k_olmo_mix` | ok `12484996` | ok `9109832` | ok `33894` (4N) |
| `agpt_v2_10b_4k_olmo_mix` | ok `12484996` | ok `9109832` | ok `33894` (4N) |
| `agpt_20b_real` (8N) | ok `12484997` | ok `9109577` | ok `33899` |
| `agpt_debugmodel` TP=2 | ok `12484996` | ok `9109576` | ok `33893` |
| `agpt_debugmodel` CP=2 | ok `12484996` | ok `9109832` | ok `33896` |
| `moe_debugmodel_ep` EP=2 | ok `12484996` | ok `9109576` | ok `33893` |

On every arm marked ok, the resumed run matched the uninterrupted run exactly
(max abs diff `0`, 7/7 steps). Step 1 and step 10 losses of the first run match the
cc020983 table on every machine and config, except 10B on XPU (Sunspot `10.49838` vs
`10.48947`, Aurora `11.33080` vs `11.15326`), which is not run-to-run deterministic
there. Sirius 10B, which is deterministic, matches exactly (`12.02447 -> 11.21457`).

Not code failures:

- **Sirius CP=2, first attempt `33893`:** the first run and the uninterrupted run passed;
  the resumed run failed before training with `EADDRINUSE` on TCPStore port `49717`,
  most likely still held by the previous launch on the same node. Rerun alone as
  `33896`.
- **Sirius 20B, first attempt `33895`:** the resumed run spent more than 300 s loading
  the step-3 checkpoint from `/home` (23:24:04 to 23:29:52), and the NCCL watchdog
  aborted it on `comm.init_timeout_seconds` (default `300`), which applies until the
  first training step. `--comm.train-timeout-seconds=600` does not cover the load.
  The rerun with `--comm.init-timeout-seconds=1800` (`33898`) failed one step earlier:
  the uninterrupted run's step-3 save to `/home` ran past the 600 s train timeout
  (save started 00:34:10, watchdog abort with signal 6 about 600 s later). The same
  save finished inside 600 s in `33895`, so `/home` write time varies by more than
  that between runs. The third attempt, with both timeouts at 1800 s (`33899`),
  passed. Its step-3 save took 337 s, later saves 34-59 s, and the resume load 63 s.
  Losses match the cc020983 Sirius run (`12.96719 -> 10.08218`). On Sirius, 20B
  resume checks need `--comm.train-timeout-seconds=1800 --comm.init-timeout-seconds=1800`.

## 2026-11-19: upstream `cc020983`, 12 commits (merged as #120, `6e786a7a`)

Trial merge of `pytorch/torchtitan` `main` at `cc020983a4` into `ezpz` `9904597a`
(#113), on branch `sync/upstream-cc020983a-trial`. Merge base `fb1d2ba4`: the head of
the last sync (#103), so nothing upstream had been merged since. Upstream is linear over
the range (12 commits, 0 merges), not the ~50 expected.

No textual conflicts. Two files changed on both sides and auto-merged:

- `components/checkpointer/dcp.py`: ezpz's `_native_storage_reader` and the
  `legacy_native_dcp` load path (both in `load`) vs upstream moving `async_mode` from
  `CheckpointManager.Config` to `BaseCheckpointManager.Config` (#6196). Disjoint hunks.
- `models/common/attention/cp_linear_attention.py`: ezpz's EOF alias
  `prepare_linear_attention_cp_metadata = prepare_cp_linear_attention_metadata` vs
  upstream's fixed-capacity CP routing in the function body (#5680). The alias still
  resolves for ezpz's `cp_gdn`/`cp_kda` importers.

One commit needs a replay onto both `agpt/` and `moe/`: #5721 changes `RoPE.Config.scaling`
from a string to a typed config. As merged, every agpt and MoE config fails.

### What the 12 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| `RoPE.Config.scaling: str` -> `RoPEScalingConfig \| None` (`Llama3ScalingConfig`, `YaRNScalingConfig`); flat `rope_factor`/`beta_fast`/`beta_slow`/`original_seq_len`/`scaling_factor` removed; `softmax_scale` uses `rope.attention_factor(mscale=)`; vision RoPE per attention layer (#5721) | **Breaks every agpt and MoE config.** Touches `models/llama3/flavors.py` and `models/deepseek_v3/{flavors,attention}.py`. Replay below |
| `Decoder._parallelize` re-ties `tok_embeddings.weight` to `lm_head.weight`; `Decoder.Config.__post_init__` requires both to declare the same weight sharding when tied (#6144) | `agpt/parallelize.py` calls `model._parallelize`, so tied agpt models now stay tied through FSDP; the ezpz tied branch already puts `tok_embeddings`+`norm`+`lm_head` in one `fully_shard` group. Only `agpt_2b_tied` (arch experiment, not production) sets `enable_weight_tying`; it builds and stays tied. No production config is tied |
| `async_mode` moves to `BaseCheckpointManager.Config`; `TorchCheckpointingManager` default flips from always-async to sync (#6196) | Same values, default and validation for the DCP manager. `GrainStreamingCheckpointManager` subclasses `TorchFTCheckpointManager` (DCP) and has no `Config.__post_init__` override. `competition/configs.py` sets `async_mode` on the DCP manager. No behavior change for ezpz |
| Quantized FSDP wrappers survive async checkpoint staging (#6187) | ezpz does not use quantized FSDP |
| `GrainDataLoader.Config.per_sample_pad_multiple` (default `1`), new `Config.__post_init__`; `DatasetBuildContext.per_sample_pad_multiple` (#6059) | Default is a no-op; the Grain anneal and SFT configs parse. ezpz reads `DatasetBuildContext` but never constructs one |
| Linear-attention CP metadata registered with pytree, fixed-shape CP routing; `PTRRFlexAttentionCPLoadBalancer` rejected for linear attention (#5680) | agpt Ulysses CP uses softmax attention; ezpz configures no PTRR balancer. CP2 parses |
| `apply_overrides` groups equivalent startup log lines (#6180) | Log format only; the return value `trainer.py` ignores is unchanged |
| LoRA `expert_adapter_layout="shared_outer"` for routed experts (#5738) | New field with a default; `rl/model_configs.py` and `rl/xpu_trial/alphabet_sort.py` kwargs (`rank`, `alpha`, `target_modules`) unchanged |
| deepseek_v4 sparse-attention geometry built once (#6181) | ezpz MoE derives from deepseek_v3, not v4 |
| RL allocator env aliases (#5662), RL README (#6016), graph_trainer fusion_finder (#6171) | Not used by ezpz |

### Required replay (#5721)

Four sites, all inside `experiments/ezpz/`, committed on this branch as `6612da93`
(15 insertions, 57 deletions).

| File | Change |
|---|---|
| `agpt/__init__.py` `_build_agpt_config` | `scaling: Literal["none", "llama", "yarn"] = "none"` -> `scaling: RoPEScalingConfig \| None = None`. No caller passes a value, so every agpt flavor was `"none"` and is now `None` |
| `moe/__init__.py`, 11 flavors | `scaling="yarn", rope_factor=40.0, beta_fast=32.0, beta_slow=1.0, original_seq_len=4096` -> `scaling=YaRNScalingConfig(factor=40.0)`, as upstream did to `deepseek_v3/flavors.py` |
| `moe/__init__.py` `_agpt_2b_50k_moe_sdpa_aurora_full_sonic` | `scaling="none"` -> `scaling=None` |
| `eval/hf_agpt_moe/assets.py` `_validate_semantics` | `attention.rope.scaling != "none"` -> `is not None`. Unchanged, the HF export would reject every config once scaling is `None` |

The MoE `Attention` subclasses `DeepSeekMLAAttention.Config` and inherits its
`softmax_scale`, so the `attention_factor` change needs no ezpz edit. The two
rope-backend flippers (`_set_rope_backend`, the `CosSinRoPE` swap in `agpt/__init__.py`)
copy fields generically and carry the typed value over.

With the patch, `softmax_scale` and the SHA-1 of the built RoPE cache match `origin/ezpz`
for all 15 entries in the MoE model registry (`0.11425195291833387` for the `mscale=0.70`
flavors, `0.1352337788608801` for 236B/671B). The replay is numerics-neutral at config
level.

### Laptop checks

`mbph`, CPU, meta-device model builds only. Venv: Python 3.12, torch `2.15.0`,
`spmd_types` `0.3.1`, repo `requirements.txt`, `tyro`, local `ezpz`. Artifact gates were
pointed at stub files (`MDS_ANNEAL_BASE`, `MDS154391_SFT_BASE`, `MDS154391_SFT_DCP`,
`AGPT_V2_DATA_MANIFEST`, a patched `_FINEWEB_EDU_DIR`), so these checks test config
parsing and model construction, not data.

Each config was parsed with `ConfigManager` the way `train.py` does, then `cfg.model.build()`
on meta:

| Config | `origin/ezpz` | trial merge | trial + replay |
|---|---|---|---|
| `agpt_debugmodel`, `agpt_2b_real`, `agpt_20b_real` | ok | `'str' object has no attribute 'inv_freq'` | ok |
| `agpt_v2_4b_4k_olmo_mix`, `agpt_v2_10b_4k_olmo_mix` | ok | same | ok |
| `agpt_debugmodel` TP=2, CP=2 | ok | same | ok |
| `agpt_2b_grain_cpt_anneal`, `agpt_2b_grain_cpt_anneal_at` | ok | same | ok |
| `agpt_2b_mds_sft_mcq_template_probe_streaming` | ok | same | ok |
| `moe_debugmodel`, `moe_debugmodel_ep` | ok | `unexpected keyword argument 'rope_factor'` | ok |

The agpt configs parse on the trial merge and fail only at build, because nothing
type-checks `scaling` at config time. A parse-only smoke would miss this.

Tests (`test_config_validation_order.py`, `test_moe_spmd_sharding.py`,
`test_moe_mla_flat_layout.py`, `test_agpt_model_contract.py`,
`test_trainer_init_parity.py`, `agpt/test_mup.py`):

| Tree | Result |
|---|---|
| `origin/ezpz` | 43 passed, 1 failed |
| trial merge | 30 passed, 14 failed |
| trial + replay | 43 passed, 1 failed |

The one failure on every tree,
`test_model_owns_adapter_pipeline_fragment_and_xpu_parallelization`, predates this sync.
Also predating it: `tests/moe/test_agpt_moe_hf_*.py` and `eval/hf_agpt_moe` fail to import
`RouterGateLinear` from `models/common/linear`, so the `assets.py` edit is untested, and
`test_ckpt_key_compat.py` needs an Aurora path.

### Smoke results

Tree `6612da93`, pinned clean clones on each machine. Each run: 10 seeded deterministic
steps, then a resume check (checkpoint at step 3, an uninterrupted 10-step run and a run
resumed from step 3, compared on steps 4-10). Small configs use
`--training.max-context-length=512 --training.num-tokens-per-microbatch-per-dp-rank=512`.
2 nodes unless noted. Torch `2.16.0.dev20261015+xpu` (Sunspot, Aurora), `2.15.0+cu132`
(Polaris, Sirius).

| Config | Sunspot | Aurora | Polaris (A100 40 GB) | Sirius (H100) |
|---|---|---|---|---|
| `agpt_2b_real` | intermittent `ur_die`, see below | ok `9105491` | ok `7865139` | ok `33886` |
| `agpt_v2_4b_4k_olmo_mix` | ok `12484940` | ok `9106730` | ok `7867375` (4N) | ok `33887` (4N) |
| `agpt_v2_10b_4k_olmo_mix` | ok `12484974` | ok `9106777` | ok `7868156` (4N) | ok `33889` (4N) |
| `agpt_20b_real` (8N) | ok `12484975` | ok `9108501` | ok `7868262` | ok `33890` |
| `agpt_debugmodel` TP=2 | ok `12484943` | ok `9106819` | ok `7867260` | ok `33888` |
| `agpt_debugmodel` CP=2 | ok `12484944` | ok `9106854` | ok `7867920` | ok `33888` |
| `moe_debugmodel_ep` EP=2 | ok `12484945` | ok `9106926` | ok `7868147` | ok `33888` |

Loss, step 1 -> 10, of the first 10-step run:

| Config | Sunspot | Aurora | Polaris | Sirius |
|---|---|---|---|---|
| `agpt_2b_real` | 12.88247 -> 12.45318 (`12484978`) | 12.88247 -> 12.45318 | 12.94489 -> 9.57615 | 12.94318 -> 8.19822 |
| `agpt_v2_4b_4k_olmo_mix` | 12.01617 -> 10.14911 | 12.00635 -> 8.25650 | 12.00943 -> 8.81364 | 12.02376 -> 10.24320 |
| `agpt_v2_10b_4k_olmo_mix` | 11.99995 -> 10.48947 | 12.00496 -> 11.15326 | 12.01073 -> 10.47324 | 12.02447 -> 11.21457 |
| `agpt_20b_real` | 12.94795 -> 11.76136 | 12.94795 -> 11.76136 | 12.96308 -> 9.63661 | 12.96719 -> 10.08218 |
| `agpt_debugmodel` TP=2 | 10.86006 -> 9.02420 | 10.86006 -> 9.02420 | 10.86842 -> 9.50705 | 10.85575 -> 9.37850 |
| `agpt_debugmodel` CP=2 | 10.88189 -> 9.09735 | 10.88189 -> 9.09735 | 10.85987 -> 9.51827 | 10.88160 -> 9.44687 |
| `moe_debugmodel_ep` EP=2 | 12.93532 -> 10.48273 | 12.93532 -> 10.48273 | 12.98223 -> 10.54844 | 12.97502 -> 10.54998 |

On every arm marked ok, the resumed run matched the uninterrupted run exactly
(max abs diff `0`, 7/7 steps). Sunspot and Aurora print identical losses for 2B, 20B,
TP=2, CP=2 and MoE EP=2. Sirius 20B matches the pre-sync Sirius run on `13223cc38`
(`33751`) at every step.

Sirius needs two harness settings, neither a code change:

- `--comm.train-timeout-seconds=600` on the resume runs. At these node counts each rank
  writes a ~3 GB shard to `/home`; with the default 100 s the watchdog aborts the
  step-3 save (2B `33882`: 4 of 8 ranks finished writing ~67 s after the others, no
  `.metadata`). Not a sync change: `async_mode` was `disabled` on `13223cc38` too.
- Pinned `ezpz` utils `4a2aba37` and a login shell. Compute nodes cannot reach
  `ezpz.cool`, and the older `f7deda79` pin loads no MPI module on Sirius
  (`libmpi.so.12` -> `libfabric.so.1` not found).

Sirius nodes `x3200c0s13`, `s31` and `s37` (b0n0 and b1n0) fail every launch in
`torch.cuda.set_device` with `CUDA-capable device(s) is/are busy or unavailable`
(`33881`, `33884`). Jobs on `s1`, `s7`, `s19` and `s25` pass. Reported to ALCF
support 2026-11-20; the passing debug, 10B and 20B runs are pinned to the good nodes.

Sunspot 2B is not a sync failure. It aborts in the Level Zero runtime:

```
ur_die: urEventWait must not be called for an internal event
terminate called without an active exception
```

the same Intel fault tracked in
[upstream-issues/intel-ur-die-urEventWait-a2a.md](upstream-issues/intel-ur-die-urEventWait-a2a.md).
It is intermittent, and `SYCL_UR_USE_LEVEL_ZERO_V2=1` removes it. Control vs v2 on the
same tree, venv and settings, 2N:

| Jobs | Control crashes | v2 crashes |
|---|---:|---:|
| `12484977` / `12484978` (separate jobs, 3 launches each) | 1 / 3 | 0 / 3 |
| `12484980`, `12484981` (one allocation each, 3 rounds, arm order alternating), first 10-step run of each trial | 5 / 6 | 0 / 6 |
| same jobs, round-1 resume launches | 2 / 2 | 0 / 4 |
| **total** | **8 / 11** | **0 / 13** |

Every control crash is rc `137` at step 1. The `ur_die` signature is confirmed in
`12484977`'s logs; the trial jobs share one log directory per job, so later trials
overwrote the per-launch logs and only the rc survives. From round 2 on, the resume
launches in `12484980`/`12484981` resumed the previous trial's step-10 checkpoint and
are excluded. The v2 runs' losses are identical to Aurora's (12.88247 -> 12.45318) and
resume exactly. Throughput under v2 is not measured. The pre-sync tree `4103a65a1`
fails the same way (`12484899`), so this predates the sync.

Not code failures:

- **Sunspot 10B and 20B, first attempts: `/lus/tegu` quota.** The `datascience` project
  was at its hard limit (33T used, 33T limit); `Errno 122` killed 10B in the resume
  check (`12484941`) and 20B at step 8 (`12484942`). After cleanup (22.41T) both pass.
- **Aurora 20B, first attempt `9106838`: walltime.** PBS killed it at the 1 h
  `debug-scaling` limit during the resume check; the 8-node venv copy took 1,485 s.
  The rerun without the copy (`PS_YEET=0`) passed in 55 min.
- **Aurora MoE EP=2, first attempt `9106882`:** trained all 10 steps, then the resume
  launch failed with `start failed on x4615c0s1b0n0: No reply from shepherd after 108s`
  before any rank started. The rerun `9106926` passed.
- **Polaris MoE EP=2, first attempt `7868103`:** the Polaris copy of the smoke wrapper
  hardcoded `ezpz.agpt`, so the run looked up `moe_debugmodel_ep` in the agpt registry
  and stopped before training. With the wrapper fixed, the rerun `7868147` passed. This
  is the first MoE EP run on Polaris.

10B is not run-to-run deterministic on XPU: on both Sunspot and Aurora the uninterrupted
resume run drifts from the first run after step 3 (Aurora step 7: `19.26706` vs
`20.00462`). The resumed run still matches the uninterrupted run exactly. On Polaris
the two runs are identical.

20B spikes in the first 10 steps on every machine (no warmup in the smoke): Polaris
steps 2 and 7 print `24.93495` and `29.40991`, and the resumed run reproduces both.

`moe_debugmodel_ep` failed at FSDP setup on Aurora in the last sync (`9101603`). It
trains here on every XPU attempt; #110 (in the `9904597a` base) targeted that failure.

## 2026-11-18: upstream `fb1d2ba4`, 18 commits

Merge of `pytorch/torchtitan` `main` at `fb1d2ba4` into `ezpz` `7ebad1d6`. Merge base
`4122eafc`. No textual conflicts. Nothing under `models/llama3/` or
`models/deepseek_v3/` changed, so nothing to replay onto `agpt/` or `moe/`. No upstream
commit touches a core file `ezpz` has modified.

### What the 18 commits change for us

| Upstream (PR) | Effect on ezpz |
|---|---|
| `validate_model_training_config` checks that every sharding layout names each active mesh axis (#5995) | Broke every MoE config with `expert_parallel_degree > 1` at parse time: ezpz flavors are templates, and `FaultTolerantTrainer.__init__` applied the final sharding only after `Trainer.Config.__post_init__` had validated. Fixed in `d6785184`: `update_from_config` now runs in `FaultTolerantTrainer.Config.__post_init__`, before the parent |
| `Module` raises when a parameter-owning module has no `sharding_config` under TP/EP (#5995) | Runtime only. agpt TP=2 passes (Sunspot `12484892`) |
| Per-block remat overrides; `ActivationRematConfig.apply(model)` -> `apply(module, *, module_fqn=...)` (#6104) | `agpt/parallelize.py` and `moe/parallelize.py` pass the module positionally; unchanged |
| `AcceleratorGraphWrapper` drops the `empty_cache()` before capture (#6131) | ezpz keeps XPU out of upstream graph capture; no effect on XPU |
| XPU runtime env plumbing for CI (#6126) | `run_train.sh` and the integration-test runner only |
| datasets >= 5.2.0 in CI docker requirements (#6095) | CI only; the venvs are unchanged |
| graph_trainer fusion_finder / autokernel skills, SGLang generator, RL transport default, test infra | Not used by ezpz |

### Pre-existing: MoE EP on XPU

`moe_debugmodel_ep` failed at parse time on Sunspot before this sync too
(`origin/ezpz` `7ebad1d6`): the accelerator-graph check in `validate_model_training_config`
rejects the all-to-all dispatcher, and ezpz's XPU opt-out
(`maybe_disable_accelerator_graphs`) ran only in `_initialize_forward_backward`. Fixed in
`bd20b261` by running it in `Config.__post_init__`.
`tests/test_config_validation_order.py` parses MoE EP configs with graphs reported
supported on XPU; it fails on `7ebad1d6` and passes after both fixes.

### Integration smokes

Branch `ezpz-integration-20261118` (this sync plus #97-#102, tree `4103a65a1d`). Each
run: 10 seeded steps, checkpoint at 5, resume, compare steps 6-10.

| Config | Aurora | Polaris (A100 40 GB) |
|---|---|---|
| `agpt_2b_real` | ok `9101302` | ok `7860343` |
| `agpt_v2_4b_4k_olmo_mix` | ok `9101343` | ok `7860397` |
| `agpt_v2_10b_4k_olmo_mix` | ok `9101671` | ok `7860453` |
| `agpt_20b_real` | ok `9101414` | ok `7861136` (8N) |
| `agpt_debugmodel` TP=2 | ok `9101585` | -- |
| `moe_debugmodel_ep` EP=2 | fails `9101603` | -- |

Resume matched the uninterrupted run on every passing arm. The first Aurora 10B
(`9101375`) trained to step 10 and the resume rank was killed (rc `137`); the rerun
`9101671` passed. Sunspot and Sirius were down for maintenance.

Known issue: MoE EP=2 on Aurora fails at FSDP setup with `ValueError: Parameter
'weight' has spmd_types annotation on axis default_pg, which is neither a non-FSDP
storage-mesh axis nor contained in the FSDP DP mesh.` Parsing now succeeds (the
`bd20b261` fix); this is the next failure in the same config. Not fixed here.

## 2026-11-16: upstream `4122eafc`, 1 commit; `631d544b` sync landed

PR #90 (the `631d544b` sync below) merged into `ezpz` as `a4de9f29a6`, then PR #92 (docs) as `e4d84f795b`. The #90 head `919e2eeb3c` branched before #89, #91 and #93; the merge is clean. Two files changed on both sides and auto-merged: `train.py` (ezpz side: `getattr(torchtitan, "__version__", ...)`) and `scripts/sync_smoke_alcf.sh` (#91's rewrite plus the sync's empty `KNOWN_FAILURES`). The sync hunk carries over byte for byte.

Then upstream `main` at `4122eafc` ("[rl] Run Verifiers groups in rollout workers", #5511) into `ezpz` `e4d84f795b`. RL only: nothing under `models/llama3/` or `models/deepseek_v3/`, so nothing to replay onto `agpt/` or `moe/`. No conflicts. One file overlaps an ezpz change: `rl/actors/monarch/system.py`, where `spawn_rollout_workers` gains `**kwargs` and forwards `worker_kwargs`; the ezpz edits elsewhere in the file are untouched. `EzpzMonarchActorSystem` does not override `spawn_rollout_workers`.

### Verification of the `631d544b` sync before merge

Base `1fc1fce71c` vs sync `919e2eeb3c`, seeded deterministic steps plus a save/resume at step 5, per production agpt config:

| Machine | debug | 2B | 4B | 10B | 20B |
|---|---|---|---|---|---|
| Polaris (A100) | bitwise | bitwise | bitwise | bitwise | bitwise (8N) |
| Sirius (A100 40 GB) | bitwise | bitwise | bitwise | bitwise | bitwise (8N) |
| Sunspot (XPU, torch `2.16.0.dev20261015`) | -- | run-to-run nondeterministic on both commits | bitwise | run-to-run nondeterministic on both commits | bitwise at 8N with `dp_replicate=3` (`12483922`) |

Resume reproduced the uninterrupted run exactly on every passing arm. TP=2 fails on the base and passes on the sync, on both CUDA machines.

The XPU 20B needs `--parallelism.data-parallel-replicate-degree=3`. The fused `w13` `(2, 14336, 5120)` has `14336 = 2^11 * 7` rows; no `12 * N` shard degree divides them, so `divisible_linear_param_shard_placements` falls back to padded `Shard(0)` and every rank holds 17.5 GiB of padding. See `docs/journal.md`, 2026-11-16.

## 2026-11-15: upstream `631d544b`, 20 commits

Merge of `pytorch/torchtitan` `main` at `631d544b` into `ezpz` `0c47bbf4`. Merge base
`8e63247c`. No textual conflicts, and upstream touches nothing under
`experiments/ezpz/`. The merge commit is upstream only; the ports are one follow-up
commit.

### What the 20 commits change for us

| Upstream (PR) | ezpz port |
|---|---|
| `Decoder.tok_embeddings` is `VocabParallelEmbedding.Config` (#5802) | agpt and MoE registries build `VocabParallelEmbedding.Config`, as `llama3` and `deepseek_v3` flavors now do |
| `pre_lm_head_norm_sharding_config` removed; the final norm uses `norm_sharding_config` (#5802) | `agpt/sharding.py`, `moe/sharding.py` |
| `ShardingConfig` never redistributes (#5807); `Decoder._pre_lm_head_norm_and_gather` issues the TP gather before `lm_head` (#5802) | `AgptFp32ResidualModel.forward` (`agpt/fp32_residual.py`) mirrors `Decoder.forward`, so it calls the same helper. Without it TP>1 hands `lm_head` a sharded `h` |
| `in_src_shardings`/`out_src_shardings` -> `input_shardings`/`output_shardings`; `in_dst_shardings`/`out_dst_shardings` removed (#5807) | ezpz builds one `ShardingConfig`, with `state_shardings` only. Comments updated. The local-SPMD attention keys stay `q_THK`/`k_THK`/`v_THV`, so the inner-attention signatures are unchanged |
| `RolloutWorker` -> `BaseRolloutWorker` + `MessageEnvRolloutWorker` (#6033) | `reason_agpt/rollouter.py`, `alphabet_sort_agpt/config_registry.py`, `rl/xpu_trial/alphabet_sort.py` use `MessageEnvRolloutWorker`; their configs keep `message_env`/`token_env` |
| `deepseek_v3`: `build_mla_moe_layers` drops `first_layer_sharding_config`; `MTPDecoder` gathers after `mtp_norm` | ezpz MoE uses neither |
| `Controller._push_model_state_dict` -> `_start_push_model_state_dict`; `ModelStateDictTransport` behind a flag (#5996, #5997) | `EzpzHostMeshController` overrides only `_build_actor_system`, which is unchanged. `MonarchActorSystem.provision` is unchanged, so `EzpzMonarchActorSystem.provision` still mirrors it |
| LoRA RL: generators load the base checkpoint, weight syncs carry only adapters (#5844) | ezpz applies the same `LoRATransform` to trainer and generator configs (`rl/model_configs.py`); no override of the sync path |
| attn-gym `0.0.20` from PyPI, `kernel_options` API (#6063) | ezpz has no `kernel_options` callers |

### `ff3297d4`: skip the first-step `empty_cache()` on XPU (#5911)

`Optim.step()` has called `device_module.empty_cache()` before the first optimizer step
since #5450. Under XCCL the memory that call releases does not go back to the driver
(intel/torch-xpu-ops#6125), and upstream saw OOMs, segfaults and hangs in step 2 of
DeepSeek-V3 16B. The commit adds `device_type != "xpu"` to the guard in
`components/optim/optim.py` and clears `_is_first_step_call` unconditionally. On XPU
the first step now runs without the cache release; CUDA is unchanged.

For us: every XPU run (agpt and MoE, Sunspot and Aurora) stops releasing the cache
before step 1. Step-1 and step-2 memory readings on XPU are not comparable with
pre-sync runs. `moe/model.py`'s own `torch.xpu.empty_cache()` between attention and
the MoE is opt-in (`TT_MOE_EMPTY_CACHE_BETWEEN_ATTN_MOE=1`, off by default) and is
untouched; under XCCL it can hit the same driver issue. The pinned production clones
do not have this commit.

### Results

2 nodes, seed `42`, deterministic, `6` steps, venv `xpu-torch216-sync-5a7a622f16`
(`torch 2.16.0.dev20261015+xpu`). Baseline `0c47bbf4` and sync `90adc433` ran back to
back in the same allocation: Aurora `9091906`, Sunspot `12483859`.

| Check | Aurora pre | Aurora post | Sunspot pre | Sunspot post |
|---|---|---|---|---|
| agpt TP=1 | `10.88101` -> `9.93350` | identical | `10.88101` -> `9.93350` | identical |
| MoE TP=1 | `12.94051` -> `10.97520` | identical | `12.94051` -> `10.97520` | identical |
| resume at step 3 | no result (see below) | diff `0` | diff `0` | diff `0` |
| agpt TP=2 | known failure | known failure | known failure | known failure |

Every step matches, not only the endpoints, and the numbers match the pre-sync Sunspot
row of the `8e63247c` entry. TP=2 fails on both trees with the same
`token count 256 is not a multiple of max_context_length 512`; the fix is below.

The Aurora baseline resume died in Inductor's async compile pool
(`OSError: [Errno 9] Bad file descriptor` in `async_compile.wakeup`, rank 18) before
step 1. The Sunspot baseline resume in the same venv passes.

### Fixed in this PR: TP>1 training

The TP=2 failure predates this sync, and the smoke script carried it as a known
failure. Its comment blamed the attention `local_map`; the cause is autograd
multithreading. Upstream's `dist_utils.init_distributed()` calls
`torch.autograd.set_multithreading_enabled(False)` (#3565) so activation-checkpoint
recompute runs on the thread that holds the `spmd_types` TLS mesh. `ezpz/train.py` calls
`ezpz.distributed.setup_torch()` first, `init_distributed()` sees an initialized process
group and returns early, and the call never runs. Recompute on a backward thread then
finds no mesh, `maybe_gather_tp_input()` skips the sequence-parallel all-gather, and
attention gets the `1/TP` shard (256 of 512 tokens). The traceback is in `recompute_fn`,
not the first forward. `train.py` now makes the call itself after `setup_torch()`.

Sunspot `12483861`, sync tip `7d688310`, same smoke settings:

| Config | Steps `1` -> `6` |
|---|---|
| agpt TP=1 | `10.88101` -> `9.93350`, unchanged |
| agpt TP=2 | `10.86447` -> `9.95684` |
| MoE TP=1 | `12.94051` -> `10.97520`, unchanged |
| resume at step 3 | diff `0` |

`KNOWN_FAILURES` in `sync_smoke_alcf.sh` is now empty. MoE at TP=2 needs
`expert_parallel_degree >= tensor_parallel_degree` (upstream config validation), so it
was not run here; MoE EP is still open from earlier entries.

### Fixed in this PR: `rl/xpu_trial/alphabet_sort.py`

It was a verbatim copy of Guoqiong's recipe pinned to the RL API before upstream's
rebuild (`VLLMGenerator`, `torchtitan.rl.losses`, `torchtitan.rl.rubric`,
`LinearLoRAHandler`, `TrainingSampleBuilder`), and had not imported since before
`959b851a`. Upstream now ships the recipe in-tree, so the module re-exports
`torchtitan_recipes.rl.alphabet_sort` and rebuilds only the trial's multi-host Qwen3-0.6B
layouts (`full`/`lora`, `_rep<R>`, `_gtp<T>`) on the current API. Model configs bake in
their parallelism, so each layout rebuilds both instead of editing `parallelism`. LoRA
uses `LoRATransform` on `wqkv`/`wo`, as `rl/model_configs.py` does.

Sunspot `12483862`, `rl-monarch-torch216-sync-20261112`: `recipe_adapter` imports and
706 of its 708 recipes build. `1n_ppn12` gives `dp_shard=6` and `6` generators; `8n_ppn12`
gives `4 x 12` and `48`; `4n_ppn12_rep2` gives `2 x 12`; LoRA layouts build
`FrozenQwen3Model`. The other two, upstream's `_mxfp8` (SM100 only) and `_sglang` (not
installed), are excluded in `recipe_adapter.py`. No GRPO run on this tree yet.

### Fixed in this PR: LoRA GRPO after #5844

#5844 makes weight syncs carry only trainable parameters and raises when a generator
model freezes parameters without a checkpointer. `agpt_rl_model_configs` always applies
LoRA, so every `alphabet_sort_agpt` and `reason_agpt` config failed at generator setup
(`The model config freezes 227 parameters ... Set generator.checkpointer`). They, and the
`xpu_trial` LoRA layouts, now set `generator.checkpointer =
CheckpointManager.Config(initial_load_in_hf=True)`, as upstream's `geometry3k` LoRA recipe
does.

On XPU that load then segfaulted. The generator's DCP load plans with object collectives
on the default group, which in the generator is vLLM's pure-XCCL `external_launcher` group;
the core (Aurora `9092177`) is in oneCCL's worker thread (`ccl_comp_copy` -> `memmove`). The
trainer avoids this through `patch_init_distributed_for_xpu`'s hybrid `xpu:xccl,cpu:gloo`
group. `patch_generator_initial_load_gloo_for_xpu` (`rl/xpu_overrides.py`) gives `dcp.load`
a Gloo group for the generator's initial load.

Aurora, sync tip `6aae5b6a`, `multihost_grpo_e2e.pbs` (trainer on host 0, one vLLM
generator on host 1, TorchStore sync every step), `rl-monarch-torch216-sync-20261112`:

| Run | Job | Steps | Loss | Reward | Max logprob diff | Generator pull, share of step |
|---|---|---|---|---|---|---|
| AGPT-2B LoRA, GSM8K (reference recipe) | `9092336` | `3`, exit `0` | `0.0054` / `-0.11` / `-0.022` | `0.35` / `0.45` / `0.41` | `0.011`-`0.035` | ~`0` |
| Qwen3-0.6B LoRA, `xpu_trial` `lora_2n_ppn1_10steps` | `9092341` | `10`, exit `0` | `-0.0030` -> `-0.0025` | `0.54` -> `0.17` | `0.32`-`0.54` | `0.17`-`0.22` |
| Qwen3-0.6B full, `xpu_trial` `full_2n_ppn1_10steps` | `9092084` | `10`, exit `0` | `-0.0056` -> `-0.0022` | `0.53` -> `0.27` | `0.44`-`2.40` | `0.84`-`0.90` |

The LoRA run waits on the weight pull for a fifth of each step, the full run for most of
it: syncs now carry only the adapters. Ten steps at `lr=2e-6` do not move the reward; these
runs check the loop, not learning. The Qwen recipes generate in bf16, which is why their
logprob gap is wider than the fp32 AGPT reference.

Still open: `xpu_trial` layouts with a 4-tile trainer and a TP=4 generator
(`*_2n_ppn4_gtp4_*`) hang at process-mesh setup after a `sig=11` in a Monarch `SetupActor`,
with and without LoRA (`9091990`, `9092084`). `multihost_train_upstream.py` supports exactly
one generator, so layouts with more generators were not run.

### Not checked

- RL on CUDA, and XPU layouts beyond one trainer host plus one generator.
- `30ffb3b7` (#6057): HF export now raises for models with frozen parameters. A LoRA
  checkpoint exported to HF would hit it.

## 2026-11-12: upstream `8e63247c`, 282 commits

Merge of `pytorch/torchtitan` `main` at `8e63247c` into `ezpz` `959b851a` (all fork
PRs from the pre-sync gate below landed first). Merge base `5a7a622f16`.

### Conflicts

8 files. `models/common/attn_gym.py` and `test_optional_imports.py` take upstream
(#76's copies were a stopgap for the same fix). `models/base/state_dict_adapter.py`,
`test_state_dict_adapter.py`, `rl/generator/vllm/worker.py` and
`torchft/tests/test_torchft_trainer.py` keep both sides. `rl/train.py` and
`rl/controller/controller.py` take upstream, which moved provisioning and TorchStore
setup into `rl/actors/monarch/`; the ezpz `repair_hostname_env()` call and TorchStore
transport override moved to `provisioning.py` and `system.py`.

### Ported upstream changes

| Upstream (PR) | ezpz port |
|---|---|
| `cuda_graph.py` -> `accelerator_graph.py`, capture on any `torch.accelerator.Graph` device (#5353) | guard uses the new names; upstream capture stays off on XPU, where ezpz's opt-in `EZPZ_XPU_GRAPHS=1` wrapper owns capture |
| dtypes -> root `PrecisionConfig`, CPU offload -> `parallelism` (#5776) | `parallelize_*`, native DDP validation and registries read `precision.*` |
| `training.max_context_length` -> `model.max_context_length` (#5779) | `set_max_context_length()` resizes model and RoPE; MoE factories that swap the model template keep the length |
| `local_compile_regions` -> `LocalCompileConfig` (#5463) | `parallelize_*` take `local_compile` |
| metric exporters -> `MetricsProcessor.Config.loggers` (#5775) | registries set `loggers=[WandBLogger.Config()]` |
| `BaseLoss` -> `Loss` (#4582) | z-loss on `Loss[Tensor]` |
| per-batch FLOPs estimator (#4819) | MoE FLOPs override removed; trainer passes `num_flops` |
| MLA `wkv_b` moved into `MLAAttention` (#4760) | ezpz MoE keeps a flat `attention.wkv_b`, so keys and checkpoints are unchanged |
| routing map replaces counts (#5516); DeepEP combine drops router scores (#5543) | `EzpzRoutedExperts` takes the map; ezpz backends apply scores |
| RL rebuilt: `Generator` + engine config, `ActorSystem`, `rollout.message_env` (#5277, #5316, ...) | both AuroraGPT RL registries, `train_upstream.py`, multihost launcher, GRPO launchers |

ezpz cannot take `--model.*` on the CLI (`config_manager.py` keeps the model config
opaque), and ~50 launchers, PBS seats and JSON configs pass the old names. So
`EzpzTrainingConfig` and `EzpzMetricsConfig` keep `--training.dtype`,
`--training.mixed-precision-{param,reduce}`, `--training.max-context-length`,
`training.enable_cpu_offload` and `--metrics.[no-]enable-{wandb,tensorboard}` as
one-way aliases: `None` by default, copied to the upstream field in
`FaultTolerantTrainer.Config.__post_init__`, then reset. Python code uses the upstream
fields. This is a deliberate divergence from upstream.

### Results

2 nodes, seed `42`, deterministic, `6` steps, against the pre-sync tree.

| Check | Sirius pre `33453` | Sirius post `33466` | Sunspot pre `12483333` | Sunspot post `12483457` |
|---|---|---|---|---|
| agpt TP=1 | `10.85438` -> `9.96705` | identical | `10.88101` -> `9.93350` | identical |
| MoE TP=1 | `12.96243` -> `11.07915` | identical | `12.94051` -> `10.97520` | identical |
| resume, ZeRO-1 BF16 | diff `0.00412` | diff `0.00412` | diff `0.00406` | diff `0.00406` |
| local batch 2 | `10.85056` -> `9.74857` | `10.85056` -> `9.74857`, identical | `10.87751` -> `9.86143` | `10.87751` -> `9.86143`, identical |
| agpt TP=2 | known failure | `redistribute()` rejects `async_op` (`spmd_types` `0.2.0`) | known failure | known failure |

Polaris at the final tip (`0d880d87`, job `7842085`, CUDA graphs on, `spmd_types`
`0.3.1`) matches pre-sync `7839953` at every step: agpt `10.88036` -> `10.10732`, MoE
`12.98994` -> `11.06904`, ZeRO-1 resume diff `0.00405`, local batch 2 `10.84177` ->
`9.79647`; TP=2 reaches the known failure.

Meta-device parameter counts, state-dict keys and shapes are identical pre/post for
agpt `debugmodel`, `2b`, `2b-rl` and moe `debugmodel`. Of 163 non-RL registry
factories, 99 build the same config and 20 differ only in an error message's wording;
44 fail on both trees for missing data or checkpoints on Sirius (25), a
`TT_CONFIG_JSON` requirement (13) or older code gaps (6). Every ezpz unit-test file
has the same pass/fail as pre-sync (Sirius `33466`; new upstream test files `test_decoder_loss_kwargs`, `test_mla_remat` and `test_varlen_cp` fail at collection, unchecked).

RL: all 13 AuroraGPT RL factories build, and trainer and generator model configs match
pre-sync (LoRA rank 8: `1,986,938,880` params, `884,736` trainable). RL unit tests:
`31` passed, `2` skipped; they failed at collection before the sync. The RL path was
already broken at `959b851a` (removed `rollout.environment`, moved `Controller`); the
last passing RL gate is Sunspot `12479177` (2026-09-30). A post-sync RL venv now exists on
Sunspot, `rl-monarch-torch216-sync-20261112`: torch `2.16.0.dev20261015+xpu`,
`torchmonarch` `0.7.0` (+ `torchx-nightly`), TorchStore songhappy `xpu-all` @ `3edc47f`,
vLLM `b46907cce` built for XPU, `vllm-xpu-kernels` `4e38707` (`0.1.16.4.dev0`).
Monarch GRPO attempts on it (2 nodes, AGPT-2B, GSM8K) found and fixed: torchmonarch 0.7
dropping `host_mesh_from_store` (`rl/monarch_compat.py`, `StoreJob`), tyro on
`VllmOtelStatLogger.Config`, the renderer's `vision_processor`, the AGPT adapter's
quantized-layout kwargs, and vLLM-XPU's missing `PretrainedConfig` re-export.
Aurora `9087154` then reached generator setup and failed on `PassConfig(enable_sp=...)`:
vLLM removed the SP pass in `194bd72be`, so `xpu_overrides.py` drops those two fields
on that vLLM.

Aurora `9087211` and `9088919` got past that and failed in `DeviceConfig`:
`Device string must not be empty`. vLLM picked `UnspecifiedPlatform` on both hosts,
outside Monarch too, while `torch.xpu` saw 12 tiles. `vllm/platforms/xpu.py` imports
`vllm_xpu_kernels._xpu_C`, and that import failed (`9088933`) on
`undefined symbol: mhc_fused_post_pre`; vLLM treats the failed import as no XPU.
`vllm-xpu-kernels` `4e38707` adds `-DVLLM_MHC_ENABLED`, `-DVLLM_MQA_LOGITS_ENABLED`
and `-DVLLM_GDN_ENABLED` whenever those kernel options are on (the default), but
compiles those kernels only under `VLLM_XPU_ENABLE_XE2`. A PVC build has Xe2 off, so
`_xpu_C` binds three functions that were never built. The Sunspot wheel had the same
hole. Rebuilt wheel, `0.1.16.4.dev0+g4e38707.pvconly`, on an Aurora compute node:

```bash
MHC_KERNELS_ENABLED=0 MQA_LOGITS_KERNELS_ENABLED=0 GDN_KERNELS_ENABLED=0 \
VLLM_XPU_ENABLE_XE2=0 VLLM_XPU_ENABLE_XE3P=0 VLLM_XPU_ENABLE_XE_DEFAULT=1 \
VLLM_XPU_AOT_DEVICES=pvc VLLM_XPU_XE2_AOT_DEVICES=pvc MAX_JOBS=96 \
python setup.py bdist_wheel
```

AGPT uses none of the three kernels. `VLLM_XPU_AOT_DEVICES=pvc` is needed too: the
default list includes `bmg-g31-a0`, which the compute-node `ocloc` rejects
(`9088980`). Build-time pitfalls: the venv's SYCL/UR libs must be first on
`LD_LIBRARY_PATH` before `import torch` (`urGraphGetIdExp`), and a source tree copied
from another machine must drop `.deps/*-subbuild` and `.deps/*-build`, whose CMake
caches keep the old absolute paths. With the rebuilt wheel all five extensions import
and vLLM reports `XPUPlatform` (`9089010`). It is installed in the Aurora and Sunspot
`rl-monarch-torch216-sync-20261112` venvs; the old wheel is kept beside each.
`rl/scripts/build_vllm_xpu_kernels_pvc.pbs` is that build as a job.

The next blocker was upstream's own vLLM floor: `rl/generator/vllm/attention/mla.py`
imports `vllm.utils.torch_utils.is_quantized_kv_cache`, which `b46907cce` predates, and
`model_wrapper.py` imports that module for every model (Sunspot `12483730`, Aurora
`9089026`). `xpu_overrides.py` adds the pinned vLLM's definition when it is missing.
A static check of all 102 `vllm` imports under `torchtitan/rl` and
`experiments/ezpz/rl` against `b46907cce` found no other gaps.

Last, vLLM's kernel warmup imports its Qwen3-VL module for every model, and that needs
`torchvision` (Sunspot `12483737`). Upstream's CUDA installer brings it in; the XPU venvs
lacked it. The XPU nightly index has no `torchvision` for torch `20261015`, so both venvs
have `torchvision==0.30.0.dev20261007+xpu` installed with `--no-deps`. On an Aurora
compute node it imports, runs `ops.nms`, and serves vLLM's `qwen3_vl` import
(`9089110`).

`rl/scripts/grpo/multihost_grpo_e2e.pbs` is the two-host GRPO smoke for all four
machines. It checks that vLLM picks an accelerator on both hosts before launching.

Monarch GRPO trains on XPU, both machines, `3f34e7143`, same recipe as Sirius, exit `0`:

| Step | Sunspot `12483743` loss | reward | Aurora `9089138` loss | reward |
|---|---|---|---|---|
| 1 | `0.024` | `0.47` | `0.017` | `0.47` |
| 2 | `0.054` | `0.52` | `0.082` | `0.46` |
| 3 | `0.093` | `0.42` | `0.11` | `0.48` |

Wall time `851` s (Sunspot) and `1150` s (Aurora). Validation response length `117.9`
at steps 0 and 3 on both, the same as Sirius; checkpoints step-1..3. Grad norm
`0.37`-`0.48`; max trainer/generator logprob difference `0.0077`-`0.011`. The XPU compat
tests pass on both machines (`8`/`8`). TorchStore (automatic policy: Gloo across hosts)
moved weights at setup and after each step: trainer push `4.5` s then `0.07`-`0.14` s,
generator fetch `72`-`75` s, load `0.2` s, identical on both machines. The fetch never
blocked a step (`blocking_generator_pull` ratio ~`0`), but it is ~19x the CUDA Gloo
fetch (`3.9` s).

The same Monarch GRPO path trains on CUDA. Sirius `33518`, 2 A100 nodes (trainer on
host 0, vLLM generator on host 1), AGPT-2B LoRA, GSM8K, 3 steps, exit `0`:

| Step | loss | rollout reward |
|---|---|---|
| 1 | `0.0022` | `0.43` |
| 2 | `-0.037` | `0.54` |
| 3 | `0.062` | `0.44` |

TorchStore (Gloo) moved the weights each step: trainer push `2.5`-`2.7` s, generator
fetch `3.9` s and load `0.35` s, policy versions up to `3` (`33515`). Step 1 takes
about 17 minutes (first compile), steps 2 and 3 about 30 s. The venv is upstream's
`scripts/install_rl_env.sh --cuda cu132` (torch `2.16.0.dev20261107+cu132`, vLLM
`1.0.0.dev20261107+cu132`, TorchStore `804ae43`) plus ezpz's own dependencies; it runs
on driver `580`. Fixes it needed, all under `experiments/ezpz/`:

- `rl/monarch_compat.py`: Polaris and Sirius `*.hsn` names have one A record per NIC.
  The worker bound one and the client dialed the other ("never connected"). Workers
  now advertise the lowest bindable IP when the name has several.
- `ezpz/__init__.py`, `rl/train_upstream.py`, `rl/xpu_overrides.py`: `import ezpz`
  runs `MPI_Init` on `x3*` hosts. In Monarch-spawned actors that aborted (exit `15`)
  or hung. On CUDA, actors get `EZPZ_NO_MPI_INIT=1`, which turns off
  `mpi4py.rc.initialize`, and `CUDA_VISIBLE_DEVICES` from the provisioner.
- `rl/scripts/grpo/multihost_train_upstream.py`: rank 1 exits through `os._exit` like
  rank 0; its `MPI_Finalize` against the departed peer turned success into exit `143`.

Job environment, not code: `CC=/usr/bin/gcc` (the PrgEnv `nvc` cannot build Triton's
driver stub), `TORCHTITAN_TORCHSTORE_TRANSPORT=gloo`, `unset HOSTNAME`.

### Behaviour changes

- RL precision is `PrecisionConfig(dtype="float32", param_dtype="float32")`: the
  generator now runs in `param_dtype`, and keeping fp32 generation moves the trainer
  forward from bf16 to fp32. `top_p` is `1.0`; upstream rejects `< 1`. The next RL run
  is a new baseline.
- W&B: upstream makes logger start-up failures fatal and stops passing `step=`
  (#5903). `EzpzWandBLogger` (`ezpz/wandb_logger.py`) keeps the pre-sync behaviour: a
  failed `wandb.init` logs one warning and training continues, and `_step` is the
  training step, which `utils/wandb_fetch.py` and the production plots key on. Sirius
  `33467`: pre-sync and post-sync runs log the same 6 rows, losses and keys (plus
  `trainer/step`); with W&B forced to fail the run finishes with the same losses.
- MoE MFU uses upstream's FLOPs accounting.

### Known failures the next sync inherits

- **TP>1** needs `spmd_types==0.3.1`; with `0.2.0`, `redistribute()` rejects `async_op`.
  The Sunspot, Sirius and Polaris sync venvs were upgraded on 2026-11-12 (Aurora already
  had it). TP=2 then reaches the old known failure.
- TP=2 sequence sharding, XPU FSDP hang after step 7, MoE EP and flex attention: still
  open from the entries below.
- Already broken before this sync and left alone: `lr_finder` trainer attributes,
  `EzpzValidator`'s PP branch, `moe/agpt_hf_state_dict_adapter.py`'s
  `torchtitan.models.utils` import, `rl/xpu_trial/`.

## 2026-11-11: pre-sync gate, `ezpz` `b9dd4eb7`, 274 commits behind upstream

No merge yet. `origin/ezpz` at `b9dd4eb7` is 274 commits behind
`upstream/main` (merge base `5a7a622f16`, the 2026-10-15 sync below). Before
the next sync the open `ezpz` PRs are landed in this order, so the merge
starts from one tree:

1. #77, MoE TP=2 doc salvage (docs only)
2. #74, AGPT XPU throughput recovery (includes the ZeRO-1 BF16 resume fix,
   `da9ceb8f`)
3. #78, cross-system smoke script (this entry)
4. #76, grain SFT CoT. Its manifest builder sorted the olmo-mix file list,
   which `split_dataset_by_node` turns into a curriculum (no `starcoder` until
   each rank's last file). Fixed in #76 (`288020c3`): seed-0 shuffle by
   default, and the 10B seat defaults to `olmo-mix-dp6144-shuf0.txt`. The 4B
   stays on the sorted file it resumes from. Queued 10B job `9076371` was
   submitted before the fix and must be resubmitted to pick it up.

   After #77 #74 #78 land, #76 conflicts with `ezpz` in
   `agpt/config_registry.py` (2 hunks, against #74's reformatting) and
   `docs/production/sft/README.md` (1 hunk). Every hunk resolves to #76's
   added lines; merge `ezpz` into the #76 branch and keep its side of each
   hunk.

During the sync take upstream's `models/common/attn_gym.py` and
`tests/unit_tests/cpu/models/common/test_optional_imports.py`; #76's copies
were a stopgap for the same optional-import fix.

### Smoke script

`scripts/sync_smoke_alcf.sh` replaces the per-machine scripts. The wrappers
`sync_smoke_{sunspot,aurora,polaris,sirius}.sh` carry only the `#PBS` headers.

```bash
qsub -A <account> -q debug -l select=2 -l walltime=01:00:00 \
  -l filesystems=<fs> torchtitan/experiments/ezpz/scripts/sync_smoke_sunspot.sh
```

It picks the venv and tokenizer per machine (2026-12-04, `f4b561bda5`: the
`sync_smoke_{aurora,sunspot,polaris}.sh` wrappers set `SMOKE_VENV` per machine.
Run alone, the generic script defaults to the checkout `.venv` (`4fdbb2b43`),
which cannot import post-sync HEAD on those machines), probes `import torch` under
`mpiexec` before training, runs each config under `SMOKE_CONFIG_TIMEOUT`
(default `900` s), and runs an exact resume check: `6` steps with a checkpoint
at `3`, resume a copy, compare steps `4`-`6` (`SMOKE_RESUME_TOL`, default
`1e-3`). The last line is `VERDICT: ok`, `ok_with_known_failures` or
`failed`. Env knobs are listed at the top of the script.

| Machine | Default venv | torch |
|---|---|---|
| Sunspot | `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16` | `2.16.0.dev20261015+xpu` |
| Aurora | `/flare/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16` | same |
| Polaris | `/eagle/AuroraGPT/foremans/venvs/cuda-torch215-cu132` | `2.15.0+cu132` |
| Sirius | `/home/foremans/torchtitan/.venv` | `2.15.0+cu132` |

### Results, `ezpz` + #77 #74 #76 #78

2 nodes, `agpt_debugmodel` and `moe_debugmodel`, `6` steps, seed `42`,
deterministic.

| Check | Sunspot `12483333` | Aurora `9077299` | Polaris `7839481` | Sirius `33453` |
|---|---|---|---|---|
| agpt TP=1 | `10.881` -> `9.934`, same as `ezpz` | bit-identical to Sunspot | `10.880` -> `10.107` | `10.854` -> `9.967`, same as `ezpz`* |
| agpt TP=2 | known failure | known failure | known failure | known failure |
| MoE TP=1 | `12.941` -> `10.975`, same as `ezpz` | same as Sunspot | `12.990` -> `11.069` | `12.962` -> `11.079`, same as `ezpz`* |
| resume, FSDP | exact, diff `0` | exact, diff `0` | not run | exact, diff `0`* |
| resume, ZeRO-1 BF16 all-gather | diff `0.0041` | diff `0.0041` | diff `0.0041` | diff `0.0041` |
| same, pre-fix `zero1.py` | diff `0.318` | diff `0.318` | diff `0.278` | not run |

`0.0041` is the documented ZeRO-1 limitation: the FP32 master is not
checkpointed and is rebuilt from the BF16 weights. Aurora's baseline MoE run
hit a transient Lustre `EBADF` in inductor; the candidate MoE run passed.

Polaris `7839481` ran eager (`--training.disable-cuda-graphs`). Rerun
`7839729` with the CUDA graph guard and graphs on gave the same losses and
resume diff; the smoke now leaves graphs on by default. Both used the new venv
with torch `2.15.0+cu132`. It needed three
environment fixes first: a `libmpi.so.12` link for pip's `mpi4py`,
`PALS_TRANSFER=0` for the `uv`-managed interpreter, and `blendcorpus` in the
venv. Plain `ezpz` does not import there (`cutlass`, below), so Polaris has no
baseline column; CUDA and XPU losses are not expected to match.

Beyond the smoke (Sunspot, 2026-11-12):

- **Unit tests**, `ezpz/tests` and `tests/unit_tests/cpu/models/common`, run
  one file at a time on `ezpz` and on the candidate. Three files passed on
  `ezpz` and failed on the candidate; all are fixed. #74's
  `_batch_input_witness` was set only in `__init__` (6 blendcorpus tests,
  `4cab5c50`). #76 copied upstream's optional-import test without upstream's
  `require_attn_gym` calls in `cp_kda.py`/`cp_gdn.py` (4 tests, `29e5af07`).
  16 files fail identically on both trees and predate these PRs (HF
  conversion and `ckpt_key_compat` imports, `test_cp_attention` circular
  import, script-style files that `sys.exit` on import).
- **Local batch 2** (`agpt_debugmodel`, 1024 tokens over 512 context): `ezpz`
  dies at step 1 (`shape '[1024, 1, 8]' is invalid for input of size 4096`);
  the candidate trains (`10.878` -> `9.861`). #74's per-row RoPE positions.
- **`agpt_2b`, 24 ranks**: `ezpz` fails at `fully_shard` (`11008` rows over
  24); the candidate shards (#74's padded fallback) and then runs out of
  memory in SDPA at the default context. At 16 ranks and 4096 tokens both
  run: median `3524` (`ezpz`) vs `3449`/`3484` tok/s (candidate) over steps
  11-30, same step-1 loss `12.91284`, same `17.56 GiB`. #74's speedups are
  opt-in and were off.

\* Sirius compares against `ezpz` plus only #76's optional-import model files
and #78's smoke scripts, the same baseline as below: plain `ezpz` does not
import on CUDA systems with `attn_gym` installed.

Sirius (2026-11-12) needed `blendcorpus` in the venv and a third column
(`books`) in `data-lists/sirius/books.txt` (`3e97da72`); the earlier
`encodings` failure was `PYTHONHOME`, already fixed. Against that baseline:

- local batch 2: baseline dies with the same `shape '[1024, 1, 8]'` error,
  candidate trains (`10.851` -> `9.749`);
- `agpt_2b`, 8 ranks, 4096 tokens: median `994` vs `986` tok/s, same
  `16.42 GiB`, same step-1 loss `12.91722` (one warm run per tree);
- unit tests on a compute node (`33455`): no file regresses. #74's
  `test_zero1.py` and `test_agpt_fsdp_uneven_rows.py` pass (they SIGSEGV on
  login nodes, an environment artifact); #76's `test_optional_imports.py` goes
  from 3 failures to 25 passes. 19 files fail identically on both trees.

### Known failures the next sync inherits

- **TP=2**: attention receives sequence-sharded tokens (`256` of `512`), so
  dense TP=2 fails on every system. Open `local_map` bug,
  [moe-tp2-wo-placement.md](guides/known-bugs/moe-tp2-wo-placement.md). The
  smoke labels it `KNOWN_FAILURES`.
- **XPU hang after step 7**: all ranks wait in the same FSDP all-gather, about
  half of default-env runs. The smoke runs `6` steps.
  [xpu-fsdp-allgather-hang-after-step-7.md](guides/known-bugs/xpu-fsdp-allgather-hang-after-step-7.md).
- **CUDA graphs on by default**: since `5a7a622f16` upstream captures
  fwd/bwd in a CUDA graph. ezpz MoE (`for_loop` experts) and native DDP failed
  at the first captured step on Polaris (`7839433`). Fixed in #78
  (`bae44ff5`): the ezpz trainer drops those to eager with a warning, and
  Polaris `7839729` passes with graphs on.
  [cuda-graphs-moe-native-ddp.md](guides/known-bugs/cuda-graphs-moe-native-ddp.md).
  The note near the 78th sync saying `disable_cuda_graphs` defaults `True` is
  out of date.
- **Plain `ezpz` does not import on Polaris** when `attn_gym` is installed
  without `cutlass`; #76 (and upstream) make that import optional.
- Still open from the 2026-10-15 entry: MoE EP, MoE flex attention, RL
  overlays.

## 2026-10-15: upstream `5a7a622f16`, 236 commits, smoke-validated on Sunspot

Branch `sync/upstream-5a7a622f16` merges **236 upstream commits**
(`5112abcb6f..5a7a622f16`, the `main` tip of 2026-10-15) into `origin/ezpz` at
`d4449ba0ec`. The merge is `f71d5df8aa`; follow-up commits port ezpz. Twelve
paths conflicted, none under `experiments/ezpz/`.

Verdict: dense TP=1 and MoE TP=1 train on 2 Sunspot nodes and reproduce the
pre-sync losses to 3e-5 and 2e-4. Four things are **not** green: dense TP=2
with full AC (known, fails on base too), MoE EP, MoE flex attention, and the RL
overlays (not run). Details below.

### What the 236 commits change for us

- **Tyro CLI removed** (#4908). `torchtitan/config/manager.py` is deleted;
  `ConfigLoader` accepts only `--module/--config/--override/--output-dir/
  --comm-backend/--resume-step/--print-config`. Every ezpz launcher passes
  `--section.field` flags, so the tyro `ConfigManager` now lives in
  `experiments/ezpz/config_manager.py`.
- **Recipes moved** to `torchtitan_recipes/` (#4913); the `--module` shorthand
  tables are gone. `config_manager.py` resolves `ezpz.<name>` and the core
  names itself.
- **Config schema**: `CompileConfig` and `TrainingEngine.Config.compile` are
  gone (#5026, `local_compile_regions` on the model config); `activation_checkpoint`
  is `activation_remat` on `torch_remat` (#4893, #5101, #5102); sharding is
  baked into model configs at construction (`build_model_config(...,
  parallelism=...)`); `training.max_context_length` must equal the model's;
  `training.gc_freq` moved to `garbage_collector.gc_freq`.
- **MoE**: `layers.N.moe.*` is now `layers.N.feed_forward.*` (#5345, native
  checkpoint keys change; HF mappings do not), `RouterGateLinear` ->
  `HiMidLoLinear`, dispatchers lost `score_before_experts`, take the EP mesh
  from the ambient SPMD runtime and run dispatch/combine as remat regions.
- **SDPA removed** from the language-model attention path (#5296, #5307).
- **RL package reorganized** (`rl/controller/`, `rl/generator/`, `rl/trainer/`,
  `rl/actors/`); TorchStore uses `TorchStoreStrategy` + `ClientType.ROUTING`.
- **Runtime**: `models.common.dist_moe.runtime` imports
  `torch.distributed.pipelining.analyze_pipeline_activation_liveness`, absent
  from `2.14.0+xpu` and `2.15.0.dev20260915+xpu`. Even `import
  torchtitan.models.llama3` fails on both Sunspot venvs.

### New Sunspot venv (required)

`/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16`:
`torch 2.16.0.dev20261015+xpu` (XPU nightly index), `torchao
0.19.0.dev20261015+xpu` (0.18.0 fails import: a `triton.autotune` key check in
`float8_rowwise.py` under `triton_xpu 3.9`), `renderers 0.1.12`, `spmd_types`,
`torch_remat`, `torch_checkpointing` at the commits pinned in `requirements.txt`,
`expecttest`, and the non-torch packages of `xpu-torch215`. Two environment
traps hit while bringing it up, both now handled in
`scripts/sync_smoke_sunspot.sh`:

1. `import torch` on a compute node dies with `libsycl.so.9: undefined symbol:
   urGraphGetIdExp` because the oneAPI module's older `libur_loader` is found
   first. The script links only the UR/SYCL/UMF/TCM libs from the venv into
   `.cache/xpu-ld-first/` and prepends that directory (jobs `12481003`,
   `12481004`; putting all of `venv/lib` first also works but shadows MPI).
2. The venv's own `mpiexec` shadows PALS (`unrecognized argument line-buffer`);
   `mpiexec`, `mpirun`, `mpiexec.hydra` were renamed `*.disabled`. 24 ranks
   cold-importing from Lustre can exceed the 120 s PALS start timeout, so the
   script sets `PALS_RPC_TIMEOUT=600`.

Aurora and Polaris were **not** touched: no venv exists there with a torch new
enough for this tree, so Aurora production runs must stay on their current
checkout until that venv is built. Job `8929146` was not touched.

### Conflicts (12 paths)

| Path | Resolution |
| --- | --- |
| `torchtitan/config/manager.py`, `tests/.../test_config_manager.py` | deleted upstream; taken. Legacy flag migration re-homed to `ezpz/config_manager.py` |
| `torchtitan/components/renderer.py` | upstream. `ExtraStopTokensRendererConfig` and the HF default-renderer support moved to `ezpz/rl/renderer.py` |
| `torchtitan/experiments/__init__.py` | upstream (shorthand table deleted) |
| `scripts/checkpoint_conversion/utils.py` | upstream call, kept our `torchtitan.`-qualified module name |
| `rl/controller`, `rl/generator`, `rl/train.py`, `generator/vllm/worker.py`, `alphabet_sort/config_registry.py` | upstream. HOSTNAME repair, forced transport env and the XPU vLLM worker re-applied at the new paths; the `enable_cumem_allocator` patch is dropped (upstream hard-codes `False`) |
| `torchtitan/experiments/torchft/trainer.py` | upstream lifecycle plus the optional `ft_manager` kwarg |
| `tests/.../models/test_state_dict_adapter.py` | upstream |

Core patches **removed** by this sync, so ezpz no longer edits these files:
`TrainingEngine._get_train_context` (native-DDP autocast now lives in
`EzpzTrainingEngine._non_pp_forward_backward_microbatch`; the hook also broke
two upstream `test_trainer.py` tests), the `components/renderer.py` additions.

### ezpz replay (all under `experiments/ezpz/`)

- `config_manager.py`: tyro manager over the new schema. Applies
  `tyro.conf.AvoidSubcommands` globally, an opaque-struct rule for configs tyro
  cannot introspect (the model config and `ShardingConfig`/`SpmdType`), and
  translates `--checkpoint.*`, `--compile.enable`, and the
  `activation-checkpoint:{none,full,selective}` tokens. `selective` maps to
  `DefaultActivationRematConfig` (selective-op AC no longer exists).
- `compile.py` + `FaultTolerantTrainer.Config.compile`: keeps
  `--compile.enable/--compile.no-enable`; `compile=None` now means
  `local_compile_regions=[]` (upstream defaults would otherwise compile
  `loss` and `fused_binary_activation` unconditionally).
- `trainer.py`: `engine.initialize(extra_states={DATALOADER: ...})`,
  `loss_token_counts`/`routing_token_counts` microbatches, new
  `forward_backward` signature, model-config sync of `max_context_length` (and
  RoPE) in `Config.__post_init__`, `clip_grad_norm_` without `ep_enabled`.
- `agpt/`: SDPA inner attention re-homed (`ScaledDotProductInnerAttention`
  in `agpt/__init__.py`), `agpt/sharding.py` rewritten for config-time sharding
  (re-applied for the CLI's `enable_sequence_parallel`), `parallelize_llama`
  takes `local_compile_regions`/`activation_remat`, `build_model_config` added,
  fp32-residual blocks follow the new block/Decoder signatures. FFN `w13` init
  keeps gate=linear, up=depth-scaled (upstream now uses one init for both).
- `moe/`: MLA reuses `DeepSeekMLAAttention` via `make_mla_attention_config`
  (keeps the XPU V-padding `forward`, eps stays 1e-5), block is
  `DeepSeekV3TransformerBlock` with the cache-release hook, state-dict adapter
  is a thin `DeepSeekV3StateDictAdapter` subclass (the copy mapped HF
  `lm_head.weight` to a nonexistent `output.weight`), FSDP is upstream
  `apply_fsdp_to_decoder` with a divisibility fallback for expert rows
  (`moe_debugmodel` F=256 over 24 ranks), `_LegacyInterleavedColumnParallelLinear`
  gained `inplace_wgrad_accum`. **Retired:** the forked `moe/token_dispatcher.py`
  (equal-split A2A padding, fast-path telemetry, `deterministic_scatter_add_1d`,
  `wire_meshes`) and `moe/activation_checkpoint.py` (`MoeSelectiveAC`). The env
  knobs `TT_MOE_NORMAL_EQUAL_A2A_PADDING*` and `TT_MOE_DEBUG_FASTPATHS` are now
  no-ops, so the `PADDING=1` arm of `scripts/moe_ab_check.sh` measures nothing.
  `moe_671b` no longer quantizes (Float8 converters were deleted upstream) and
  logs a warning.
- JSON launch files: `training.gc_freq`/`gc_debug` and `activation_checkpoint.mode`
  are mapped to the new fields by `_apply_config_overrides` (agpt and moe).
- `rl/`: imports moved to the new modules; `rl/model_configs.py` builds the
  split trainer/generator models; `alphabet_sort_agpt` and `reason_agpt` configs
  follow the new `Controller.Config`. **Not run** (see below).

### Verification

| Gate | Result | Evidence |
| --- | --- | --- |
| `torchtitan/experiments/ezpz/tests/test_launcher_contracts.sh` | pass | run locally on the worktree |
| ezpz suite (`tests/unit_tests/ezpz`, `experiments/ezpz/tests`, `agpt/test_mup.py`; files that are scripts or need `/flare`/RL excluded) | **363 passed, 2 skipped, 15 subtests** | base `d4449ba0ec` on `xpu-torch214`: 362 passed, 2 skipped, 21 subtests. The 6 fewer subtests are the removed `score_before_experts=True` expert-backend cases |
| core CPU suite `tests/unit_tests/cpu`, merged tree, new venv | 18 failures on the unmodified `upstream/main` in this venv too (network tokenizer downloads, Kimi/Qwen3.5/DSv4/Muse kernels, CP recipes) | same 18 tests fail on a clean `upstream/main` checkout run in the same venv |
| fork-owned core tests (`test_trainer`, `test_parallelism_context`, `test_state_dict_adapter`, `test_upstream_sync_contracts`, `test_legacy_native_dcp*`, `torchft/tests`) | pass after porting to the new API | targeted run, last green on the final commit |
| Sunspot dense TP=1 | pass | job `12481021` arm 1: loss 10.87746 / 10.75454 / 10.48067 |
| Sunspot dense TP=2, AC none | pass | arm 3: 10.88011 / 10.70814 / 10.55886 |
| Sunspot MoE TP=1 | pass | arm 4: 12.95225 / 12.59617 / 11.47114 |
| Sunspot dense TP=2, full AC (default) | **fails** | arm 2 `rc=143`; also fails on base (`12481014` arm 2). Same limitation as `12479099` in the previous sync (replay sees global vs TP-local token counts) |
| Sunspot MoE EP (`moe_debugmodel_ep`) | **fails** | arm 5; base failed with `KeyError 'efsdp'`, now gets past FSDP mesh setup and dies in `fully_shard` with `Parameter 'weight' has spmd_types annotation on axis default_pg`. Not diagnosed |
| Sunspot MoE flex (`moe_debugmodel_flex_attn`) | **fails** | arm 6; `attention_metadata must be instance of BlockMask, got NoneType`: the blendcorpus batches carry no `positions`, so no mask metadata is built. Not fixed |

Cross-version A/B (same seed, 2 nodes, 24 ranks, 3 steps), base on torch
`2.14.0+xpu` (`12481014`) vs merged on `2.16.0.dev20261015+xpu`:

| Arm | Step 1 | Step 2 | Step 3 |
| --- | --- | --- | --- |
| dense TP=1 base | 10.87746 | 10.75457 | 10.48066 |
| dense TP=1 merged | 10.87746 | 10.75454 | 10.48067 |
| MoE TP=1 base | 12.95227 | 12.59629 | 11.47133 |
| MoE TP=1 merged | 12.95225 | 12.59617 | 11.47114 |

This is a 3-step debugmodel check, not a convergence result. The MoE gap
(1e-4 relative at most) is consistent with the changed router gate kernel and
torch version; it was not bisected.

### NOT tested / deferred

- **RL**: no RL job was run. The overlays were ported statically; the RL venv
  (`rl-monarch-torch214-locality-20261001`) has a TorchStore without
  `ClientType`, which upstream's controller needs, and torch 2.14. Treat RL as
  broken until the RL venv is rebuilt and the overlays are smoked. The HOSTNAME
  repair / forced-transport patch was re-applied to the new controller without
  being run.
- Aurora, Polaris, and any scale above 2 nodes; PP; CP; native DDP; the LR
  finder; DCP save/resume beyond the BlendCorpus data position (see
  post-merge verification below); the 20B/30B/80B configs (only `*_debugmodel` was run).
- Old native MoE checkpoints (`layers.N.moe.*`) do not load into the new
  layout; no key-rename shim was written.
- `ezpz/validator.py` pipeline-parallel validation still uses the pre-sync
  `pp_schedule.eval` call shape.
- MoE EP and flex-attention failures above, owned by the
  `fix-moe-ep-mesh-flex-att` session.

### Post-merge verification: BlendCorpus data position

Tree `origin/ezpz` at `786306ff18` (this sync plus #66 and #64), torch
`2.16.0.dev20261015+xpu`, Sunspot 2 nodes / 24 ranks, `agpt_debugmodel` on
`--dataloader.dataset=blendcorpus` (`data-lists/sunspot/books.txt`), seed 42,
`--debug.deterministic`, 512 tokens per rank, GAS 1, so 24 samples per step.
The sync changed how the trainer hands the dataloader to the engine
(`engine.initialize(extra_states={DATALOADER: ...})`); this checks that #66
still works through it. Script: `scripts/data_resume_sunspot.sh`, counter tool:
`scripts/dcp_dataloader_counter.py`. Jobs `12481024`, `12481025`, `12481026`;
`12481026` is the result (source `d9bf632c2`, scripts only on top of
`786306ff18`).

| Check | Result |
| --- | --- |
| Saved `dataloader.consumed_samples` at step 2 / 4 / 6 | 48 / 96 / 144 (steps x 24) |
| Uninterrupted reference, 3 runs (no ckpt, ckpt, repeat) | identical, step 5 = `10.26074`, step 6 = `9.93350` |
| Restart from the reference's own `step-4` | step 5 = `10.26074`, step 6 = `9.93350` (equal) |
| Counter-0 copy + `--dataloader.resume-consumed-samples=96` | `10.26074` / `9.93350`, counter at step 6 = 144 |
| Counter-0 copy + `BLENDCORPUS_RESUME_CONSUMED_SAMPLES=96` | `10.26074` / `9.93350`, counter at step 6 = 144 |
| Counter-0 copy, no override (negative control) | `10.13866` / `9.77017`, counter at step 6 = 48 (replayed from 0) |
| Nonzero counter (96) + `--resume-consumed-samples=48` | override ignored (warning logged), `10.26074` / `9.93350` |

Equality is on the five printed digits of stdout, not bitwise. The counter-0
copies were made with `dcp_dataloader_counter.py zero` from the reference
`step-4`. The env var reached the ranks through `ezpz launch` (the log line
reports `=96` with no flag passed).

No defect found; nothing in the sync needed changing.

Two traps in the test itself, kept so they are not repeated: (1) the LR
schedule depends on `--training.steps`, so a separate 4-step save run is not on
the 6-step trajectory (step 1 loss `10.87813` vs `10.88101`); save from the
6-step run and copy its `step-4`. (2) A run without a checkpoint is a valid
reference here, it matched the checkpointed runs exactly.

Not covered: GAS > 1 (the `samples_per_yield` x microbatch count path is only
unit-tested in `tests/test_blendcorpus_resume_position.py`), TP/PP/CP, more than
2 nodes, the validator loader (`serve_validation`), the `dp` != 24 case,
a restart after a changed `dp` degree, and anything on Aurora. The counter-0
checkpoints are synthetic copies of a new checkpoint, not real pre-#66 files.

## Current trial (2026-09-30): upstream `97e673b779`, hardware-qualified

Branch `sync/upstream-97e673b779` merges upstream through
[`97e673b779de03dd209f86a01ccb81f7fa9c5851`](https://github.com/pytorch/torchtitan/commit/97e673b779de03dd209f86a01ccb81f7fa9c5851).
The semantic replay migrated ezpz to `components.optim`, nested `Optim`,
`TrainingEngine`, and `ParallelismContext`; removed retired per-block model
compilation; and preserved AGPT's stacked-linear `Shard(1)` FSDP placement.

Static/exact-runtime gates include Torch 2.15 import/config construction, 163
focused tests, compileall, diff checks, and independent review. Sunspot job
`12479099` passed dense TP1 and MoE. TP2 full activation checkpointing remains
an explicit limitation because checkpoint replay compares global 512-token
metadata with TP-local 256-token metadata; no-AC control `12479103` passed three
finite TP2 updates. This limitation was not hidden by disabling determinism
checks or broad skips.

The full 30B hardware gate passed in job `12479105` on repaired Torch 2.15,
192 ranks / 16 nodes, HSDP `3 x 64`, with three finite updates and PBS exit 0.
The bounded AdamW-only LR canary `12479108` then completed ten finite points and
wrote validated CSV/NPZ/plot artifacts. Its sampled coarse minimum is `1e-5`;
fixed-LR validation remains required before a production recommendation or
optimizer-matrix release.

The candidate then incorporated historical full-state checkpoint migration PR
[#47](https://github.com/saforem2/torchtitan/pull/47) as `a4283256de`.
Final-head DCP job `12479113` reproduced uninterrupted step-3/4 metrics exactly
after a step-2 save/load and wrote nonempty step-2/step-4 metadata. Final-head
two-host RL job `12479114` completed 40/40 rollouts, policy versions 0–3, four
pushes/pulls, three finite nonzero-gradient updates, three checkpoints, and PBS
exit 0. The collectable suite passed 382 tests, 4 skips, and 21 subtests.

Matched 30B AdamW jobs `12479115`–`12479117` each completed ten finite updates
at `4.64e-6`, `1e-5`, and `2.15e-5`. The `1e-5` arm had the lowest final loss
and substantially lower final gradient norm than the outer arms, making it the
best tested short-horizon candidate. This does not yet establish long-horizon
production stability.

## Current trial (2026-09-29): upstream `f359667`, validation in progress

Branch `sync/upstream-f359667` merges upstream through
[`f359667137438bef39274cb869626c3798512ecd`](https://github.com/pytorch/torchtitan/commit/f359667137438bef39274cb869626c3798512ecd)
as `780f0a73e2`. It replays the local configuration/topology, MoE, RL, and
regression surfaces as `32e72d34f9`, `1aa37d3b57`, `0aa353bdd3`, and
`92d0e85c32`/`967b308ccf`.

Independent review exposed three real runtime risks after the initial green
suite: `EzpzValidator` requested nonexistent mesh axis `batch`, called a removed
`self.validation_context()`, and fake-SPMD could silently expose invalid
multi-axis PP meshes or attempt to serialize a live process group. The current
uncommitted fixes use the `dp` mesh, enter `get_spmd_context()`, and fail closed
for unsupported topology and serialization. The validator test now executes a
real CPU validation pass; tautological strict-`xfail` controls were removed.

Validation completed so far:

- collectable ezpz suite after replay: **260 passed, 2 skipped, 14 subtests**;
- focused post-review suite: **50 passed, 2 skipped**;
- full `tests/unit_tests/ezpz`: **75 passed, 2 skipped**;
- broad collection comparison: all 33 pre-sync collection failures are shared;
  five post-only files are newly added tests;
- deterministic dense and MoE pre/post parity passed at `rtol=0`, `atol=0` for
  two AdamW updates, including exact outputs, losses, gradients, optimizer state,
  post-step parameters, and bidirectional pre/post checkpoint resume.

The numerical gate compares clean pre-sync `7d32b27055` with post-sync
`967b308ccf` using `llama3/debugmodel` and `deepseek_v3/debugmodel`. Its script
SHA-256 is
`5b5cfe04d075ad4ea4718d0c08e03dc4a7217bb5236adb92efc8659b71a9b9ae`.
Because native `FlexInnerAttention` backward is unsupported on this CPU runtime,
only the inner-attention runtime module was replaced with deterministic causal
eager attention; distributed DCP remains a hardware gate.

The PR is deliberately not open. Sunspot dense/MoE/RL/checkpoint gates, Aurora
dense/MoE gates, the final independent review, and exact-head CI remain pending.
See the
[standalone merge-readiness report](experiments/upstream-f359667-merge-readiness.md)
for the live evidence matrix.

## Previous landing (2026-09-26): upstream `58d2f429`, landed and validated

PR [#37](https://github.com/saforem2/torchtitan/pull/37) landed as merge commit
`3254972de6bf08fc5ce7d3fbad817b586dce98b7`, integrating 17 upstream commits
through `58d2f429ef`.

The material ezpz replay was the upstream routed-expert migration to first-class
`GroupedLinear` projections. The local MoE implementation was ported while
preserving the XPU/Sonic expert backends; HF and DTensor routed-expert state-dict
round trips were updated for the new layout. The integration recorded **244
passed, 2 skipped, and 9 subtests**; all 22 workflow YAML files parsed and the
exact-head CI passed.

The previous `0fd69d0b` integration below is retained as historical provenance.

## Earlier landing (2026-09-23): upstream `0fd69d0b`, landed and validated
### Exact-head cross-system validation (2026-09-29)

Aurora job `8879698` validated source `f4e678c023` on two nodes with the
isolated Torch 2.15 XPU runtime. Dense TP=1, dense TP=2, and the repaired MoE
arm each completed three finite optimizer updates and returned `rc=0`; their
step-3 losses were 10.66281, 10.71614, and 11.47138 respectively. The wrapper
emitted `VERDICT: ok`, and PBS finished in 00:07:44 with `Exit_status=0`
(`Stageout_status=1`). Together with Sunspot jobs `12479017` and `12479018`,
this closes the current-head dense TP and repaired-MoE execution gate on both
XPU systems.

## Previous landing (2026-09-23): upstream `0fd69d0b`, landed and validated

The Sync 84 trial described below is historical. The current branch
`sync/upstream-0fd69d0b` landed the audited upstream merge as `fa3147727`
(`Merge upstream TorchTitan through 0fd69d0b4`) and now contains every commit in
`upstream/main` at `0fd69d0b43d8dd0ab59ea0fc1b71def9e091df14`. Follow-up ezpz
ports and fixes continue above that merge; the validated integration point was
`416e12cb82190a70aa744f4954cbbe5a81c02a31`.

The current integration is published as
[PR #21](https://github.com/saforem2/torchtitan/pull/21), targeting `ezpz` from
`sync/upstream-0fd69d0b`. Actionable review findings were resolved and branch
lint passed. The merge preserved both MLA and GQA sharding paths.

### Current validation status

- The audited local suite completed with **98 passed and 2 legitimate
  platform/dependency skips**, plus nine parameterized subtests.
- `aurora_full_sonic` is ported and validated on the current TorchTitan stack;
  activation checkpointing remains disabled for that backend.
- The restored production-shaped
  `AGPT_2B_50K_MOE_sdpa_aurora_full_sonic` factory completed a current-stack
  Sunspot validation on 12 XPU ranks (job `12478353`, commit `b8e070ba4`).
- The Torch 2.14 Monarch/TorchStore/vLLM work continued on this same branch.
  Automatic TorchStore synchronization of the stage-3-derived AGPT SFT-100
  checkpoint completed end to end in Sunspot job `12478538`, including initial
  publication/pull, one optimizer step, second publication/pull, bounded pre-
  and post-sync validation, checkpointing, and clean shutdown.
- Explicitly forcing TorchStore XCCL is **not** a supported result yet: job
  `12478537` hung in the first publication under the current Monarch TCP-KVS
  actor bootstrap and was cancelled. This does not invalidate ordinary XCCL
  training collectives or the successful automatic TorchStore path.

Detailed AGPT checkpoint, SFT, synchronization, and raw-generation evidence is
maintained in
[`torch214-reproduction.md`](https://github.com/saforem2/torchtitan/blob/sync/upstream-0fd69d0b/torchtitan/experiments/ezpz/docs/production/rl/grpo/torch214-reproduction.md).

The remainder of this file preserves the state and reasoning at each older sync
checkpoint. Statements such as “not landed” below describe those historical
moments and are superseded by this section.


## Sync 84 (2026-09-15): 148 commits, MERGED IN A TRIAL WORKTREE, not landed

148 behind `upstream/main`, 2,824 ahead. Merged in a throwaway worktree
(`../tt-sync84`, branch `sync84-trial`) rather than on the production clone.

**Zero of the 148 commits touch `torchtitan/experiments/ezpz`.** Every break
below is INDIRECT: upstream moved, renamed, or re-defaulted something ezpz
imports, subclasses, or calls. This is the largest sync so far and the first
one that was NOT clean.

### The merge itself

One conflict, in `.claude/skills/numerics_debugging/scripts/activation_tracer.py`
-- upstream hoisted the logger to a module-level `logging.getLogger(__name__)`
while our side had added `op_filter`/`min_numel` to the arming message. Kept
upstream's logger and our message. 542 files changed.

### What broke, and how it was found

The AST import sweep found the renames. It could NOT find the last two, which
hide behind the ImportErrors -- they only surface once the renames resolve and
you actually construct a model. **Static analysis was necessary and not
sufficient; the breaks that would have reached production were the ones only a
real import and a real `cfg.build()` exposed.**

| # | upstream | change | ezpz sites |
|---|----------|--------|-----------|
| #4628 | logging reorg | `tools.logging` DELETED the shared `logger`; `tools.profiler`, `components.metrics` -> `observability.*` | 16 |
| #4630 | quantization/lora move | split: kernels -> `torchtitan.quantization`, converters -> `config.transform.*` | 5 |
| #4444 | renderer | `experiments.rl.renderer` -> `components.renderer` | 2 |
| #4648 | converters | `models.utils.validate_converter_order` -> `config.transform.converter` | 1 |
| #4533 | attention rename | `ScaledDotProductAttention` -> `...InnerAttention`, `FlexAttention` -> `FlexInnerAttention`, contract fn -> `..._local_spmd`, keys `_TNH` -> `q_THK/k_THK/v_THV` | 9 |
| #4419 | spmd backend | `get_spmd_backend` DELETED; `spmd_types` is the only backend | 2 |
| #4526 | fused QKV | `make_gqa_config(fuse_qkv=)` removed; `QKVLinear` always fused | 5 |
| #4535 | fused gate-up | `FeedForward.Config` w1/w3 -> single interleaved `w13` | 2 |

### The one to be careful about: #4533

It rekeyed the sharding contract a SECOND time. The check matches by
positional-arg NAME and asserts **only under TP>1**, so a missed rename passes
every TP=1 smoke and fails at TP=2. That is the third time this exact trap has
fired here (#4121 in August, the 57th sync before it). The warning comments in
both `agpt/__init__.py` and `moe/__init__.py` now record all three.

**Rule: whenever a sync touches `decoder_sharding.py`, diff its
`in_dst_shardings` keys against the ezpz `forward()` signatures BEFORE running
anything at TP>1.**

### THREE new required third-party deps

`renderers==0.1.11` and `torch_remat` (a git pin, not PyPI) moved from optional
to REQUIRED, and are hard-imported on paths ezpz reaches
(`models/common/attention.py:22`, `feed_forward.py:10`,
`hf_datasets/text_datasets.py:14`). `renderers` additionally pulls `openai` and
`prime-pydantic-config` transitively.

They **mask** every break above -- you get `ModuleNotFoundError` first, so
installing them REVEALS the real breaks rather than fixing anything. On the
clusters these must be installed before any ezpz import succeeds, and
`torch_remat` being a git pin means no offline wheel.

### Verification -- run, not read

```
14/14 ezpz modules import against the merged tree
       (agpt, moe, trainer, validator, train, zloss, mup, sharding,
        local_rmsnorm, both config registries)
       pre-merge control: same 14 pass -> a real comparison, not a one-sided check
12/12 agpt flavors build on meta device
 5/5  flavors have IDENTICAL param counts AND state-dict key names,
       pre- vs post-merge -- including 2B_relu2 (feed-forward rewritten) and
       2b-rl (the ex-fuse_qkv=True flavor)
```

Checkpoint compatibility is therefore **proven, not assumed**: upstream keeps
the logical `wq/wk/wv` and gate/up keys through save/load hooks
(`attention.py:742-743`, `feed_forward.py:74,84`).

### NOT verified, and required before landing

**Numerics.** Fused vs unfused QKV is a different compute path -- one GEMM
instead of three -- and ezpz defaulted to unfused. Same for gate-up. A seeded
loss/grad_norm comparison is still owed. Do NOT land this on a production clone
on the strength of the import check alone.

Also outstanding: a 2N smoke, and a checkpoint resume against a real ckpt (the
#4187/#4188/#4191/#4197/#4270 cluster rewrote discovery, retention, saves, and
loads -- and this project has a standing scar from `keep-latest-k`).

### What each method actually caught

Worth recording, because the methods were not interchangeable:

| method | found | missed |
|--------|-------|--------|
| AST import sweep | the 5 renames/moves | everything below |
| real import (14 modules) | the 3 new required deps | all config-construction breaks |
| `cfg.build()` on agpt | #4526, #4535 | **the entire moe surface** |
| `cfg.build()` on moe | #4631 (0/14 building) | -- |
| pytest suite | #4328, the 2 new trainer attrs | -- |
| parallel surface audit | #4572/#4398 batch protocol | -- |

**The moe row is the lesson.** moe imported 14/14 clean, so it was called
healthy on that basis and only agpt got build-tested. Every one of its 14
flavors was dead at config construction. An import proves a module can be
loaded, nothing more.

The batch-protocol break (#4572) is the other one to note: imports pass, meta
builds pass, the whole pytest suite passes, and the run still dies at step 1
because `batch_generator` yields one dict where ezpz unpacked two values.
Nothing short of feeding the trainer real batches finds it.

### One finding was refuted, and the refutation mattered

An audit reported the router `gate` change as a SOFT break -- "degraded
routing precision and a worse loss curve, not a traceback". An adversarial
check reproduced it and found the opposite: construction raises `TypeError`
before the gate is ever inspected, so the loss regression it predicted CANNOT
occur. It also established that pre-merge already got FP32 gating from an
explicit `torch.autocast` wrapper that the merge deleted in favour of
`RouterGateLinear` -- so ezpz was never silently losing precision by passing a
plain `Linear`.

The port is the same either way (all three fields had to change), but the
wrong diagnosis would have sent someone hunting a loss-curve regression that
does not exist.

### The checkpoint-retention cluster cannot touch ezpz runs

#4187/#4188/#4190/#4191/#4197/#4270/#4278/#4279/#4292/#4420/#4474/#4528/#4574
rewrote checkpoint discovery, retention, saves and loads. Given this project
lost ~334 checkpoints to `keep-latest-k` once, that cluster got checked
directly rather than reasoned about:

```
base.py:419-425   _should_purge() returns keep_latest_k > 0 and rank==0 and isdir(folder)
                  -> keep_latest_k == 0 gates the ENTIRE purge path off
every ezpz submit script:  CKPT_KEEP_LATEST_K="${CKPT_KEEP_LATEST_K:-0}"
```

All 10+ submit scripts under `submit/aurora/` and `submit/sunspot/` default it
to **0**, so `_purge_stale_checkpoints` is unreachable on every ezpz run. Note
core's own default is **10** (`base.py:566`) -- the ezpz scripts are what
stands between a run and deletion, and they still do.

A finding claimed the rewrite drops effective retention from 10 to 9. Verified
otherwise: the purge moved from after the save to before it and now excludes
the in-flight step (`base.py:482`, "reserve one retained slot for this save"),
so the two changes compensate exactly. Moot for ezpz either way at k=0.

### Core's own CPU tests on the merged tree: 753 passed, 33 failed -- ALL environmental

Run for completeness, since the merge changed 542 core files. The 33 failures
are NOT merge damage, and the reason matters more than the number:

```
28  RuntimeError: Expected out tensor to have device cpu, but got mps:0
 9  ModuleNotFoundError: cutlass       (attn-gym[linear], CUDA-only)
 8  ModuleNotFoundError: expecttest
 5  ModuleNotFoundError: torchvision
```

Every one is a macOS artifact. torchtitan resolves the default device to MPS
on this machine (`torch.backends.mps.is_available()` is True) while these
tests assume CPU -- a condition that cannot arise on the XPU clusters. The
missing modules are optional deps, one of them CUDA-only.

The pre-merge control had 1 failure (`test_flux_config_via_cli`), and it
**still fails post-merge, identically** -- so nothing regressed, and the count
jumped from 1 to 33 only because the merge ADDED test files (453 -> 753
collected) that happen to trip the MPS path.

**This is not evidence the merge is clean on core.** It is evidence that this
Mac cannot test core, and that the ezpz results above -- which were compared
against a pre-merge control on the same machine -- are the load-bearing ones.
Core coverage has to come from CI or a cluster.

### Pre-existing, NOT caused by this merge

`distributed.full_dtensor` (already guarded by `except ImportError`),
`hf_datasets` `HFDataSource` / `InterleavedHuggingFaceTextDataLoader`,
`rl.components.batcher.BatchConfig`, and three `distributed.deepep` deferred
imports. All absent from core on BOTH sides of the merge -- verified against
`HEAD^1`, not assumed.

## Sync 82 (2026-08-28): LANDED 2026-08-29 -- moe break ported, sync 83 on top

> [!NOTE]
> **CORRECTED 2026-08-31.** This heading used to read "TRIAL MERGE DONE, NOT
> LANDED -- moe is broken", and the section below is written from that
> moment. Both halves of that claim are now stale:
>
> - **It landed.** Merge `09b4ef235` (2026-08-29) is an ancestor of `ezpz`
>   HEAD.
> - **The moe break is fixed.** `c52bb0ddd` ported `moe/model.py` to
>   `get_nparams_and_active_nparams` plus explicit FLOP composition, exactly
>   as the port table below prescribes. A second break the trial merge did
>   NOT catch -- `EzpzValidator` calling the `post_dataloading_process` hook
>   that #4116 removed -- was ported in `5d8c85b74`. Both import clean on
>   this tree.
> - **Sync 83 landed on top of it** (`602bd715c`, merge `609777a0e`,
>   2026-08-31): 6 upstream commits, clean, no ezpz ports required. It has
>   no section of its own in this log yet.
>
> Everything below is left as written. It is the record of the trial merge,
> and the `ImportError` string is still what someone would grep for.


21 commits behind `upstream/main` (2,564 ahead). Merged into a scratch clone
`../tt-sync82` to test ahead of landing. **The merge itself is clean: zero
conflicts across 127 files.**

NOT landed on the production clone yet, deliberately: three optcmp arms are
mid-chain with 7 links queued on `afterany`. Each released link re-reads the
working tree at launch, so merging under a running chain means later links
train on different code than earlier ones -- which silently breaks
comparability of the +10B measurement in progress. Land it after those finish.

### What works

`agpt` imports and all three optcmp configs build:
`agpt_30b_olmo2tok_optcmp_adamw`, `..._mano`, `..._sophiag`. The arms training
right now are unaffected by anything in this sync.

`SpmdLayout` (removed by #4265) appears in ezpz only in comments and as a
local variable name `attn_x_layout` -- no imports, no annotations. Not a break.

### What breaks: ezpz/moe (RESOLVED 2026-08-28 in `c52bb0ddd`)

```
ImportError: cannot import name 'get_moe_model_nparams_and_flops'
             from 'torchtitan.models.utils'
```

`Fix mfu calculation for muse glimmer and gpt_oss (#4300)` rewrote
`models/utils.py` and removed that helper. One real callsite:
`experiments/ezpz/moe/model.py:30` (import) and `:344` (call).

This is a port, not a rename -- the API changed shape:

| | old | new |
|---|---|---|
| name | `get_moe_model_nparams_and_flops` | `get_nparams_and_active_nparams` |
| args | `(model_config, model, n_heads, head_dims, seq_len)` | `(model, *, modules_excluded_from_active_params=())` |
| returns | `(nparams, nflops)` | `(nparams, active_nparams)` |

FLOPs are no longer returned; they are composed separately from
`quadratic_attention_flops_per_token`. Follow
`models/deepseek_v3/model.py:195` (`get_deepseek_v3_nparams_and_flops`) as the
reference pattern -- it calls the new helper, then sums attention op flops per
layer, and is the closest analogue to what moe needs.

Note `agpt` does NOT hit this; only `moe` imports the removed helper.

## HEADS-UP for the 80th sync: `full_dtensor.py` is deleted upstream

`601cf4d23` (#4217, 2026-08-19) removes `torchtitan/distributed/full_dtensor.py`
entirely. Two ezpz files import from it and will fail at import time:

- `agpt/parallelize.py:44` -- `resolve_fsdp_mesh, validate_config`
- `moe/parallelize.py:50` -- `resolve_fsdp_mesh, resolve_sparse_fsdp_mesh, ...`

Where things went:

| symbol | upstream/main |
|---|---|
| `resolve_fsdp_mesh` | moved to `distributed/fsdp.py:32`, logic unchanged |
| `resolve_sparse_fsdp_mesh` | moved to `distributed/fsdp.py:65`, logic unchanged |
| `validate_config` | **GONE** -- no definition anywhere in `distributed/` |

**Already handled (`bf3c4f47d`), so the sync should not trip on this.**

`ezpz/fsdp_compat.py` resolves the two survivors from whichever location
exists -- post-#4217 `distributed.fsdp` first, falling back to
`distributed.full_dtensor` on this tree -- and both models import from it.

`validate_config` was NOT shimmed. Upstream removed it outright and its
callers just dropped the call (`llama3/parallelize.py:40` is now
`if spmd_backend == "spmd_types" or tp_enabled: model.parallelize(...)`;
deepseek_v3 likewise). Both ezpz call sites are dropped to match.

That is a behavior change, so it was verified on hardware rather than by an
import test (job 12473452), against the pre-change numbers:

| config | steps | memory | was |
|---|---|---|---|
| `agpt_20b` | 5/5 | 84.86% | 84.86% |
| `moe_small` | 5/5 | 72.70% | 72.55% |
| `moe_10b_2b` | 5/5 | 79.97% | 79.97% |
| `moe_10b_2b_sdpa` | 5/5 | 74.03% | 73.98% |

Identical to within 0.15pp, i.e. the sharding plan is unchanged -- which is
the property `validate_config` existed to guard.

Remaining at sync time: `"full_dtensor"` stops being a legal `spmd_backend`
value, so drop it from the `spmd_backend in (...)` tuples in both
`parallelize.py` files. Our config pins already moved to `partial_dtensor`
(`b2ff09632`).

## 2026-08-16 -- 78th sync (31 commits)

Merged `upstream/main` into `ezpz`. Conflict-free and it touched **no** ezpz
file -- and it still broke the branch **twice**. Both breaks were deleted or
added symbols in files the merge never opened, which no conflict marker can
catch.

### Break 1: `maybe_enable_async_tp` deleted (#4045)

[#4045](https://github.com/pytorch/torchtitan/pull/4045) removed
`maybe_enable_async_tp` from `distributed/tensor_parallel.py` (async TP moved
*inside* `apply_compile`, which gained a keyword-only `parallel_dims`). Both
`ezpz/agpt/parallelize.py` and `ezpz/moe/parallelize.py` imported it, so
post-merge they died at **import**.

Replay (commit `87e061714`):
- `agpt`: thread `parallel_dims` through `_apply_compile_with_mode` into
  `apply_compile`; drop the standalone call.
- `moe`: drop import + call. This file compiles per-block rather than via
  `apply_compile`, so async TP is simply unavailable there now. Not a
  regression -- the call only ran under `tp_enabled` and MoE+async-TP was never
  validated on XPU.

### Break 2: `fwd_bwd_fn` added (#3559 + #4146)

[#3559](https://github.com/pytorch/torchtitan/pull/3559) (CUDA-graph capture) and
[#4146](https://github.com/pytorch/torchtitan/pull/4146) (in-place loss
accumulation) added a `self.fwd_bwd_fn` indirection to `Trainer.__init__`, and
`forward_backward_step` now dispatches through it. `FaultTolerantTrainer` does
**not** call `super().__init__()`, so the assignment never ran:

```
AttributeError: 'FaultTolerantTrainer' object has no attribute 'fwd_bwd_fn'
```

Job `12473170`: 3/3 arms rc=143, **zero** steps. Fixed in `ef1736618` by binding
`self._forward_backward_body` directly (NOT the CUDA-graph wrapper -- that is a
CUDA capture path, `disable_cuda_graphs` defaults True, and no XPU run has
exercised it, so behaviour is unchanged from pre-merge).

This is the **second** time an upstream `__init__` attribute has gone missing
this way (`num_pipeline_parallel_microbatches` was the first). Added
[`tests/test_trainer_init_parity.py`](../tests/test_trainer_init_parity.py)
-- a static AST diff of what each `__init__` sets. Pure stdlib, no torch
needed, mutation-tested. **Run it on every sync.**

### Verification (jobs `12473171`, `12473172`, frameworks RC, 2N)

| arm | result |
|---|---|
| 2B compile TP=4 (post) | PASS, 10 steps |
| MoE EP=1 (post) | PASS, 10 steps -- covers the token_dispatcher +333 rewrite |
| loss A/B pre vs post | **no change attributable to the merge** (see below) |

### The loss A/B needed a control -- and `--debug.deterministic` is BROKEN here

The first A/B reported "DIFFERS -- the merge CHANGED numerics": identical for
steps 1-7, diverging from step 8. That verdict was **wrong**, and the run that
produced it was invalid. Re-running the *same* pre-merge commit twice gives:

| step | pre-vs-**pre** (same commit) | pre-vs-post |
|---:|---:|---:|
| 1-7 | 0.00000 | 0.00000 |
| 8 | 0.00106 | 0.00106 |
| 9 | 0.00260 | 0.00259 |
| 10 | 0.01201 | 0.01206 |

The merge difference is **indistinguishable from the run's own noise** -- same
onset step, same magnitude to three decimals. So: the 78th sync does not change
numerics.

> [!WARNING]
> **`--debug.seed=42 --debug.deterministic` does NOT give bit-identical runs on
> the frameworks RC.** CLAUDE.md requires that two such runs "produce bit-wise
> identical loss and grad_norm"; they do not. Any future "identical loss"
> verification on this stack is currently unable to detect a real regression
> smaller than ~0.012 at step 10 -- today that produced a false positive, but
> the same blind spot could hide a true one.
>
> Steps 1-7 being *exactly* identical is a clue: the divergence has a specific
> onset rather than being immediate, which points at a particular op or a
> reduction-order effect rather than general float chaos. Candidates: an XPU
> kernel with no deterministic implementation (there is a known `_histc_xpu`
> gap) or nondeterminism entering via the collectives. Untriaged; a 1-rank vs
> multi-rank and TP=1 vs TP=4 split would separate kernel from collective.

## 2026-08-11 -- 77th sync (6 commits, 31 files)

Merged `upstream/main` into `ezpz`. **No conflicts, no replay required** -- but
this is the largest sync in a while and it DID need checking, because three of
the six touch code `ezpz/moe` imports.

- **`45ea2f093` "Experimenting MoE new sharding" (#3996)** -- the one that
  mattered. Rewrites `models/common/moe_sharding.py` (+325/-170) and
  `models/common/moe.py`.
- **`f59c215e8` "[MTP] Add MTP module for deepseek_v3" (#3392)** -- new
  `deepseek_v3/mtp.py` plus edits across that model folder.
- **`547b0b481` "[CP] Move context parallel code into a context_parallel
  package" (#3977)**, `5de7d1150` Muse Glimmer 30B (new model folder),
  `f4f7cf717` inference MoE expert SP padding (#4080), `5c0b804ce` fake process
  groups (#4018).

**Why no replay onto `ezpz/moe`.** The protocol replays `deepseek_v3/` changes
onto `ezpz/moe/`, so this was checked rather than assumed:

1. `ezpz/moe` imports `MoE`, `RoutedExperts`, `TokenChoiceTopKRouter` (from
   `models/common/moe.py`) and `GroupedExperts` -- all four still exist after
   the rewrite (verified by AST, not grep).
2. `#3996` changed **no** class or `__init__`/`forward` signatures in
   `common/moe.py`; the 325-line churn in `moe_sharding.py` is internal.
3. Our only direct call into the changed sharding code is
   `set_moe_sharding_config` at `ezpz/moe/sharding.py:167`. Current upstream
   signature is `(moe_cfg, *, enable_ep, enable_sp, expert_param_layout)` and
   our call passes exactly those four as keywords -- unchanged.
4. `ezpz/moe/*.py` and the three rewritten shared modules all parse.

Nothing touched `llama3/`, so `ezpz/agpt` is unaffected. The MTP module and Muse
Glimmer are additive new code we do not import.

**Caveat:** this is a static check. `ezpz/moe` could not be smoke-tested because
Sunspot is down (see
[known-bugs/sunspot-ccl-allgatherv-outage-20260810](guides/known-bugs/sunspot-ccl-allgatherv-outage-20260810.md)
-- all multi-node FSDP fails in oneCCL `allgatherv_ring`, and PBS returns empty
result sets). Given #3996 rewrote MoE sharding internals, **run a MoE smoke
before trusting an EP/SP run on this sync.**

## 2026-08-10 -- 76th sync (2 commits)

Merged `upstream/main` into `ezpz`. **No conflicts, no replay, inert for ezpz.**

- **`e06102808` "Decouple memory snapshot frequency from profiler" (#4092)** --
  adds `Profiler.Config.memory_snapshot_freq: int | None = None`, defaulting to
  `profile_freq` when unset, plus a positive-value guard. Backward-compatible by
  construction.
- **`95007d217`** -- TitanRL README + a pipeline diagram asset. Docs only.

**Why no replay.** Nothing touched `llama3/` or `deepseek_v3/`, so neither
`ezpz/agpt` nor `ezpz/moe` has a counterpart to update. The only code file is
`torchtitan/tools/profiler.py`; `ezpz/trainer.py:39` imports `Profiler` for a
type reference and never sets `profile_freq`, and the numerics path uses an
unrelated `ActivationCaptureProfiler` (trainer.py:960-965). The new field
defaults to the old behaviour, so ezpz is unaffected either way.

## 2026-08-08 -- 75th sync (4 commits)

Merged `upstream/main` into `ezpz`. **No conflicts, no replay required** -- but
unlike the last few syncs this one carries a REAL CORRECTNESS FIX we inherit.

- **`ecae62f15` "[MoE] fix: pass the computed `in_grad_placements` without EP too"
  (#4054)** -- the important one. Without EP the experts run replicated on the TP
  axis, so each rank's gradient w.r.t. the `local_map` inputs is one contribution
  to a sum, not the finished value. Leaving `in_grad_placements=None` let it
  default to the input placement (Replicate), which keeps one rank's share and
  discards the rest: **the router gate's gradient came back a factor of ~sqrt(tp)
  short on every MoE layer.** Applies to `moe` runs at TP>1 with EP disabled.
- `96276d865` exclude fake-backed axes from `get_all_one_dimensional_meshes` (#4068)
- `57cfb2745` pass correct fsdp mesh for `backend=spmd_types` (kimi2.7) (#4070)
- `a6948f508` enable varlen full cudagraph (#3893) -- CUDA-only, inert on XPU.

**Why no replay onto `ezpz/moe`.** The protocol replays `deepseek_v3/` changes
onto `ezpz/moe/`, and #4054 touches shared
`torchtitan/models/common/moe_sharding.py`. Checked directly:
`ezpz/moe/sharding.py:37` imports `set_moe_sharding_config` from that module and
`ezpz/moe/` defines **zero** occurrences of `in_grad_placements` /
`experts_in_grad_layout` of its own. So the fix is inherited at the import, not
copied -- nothing to port.

Nothing touched `llama3/`, so `ezpz/agpt` is unaffected.

## 2026-08-05 -- 74th sync (2 commits, merge `ddb41730a`)

Merged `upstream/main` into `ezpz`. **No conflicts, no replay required** -- this
sync is inert for ezpz.

The two commits:

- **`bcc09297a` "Add an NVFP4 quantization converter (#3914)"** -- new
  `torchtitan/components/quantization/nvfp4.py` plus `NVFP4LinearConverter`
  entries in `llama3/config_registry.py` (+73) and `qwen3/config_registry.py`
  (+77), and 3-line additions to `quantization/__init__.py` and
  `quantization/utils.py`.
- **`d905f735d`** -- dependabot bump of `pypa/gh-action-pypi-publish` in
  `.github/workflows/release.yml`. CI only.

**Why no replay onto `ezpz/agpt`.** The sync protocol replays `llama3/` changes
onto `ezpz/agpt/`, so `bcc09297a` was checked line by line. It is **purely
additive**: `git show bcc09297a -- torchtitan/models/llama3/config_registry.py`
has ZERO removed or modified lines, and the two shared `quantization/` files gain
3 lines each with nothing existing changed. No behavior our configs depend on
moved.

NVFP4 is also **NVIDIA-only** (it targets Blackwell FP4 tensor cores and requires
every GEMM dim divisible by 128), so the converter itself is inapplicable on
Intel XPU regardless. Nothing to port; the new flavors simply go unused here.

## 2026-08-03 -- 73rd sync (11 commits, `4bed50210..upstream/main`, merge `23b4000dd`)

Merged `upstream/main` into `ezpz` (merge commit `23b4000dd`), 11 upstream commits
since the 72nd sync. **One real conflict + one required replay** -- this sync was
NOT inert, unlike the last few.

**CONFLICT (resolved): `experiments/torchft/trainer.py`.** Both sides edited the
dataloader-build kwargs since the merge base: ours added `training_steps` /
`global_batch_size` / `parallel_dims`; upstream (#3856) changed
`local_batch_size=config.training.local_batch_size` ->
`local_batch_size=dataloader_batch_size`. The two are COMPLEMENTARY, so the
resolution takes upstream's `dataloader_batch_size` and keeps our three kwargs
(`dataloader_batch_size` is defined just above in the same function; identical
pattern to the base `trainer.py`).

**REPLAY (required, done): `922856452` "Always Pre-Split Microbatches for PP"
(#3856)** -- rewrote base `trainer.py` (+184) so the DATALOADER serves
microbatches under PP instead of the trainer splitting a full local batch.
`experiments/ezpz/trainer.py` builds its OWN dataloader (it overrides the base
Trainer), so it needed the same change or a PP run would receive full-size
batches and mis-shape every microbatch. Mirrored the base exactly:
```python
dataloader_batch_size = (
    config.parallelism.pipeline_parallel_microbatch_size
    if parallel_dims.pp_enabled
    else config.training.local_batch_size
)
```
Scope note: applied to the TRAINING dataloader only. The ezpz VALIDATOR build
intentionally keeps `local_batch_size` -- upstream did not change its validator
path either (`trainer.py:589`). Also in #3856: `common/decoder.py` (-11) merely
DROPPED a PP-incompatible-with-VarlenAttention guard (now unnecessary since
microbatches are pre-split); agpt/moe use neither PP nor VarlenAttention, so
nothing to mirror there.

**NO replay needed:**
- `95e42269f` graph trainer + mxfp8 composability (#3558) -- touches
  `llama3/config_registry.py` (+20), but only ADDS a new opt-in `llama3_8b_mxfp8()`
  config fn; changes nothing existing. `MXFP8LinearConverter` hard-raises
  "MXFP8 is only supported on SM100 or later" (`has_cuda_capability(10,0)` =
  NVIDIA Blackwell) AND requires `torch.compile` -- doubly inapplicable on Intel
  XPU (and 80B runs compile=OFF). Touched 0 lines of `deepseek_v3/__init__.py`.
- `85c549b93` kimi_k2_7 (#3532) -- an entire new vision/MoE model (+1800);
  self-contained, no shared-path edits.
- `qwen3_5` multimodal / `flux/trainer` / `gpt_oss/moe` / `overrides/fused_swiglu`
  (+8) -- other models' own code.
- CI/test/pin-only, zero runtime impact: `b175497ea` (#4053), `681fd4b50` (#4048),
  `d84e54ef9` (#4046), `df51ae9ca` (#4036), `c91448d20` DeepEP pin (#4033),
  `20f12e3bf` ROCm CI (#4002), `b5eb9d92f` llama3 CUDA loss golden (#4024),
  `1ac465391` HF cache in H100 CI (#4006).

**Verification:** no conflict markers remain; `experiments/ezpz/trainer.py` and
`experiments/torchft/trainer.py` both parse clean (`ast.parse`).

**PP SMOKE RUN -> ezpz does NOT support PP at all (pre-existing gap, not a
regression).** Ran the first-ever ezpz PP test (job `12472451`, agpt-2b, 2N,
PP=2, microbatch 1 / LBS 2). It fails at step 0:
```
torchtitan/trainer.py:742 in forward_backward_step
    assert isinstance(input_dict, list)
AssertionError
```
Cause: upstream's PP contract is to hand `forward_backward_step` the **whole
microbatch list** so the pipeline schedule can drive the stages
(`trainer.py:742-748` -> `pp_forward_backward_step`, `trainer.py:767`). But
`experiments/ezpz/trainer.py.train_step` has **no `pp_enabled` branch**: it
unconditionally loops microbatches for gradient accumulation and calls
`forward_backward_step` once per microbatch (a `dict`, not a `list`).

This is NOT caused by the #3856 replay -- the replay only fixed the dataloader's
batch SIZE. The trainer's ITERATION contract was never PP-aware. Confirmed
pre-existing: `grep` finds no `pipeline_parallel_degree>1` anywhere in
`experiments/ezpz/`, i.e. PP has never been exercised here.

To actually support PP, `ezpz/trainer.py.train_step` needs a `pp_enabled`
branch that passes the microbatch list through in one call (mirroring the base
Trainer) instead of looping. Not done -- no current workload needs PP, and the
gradient-accumulation loop is load-bearing for everything that does run. Filed
here so the next person who enables PP knows the shape of the work rather than
rediscovering it from the assert.


## 2026-07-29 -- 72nd sync (2 commits, `1c40dd26a..upstream/main`, merge `e5841d611`)

Merged `upstream/main` into `ezpz` (merge commit `e5841d611`), 2 upstream commits
since the 71st sync. No conflicts. Files touched vs ezpz-relevant paths:
- `b3cf840ce` Fix float8 filter_fqns to exclude lm_head, not output (#4008) --
  touches `models/deepseek_v3/config_registry.py` (+llama3). REPLAYED onto
  `experiments/ezpz/moe/config_registry.py` (commit `2db11d18c`): our 671B float8
  config had the SAME stale `filter_fqns=["output", ...]`. `filter_fqns` is an
  EXCLUDE-list, and the head module is named `lm_head`, so `output` matched
  nothing and the precision-sensitive LM head was silently fp8-quantized. Changed
  to `["lm_head", "router.gate"]`. Only affects the float8 671B MoE path (no live
  run uses it), but the fix is correct hygiene. agpt has no float8 config, so no
  agpt replay needed.
- `4bed50210` Select FA4 varlen attention on Blackwell (#4012) -- touches shared
  `models/common/attention.py` (+ `tools/utils.py`, unit test). The change swaps
  the Hopper-only `has_cuda_capability(9,0)`->FA3 branch for a generic
  `get_cuda_flash_attention_impl()` that also selects FA4 on Blackwell (SM 10.0).
  This is a CUDA-capability-gated path: on XPU `get_cuda_flash_attention_impl()`
  returns None and the whole block is skipped, so the agpt/moe SDPA path is
  UNAFFECTED (verified). No replay needed.


## 2026-07-27 -- 71st sync (4 commits, `725b995d3..upstream/main`, merge `e0c9c615e`)

Merged `upstream/main` into `ezpz` (merge commit `e0c9c615e`), 4 upstream commits
since the 70th sync. No conflicts. Files touched vs ezpz-relevant paths:
- `d24ae4031` Qwen 3.5 Varlen Attention (#3801) -- touches shared
  `models/common/attention.py` (+34) but ONLY the varlen/document-masking path
  (`VarlenMetadata`, `create_varlen_metadata_for_document`): adds an OPTIONAL
  `include_host_offsets` param (default False). The `ScaledDotProductAttention`
  SDPA/flash path agpt+moe use is UNTOUCHED (verified: empty diff on the SDPA
  class). No agpt/moe replay needed.
- `4c6481182` [cp] PTRR load balancer mask-from-dict (#3972) -- `distributed/
  context_parallel.py`; we use pure FSDP (no CP), no impact.
- `fd2776584` [rl] window FIFO scheduling (#3927) + `c30a80008` [rl] fix rl tests
  (#3981) -- `experiments/rl/` engine + tests. The ezpz RL overlay drives this
  engine; nice-to-have (window FIFO) when GRPO resumes, no replay needed now.
Also minor +lines in `components/loss.py`, `config/configs.py`, `trainer.py`,
`components/validate.py` (upstream plumbing; syntax-checked clean, agpt/moe build
unaffected). NOTE: components/loss.py touched here -- keep in mind for the planned
ezpz z-loss addition (rebase that onto the merged loss.py).


Tracks changes merged from `upstream/main` (pytorch/torchtitan) into the `ezpz`
branch, and any modifications required to keep `experiments/ezpz/{agpt,moe,qwen3}`
compatible.

## How to use this document

After each `git merge upstream/main`, check if the incoming commits touch:

1. **`models/llama3/`** — replay changes onto `experiments/ezpz/agpt/`
2. **`models/deepseek_v3/`** — replay changes onto `experiments/ezpz/moe/`
3. **`models/qwen3/`** — replay changes onto `experiments/ezpz/qwen3/`
4. **`models/common/`** — check if ezpz models depend on changed APIs
5. **`distributed/`** — check if ezpz trainer or parallelize files use removed/renamed APIs
6. **`trainer.py`** — check if ezpz trainer mirrors the same code path

Add an entry below with the date, upstream commits, what changed, and what
was required in ezpz.

---

## 2026-07-21 — RL cherry-pick sync (2 commits, `git cherry-pick`, NOT a full merge)

Cherry-picked 2 targeted upstream bugfixes into `experiments/rl/` (the Monarch RL
engine our `experiments/ezpz/` GRPO overlay drives) and the shared attention
component they depend on. This was **not** a `git merge upstream/main` -- our tree
is ~1692 commits ahead of `upstream/main` on the `experiments/rl` path, so a full
merge was not wanted. Instead each fix was applied with `git cherry-pick <sha>`.
Done in an isolated `git worktree` (`/tmp/rl-upstream-merge-wt`, branch
`rl-upstream-sync-3950-3937`) off `ezpz` HEAD `4c035d8af` so the live checkout
(training job 12471247) was never touched.

### Upstream commits
| Commit (upstream) | Cherry-pick sha | Title | Files | Conflict |
|-------------------|-----------------|-------|-------|----------|
| `cadbf3791` | `9d96198d4` | Patch readline-import issue which causes VLLMGenerator hang (#3950) | `experiments/rl/train.py` (+41/-8), `experiments/rl/README.md` (+6/-3) | none (clean) |
| `5059f32c5` | `6463b0050` | [spmd_types] VarlenAttention: remove hardcoded spmd_types (#3937) | `models/common/attention.py` (+11/-5) | none (clean) |

### #3950 -- readline-import / VLLMGenerator hang (directly relevant to our RL path)
vLLM nightly (via vllm-project/vllm#46718) now transitively imports `readline`
during `jit_monitor` kernel warmup through the chain
`vLLM -> tilelang -> tvm -> tvm/base.py -> import readline`. `readline` calls
`tcsetattr` on import, which touches the controlling terminal. Monarch spawns
generator procs in a **background** process group, so that terminal touch makes
the kernel send `SIGTTOU`, which **stops the generator process** -- i.e. the
VLLMGenerator hangs at spawn. The fix adds a new `_bootstrap_generator()` proc
bootstrap that, when stdin is a tty, does a proactive `readline` import warmup
with `SIGTTOU` temporarily blocked (`signal.pthread_sigmask`); the later tvm
import then skips the `tcsetattr`. `_spawn_proc_mesh` gains a required
`bootstrap` kwarg: **trainer** meshes keep `_preimport_torch`, **generator**
meshes now use `_bootstrap_generator`. README also adds `torchvision` to the
vllm install line (vllm nightly imports it during warmup). This is the Monarch
RL generator path our GRPO overlay uses, so we want it.

### #3937 -- VarlenAttention spmd_types
Removes the hardcoded `spmd.PartitionSpec("dp","tp",None)` / `("tp","dp")` on the
`varlen_attn` output and LSE; instead derives the type from `q_TNH`'s own local
type + partition spec (`spmd.get_local_type` / `get_partition_spec`), and derives
the LSE spec by swapping q's first two axes. Touches core
`models/common/attention.py` -- allowed here because the cherry-pick *is* that
core fix (a legitimate upstream sync, not an experiment edit). Only affects the
`spmd_types` spmd backend under `--debug.spmd_typechecking`; no effect on our
default runs.

### Divergence check
Both target files matched upstream's pre-patch structure on the touched hunks,
so both cherry-picks applied with zero conflicts. `train.py` had one extra
`bootstrap=_preimport_torch` call site vs upstream (single-node spawn path) that
cherry-pick left as the trainer default -- correct. `python3 -m py_compile` passes
on both files. **Not pushed** -- branch left in the worktree for review + merge
after job 12471247 finishes.

---


## 2026-07-17 — 70th sync (3 commits, `..upstream/main`, merge `412d93fd8`)

Merged 3 new upstream commits (after fast-forwarding a concurrent `origin/ezpz`
push). **One structural replay required** for the MoE sibling-experts refactor
(#3859) -- caught by `sync_smoke.sh` (moe config crashed), fixed, re-smoked green.

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `3101b42f9` | [MoE] sibling token_dispatcher + grouped_experts for composable override (#3859) | **BREAKING for ezpz/moe** -- replayed, see below. |
| `fc5a72960` | [spmd_types] FlexAttention: remove hardcoded spmd_types of `_complex_flex_attn` output (#3924) | Touches `common/decoder.py` (+2); agpt uses Decoder but no signature we call changed. agpt smoke bit-clean. |
| `fbceec07e` | fix RL ci (#3930) | CI only. |

### MoE refactor replay (#3859 -- BREAKING, fixed as the commit before this doc)
Upstream split the routed experts so communication and computation are sibling
submodules under a `local_map` region:
```
MoE
|- routed_experts (RoutedExperts -- local_map region)
|   |- inner_experts     (GroupedExperts: grouped-GEMM weights)
|   \- token_dispatcher  (dispatch/combine)
\- shared_experts
```
Previously `MoE.experts` WAS a `GroupedExperts` that owned `token_dispatcher` as
a child and did dispatch/combine in its own forward. Now: `GroupedExperts` is
just the weights (its `_experts_forward` was renamed to `forward`, and
`token_dispatcher` dropped from its Config); a new `RoutedExperts` composes
`inner_experts` + `token_dispatcher` as siblings and owns the dispatch/combine
forward. Expert FQNs moved `moe.experts.*` -> `moe.routed_experts.inner_experts.*`.

Our `ezpz/moe` mirrored the OLD flat pattern, so `moe_debugmodel` crashed with
`EzpzGroupedExperts.Config.__init__() got an unexpected keyword argument
token_dispatcher` (sync_smoke job 12470895, `3-moe_debugmodel rc=143`).
Replayed across 5 files:
- `experts.py`: `_experts_forward` -> `forward` (override + `super()` call + doc).
- `__init__.py`: `make_ezpz_experts_config` now returns
  `RoutedExperts.Config(inner_experts=EzpzGroupedExperts.Config, token_dispatcher=...)`;
  `make_ezpz_moe_config` + its caller pass `routed_experts=`; the EP=1
  dispatcher-rebuild block walks `routed_experts.{inner_experts,token_dispatcher}`.
- `model.py`: config-mutation walks `routed_experts.inner_experts.compute_backend`
  + `routed_experts.token_dispatcher`.
- `parallelize.py`: runtime `moe.routed_experts.inner_experts.parameters()`.
- `state_dict_adapter.py`: torchtitan-side expert weight FQNs
  `moe.experts.wN` -> `moe.routed_experts.inner_experts.wN` (HF-side
  `mlp.experts` naming unchanged). NOTE: upstream states no native-DCP
  back-compat by design; old ezpz/moe DCP checkpoints (if any) would need the
  same FQN remap to load -- no live MoE checkpoints exist, so no migration.
Our `compute_backend` XPU extension (for_loop vs grouped_mm) is preserved on
`inner_experts`.

### Validation -- smoke-passed (Sunspot, 2026-07-17)
`sync_smoke.sh` **VERDICT: ok** (job 12470902, post-replay): all 3 configs rc=0
-- `agpt_debugmodel` (loss 10.84->10.67), `agpt_debugmodel @ TP=2`, and
`moe_debugmodel` (now rc=0, was rc=143 pre-replay). Config-build verified:
`moe_debugmodel()` constructs the `RoutedExperts(inner_experts + token_dispatcher)`
hierarchy. agpt (all current production) was unaffected throughout.

## 2026-07-16 — 69th sync (9 commits, `..upstream/main`, merge `8c92de86b`)

Merged `upstream/main` into `ezpz` as `8c92de86b` (after fast-forwarding a
concurrent `origin/ezpz` push `36fdfe2b1`). **One replay/fix required** for the
`Linear` move (below); no `agpt/`<-`llama3/` or `moe/`<-`deepseek_v3/` content
replay (neither model dir changed upstream).

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `659a0d2ce` | [common] Move Linear + ScaledBiasRowwiseLinear into common/linear.py (#3923) | **BREAKING for us** -- see fix below. Deletes `Linear` from `common/nn_modules.py`. |
| `fec3e196a` | Support remote fsspec checkpoint paths (gs://) (#3887) | New `tools/filesystem.py`; no ezpz callsite. |
| `ec8c90691` | [gpt_oss] Build flex masks via shared decoder helper (#3814) | Touches `models/common/decoder.py` (agpt uses Decoder), but centralizes gpt_oss mask-building into an existing helper; upstream-verified bit-identical, no signature agpt calls changed. |
| `bee12f1dd` | Add local install command to README (#3902) | docs only. |
| `fd16c70ac` | [CI] Fix lychee error (#3917) | CI only. |
| `e622688af` | [rl] Revert generator init race condition fix (#3809) (#3871) | experiments/rl; ezpz/rl unaffected. |
| `ea3562e70` | batch invariant configs max off-policy=0 (#3910) | rl configs; unaffected. |
| `491596e86` | [qwen3.5] fix DTensor TP vision position caches (#3899) | qwen3.5 only. |
| `6ad8c3d30` | Fix dataloader restarting on second resume (#3908) | core dataloader; mildly relevant to our afterany-resume pattern (positive). |

### Linear-move fix (#3923 -- BREAKING, fixed as `2148074cb`)
The PR moves `Linear` + `ScaledBiasRowwiseLinear` OUT of
`models/common/nn_modules.py` INTO a new `models/common/linear.py` (nn_modules
loses 18 lines; `common/__init__.py` re-exports from the new module). Our ezpz
models import the **deep path** `common.nn_modules`, not the package root, so the
re-export does NOT save us -- both would raise `ImportError: cannot import name
Linear`:
- `agpt/__init__.py:108`: `from ...common.nn_modules import Linear`
  -> `from ...common.linear import Linear`.
- `moe/model.py:22`: `from ...common.nn_modules import Linear, RMSNorm`
  -> split: `Linear` from `common.linear`, `RMSNorm` stays in `common.nn_modules`
  (RMSNorm was NOT moved).

### Validation -- smoke-passed (Sunspot, 2026-07-16)
`sync_smoke.sh`, **VERDICT: ok** (job 12470795, post-merge+fix), all 3 configs
rc=0: `agpt_debugmodel` (loss 10.84->10.67), `agpt_debugmodel @ TP=2`
(10.84->10.66, matches TP=1), `moe_debugmodel` (12.91->12.37). Import smoke:
agpt + moe registries import clean. This sync landed right after the full-mix 8N
SFT completed (epoch 1.0, checkpoint-8672).

## 2026-07-12 — 68th sync (2 commits, `4b041be61..upstream/main`)

Merged as `3d277c141` directly on `ezpz`. **No replays required** -- post-merge
`git diff -- experiments/ezpz/agpt/ experiments/ezpz/moe/` is EMPTY. Clean
automatic merge, **zero conflicts**.

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `51c197c86` | Unify CosSinRoPE and ComplexRoPE YaRN computation (#3787) | Touches `models/common/rope.py` (which ezpz/agpt imports: CosSinRoPE/ComplexRoPE/RoPE.Config). **Numerically neutral for us** -- see analysis below. |
| `0d7f4ab33` | [ci][models] block qwen3.5 spmd_types, fix dsv3 compile (#3901) | Touches `models/common/token_dispatcher.py` + `models/deepseek_v3/model.py`. ezpz/moe imports token_dispatcher but the changes are a qwen3.5 CI block + a dsv3 compile fix; no API our moe uses changed. |

### RoPE change analysis (numerics-sensitive -- checked carefully)
PR #3787 (a) removes the `mscale` field from `RoPE.Config`, (b) swaps
`CosSinRoPE` `beta_fast`/`beta_slow` to the YaRN-paper convention, and (c) makes
`CosSinRoPE` a pure rotation (GPT-OSS folds mscale into its softmax_scale). Our
production agpt runs use the `_real` (cos_sin) RoPE -- the class this PR
modifies -- so this needed verification, but it is safe:
- agpt rope defaults to **`scaling="none"`** (agpt/__init__.py:342), so it never
  enters the modified YaRN branch. The beta_fast/beta_slow + YaRN math changes
  are irrelevant to our runs.
- agpt **never sets `mscale`** (grep clean), so the removed `RoPE.Config.mscale`
  field does not break `_set_rope_backend`'s `fields()` copy or construction.
- ezpz/moe's `mscale` is on its **`Attention.Config`** (folded into
  `softmax_scale` in moe/model.py:110), NOT on `RoPE.Config` -- this already
  matches the pattern the PR moves toward; unaffected.

### Validation -- smoke-passed (Sunspot, 2026-07-12)
`sync_smoke.sh`, **VERDICT: ok** (job 12470359, post-merge), all 3 configs rc=0,
`IMPORT_OK`, and losses **bit-identical to the 64th-67th syncs** (seed=42),
confirming the RoPE refactor changed nothing on our path:

| Config | step 1 -> step 2 loss |
|--------|-----------------------|
| ezpz.agpt / agpt_debugmodel (TP=1) | 10.83863 -> 10.67256 |
| ezpz.agpt / agpt_debugmodel (TP=2) | 10.83968 -> 10.66184 |
| ezpz.moe / moe_debugmodel | 12.90956 -> 12.36751 |

(A first smoke submission accidentally ran on pre-merge code; 12470359 is the
post-merge run.) Landed to `origin/ezpz` after VERDICT: ok.

---

## 2026-07-10 — 67th sync (1 commit, `4b041be61`)

Direct merge on `ezpz` (single trivial commit, no worktree). **No replays
required** -- no `models/llama3/`, `models/deepseek_v3/`, or `models/qwen3/`
changes; agpt/moe diff empty. Clean automatic merge, **zero conflicts**.

### Upstream commit
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `4b041be61` | [rl] Remove RL H100 CI to A10G and drop oversized sample before packing (#3855) | None. Entirely `experiments/rl/` (upstream's RL experiment, which we don't run) + CI YAML: moves the RL loss-guard to A10G, deletes the H100 workflow, and adds an oversized-sample drop in `rl/components/batcher.py`. |

### Content note (adjacent to our SFT work, but different code path)
The substantive change is *"drop samples longer than seq_len before packing"* in
upstream's `rl/components/batcher.py` -- same class of issue as our recent SFT
packing work, but that batcher is upstream's RL path, not our `ezpz/rl` SFT
(TRL `SFTTrainer` packing, where we already filter empty rows pre-interleave).
No action; no shared code.

### Validation
Merge-only, no files on the agpt/moe/qwen3 or core paths -> no smoke required
(nothing our runs touch changed). Pushed to `origin/ezpz`.

---

## 2026-07-07 — 66th sync (4 commits, `533f604fe..upstream/main`)

Merged as `5dee427fc` in worktree `.worktrees/ezpz-66th-sync`. **No replays
required** -- no `models/llama3/`, `models/deepseek_v3/`, or `models/qwen3/`
changes; agpt/moe diff empty. Clean automatic merge, **zero conflicts**.

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `31948fb27` | Enable SFT for HF Transformer backed trainer (#3243) | None. `transformers_modeling_backend/` (HF-backed models; we do not use it). |
| `1d2d58c00` | Support Helion RoPE override for ComplexRoPE (#3767) | None. `overrides/helion_rope.py` -- ezpz agpt uses its own RoPE, not the Helion override. |
| `7cdf0aa9f` | Fix Helion RoPE fake strides (#3862) | None. Helion override. |
| `013cd8be7` | [graph_trainer] fix red CI (#3872) | None. graph_trainer + tests. |

### One landmine noted (does NOT affect the smoke or our runs)
`distributed/deepep/hybridep.py` changed its base class
`OpaqueBase -> CustomClassBase` (`torch._library.opaque_object`, a torch-side
rename for a NEWER torch). **Our venv torch (2.13-era) has only `OpaqueBase`;
`CustomClassBase` does not exist** (`ImportError` confirmed). ezpz `moe/`
does import `HybridEPTokenDispatcher`, BUT the `hybridep` *module* import is
lazy everywhere (all `from ...deepep import hybridep` are inside methods, fired
only when `comm_backend=hybridep` is actually used). `import ezpz.moe` does NOT
load `hybridep.py`, so standard/EP MoE + the moe smoke are unaffected.
**Caveat for later:** if we ever run `comm_backend=hybridep` on this torch, the
post-66th `hybridep.py` will `ImportError` on `CustomClassBase` -- that path
needs a newer torch (or a local shim) before use. We do not run it today.

### Validation -- smoke-passed (Sunspot, 2026-07-07)
`sync_smoke.sh`, **VERDICT: ok** (job 12470255), all 3 configs rc=0:

| Config | rc | step-1 -> step-2 loss |
|--------|----|-----------------------|
| ezpz.agpt / agpt_debugmodel (TP=1) | 0 | 10.839 -> 10.673 |
| ezpz.agpt / agpt_debugmodel (TP=2) | 0 | 10.840 -> 10.662 |
| ezpz.moe / moe_debugmodel | 0 | 12.910 -> 12.368 |

`IMPORT_OK` (confirms the hybridep `CustomClassBase` rename does NOT break
`import ezpz.moe` -- the module import is lazy); losses bit-identical to the
64th/65th syncs (seed=42), so the merge changed nothing on the agpt/moe path.
Landed to `origin/ezpz` after VERDICT: ok.

---

## 2026-07-07 — 65th sync (9 commits, `77444f3d3..upstream/main`)

Merged as `ec01f510c` in worktree `.worktrees/ezpz-65th-sync`. **No replays
required** -- nothing touches `models/llama3/`, `models/deepseek_v3/`, or
`models/qwen3/`. Post-merge `git diff HEAD~1 HEAD -- experiments/ezpz/agpt/
experiments/ezpz/moe/` is EMPTY. Clean automatic merge, **zero conflicts**.

Theme: mostly upstream RL-experiment (`experiments/rl/`, which we don't run) +
a new **crash-on-invalid-loss** guard.

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `99a587f4d` | Use HostMesh.spawn's bootstrap_command to setup env vars (#3851) | None. RL/Monarch. |
| `6164a75a0` | remove full_dtensor features/models tests (#3879) | None. tests/. |
| `da3be38c1` | Avoid per-microbatch D2H caused by isfinite (#3873) | None (upstream `Trainer`; ezpz overrides `train()`). |
| `957bf3895` | Controller sends request to generator rank0 when applicable (#3870) | None. RL. |
| `25c9530c1` | [spmd_types] fix dsv3 ep + chunk loss typecheck (#3866) | None (spmd_types-guarded). |
| `d04f7b928` | [rl] Add trainer entropy metric (#3848) | None (adds optional `return_entropy` kwarg to `compute_logprobs`; additive/back-compat). |
| `badf21a13` | [rl] update bitwise identity doc with perf numbers (#3854) | None. docs. |
| `828ab9c61` | [rl] use checkpoint utils to avoid silent buffer-dtype downcast (#3861) | None. RL. |
| `90a542ac2` | Crash on invalid loss (infinite or nan) (#3863) | None directly (upstream `Trainer.train()`); see note. |

### Shared files changed (none break ezpz)
- `components/loss.py` (+40): (a) `spmd_types`-guarded `assert_type` calls
  (no-op on our default backend); (b) an **additive** `return_entropy=False`
  kwarg on `compute_logprobs` -- back-compatible, ezpz callers unaffected.
- `models/common/token_dispatcher.py` (+2/-1): extra `spmd.is_type_checking()`
  guard on an already-`spmd_types`-gated branch -- no-op on our backend
  (ezpz `moe/token_dispatcher.py` imports this; safe).
- `torchtitan/trainer.py` (+11): the invalid-loss crash lands in **upstream's**
  `Trainer.train()`. ezpz's `FaultTolerantTrainer` **overrides `train()`**
  (`trainer.py:787`) and already has its own `math.isfinite` NaN handling (the
  `nan_abort_consecutive` guard added 2026-07-06, `trainer.py:870`), so it does
  NOT inherit upstream's new check and there is no conflict. Our approach
  (abort after N *consecutive* non-finite losses, opt-in) is intentionally
  softer than upstream's (crash on the first) -- keep it.

### Validation -- smoke-passed (Sunspot, 2026-07-07)
`sync_smoke.sh` from the sync worktree, **VERDICT: ok** (job 12470143), all 3
configs rc=0:

| Config | rc | step-1 -> step-2 loss |
|--------|----|-----------------------|
| ezpz.agpt / agpt_debugmodel (TP=1) | 0 | 10.839 -> 10.673 |
| ezpz.agpt / agpt_debugmodel (TP=2) | 0 | 10.840 -> 10.662 |
| ezpz.moe / moe_debugmodel | 0 | 12.910 -> 12.368 |

`IMPORT_OK`; losses are **bit-identical to the 64th sync** (seed=42
deterministic) -- confirming the merge changed nothing on the agpt/moe path.
Landed to `origin/ezpz` after VERDICT: ok. (Worktree needs `.venv` +
`assets/hf/` symlinked from the main checkout before smoking -- both gitignored;
done upfront this time, no false-starts.)

---

## 2026-07-06 — 64th sync (6 commits, `952427842..upstream/main`)

Merged as `01e575116` in worktree `.worktrees/ezpz-64th-sync`. **No replays
required** — nothing touches `models/llama3/`, `models/deepseek_v3/`,
`models/qwen3/`, `models/common/`, `distributed/`, or core `trainer.py`.
Post-merge `git diff 4e4f75666 HEAD -- experiments/ezpz/agpt/
experiments/ezpz/moe/` is EMPTY (our model code untouched). Clean automatic
merge, **zero conflicts** (disjoint file sets — the whole sync is confined to
`experiments/graph_trainer/` plus two loss test assets).

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `77444f3d3` | Fix loss comparison failure because of pytorch triton version upgrade (#3858) | None (updates `tests/assets/losses/{llama3,qwen3_moe}_cuda.txt` reference numbers only). |
| `11f8dd125` | [graph_trainer][aot_fx_trace][graph_pp] Add multiplexed graph coverage and DualPipeV validation (#3090) | None. `experiments/graph_trainer/` — we don't use it. |
| `21e795494` | [graph_trainer][aot_fx_trace][graph_pp] Add GraphPP runner integration (#3089) | None. graph_trainer. |
| `0ea4b78c7` | [graph_trainer][aot_fx_trace][graph_pp] Add FSDP collective splitting (#3088) | None. graph_trainer. |
| `ae1f88f2f` | [graph_trainer][aot_fx_trace][graph_pp] Add dI/dW backward splitting (#2727) | None. graph_trainer. |
| `e8adc7904` | [graph_trainer][aot_fx_trace][graph_pp] Add stage graph partitioning (#2726) | None. graph_trainer. |

### Shared files changed (none affect our DTensor-backend agpt/moe)
- `tests/assets/losses/llama3_cuda.txt`, `tests/assets/losses/qwen3_moe_cuda.txt`:
  reference-loss numbers bumped for the upstream triton version upgrade
  (CUDA-only test fixtures; not exercised on our XPU path).
- Everything else is new/modified files under `experiments/graph_trainer/`
  (GraphPP: `graph_pp/`, `fsdp_patterns.py`, `fsdp_passes.py`, tests) — an
  experiment we don't run; the `llama3/`/`deepseek_v3/`/`qwen3/` files touched
  are graph_trainer's OWN per-model copies, NOT the core models, so no replay
  to `agpt/`/`moe/`.

### Validation -- smoke-passed (Sunspot, 2026-07-06)
`scripts/sync_smoke.sh` from the sync worktree (single node, import probe +
2 deterministic steps per config). **VERDICT: ok** (job 12470095):

| Config | rc | step-1 -> step-2 loss |
|--------|----|-----------------------|
| ezpz.agpt / agpt_debugmodel (TP=1) | 0 | 10.839 -> 10.673 |
| ezpz.agpt / agpt_debugmodel (TP=2) | 0 | 10.840 -> 10.662 |
| ezpz.moe / moe_debugmodel | 0 | 12.910 -> 12.368 |

`IMPORT_OK` (all ezpz modules import against the merged tree); all 3 configs
train, loss descends, TP=1/TP=2 match at step 1 (TP-invariant).

**The smoke earned its keep:** it caught a real, pre-existing bug UNRELATED to
the merge -- the NaN-abort guard (`a6682a4aa`) read
`config.training.nan_abort_consecutive` but the field lives on the top-level
trainer `Config`, so `trainer.train()` raised `AttributeError` on EVERY
agpt/moe run (SFT via `train_sft.py` was unaffected, so it went unnoticed).
Fixed in `0063c4f31` (read `config.nan_abort_consecutive`); this sync branch
merges that fix, then re-smoked green.

Landed to `origin/ezpz` after VERDICT: ok. Worktree symlink note: a fresh
worktree lacks `.venv` and `assets/hf/gemma-7b/` (both gitignored) -- symlink
them from the main checkout before smoking (2 false-start jobs, 12470092/94,
were missing-venv then missing-tokenizer, not code issues).

---

## 2026-06-30 — 63rd sync (13 commits, `390ea37cc..upstream/main`)

Merged as `11356e218` in worktree `.worktrees/ezpz-63rd-sync`. **No replays
required** — nothing touches `models/llama3/` or `models/deepseek_v3/`, so
`agpt/` and `moe/` need no replay. Post-merge `git diff 006643ca8 HEAD --
experiments/ezpz/agpt/ experiments/ezpz/moe/` is EMPTY (our model code
untouched).

### One merge conflict (RL, resolved)
`experiments/rl/actors/generator.py`: our HEAD only dropped a TODO comment;
upstream wrapped the `ts.get_state_dict` call in a `spmd_types` if/else
(new `_get_spmd_state_dict` path). Took upstream — its `else` branch preserves
our exact call, so upstream is a strict superset. RL code, not on any path we
run.

### Upstream commits
| Commit | Title | ezpz impact |
|--------|-------|-------------|
| `952427842` | [spmd_types] FLUX enablement (#3823) | None (flux/ + spmd_types-guarded loss.py). |
| `d9ebce1bd` | Pin MONARCH_ACTOR_QUEUE_DISPATCH to 0 (#3832) | None. RL. |
| `0052a3870` | Set drop_zero_std_reward_groups=False for debug configs (#3802) | None. RL. |
| `9e4a8512b` | [rl] fix the breakable cudagraph env var (#3829) | None. RL. |
| `02f00eec3` | [RL] spmd_types: fix trainer logprob grad, generator TP all-reduce, FusedSwiGLU sync (#3827) | None (spmd_types + RL). |
| `a06d4e757` | Revert "[RL] spmd_types: fix trainer logprob gradient..." (#3826) | None. RL. |
| `5aefc0229` | [RL] spmd_types: fix trainer logprob gradient... (#3822) | None. RL. |
| `c2a3293fb` | [rl] Remove buffer from weight sync dtype conversion (#3825) | None. RL. |
| `3e819667f` | [rl] Enable batch-invariant using FSDP mixed precision (#2932) | None. RL. |
| `ac240f926` | Fix transformers_modeling_backend for pretrained dense models (#3772) | None (eval-backend path we don't use in training). |
| `0f5dfc1e9` | [rl] add perf run config (#3778) | None. RL. |
| `756213e15` | Upgrade DeepEP to DeepEP v2 APIs, cudagraphable (#3808) | **Touches `distributed/deepep/` + `models/common/token_dispatcher.py`, which ezpz `moe/token_dispatcher.py` imports.** The one change worth smoking on moe. |
| `0e2565100` | Fix RL spmd_types generator weight sync (#3804) | None. RL. |

### Shared files changed (none break our DTensor-backend agpt/moe)
- `components/loss.py` (+23): all under `spmd.no_typecheck()` /
  `get_spmd_backend()=="spmd_types"` guards — no-op on our default backend.
- `distributed/deepep/*` + `models/common/token_dispatcher.py` (+690): DeepEP
  v2 upgrade — the moe smoke exercises this.
- `models/{flux,gpt_oss,qwen3}/`: other families, not run here.

### Validation — smoke-passed (Sunspot, 2026-07-01)
Both 2N smokes run from the sync worktree so `$PBS_O_WORKDIR` uses the merged
code. Landed to `origin/ezpz` as `cf99e127e` after these passed.

- **agpt 2B (job 12469960): PASS.** Clean 10-step train, final loss 8.35,
  0 NaN — the regression check is green (agpt was untouched by the merge, and
  it still trains).
- **moe debugmodel (job 12469961): DeepEP-v2 path exercised OK.** Built the
  mesh + MoE model + expert backend (past the token-dispatcher code the merge
  changed), logged the expected pre-existing XPU note `torch._grouped_mm
  requires SM90+ CUDA; falling back to for_loop expert backend`, then OOM'd
  downstream on a compute kernel (`RuntimeError: level_zero backend failed
  with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)`). That is a **known XPU
  resource limit at debugmodel's default 2N settings, NOT a merge regression**
  — the changed DeepEP-v2 dispatcher ran without error before the OOM.
- **Conclusion: merge is safe.** agpt trains clean; the one ezpz-relevant
  upstream change (DeepEP v2) runs. Merge landed.
- Note: running jobs from a git worktree needs `.venv`, `.venv.tar.gz`, and
  `assets/hf` symlinked in (worktrees carry only tracked files) — this cost a
  few false-start smokes (missing tokenizer, missing venv) before the real
  validation. Config `ImportError: Cannot import config_registry` is a generic
  mask; the real cause was the missing tokenizer path.

## 2026-06-28 — 62nd sync (3 commits, `0e886617e..upstream/main`)

Merged clean (no conflicts) as `fc4e1ae84` in worktree `ezpz-62nd-sync`.
**No replays required.** All 3 commits touch only `experiments/rl/` (the
GRPO/RL experiment), which ezpz does not import from; our entire model /
parallelize / config / trainer surface is byte-identical pre- and
post-merge (`git diff 0cacad95d HEAD -- experiments/ezpz/ config/ models/
distributed/` is empty).

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `390ea37cc` | [rl] Overlap trainer->generator weight sync with next training step (#3810) | None. `experiments/rl/` only. |
| `ce4f4cc4d` | Enable chunked loss for Search R1 (#3813) | None. `experiments/rl/examples/search_r1/` only. |
| `abaf11c5a` | [rl] Fix generator initialization race condition (#3809) | None. `experiments/rl/` only. |

### Validation

Import probe (the sync_smoke phase-1 surface: agpt/moe parallelize +
config_registry + activation_checkpoint + trainer) confirmed unchanged --
no symbol-table diff to check. Skipped the distributed train smoke: the
merge changes zero bytes of any code path the smoke exercises, so it would
only re-confirm the 61st-sync baseline. RL-only sync, lowest-risk class.

---

## 2026-06-27 — 61st sync (7 commits, `0b083d3ee..upstream/main`)

Merged clean (no conflicts) as `5245d470e` in worktree
`ezpz-61st-sync`. **One replay required** (`600e79f63`): the #3779
`ChunkedCELoss -> ChunkedLossWrapper` rename. (My first-pass "no replays"
read was WRONG -- the runtime smoke caught it as `import_failed`; an audit
grep with a bad glob had hidden the two ezpz usages. The smoke gate
working as intended.)

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `0e886617e` | Fix weight-tying corrupting lm_head.weight in HF checkpoint (#3764) | **Relevant to eval, benign.** Touches `llama3/state_dict_adapter.py` (which agpt imports as `Llama3StateDictAdapter` for DCP->HF convert) + `distributed/utils.py`. The fix corrects a real safetensors corruption on tied embeddings; agpt uses the adapter unchanged (symbol intact, import OK). Improves eval/convert correctness, no replay. |
| `3c9940675` | Fix fused qkv load weights + init when FSDP > n_kv_heads (#3807) | **No-op for ezpz.** Only the `FusedQKVLinear` path in `common/attention.py`/`config_utils.py`. agpt keeps `fuse_qkv=False` (4 callsites), so it never constructs FusedQKV. SDPA forward unchanged. No replay. |
| `9530a874d` | [rl] grpo chunked loss (#3779) | **REPLAY (`600e79f63`).** Renames `ChunkedCELoss` -> `ChunkedLossWrapper` in `components/loss.py` (no back-compat alias). ezpz uses it in TWO files: `agpt/config_registry.py` (import + agpt_{2b,20b,80b}_chunkedce builders) and `trainer.py` (import + `isinstance(loss_fn, ...)` lm_head-plumbing gate). Replayed the rename; API-compatible (`.Config(num_chunks=8)`, `set_lm_head`, `_skip_lm_head` all unchanged). moe imports `Decoder`/`TransformerBlock` from `common/decoder.py`, fine. |
| `c8abb170a` | expand model integration tests to full_dtensor, spmd_types backends (#3740) | None -- CI test matrix only. |
| `fcbcb6d53` | Enable RL spmd backend selection (#3803) | None -- `distributed/utils.py` spmd-backend knob + experiments/{rl,forge,graph_trainer,torchft}; ezpz uses spmd_backend=default. |
| `2e962a153` | [rl] cudagraph capture size + batched-tokens knobs (#3806) | None -- experiments/rl only. |
| `574502c80` | Add DPRequestRouter, use in generator (#3768) | None -- experiments/rl generator only. |

### Replays required (3 -- all spmd_types-series fallout)

The runtime smoke caught these one at a time (an import probe alone misses
runtime attribute access; my first-pass static audit also missed them --
grep glob bug). All three are plumbing renames/API shifts with **zero
numerical effect** (final losses match the 60th-sync baseline exactly):

1. **`600e79f63`** -- `ChunkedCELoss -> ChunkedLossWrapper` (#3779), no
   back-compat alias. ezpz used it in `agpt/config_registry.py`
   (agpt_{2b,20b,80b}_chunkedce) + `trainer.py` (isinstance gate).
   API-compatible (`.Config(num_chunks=8)`, `set_lm_head`).
2. **`5701faef8`** -- `dist_utils.get_train_context -> get_spmd_context`
   (+ `spmd_typechecking` kwarg). ezpz `trainer.py` train_context build.
   Mirrored upstream; inert at our `spmd_backend=default`.
3. **`3cf8c9343`** -- upstream `set_pg_timeouts` switched from
   `distributed_c10d._set_pg_timeout` to `torch.distributed.set_timeout`,
   which our **torch 2.13 does not have**. The ezpz
   `_set_pg_timeouts_xpu_aware` shim no longer delegates to the upstream
   helper; it inlines the pre-sync `_set_pg_timeout` path (present in 2.13)
   before its XCCL patch. (Not an ezpz-rename -- a torch-version skew the
   sync introduced; scanned all ezpz `torch.distributed.*` calls, this was
   the only 2.13-missing one.)

### Verification

- Clean merge, no conflicts (`5245d470e`, worktree `ezpz-61st-sync`).
- **Runtime smoke PASSED** (`sync_smoke.sh`, job 12469757, own select=1)
  -> `VERDICT: ok` after the 3 replays:
  - `agpt_debugmodel` TP=1 rc=0 (loss -> 10.673)
  - `agpt_debugmodel` **TP=2** rc=0 (loss -> 10.662, mem halved)
  - `moe_debugmodel` rc=0 (loss -> 12.368)
  All three match the 60th-sync baseline exactly -> the replays are pure
  plumbing, no numerical change. (Smokes 12469753/755/756 failed on the 3
  issues above before the fixes -- the gate working as intended.)

---

## 2026-06-26 — 60th sync (23 commits, `daa9d7453..upstream/main`)

Merged clean (no conflicts) as `0b083d3ee` in worktree
`ezpz-60th-sync`. **No code replays required**, but this sync adds a
**new pip dependency**: `spmd_types==0.2.1`. The `[spmd_types]` commit
series adds a hard top-level `import spmd_types as spmd` to
`common/attention.py`, `common/moe.py`, and ~20 other core files that
ezpz agpt/moe import. The module is a pure-Python wheel but declares
`torch>=2.10`, so it was installed `--no-deps --no-cache` to protect the
XPU torch build (verified torch still `2.13.0.dev...+xpu`, untouched).

All the new spmd-typing logic is gated behind
`get_spmd_backend() == "spmd_types"` (default is `"default"`), so it is a
**functional no-op for ezpz** -- we just need the module importable so
the hard imports resolve. agpt subclasses `ScaledDotProductAttention`
(forward signature **unchanged** by this merge -- the new
`@spmd.local_map` decorator landed on `VarlenAttention.forward`, which
agpt does not use); moe imports `MoE`/`GroupedExperts`/
`TokenChoiceTopKRouter`/token_dispatcher, whose new spmd typecheck blocks
are all `spmd_backend`-gated. Import smoke (login node, merged code +
installed dep): agpt, common.attention, ezpz.moe all import OK.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `0a4aa4542` | [spmd_types] llama3 enablement (#3763) | **Dep + no-op.** Adds `import spmd_types` to `common/attention.py` + `common/rope.py` and `@spmd.local_map` on `VarlenAttention.forward`. agpt subclasses `ScaledDotProductAttention` (untouched); not the varlen path. Gated by `spmd_backend`. No replay. |
| `9b91827ab` | [spmd_types] qwen3 enablement (#3655) | Same surface (`common/attention.py` + `rope.py`). ezpz has no live qwen3 fork. No replay. |
| `622c1acaa` | [spmd_types] dsv3 enablement (#3673) | `deepseek_v3/{model,parallelize,sharding}.py`. moe replays from dsv3 but the changes are spmd-typecheck annotations gated by `spmd_backend`; inert at `default`. No replay. |
| `7144431d6` | [spmd_types] GPT-OSS enablement (#3690) | `gpt_oss/` only; ezpz has no gpt_oss fork. None. |
| `565cb810c` | [spmd_types] fix MoE sequence-sharded combine (#3664) | `common/moe.py` + `moe_sharding.py`. ezpz/moe uses `sp_size=1` so the SP-combine path is never live (same as the 54th-sync MoE SP fix). Inert. No replay. |
| `b052f36fe` | [spmd_types] MoE sparse mesh transitions (#3654) | `common/moe.py` + `token_dispatcher.py`: adds `maybe_set_sparse_mesh()` context (no-op unless spmd active). moe imports through it; inert at `default`. No replay. |
| `fbf79bcc5` | [spmd_types] helion rope & fused_swiglu rules (#3741) | `overrides/{helion_rope,fused_swiglu}.py` typecheck rules. ezpz uses neither override. None. |
| `c86821ecd` | use funcol for custom LP autograd (#3793) | `distributed/` LP autograd; ezpz doesn't use loss-parallel custom autograd. None. |
| `40f1a553b` | [graph_trainer] EP overlap scheduling pass (#3328) | `common/token_dispatcher.py` + `experiments/graph_trainer/`. moe imports token_dispatcher; the change is graph-trainer scheduling, inert outside graph_trainer. No replay. |
| `1c0fde2b6` | [graph_trainer] graph EP chunking pass (#3325) | `experiments/graph_trainer/` only. None. |
| `616182011` | [graph_trainer] EP overlap eager chunking scaffolding (#3363) | graph_trainer only. None. |
| `a37b9f98d` | [graph_trainer] marked symbolic input dims in tracing (#3362) | `common/rope.py` symbolic-dim hooks; gated/tracing-only, agpt rope path unchanged at runtime. No replay. |
| `f7a8e22e3` | [graph_trainer] Fix failing CI tests (#3791) | CI/graph_trainer only. None. |
| `966983a73` | [rl] Async RL loop (#3642) | `experiments/rl/` (upstream Monarch path). ezpz has its own XPU rl port; upstream rl flows in but isn't on our path. None. |
| `fcde6db8e` | Add DP fan-in to generator + DP routing (#3765) | upstream rl generator. None for ezpz. |
| `baa6a6446` | [rl] Fix RL load weights: fused qkv load hooks bypassed (#3794) | upstream rl. None. |
| `b67239bc9` | [rl] annotate varlen Attention cudagraph capability (#3776) | upstream rl + varlen; ezpz doesn't use the rl varlen path. None. |
| `3e477ead0` | [rl] Fix model max seq length / batcher check (#3796) | upstream rl. None. |
| `7c951af4f` | [rl] vllm All-reduce patch in generator (#3759) | upstream rl/vllm. None (ezpz rl uses its own TRL vllm-serve path). |
| `457e55d2b` | keep all_to_all_single for compiled token_dispatcher (#3797) | `common/token_dispatcher.py`. moe imports it; restores `all_to_all_single` on the compiled path (mirrors our own `82100fd67` SAC save-list intent). Benign/beneficial. No replay. |
| `2ce277326` | [flex attention] pass score_mod to flex_attn (#3789) | `common/attention.py` FlexAttention. agpt's `SoftcappedFlexAttention` subclasses FlexAttention + uses score_mod -- **verify in smoke** that the score_mod plumbing change is compatible (XPU has no flex backend, so the live agpt path is SDPA; flex is debug-only). No replay expected. |
| `16de1d625` | float8: enable on ROCm gfx942+ (#3760) | `quantization/float8`. ezpz XPU doesn't use float8. None. |
| `1dbdbc672` | Skip torchcomms install in feature CI (#3792) | CI only. None. |

### Verification

- Clean merge, no conflicts (`0b083d3ee`, worktree `ezpz-60th-sync`).
- `spmd_types==0.2.1` installed `--no-deps --no-cache`; torch unchanged
  (`2.13.0.dev20260519+xpu`, `__init__.py` mtime pre-merge).
- Import smoke (login node, merged code): agpt, common.attention,
  ezpz.moe all import OK.
- **Runtime smoke PASSED** (`sync_smoke.sh`, job 12469667, own select=1)
  -> `VERDICT: ok`. All 3 default configs trained 2 deterministic steps
  clean:
  - `agpt_debugmodel` TP=1 rc=0 (loss 10.839 -> 10.673) -- identical to
    the 59th-sync baseline, so the merge is numerically consistent.
  - `agpt_debugmodel` **TP=2** rc=0 (loss 10.839 -> 10.662, mem halved
    to 13.4%) -- confirms the `[spmd_types]` attention/parallelize
    refactor is safe on the ezpz path under TP>1 (`spmd_backend=default`,
    typechecking off), the surface the 57th sync regressed at.
  - `moe_debugmodel` rc=0 (loss 12.910 -> 12.368).
  - First attempt (12469660) hit the known blendcorpus cold-cache
    build-then-load race at TP=2 (`EOFError` in `_build_index_mappings`)
    -- NOT a sync issue (TP=2 cleared the entire spmd/parallelize path
    and only tripped in dataloader init); the cold build left the cache
    warm and 12469667 passed. (Smoke ran from worktree `ezpz-60th-sync`
    with `.venv`/`.venv.tar.gz`/`assets/hf` symlinked from the main
    checkout.)

---

## 2026-06-25 — 59th sync (10 commits, `395833a46..upstream/main`)

Merged clean (no conflicts) as `daa9d7453`. **No code replays required**;
the shared `common/` + `protocols/` changes flow into ezpz agpt/moe
automatically. Config-build smoke passed: `agpt_2b`, `agpt_2b_real`,
`agpt_80b`, `moe_10b_2b`, `moe_10b_2b_sdpa` all build through the merged
paths; both ezpz models import.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `3396a4b37` | Enable Fused qkv by default... (#3714) | **Auto via common/.** Flips llama3's `fuse_qkv` default False->True and adds `_fused_qkv_param_init` + a contiguous/`local_map`-wrapped `FusedQKVLinear.forward` in `common/attention.py` + `common/config_utils.py`. ezpz/agpt keeps its OWN `fuse_qkv=False` default (`agpt/__init__.py`), so the 2B/80B production chains are unchanged -- **zero checkpoint risk**. Attention forward sig unchanged (q_BLNH/k_BLNH/v_BLNH contract intact). moe uses MLA, unaffected. No replay. |
| `b3213ef8c` | Fix LoRA freezing for non-linear modules (#3456) | **Protocol change, benign for ezpz.** `ModelConfigConverter.convert()` now returns `Module.Config` (was `None`); `ModelSpec.traverse()` gains `recurse=`. ezpz/agpt has no converters. ezpz/moe calls `q.build().convert(config)` for side-effect (ignores return) at `moe/__init__.py:1188` -- still works because the Float8/quant converters mutate in place. LATENT GAP: if a converter ever returns a *replacement* config, moe would drop it; pre-existing pattern, not broken by this merge. moe quant config builds OK. No replay; optional hardening noted. |
| `73b64151e` | Disable Varlen + PP support (#3777) | **No-op for ezpz.** Adds a `ValueError` in `common/decoder.py` if PP>1 AND VarlenAttention. No ezpz config combines varlen+PP (agpt has a `debugmodel_varlen_attn` flavor but never with PP). No replay. |
| `7083a8055` | [spmd] normalize partial->replicate on size-1 mesh axes (#3762) | **Free fix for ezpz/moe.** `protocols/sharding.py` `resolve_placements` now normalizes `Partial` (not just `Shard`) to `Replicate` on size-1 axes -- fixes the MoE routed-expert `Partial(sum)` mismatch at `dp_shard=1`. ezpz/moe benefits automatically. No replay. |
| `7e7a234cd` | scaled bias rowwise linear (#3781) | None -- `quantization/{float8,mx}.py` rowwise path; ezpz doesn't use it. |
| `854898a36` | [graph_trainer] Fix DSv3 bucketing order... (#3770) | None -- `experiments/graph_trainer/` only. |
| `e20fe8a41` | [minAsyncMoE] Fix active swiglu int32 overflow (#3769) | None -- `distributed/minimal_async_ep/kernels.py`; ezpz/moe doesn't use minAsyncMoE. |
| `f713a0254` | [minAsyncMoE] Make Triton metadata contiguous (#3771) | None -- same minAsyncMoE kernels path. |
| `4054e01c4` | [Flux] Use CI local dataset for Flux validation (#3715) | None -- flux only. |
| `d4f3687cc` | Disable qwen3_5 for the TorchTitan CI (#3774) | None -- CI/qwen3_5 only; ezpz has no qwen3_5 fork. |

### Verification

- Clean merge, no conflicts (`daa9d7453`).
- Config-build smoke (login node): agpt_2b / agpt_2b_real / agpt_80b /
  moe_10b_2b / moe_10b_2b_sdpa all build; agpt + moe import OK.
- **Post-sync runtime smoke PASSED** (`sync_smoke.sh`, job 12469577,
  own select=1): import probe OK; all 3 default configs trained 2
  deterministic steps clean -> `VERDICT: ok`:
  - `agpt_debugmodel` TP=1 rc=0 (loss 10.84 -> 10.67)
  - `agpt_debugmodel` **TP=2** rc=0 (loss 10.84 -> 10.66, mem halved to
    13.4%) -- confirms the fused-QKV `common/attention.py` refactor is
    safe on the ezpz **non-fused** path under TP>1; the local_map /
    `in_dst_shardings` contract holds (this is the exact surface the 57th
    sync's q_BLNH rename regressed at TP>1).
  - `moe_debugmodel` rc=0 (loss 12.91 -> 12.37) -- exercises the
    `convert()` protocol change + the SPMD Partial-size-1 fix; no
    `Partial`/`in_src_shardings` mismatch. (One benign `_redistribute`
    perf warning on the moe norm -- upstream behavior, not a regression.)
- The 80B TP=4 production path (agpt_80b, fuse_qkv=False, compile=OFF) is
  unaffected by the fused-QKV default flip.

---

## 2026-06-24 — 58th sync (1 commit, `c6c2fb2c5..395833a46`)

Merged clean (no conflicts) as `2c0daba85`. No replays needed.

### Upstream commit

| Commit | Title | ezpz impact |
|---|---|---|
| `395833a46` | `Make generator actor aware of DP rank layout (#3743)` | None -- touches only `experiments/rl/actors/generator.py` + `rl/tests/test_engine_loop.py`. Fixes a v2-runner DP collective-mismatch hang (DP0 returns early when `total_num_scheduled_tokens == 0`, colliding with DP1's collective). ezpz/rl has its own GRPO loop and does not fork upstream `rl/actors/generator.py`, so nothing to replay. Relevant background for the Monarch port (`docs/production/rl/history/2026-06-14_monarch-torch213-deep-dive.md`) if/when we wire the upstream generator. |

### Verification

Static: ezpz imports clean post-merge (`agpt_debugmodel` + `moe_debugmodel`
build OK). No model/parallelize/config surface touched, so the
57th-sync smoke (job 12469469) coverage still holds.

---

## 2026-06-14 — 57th sync (59 commits, `7b579adde..c6c2fb2c5`)

Merged clean (no conflicts) as `1f288f2e7`. Largest sync in weeks --
6 commits touch `models/llama3/` or `models/deepseek_v3/` and need
replay onto `ezpz/agpt/` / `ezpz/moe/`. Replays are NOT included in
this merge commit; they will land as follow-up commits with smoke
tests per item.

### Upstream commits that need replay

| Upstream commit | Title | Source dir | ezpz target |
|---|---|---|---|
| `70dd94551` | `FusedQKVLinear checkpoint interop via state_dict hooks (#3656)` | `llama3/state_dict_adapter.py` | `ezpz/agpt/` -- no `state_dict_adapter.py` yet; check whether agpt needs FusedQKVLinear or whether we keep stock QKVLinear. |
| `b3b60dabf` | `delete --disable_loss_parallel flag (#3694)` | `llama3/{model,sharding}.py` + `deepseek_v3/{model,sharding}.py` | **Both forks have the same call site** (`model.py:49` / `model.py:313` -- `loss_parallel=not parallelism.disable_loss_parallel`). Need to remove the kwarg from both call sites AND from `agpt/sharding.py:39` + `moe/sharding.py:63` signatures. TP=on now implies LP=on for trainers via `tp_gather_logits=False`. |
| `c5d93d109` | `Refactor activation checkpointing into a policy class hierarchy (#3674)` | `llama3/{parallelize,config_registry}.py` + `deepseek_v3/{parallelize,config_registry}.py` | **Significant API change.** `ActivationCheckpointConfig(mode="...")` is replaced with a `Configurable` policy hierarchy. Every ezpz `agpt_*` / `moe_*` config that sets `ac_config` needs porting. The `apply_ac()` callers in `agpt/parallelize.py` + `moe/parallelize.py` need updating too. |
| `581f175dc` | `fuse swiglu using silu_and_mul kernel (#3712)` | `deepseek_v3/config_registry.py` | Check whether ezpz/moe MoE configs opt into `FusedGroupExperts` w13 fusion + `silu_and_mul` override. PR14 fork at `ezpz/moe/experts.py` may need parity. |
| `aa1d37414` | `Add FusedGroupedExperts override and offset-aware kernels (#3659)` | `deepseek_v3/config_registry.py` | Same as above -- offset-aware SwiGLU kernels for syncless EP (MinimalAsyncEP / HybridEP). Not currently used by ezpz/moe production. |
| `cd8950ba7` | `[MoE] Remove unused score_before_experts dispatcher flag (#3663)` | `deepseek_v3/__init__.py` | Trivial -- `ezpz/moe/__init__.py` builds the token dispatcher the same way; need to drop the `score_before_experts` kwarg from the dispatcher construction call (if present). |

### Replay outcomes (2026-06-24)

| Commit | Status | Notes |
|---|---|---|
| `b3b60dabf` (disable_loss_parallel) | **DONE** `fa6f0681e` | Dropped the kwarg from `agpt/{model,sharding}.py`, `moe/{model,sharding}.py`, and `trainer.py` (`get_train_context` no longer takes `enable_loss_parallel`). |
| `c5d93d109` (AC policy hierarchy) | **DONE** `bb38b95e1` | `ActivationCheckpointConfig(mode=...)` -> `FullAC`/`SelectiveAC`/`None`; `apply_ac()` -> `ac_config.build(...).apply(model)`. Rewrote the `ezpz/moe/activation_checkpoint.py` `_get_save_ops` monkey-patch as a clean `MoeSelectiveAC(SelectiveAC)` subclass (the extension point the refactor was designed for). Also fixed two `cfg.activation_checkpoint.mode =` mutation sites in the `agpt()`/`moe()` config-registry wrappers (slots Config has no `mode` attr). |
| `cd8950ba7` (score_before_experts) | **NO REPLAY (deliberate divergence)** | Upstream removed the flag because it was *dead* in their dispatcher. The ezpz fork's `moe/token_dispatcher.py` genuinely branches on it (`_local_reorder`: scores applied before experts when True; `combine`: scores applied after when False -- two live, mutually-exclusive code paths). ezpz's `make_ezpz_token_dispatcher_config` owns its own `score_before_experts` param and the dispatcher its own `Config` field; ezpz imports only `get_attention_config` + `make_ffn_config` from `config_utils` (NOT the `make_token_dispatcher_config` whose signature lost the kwarg), so nothing breaks. Keeping the field. Verified `moe_debugmodel` + `moe_debugmodel_ep` build clean. |
| `70dd94551` (FusedQKVLinear state_dict hooks) | **NO REPLAY (inherited via import, inactive)** | ezpz/agpt imports `Llama3StateDictAdapter` directly from upstream (no fork) -- it gets the change for free. ezpz/agpt's model uses stock `QKVLinear`, never `FusedQKVLinear.Config`, so the new `self.fuse_qkv` branch in the adapter is always False. Nothing to port. |
| `581f175dc` (fuse swiglu via silu_and_mul) | **NO REPLAY (opt-in, unused)** | Touches `deepseek_v3/config_registry.py` to opt into `FusedGroupExperts` w13 fusion + `silu_and_mul` override. ezpz/moe uses `EzpzGroupedExperts(GroupedExperts)` with a `compute_backend` selector and never references `FusedGroupExperts` / `silu_and_mul`. Not enabled by any ezpz config. |
| `aa1d37414` (FusedGroupedExperts offset-aware) | **NO REPLAY (opt-in, unused)** | Offset-aware SwiGLU kernels for syncless EP (MinimalAsyncEP / HybridEP). ezpz/moe doesn't enable these EP backends in production; zero references in `ezpz/moe/`. |

Smoke verification (job `12469466`, `venvs/rl-monarch-torch213` py3.13.6
+ torch 2.13, sunspot 1N, `--debug.seed 42 --debug.deterministic`):
- `agpt_debugmodel` (FullAC + LP): loss `10.83863 -> 10.67256`, rc=0.
  Step-1 loss bitwise identical across two runs (`12469465`, `12469466`).
- `moe_debugmodel` (MoeSelectiveAC + LP, seq_len=512/lbs=1 to fit 1
  tile): loss `12.90956 -> 12.36751`, rc=0.

#### Follow-up: TP>1 attention local_map regression (caught at 64N, fixed)

The two debugmodel smokes above run at **TP=1**, which does NOT exercise
`model.parallelize()`'s local_map wrapping. A 64N `agpt_80b` (TP=2)
functionality run (job `12469471`) then crashed at init on **every
rank**:

```
AssertionError: XPUScaledDotProductAttention: local_map is set but
in_dst_shardings is missing entries for: ['q', 'k', 'v']
```

Root cause: the 57th sync adopted the Noam Shazeer shape-suffix naming
convention upstream (see CLAUDE.md "Shape-suffix tensor names"). Upstream
`ScaledDotProductAttention.forward` renamed its positional args to
`q_BLNH/k_BLNH/v_BLNH`, and `set_gqa_inner_attention_local_map` now keys
`in_dst_shardings` by those suffixed names. The local_map contract check
(`protocols/module.py:_maybe_wrap_local_map`) matches `in_dst_shardings`
keys against the wrapped forward's **positional-arg names** -- and the
ezpz attention forks (`agpt/__init__.py` `EzpzScaledDotProductAttention`
+ `SoftcappedFlexAttention`, `moe/__init__.py`
`EzpzScaledDotProductAttention`) still used bare `q/k/v`. The mismatch
only asserts under TP>1, so the TP=1 debugmodel smokes passed.

Fix (commit pending): renamed the positional params of all three ezpz
attention `forward`s to `q_BLNH/k_BLNH/v_BLNH` (transposing into local
`q/k/v` in the body). Verified with a TP=2 smoke (job `12469472`,
`smoke_agpt_tp2.sh`, agpt_2b 2N) before relaunching 64N.

**Lesson: post-sync smokes must include a TP>1 config.** Pure-FSDP
(TP=1) debugmodels miss the entire local_map / sharding-contract
surface. `sync_smoke.sh` should grow a TP=2 entry.

Venv note: `venvs/rl-monarch-torch213` needed `sh`, editable `ezpz`
(`-e ../ezpz`, the installed 0.19.0 wheel was missing `get_timestamp`),
and editable `blendcorpus` (`-e deps/blendcorpus`) added (all `--no-deps`,
torch untouched) before the agpt/moe train path would run. The repo-root
`.venv` is currently py3.14 (torchtitan import fails on
`importlib.metadata`) and `.venv.tar.gz` is stale.

### Other notable upstream commits (no replay needed)

| Commit | Title | Why no replay |
|---|---|---|
| `c6c2fb2c5` | `[rl] Checkpoint + resume the RL training loop (#3735)` | `experiments/rl/` only; ezpz/rl has its own GRPO loop. May want to study for our Monarch port though. |
| `df81df57a` | `Switch to v1 vllm model runner (#3749)` | `experiments/rl/actors/generator.py`; same as above. |
| `739bb9a9e` | `bring back broadcasted rope branch, spmd.local_map (#3750)` | `models/common/rope.py`; ezpz consumes upstream RoPE unchanged. |
| `46c797105` | `Raise GPT-OSS Dynamo recompile limit (#3737)` | `models/gpt_oss/`; ezpz doesn't use gpt_oss. |
| `b934b0c2b` | `Exclude ROCm from has_cuda_capability (#3738)` | `tools/utils.py`; ezpz already monkey-patches this on XPU (see `ezpz/rl/xpu_overrides.py:has_xpu_kernels`). Upstream's tweak is CUDA/ROCm-only, leaves the XPU branch alone. |
| `e5cc36550` | `[spmd_types] qwen3 sharding (#3653)` | `models/qwen3/sharding.py`; no `ezpz/qwen3/` fork exists. |
| `bfd0a998c` | `[rl] add inference_perf_hillclimb skill (#3716)` | `experiments/rl/.claude/skills/`; not used. |
| `e4035785d` | `[RL] enable GPT-OSS for titan RL loop (#3687)` | `experiments/rl/`; ezpz/rl uses Qwen3 only currently. |
| Many more | misc CI / docs / spmd_types refactors | None hit ezpz directly. |

### Verification

Static: ezpz imports cleanly post-merge (no missing symbols at merge
time; all forked files are intact). Dynamic smoke deferred -- the 6
real replays above will each be smoke-tested as they land.

**Until the replays land, agpt and moe production configs that pass
`disable_loss_parallel=...` will fail with `TypeError: unexpected
keyword argument` if torchtitan's upstream config dataclass dropped
the field**. Check before re-launching production training.

---

## 2026-06-13 — 56th sync (2 commits, `0a73d82a4..7b579adde`)

Merged clean (no conflicts) as `3935fc654`. No replays needed — both
commits are additive or scoped outside ezpz.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `588fc12fd` | `[RL] Add deterministic loss guard for GRPO training (#3474)` | None — `experiments/rl/` only (generator/trainer/rollouter + new `loss_compare.py`). ezpz/rl has its own `train_grpo.py` / `train_sft.py`. |
| `7b579adde` | `Add MinimalAsyncEP (#3561)` | **Mostly additive** — new `MinimalAsyncEPTokenDispatcher` class in `common/token_dispatcher.py`, new `distributed/minimal_async_ep/` module, new deepseek_v3 + graph_trainer configs. Two small in-place mods to `AllToAllTokenDispatcher` (add `output_size=total` hint to `repeat_interleave` for compile-time shape). PR14's fork at `ezpz/moe/token_dispatcher.py` has the same `repeat_interleave` call but no replay needed: the `output_size` arg is only a static-shape hint for `torch.compile`, runtime behavior identical without it (and we run MoE with `--compile.no-enable`). |

### Verification

Static: ezpz imports cleanly. Dynamic smoke deferred — PR14's
`moe_10b_2b_sdpa_ep` 8N validation just landed (jobs `12468735` +
`12468736`), and this sync touches no path that wasn't covered.

---

## 2026-06-12 — 55th sync (3 commits, `96ab7487d..0a73d82a4`)

Merged clean (no conflicts) as `439ccf220`. No replays needed — all
three commits land in upstream code paths that ezpz consumes via
import-only (no forks, no overrides):

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `3b8e060853` | `Remove unused MetricsProcessor.lr_schedulers (#3644)` | None — ezpz's local `metrics.py` fork was removed earlier (PR #14 commit `8fbd896e5`); we now consume upstream `MetricsProcessor` directly. The deleted attribute was never read anywhere in ezpz. |
| `14fb67575` | `qwen3.5 tok_embeddings LocalMap region (#3648)` | None — `models/qwen3_5/sharding.py` only. ezpz doesn't use qwen3_5. |
| `0a73d82a4` | `avoid GradAccumulator init in ChunkedCELoss no_grad path (#3652)` | None — `components/loss.py` internal fix; ezpz uses the upstream `ChunkedCELoss` symbol unchanged (the ezpz `loss.py` fork was removed in PR #14 commit `8fbd896e5`). |

### Verification

Static: ezpz consumes all three upstream modules via direct import; no
override surface touched. Dynamic smoke deferred — last sync's
agpt_2b_chunkedce bitwise IDENTICAL (job `12468696`) already covered
the `ChunkedCELoss` code path this sync touches.

---

## 2026-06-12 — 54th sync (3 commits, `1c02a5cee..96ab7487d`)

Merged clean (no conflicts). No replays needed — all three commits
either don't touch surfaces ezpz overrides, or fix bugs in code paths
ezpz doesn't exercise.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `88030eec1` | `[rl] Fix batch invariant logprob calculation by forcing vllm use trainer's function (#3629)` | None — touches `experiments/rl/actors/generator.py`. ezpz/rl has its own `train_grpo.py` / `train_sft.py` that don't import from `experiments/rl/actors/`. |
| `5ba439938` | `[Bug] Fix MoE SP token combine indices (#3604)` | **Inherited (no-op in practice)** — fixes a `B > 1` × `sp_size > 1` bug in `common/token_dispatcher.py`. ezpz/moe re-imports the dispatcher unchanged, so the fix flows automatically. Our MoE configs (`moe_2b_ep`, `moe_10b_2b_sdpa_ep`) run with `sp_size == 1`, so the buggy code path was never live for us. |
| `96ab7487d` | `chore(ci): migrate ROCm matrix from 7.1 to 7.2 (#3267)` | None — CI matrix + ROCm loss reference files only. ezpz doesn't run on ROCm or hit these CI configs. |

### Verification

Static: `import torchtitan.experiments.ezpz.{train, optimizer.containers, moe}` all succeed.

Dynamic:

1. **agpt_2b_chunkedce bitwise check** (job `12468696`, 2N,
   `bitwise_sync_check.sh` comparing `434cfe5d1` pre-merge vs
   `f8be3bcd1` post-merge with `--debug.seed=42 --debug.deterministic`)
   — **VERDICT: IDENTICAL** (loss + grad_norm match bit-for-bit
   across all 20 steps; head step 20 = pre step 20 = 10.66272 /
   18.1259).
2. **moe_10b_2b_sdpa_ep 10-step smoke** (job `12468697`, 2N) —
   **passed** (loss 12.89 → 8.87 over 10 steps; grad_norm stayed
   bounded; ~80 GiB peak). EP=2, SP=1, so the `5ba439938` SP fix
   doesn't enter our code path — this just confirms no regression
   in the EP forward/backward.

---

## 2026-06-12 — 53rd sync (2 commits, `1cc10d1ed..1c02a5cee`)

Merged clean (no conflicts). No replays needed.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `772dd1b6c` | `[Checkpointer] Remove the dependencies on PyTorch distributed state_dict APIs (#3623)` | None — refactors `components/checkpoint.py` internals + adds `components/checkpoint_utils.py`. ezpz imports `CheckpointManager` + `ModelWrapper` by name; both still exported. Verified imports cleanly. |
| `1c02a5cee` | `Revert "Add deterministic topk for MoE routing" (#3647)` | Reverts PR #3600 from the 52nd sync. ezpz/moe re-imports `TokenChoiceTopKRouter` from `common/moe.py`, so the change flows through automatically — no ezpz-side replay needed (same as the original add). |

### Verification

Static: `import torchtitan.experiments.ezpz.{train, optimizer.containers, moe}` all succeed.
Dynamic smoke: deferred — 52nd-sync's `agpt_2b_chunkedce` bitwise
IDENTICAL already covers the checkpoint/optimizer code paths this
sync touches, and the topk revert is a no-op for ezpz.

---

## 2026-06-12 — 52nd sync (18 commits, `a97767611..1cc10d1ed`)

Merged clean (no conflicts). Two small replays required: PR #3643
(`spmd.R` → `spmd.I` for non-SP attn_x_layout) onto `agpt/sharding.py`,
and PR #3626 (rename MoE expert weight FQNs `w{1,2,3}` → `w{1,2,3}_E[F]D`)
onto `moe/state_dict_adapter.py`. Big-ticket items in the range:
PR #3619 virtual padding for SP token dispatcher (touches the same
`common/token_dispatcher.py` PR #14 already forked + extended), PR
#3600 deterministic topk for MoE routing (adds `torchtitan/ops/topk.py`),
PR #3641/3643/3468 SPMD types reorg, PR #3371 qwen3_vl → qwen3_5
rename.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `fd712e814` | `[qwen3_5] evolve qwen3_vl to qwen3_5 (#3371)` | None — qwen3_vl was deleted/renamed; ezpz doesn't import it |
| `7f0749e64` | `Add a router for multiple generators (#3583)` | None — experiments/rl, separate from ezpz/rl |
| **`db0a72345`** | **`Using "virtual padding" to calculate number_local_tokens per SP rank, and fix combine() shape mismatch #3595 (#3619)`** | **Inherited** — touches `common/token_dispatcher.py` which moe re-imports. ezpz/moe's own dispatcher fork (post-PR #14) needs awareness; see "Inherited" below |
| `67ca69023` | `[graph_trainer] Add view replay for CPU activation offloading (#3522)` | None — graph_trainer experiment |
| `831e36e8a` | `Pass original size/stride as explicit args to ao.reload (#3598)` | None — torchao reload path, not used by ezpz |
| `19258f64a` | `[RL] Enable regional_inductor in FlexAttention (#3563)` | None — experiments/rl |
| `f59f47ec4` | `[graph_trainer] Fix GraphTrainer CI for the cu130 nightly; quarantine upstream-blocked H100 tests (#3588)` | None — CI only |
| **`2816b97c2`** | **`[MoE] fix MoE state dict convert fqn names (#3626)`** | **Replay required** — see below |
| `07828a431` | `[graph_trainer] Replace stable_topological_sort with _move_overlap_nodes (#3419)` | None — graph_trainer |
| `34c6f5b0a` | `Memory snapshot: python-only stacks for fast dumps + configurable max_entries (#3628)` | None — `tools/profiler.py`; ezpz uses default profiler config |
| `7c5ea5143` | `Make GraphTrainer overlap scheduling work with current nightlies (#3635)` | None — graph_trainer |
| `2f1ca1d6b` | `[graph_trainer] Match Eager FSDP bucket order (#3590)` | None — graph_trainer |
| `3975b85b1` | `[GraphTrainer] Fix test_deterministic: update model hash and calling update_from_config (#3605)` | None — graph_trainer test |
| `1d9af9ad0` | `Add deterministic topk for MoE routing (#3600)` | New `torchtitan/ops/topk.py`; ezpz/moe doesn't import it (uses `common/moe.py`'s router directly). No replay. |
| `a0c831c49` | `[spmd_types] spmd infra (#3641)` | None — additive infra |
| `bb453e0ca` | `[rl] continuous-batching generator + multi-turn rollouts (#3593)` | None — experiments/rl |
| **`eecdf5096`** | **`[spmd_types] decoder sharding in spmd.* (#3643)`** | **Replay required** — see below |
| `1cc10d1ed` | `[spmd_types] embedding vocab parallel (#3468)` | None — opt-in via new `models/common/embedding.py`; ezpz models don't import it yet |

### Replay: rename MoE expert weight FQNs (commit `2816b97c2`)

Upstream renamed the HF→torchtitan mapping for routed expert weights
in `deepseek_v3/state_dict_adapter.py`:

| HF | old torchtitan FQN | new torchtitan FQN |
|---|---|---|
| `model.layers.{}.mlp.experts.{}.gate_proj.weight` | `layers.{}.moe.experts.w1` | `layers.{}.moe.experts.w1_EFD` |
| `model.layers.{}.mlp.experts.{}.up_proj.weight`   | `layers.{}.moe.experts.w3` | `layers.{}.moe.experts.w3_EFD` |
| `model.layers.{}.mlp.experts.{}.down_proj.weight` | `layers.{}.moe.experts.w2` | `layers.{}.moe.experts.w2_EDF` |

The new names match the Shazeer shape-suffix style that upstream
already adopted for the actual `GroupedExperts` param names back
in the 41st sync (PR #3425). The state-dict adapter was the last
holdout still using the un-suffixed names. ezpz/moe's own
`state_dict_adapter.py` mirrored the old surface, so we replay the
exact same 3-key rename onto our adapter.

### Replay: `spmd.R` → `spmd.I` for non-SP attn_x_layout (commit `eecdf5096`)

PR #3643 reorganized decoder sharding into the `spmd.*` namespace.
The mechanical change touching llama3 is one line in
`llama3/sharding.py`: when sequence-parallelism is OFF, the attention
output layout switches from `dense_activation_placement(tp=spmd.R)`
(Replicate) to `dense_activation_placement(tp=spmd.I)` (Identity).
`R` would force a redundant all-reduce that's a no-op in the eager
case but trips up the new spmd type-checking. `I` correctly says "the
tensor is already in the right shape, no reshard needed".

ezpz/agpt mirrors the same `attn_x_layout` construction in
`agpt/sharding.py` — same one-line replay.

### Inherited: PR #3619 virtual padding for SP token dispatcher

Upstream fixed a `combine()` shape-mismatch bug in
`common/token_dispatcher.py` by switching from per-rank-actual to
virtual-padded `number_local_tokens` calculation under SP. This is
exactly the area PR #14 forked into `ezpz/moe/token_dispatcher.py`,
so the inheritance story matters:

- ezpz/moe's `LocalTokenDispatcher` still imports `common/moe.py`
  helpers, so the upstream `common/token_dispatcher.py` changes
  flow through cleanly when our fork doesn't override the relevant
  call.
- The specific helpers PR #3619 touches (`_compute_input_splits`
  and `combine`'s shape derivation under SP) live in
  `common/token_dispatcher.py`. ezpz/moe's fork redefines
  `LocalTokenDispatcher.dispatch` + `combine`, so the upstream fix
  doesn't auto-propagate. We currently don't run SP on MoE
  (SP > 1 is untested for ezpz/moe), so this is a future concern
  rather than an immediate breakage.
- **Action:** revisit if/when we enable SP for ezpz/moe — port the
  virtual-padding logic into our forked dispatcher.

### Verification

Three smoke runs total. Net result: merge-ready.

1. **`agpt_2b_chunkedce` 20-step bitwise sync** (job `12468664`, 2N,
   `--debug.deterministic`, post-merge HEAD `3738b6dfb` vs pre-merge
   `1b43fb152`) — **IDENTICAL**. Loss + grad_norm match bit-for-bit
   across all 20 steps. ~3 min wall.

2. **`moe_10b_2b_sdpa_ep` 10-step drift check** (job `12468666`, 2N,
   seed-only no determ) — **drift ≤4e-4 nats / ≤0.03 grad_norm**
   through step 10. Step 1 bit-identical (12.92541 / 2.2413 on both
   sides), subsequent drift follows the same FP-summation noise
   pattern we already characterized in the PR #14 A/B work
   (non-deterministic XCCL reduction order). Both head and pre
   completed cleanly; no infra issues.

3. **`moe_debugmodel_ep` 10-step `--debug.deterministic`** (jobs
   `12468665` + `12468667`, both attempts) — **infrastructure
   failure, unrelated to sync**. oneCCL bails with
   `comm.cpp:661 get_scaleout_device_buf: EXCEPTION: malloc
   scaleout_device_buf failed` during the first `reduce_scatter_tensor`
   on both attempts on different node sets. The determinism flag
   forces XCCL to use larger workspace pools; this path is broken
   on the current oneCCL build regardless of the sync. Filed as
   pre-existing infra, not a 52nd-sync regression.

The trainer fix (PR #3641 keyword-only `get_train_context`) was a
post-merge replay required to even boot the training entry point —
discovered by the head phase of job `12468663`'s first attempt.
Committed at `3738b6dfb`.

---

## 2026-06-10 — 51st sync (9 commits, `842d354f9..a97767611`)

Merged clean (no conflicts). One replay required: PR #3571 dropped
the `mask_type` field from `GQAttention.Config` + the tuple return
from `get_attention_config()`, and our `_ezpz_get_attention_config`
+ `_build_agpt_layers` were calling that surface.

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `e6adf26b1` | Fix experimental CI trigger condition + RL CI editable install (#3541) | None — experimental/rl CI, not ezpz |
| `0f929e734` | `[rl] PR2/N — AlphabetSort task; remove SumDigits (#3582)` | None — experimental/rl task registry, separate from ezpz/rl |
| `873868905` | `[rl] PR 1/N - rollout logger (#3581)` | None — experimental/rl |
| **`169545712`** | **`[BE] deprecate SDPA and causal mask_type for language models (#3571)`** | **Replay required** — see below |
| `a9c5edc74` | `ci: skip fsdp_symm_mem integration test on ROCm (#3597)` | None — CI only |
| `51f107fbe` | `[spmd_types] state sharding and redistribution infra (#3587)` | None — adds new infra, doesn't change existing APIs |
| `9d3c7d205` | `[graph_trainer] hoist collective-PG reassignment into its own default pass (#3592)` | None — graph_trainer experiment |
| `a97767611` | `[graph_trainer] Fix precompile pickle failure with FlexAttention BlockMask (#3428)` | None — graph_trainer experiment |
| `98efb19e1` | `[Full DTensor] Enable full_dtensor for all MoE models (#3447)` | **No replay needed** (opt-in path) — see below |

### Replay: drop `mask_type` from GQAttention plumbing (commit `d27f9dbb9`)

Upstream removed the `mask_type` field from `GQAttention.Config` and
changed `get_attention_config()` to return just the inner-attention
config (no longer a `(config, mask_type)` tuple). It also removed the
SDPA branch from the language-model `get_attention_config()` entirely
(the text/chat dataloaders always emit per-document positions which
SDPA can't consume).

ezpz mirrored that surface in two places:

- `ezpz/agpt/__init__.py`
  - `_ezpz_get_attention_config()` now returns just the config (was a
    `(config, mask_type)` tuple). Keeps the XPU SDPA branch alive —
    upstream removed SDPA entirely from language models but XPU lacks
    a working FlexAttention backend, so we still need it.
  - `_build_agpt_layers()` drops the local `mask_type` variable and
    the `mask_type=...` kwarg passed to `make_gqa_config()`.

- `ezpz/moe/__init__.py`
  - Same `_ezpz_get_attention_config()` API change rippled through.
  - ezpz/moe's `Attention.Config` (MLA, defined in `moe/model.py`)
    is OUR own class and still has its own `mask_type` field —
    upstream's removal only affected `GQAttention.Config`. So we
    synthesize `_mask = "causal"` locally to keep moe behavior.

### Held: PR #3447 Full DTensor for MoE

Adds `--training.spmd_backend=full_dtensor` support to qwen3 /
llama4 / gpt_oss / deepseek_v3 parallelize.py via new helpers in
`distributed/full_dtensor.py` and `distributed/fsdp.py`. ezpz/moe's
parallelize.py has its own (non-full_dtensor) path that doesn't
go through the deepseek_v3 codepath touched by this PR, so no
replay needed unless/until we want to opt ezpz/moe into the
full_dtensor path.

### Verification

Bitwise sync check `12468399` (`agpt_2b_chunkedce`, 2N, 20 steps,
HEAD vs pre-merge `a09216324`) — **IDENTICAL**. Loss + grad_norm
match bit-for-bit across all 20 steps. 5:45 wall.

---

## 2026-06-09 — 50th sync (2 commits, `465cd676e..842d354f9`)

Two-commit follow-up to the 49th sync, both small. Merged clean (no
conflicts).

### Upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `7f5d11932` | `[graph_trainer] memory_policy: always save sym_size/shape ops (#3546)` | None — graph_trainer is a separate experiment we don't depend on. |
| `842d354f9` | `[spmd_types] global_valid_tokens: float | None (#3586)` | **Replay required** — see below. |

### Replay: `global_valid_tokens` retype (commit `bb31cab9e`)

Upstream retyped `global_valid_tokens` from `torch.Tensor` to
`float | None` in `Trainer.forward_backward_step` and
`BaseLoss.__call__`/`ChunkedCELoss.__call__`. In the no-DP branch of
`Trainer._inner_training_loop`, it also switched
`local_valid_tokens.float()` (Tensor) →
`float(local_valid_tokens.item())` (Python float) so the runtime value
matches the annotation.

Mirrored in `ezpz/trainer.py:541` and `ezpz/validator.py:137`. The DP
branch is left as-is (still returns a Tensor from `dist_sum`) —
upstream itself does the same; the annotation is loose and consumers
accept either at runtime.

Functional impact for current production / smoke runs: **none**. All
live runs go through the DP branch.

### Verification

Bitwise sync check `12468341` (`agpt_2b_chunkedce`, 2N, 20 steps,
HEAD vs pre-merge `453a386e8`) — **IDENTICAL**. Loss + grad_norm
match bit-for-bit across all 20 steps. 5:40 wall.

---

## 2026-06-09 — 49th sync (15 commits, `21c77d165..465cd676e`)

Merged with **one conflict** in `torchtitan/experiments/__init__.py`
(`ft.llama3` → `torchft.llama3` rename vs our list of ezpz experiments
in the same `_supported_experiments` frozenset). Resolved by taking the
upstream rename and keeping our ezpz entries.

### Notable upstream commits

| Commit | Title | ezpz impact |
|---|---|---|
| `465cd676e` | `[spmd_types] SpmdLayout for NamedPlacement (#3501)` | None for now (touches `models/{llama3,qwen3,deepseek_v3}/sharding.py`; ezpz/agpt + ezpz/moe have their own sharding files that don't mirror this layout). **TODO**: revisit if we hit a SpmdLayout-related error |
| `d92336fee` | `[BE] deprecate llama4, move apply_fsdp to common file (#3573)` | **Replay candidate**: ezpz/agpt + ezpz/moe each have a local `apply_fsdp` that's a subset of the new `apply_fsdp_to_decoder` in `distributed/fsdp.py`. Holding for a focused refactor session rather than replaying mid-sync |
| `43e52fd01` | `Refactor gypo.py into trainer.py and train.py (#3451)` | None (RL experiment — we have our own `experiments/ezpz/rl/train_grpo.py` + `train_sft.py`) |
| `da230bbb2` | `[rl][bug] Fix gradient accumulation zero grad (#3575)` | None (same — separate RL trainer; our train_grpo doesn't override the zero_grad path) |
| `2b22fc197` | `[BE] rename experiments/ft to experiments/torchft (#3574)` | **Replay required** (see below) |
| `577533a44` | `[fix]Allow initial_load_in_hf without initial_load_path (#3578)` | None (checkpoint.py change; we don't override that path) |
| `bc878a7c6` | `Llama3 stat dict adapter infers the head size...` | None (we don't use the Llama3 state-dict adapter directly; ezpz/agpt has its own checkpoint conversion under `eval/convert_to_hf.py`) |

### Replay: `experiments.ft` → `experiments.torchft` (commit `a96cffec7`)

Upstream renamed `torchtitan.experiments.ft` to `torchtitan.experiments.torchft`
and prefixed exported classes with `TorchFT`. Five ezpz files imported from
the old paths and needed updating:

- `agpt/__init__.py` — `FaultTolerantModelSpec` import + `fragment_llm` import
- `agpt/config_registry.py` — `FaultTolerance` import
- `moe/config_registry.py` — `FaultTolerance` import
- `trainer.py` — `FaultTolerance`, `FTManager` → `TorchFTManager`,
  `FTOptimizersContainer` → `TorchFTOptimizersContainer`,
  `FTCheckpointManager` → `TorchFTCheckpointManager`. Aliased on import
  so the rest of trainer.py is unchanged.

Verified `import torchtitan.experiments.ezpz.{agpt, moe, train, trainer,
rl.train_grpo, rl.train_sft}` all succeed post-rename.

### Held: `apply_fsdp` consolidation

Upstream PR #3573 consolidated llama3's + llama4's `apply_fsdp` functions
into a single `apply_fsdp_to_decoder` in `distributed/fsdp.py`. Per the
replay protocol we *should* also consolidate ezpz/agpt's local `apply_fsdp`
to call the new helper.

Holding for a focused session because:

1. ezpz/agpt's local `apply_fsdp` is a **subset** of `apply_fsdp_to_decoder`
   — missing `weight_tying`, `dp_mesh_dims`, `enable_symm_mem`,
   `ep_degree`, `edp_mesh` parameters. None of those are required for
   our current configs, but they're not no-ops either.
2. The consolidation is a real refactor touching ezpz/agpt/parallelize.py
   and ezpz/moe/parallelize.py — not a 1-line sed.
3. The current ezpz `apply_fsdp` is battle-tested across all v2 production
   runs (2B/20B/80B). Worth being careful before swapping it.

**TODO** track: replay PR #3573 onto ezpz/agpt + ezpz/moe in a separate
commit when there's bandwidth.

---

## 2026-06-06 (48th sync — 1-commit follow-up to spmd_types/AC story; no ezpz replay)

Pulled 1 commit (`641b5f6b8..21c77d165`) immediately after the 47th sync:

- **[`21c77d165` — disable autograd multithreading
  (#3565)](https://github.com/pytorch/torchtitan/pull/3565).** 5-line
  add to `torchtitan/distributed/utils.py:init_distributed`:
  ``torch.autograd.set_multithreading_enabled(False)``. Needed for
  AC functionality with the new spmd_types backend: multi-threaded
  autograd means BWD recompute threads can't access PGs (e.g.
  ``current_mesh().get_group("tp")``) for collectives. Touches only
  core `distributed/utils.py`. ezpz inherits the new behavior via
  `dist_utils.init_distributed(config.comm, ...)` in
  `FaultTolerantTrainer.init_distributed`. No replay needed; no
  conflicts.

---

## 2026-06-06 (47th sync — RoPE + optimizer refactors replayed; SMOKES PASSED, READY TO MERGE)

**Status: READY TO MERGE — worktree `ezpz-46th-47th-sync` validated
end-to-end.** Both structural refactors replayed; 7 of 9 configs
smoked clean (the 2 skips are pre-existing constraints, not
regressions). 4 post-smoke bugs fixed in-place. See journal for the
full smoke matrix.

Pulled 34 commits (`27aa49077..641b5f6b8`) from `upstream/main`.

### Replayed (RoPE refactor, PR #3458)

[`02d24f017` — Move centralized freqs_cis to each transform
layer](https://github.com/pytorch/torchtitan/pull/3458). Three
structural changes:

1. `RoPE.Config` split into `ComplexRoPE.Config` and `CosSinRoPE.Config`
   — `backend="complex"|"cos_sin"` field gone, backend encoded in
   type.
2. Top-level `Model.Config.rope` removed; each layer's
   `Attention.Config` owns a `rope: RoPE.Config`. `decoder.forward`
   no longer threads `freqs_cis`.
3. `apply_rotary_emb_{complex,cos_sin,single_complex}` removed.
   Caller pattern: `self.rope = config.rope.build()` then
   `q, k = self.rope(q, k, positions)`.

Replayed across 4 ezpz files in commit `02dd1e7fe`:

* `agpt/__init__.py`: `_build_agpt_layers(rope=RoPE.Config)` plumbing;
  `rope_backend` kept as a back-compat keyword that selects the
  subclass internally; dropped top-level `AgptModel.Config(rope=...)`.
* `agpt/config_registry.py`: `_set_rope_backend` rewritten to swap
  each per-layer `attention.rope` to a fresh `ComplexRoPE.Config` /
  `CosSinRoPE.Config`, carrying forward all other fields via
  `dataclasses.fields()`.
* `moe/__init__.py`: `_make_moe_attn_config(rope=...)` +
  `_build_moe_layers(rope=...)` plumbing; all 11 config functions
  push their `ComplexRoPE.Config` from `moeModel.Config(...)` into
  `_build_moe_layers(rope=...)`. `_small` keeps its outlier
  `theta=50000` / `max_seq_len=256128`.
* `moe/model.py`: `Attention.Config` drops the legacy
  `rope_{factor,max_seq_len,original_seq_len}` triple, gains
  `rope: RoPE.Config`. `Attention.__init__` reads
  `config.rope.{max_seq_len, original_seq_len, rope_factor}`, builds
  `self.rope`. `Attention.forward` drops `freqs_cis` and replaces
  two `apply_rotary_emb_single_complex` calls with one
  `self.rope(q_pe, k_pe.unsqueeze(2), positions)` returning both
  rotated tensors. `moeTransformerBlock.forward` drops `freqs_cis`.
  `moeModel.Config.update_from_config` drops the now-redundant
  rope-sync block.

**Verified end-to-end** under torch 2.13 venv (login node import test):
agpt configs `debugmodel` / `2B` / `80B` and all 10 moe flavors
`debugmodel` / `500M` / `2B` / `small` / `4B` / `7B` / `16B` / `236B`
/ `10B_2B` / `10B_2B_sdpa` all build cleanly. Numerics-equivalence
smoke against pre-merge baselines NOT yet run.

### Replayed (mixed-optimizer refactor, PR #3269)

[`632f67f12` — [optimizer] support mixed
optimizers](https://github.com/pytorch/torchtitan/pull/3269) replaces
the flat `OptimizersContainer.Config(lr=8e-4)` shape with a per-group
shape:

```python
OptimizersContainer.Config(
    param_groups=[ParamGroupConfig(pattern=r".*", optimizer_name="AdamW",
                                   optimizer_kwargs={"lr": 8e-4})],
    implementation="fused",
)
```

`OptimizersContainer.__init__` walks model params first-match-wins,
batches by `optimizer_name`, and instantiates one optimizer per
`(model_part, optimizer_name)` pair. Subclasses register additional
optimizer types via `_resolve_optimizer_cls(name)`. The flat `lr` /
`beta1` / `beta2` / `eps` / `weight_decay` / `name` fields are gone
from `OptimizersContainer.Config`; users supply them through
`ParamGroupConfig.optimizer_kwargs`.

Replayed across 6 ezpz surfaces in commit `bac0a3473`:

* `optimizer/containers.py`: each custom container subclass is now
  thin — just overrides `_resolve_optimizer_cls(name)` to register
  its optimizer class name. Dropped the flat-field Config classes
  and `_build_optimizer_kwargs` helpers. Added matching
  `default_<name>(lr=..., **kwargs)` factories
  (`default_muon`, `default_sophiag`, `default_mano`,
  `default_spam`, `default_adopt`, `default_muon_clip`,
  `default_schedule_free`, `default_torch_muon`) mirroring
  upstream's `default_adamw`. Kept the runtime extras
  (`SophiaG.update_hessian`, `ScheduleFree.train_mode/eval_mode`,
  `_CompositeOptimizer`, `register_muonclip_qk_pairs`).
  `TorchMuonOptimizersContainer` keeps its bespoke `__init__`
  (shape-based split doesn't fit pattern grouping) but reads its
  kwargs from `param_groups[0].optimizer_kwargs`.
* `optimizer/__init__.py`: re-export 8 new `default_<name>`
  factories + the previously-missing `ScheduleFree` / `TorchMuon`
  container symbols.
* `agpt/config_registry.py`, `moe/config_registry.py`: swap
  baseline `OptimizersContainer.Config(lr=8e-4)` to
  `default_adamw(lr=8e-4)`.
* `competition/configs.py`: 28 `<Custom>OptimizersContainer.Config(lr=X)`
  callsites swapped to `default_<name>(lr=X)`. 19 post-construction
  `cfg.optimizer.lr = X` mutations rewritten to
  `cfg.optimizer.param_groups[0].optimizer_kwargs["lr"] = X`.
* `train.py`: rewrote the `_build_optimizer_config` swap helper
  (`--optimizer <name> --optimizer.<key>=<val>`). The old version
  walked `dataclasses.fields(OptimizersContainer.Config)` for
  `lr`/`beta1`/etc. — those fields no longer exist. New version
  is a thin dispatch through `_OPTIMIZER_FACTORIES[name](**overrides)`
  with a `_coerce_override` helper for bool/int/float/str string
  coercion. Dropped the now-unused `dataclasses` import.

**Verified end-to-end** under torch 2.13 venv (login node import test):

- agpt configs (debugmodel, 2B, 20B, 80B) — all build, all
  show `param_groups=1 first_pg=AdamW/0.0008`.
- moe registry (10 flavors) + baseline configs
  (`moe_2b`, `moe_2b_ep`, `moe_debugmodel`) — all build.
- All **48 of 48** competition configs build cleanly (after fixing
  19 `cfg.optimizer.lr = X` mutations).
- All 9 `--optimizer <name>` swap paths exercised through
  `_build_optimizer_config` with single + multi-kwarg overrides.

`lr_finder.py:205` only reads container class names for output
directory layout — no code change needed.

Numerics-equivalence smoke against pre-merge baselines NOT yet run.

### Other commits in this sync (no ezpz replay required)

- `641b5f6b8` / `fec0c175d` / `c0428bb18` — spmd_types backend
  config + manual loss parallel CE. Adds a runtime dep on
  `spmd_types==0.2.1` (already in upstream `requirements.txt`).
  Installed into `.venv` via `uv pip install`.
- `06d4a35e2` — Qwen3 30B-A3B config. ezpz doesn't have a qwen3
  folder; n/a.
- 10 graph_trainer-only commits; n/a.
- 4 RL commits — possibly need attention if ezpz/rl/ shares the
  same surface; not yet audited.
- 6 CI / ROCm / Monarch / checkout infra commits; n/a.

### Post-replay smokes + fixes

Numerics smoke against pre-merge baselines:

- **moe_2b_ep 2N** (job 12468156): 10 steps clean, loss 12.95 → 7.92,
  memory bit-identical to 2026-06-02 baseline.
- **agpt_80b TP=2 4N** (job 12468157): 20 steps clean, all losses
  within ±0.08 nat of 2026-06-02 baseline, MFU + memory + grad-norm
  shape match.

Wider coverage smoke surfaced 3 real bugs in the initial replay, all
now fixed in the worktree:

| Commit | Fix |
|---|---|
| `6871e736b` | `optimizer/containers.py` Config-dispatch bug. Each custom container subclass now carries its own empty `Config(OptimizersContainer.Config): pass` so `build()` instantiates the subclass instead of the base. Otherwise `NotImplementedError: Optimizer Muon not added` at trainer init. |
| `455013ed5` | 5 missed `cfg.optimizer.lr = X` mutations in `moe/config_registry.py` (moe_16b, moe_671b, moe_10b_2b, moe_10b_2b_sdpa, smoke_moe_500m_50steps). Same fix pattern as the 19 in competition/configs.py. |
| `975a5bcd1` | `moe_10b_2b_sdpa{,_ep}` defaults changed to `(LBS=1, AC="selective")`. Prior `(LBS=2, AC="none")` OOMs at first forward on 2N. AC="full" hits `CheckpointError: Recomputed values have different metadata` from MoE router non-determinism under recompute. AC="selective" excludes the router from the save list → router never gets recomputed → shapes stay stable. |

One pre-existing bug found in passing (not a replay regression but
fixed while we were here):

| Commit | Fix |
|---|---|
| `8746dfe2c` | `datasets.py` `_make_text_processor` returned a local closure that couldn't be pickled by PyTorch's `forkserver` DataLoader workers. Every HF-dataset run with `--dataloader.num-workers >= 1` crashed at first batch with `PicklingError`. Fix: module-level helper + `functools.partial`. |

Final smoke matrix:

| Config | Status | Notes |
|---|---|---|
| moe_2b_ep 2N | ✅ baseline match | |
| agpt_80b TP=2 4N | ✅ baseline match | |
| agpt_2b | ✅ 10 steps, 12.95 → 7.63 | |
| agpt_2b_real | ✅ 10 steps, 12.99 → 8.50 | validates CosSinRoPE swap |
| agpt_20b | ✅ 10 steps, 12.90 → 10.39 | noisy (no warmup) but trains |
| moe_2b (LBS=2) | ✅ 10 steps, 12.94 → 8.52 | LBS=16 OOMs (pre-existing) |
| moe_10b_2b_sdpa_ep (LBS=1 + AC=selective, new defaults) | ✅ 10 steps, 12.96 → 9.44, 80% mem | |
| speedrun_2b_muon (LBS=1) | ✅ 10 steps, 12.93 → 9.32 | validates Muon dispatch |
| speedrun_2b_sophiag (LBS=1) | ✅ step 1 reached training | validates SophiaG dispatch |
| moe_10b_2b | ⏭ skipped | block_causal mask + HF-dataset mismatch (pre-existing) |
| moe_10b_2b_sdpa{,_ep} @ AC=full | ⏭ known broken | MoE router non-determinism under recompute (long-standing) |

### Action items (post-merge)

- File pytorch/pytorch issue for MoE + AC=full `CheckpointError`
  (long-standing; PR #3146/#3450 fixed the forward path only).
- Audit the 4 RL commits in this sync — `experiments/ezpz/rl/` may
  need attention if they touch shared surfaces.

Merge commit: `fb1c5a319` (worktree).
Replay commits: `02dd1e7fe` (RoPE), `bac0a3473` (mixed-optimizer).
Post-smoke fixes: `6871e736b`, `455013ed5`, `975a5bcd1`, `8746dfe2c`.

---

## 2026-06-02 (46th sync — graph_trainer-only deltas, no ezpz replay)

Pulled 2 commits (`04a309858..27aa49077`) from `upstream/main`. Both
land entirely inside `torchtitan/experiments/graph_trainer/` —
unrelated to `experiments/ezpz/`. No replay needed. No conflicts.
Tree clean.

- **[`27aa49077` — [graph_trainer] Add full recompute memory policy
  (#3429)](https://github.com/pytorch/torchtitan/pull/3429).** Adds
  a `FULL_RECOMPUTE` memory policy alongside the existing SAC
  policies; +358 / -15 across `configs.py`, `memory_policy.py`,
  `selective_activation_remat.py`, plus new `tests/test_passes.py`
  and `tests/test_sac_peak_memory.py`. Touches nothing outside
  `experiments/graph_trainer/`.
- **[`051562e31` — [graph_trainer] Re-enable DSv3 eager bitwise
  deterministic tests (#3482)](https://github.com/pytorch/torchtitan/pull/3482).**
  Single-file test-toggle change in
  `experiments/graph_trainer/tests/test_bitwise_deterministic.py`
  (+10 / -10).

Merge commit: `45a2b2568`. No ezpz code or doc changes triggered.

### Action items

(none from this sync.)

After replaying, verify convergence didn't break by running both smoke
tests and checking against the saved baselines — see
[`baselines/README.md`](baselines/README.md).

---

## 2026-06-02 (45th sync — PR #3450 closes our PR #3436 thread)

Upstream merged in 7 commits (`b72d98648..04a309858`).

- **[`4c6f72d21` — \[MoE\] Using routing map instead of histc to count number_tokens_per_expert (#3450)](https://github.com/pytorch/torchtitan/pull/3450).**
  **This is the upstream fix that supersedes our PR #3436.** Replaces
  both `torch.histc` callsites (`models/common/moe.py:262` and
  `models/common/token_dispatcher.py:92`) with a boolean
  `routing_map_BLE` built via `scatter_` in the router, then
  `routing_map.sum(...)` to derive `num_tokens_per_expert_E`. The
  `routing_map` is computed once and reused across both router and
  dispatcher. Same direction we recommended (`scatter_add_` over
  `bincount`); the upstream approach goes one step further by
  computing the map once and threading it through. Also lands a new
  `torchtitan.ops.scatter_add.deterministic_scatter_add` op used in
  the `combine()` path.

  Router signature changed: `forward()` now returns a 4-tuple
  `(topk_scores_BLK, topk_expert_ids_BLK, routing_map_BLE,
  num_tokens_per_expert_E)` instead of 3.

  `dispatch()` now takes a new `num_local_tokens_per_expert_E`
  positional arg.

  ezpz doesn't override these methods directly and doesn't unpack the
  router output (the parent class does), so the API change inherits
  cleanly. ezpz `set_moe_sharding_config` calls upstream's helper,
  so the new `num_local_tokens_per_expert_E` sharding declaration is
  also picked up automatically. **No ezpz replay needed.**

  Closes our PR #3436 thread:
  - https://github.com/pytorch/torchtitan/pull/3146 (incomplete fix
    that landed only the `aten.topk.default` save)
  - https://github.com/pytorch/torchtitan/pull/3436 (our targeted
    histc → bincount swap, kept open in case #3450 stalled)
  - https://github.com/pytorch/torchtitan/pull/3450 (this — the
    clean fix done right)

- **[`0acaaa1d7` — Enables HybridEP torch.compile support and adds eager integration tests (#3360)](https://github.com/pytorch/torchtitan/pull/3360).**
  HybridEP-specific (`distributed/deepep/hybridep.py`) +
  `deepseek_v3` config. XPU doesn't have DeepEP/HybridEP, so this
  doesn't reach ezpz. No replay.

- **[`3c4d47024` — \[Quantization\] Consolidate MXFP8 Linear and GroupedExperts converters (#3473)](https://github.com/pytorch/torchtitan/pull/3473).**
  MXFP8 quantization consolidation in `components/quantization/`.
  ezpz doesn't use MXFP8. No replay.

- **[`faa96e7a6` — \[graph_trainer\] Fix DTensor shadow-node embedding OOB; re-enable 14 disabled tests (#3480)](https://github.com/pytorch/torchtitan/pull/3480).**
  `graph_trainer` only. No-op for ezpz.

- **[`8e64b62e0` — \[graph_trainer\] Skip tests broken by upstream PyTorch nightly regressions (#3432)](https://github.com/pytorch/torchtitan/pull/3432).**
  `graph_trainer` test skips. No-op for ezpz.

- **[`b598831dd` — \[CI\] Migrate H100 8-GPU integration test to OSDC (ARC) (#3464)](https://github.com/pytorch/torchtitan/pull/3464).**
  CI plumbing only. No-op.

- **[`04a309858` — \[CI\] Migrate GraphTrainer & RL H100 integration tests to OSDC (ARC) (#3479)](https://github.com/pytorch/torchtitan/pull/3479).**
  CI plumbing only. No-op.

### Smoke status

**Imports + syntax check green** post-merge. **Live 2N smoke
deferred**: the `.venv` symlink target
(`/opt/aurora/26.26.0/spack/.../python-3.12.12-5zo3wzv/bin/python3`)
isn't present on the Sunspot compute nodes I tried (allocs 12467805 +
12467806). `ezpz_setup .venv` activates the env but the `ezpz` shim
script's shebang still points at the broken target and falls back to
`/usr/bin/python3`. Venv needs rebuilding before the per-the-journal
`GroupedExperts`-touching smoke can run.

### Smoke status

**Imports + syntax check green** post-merge. **Live 2N smoke
deferred to Aurora** — the project `.venv/bin/python` symlinks at
`/opt/aurora/26.26.0/spack/.../python-3.12.12-5zo3wzv/bin/python3`
which is an Aurora-only Spack build (Sunspot's nearest equivalent is
`python-3.12.12-nvje3vk` — different hash). The
`GroupedExperts`-touching smoke per the journal lesson should run
on Aurora the next time a production alloc is available.

### Action items

- Close PR #3436 with a comment pointing at PR #3450 as the
  upstream-canonical fix that landed.
- Smoke `moe_2b_ep` per the journal's "always smoke after
  `GroupedExperts` touches" lesson, once the venv invocation is
  sorted.
- Rebuild + re-yeet the `.venv` on a Sunspot compute node, then
  smoke `moe_2b_ep` to validate the PR #3450 routing_map flow per
  the journal lesson.

### Discovered during smoke attempt (2026-06-02)

`moe_2b_ep` failed at `ParallelDims.build_mesh` with
`RuntimeError: No backend for the parent process group or its backend
does not support splitting`. Root cause: `ProcessGroupXCCL` never
overrides `Backend::supportsSplitting()`. Workaround installed under
[`experiments/ezpz/xccl_split_group_workaround.py`](../xccl_split_group_workaround.py)
(monkey-patches `DeviceMesh._init_one_process_group` to fall back to
`new_group` when the accelerator backend's `supports_splitting` is
False). Full diagnosis in
[`docs/upstream-issues/xccl_split_group_unsupported.md`](upstream-issues/xccl_split_group_unsupported.md).

---

## 2026-06-01 (44th sync — CLAUDE.md perf-iters guidance)

Upstream merged in 1 commit (`b72d98648`).

- **[`b72d98648` — Have agents run perf runs with at least 10 iterations (#3403)](https://github.com/pytorch/torchtitan/pull/3403).**
  4-line addition to project-root `.claude/CLAUDE.md`: a new
  "Performance Testing" subsection instructing AI agents to use
  ≥10 training steps (`--training.steps 10`) on perf comparisons,
  so startup + warmup don't dominate. No code touched. No ezpz
  replay needed. (Our own stats A/B work for the PR #3436 reply
  already used 50-step runs; well within the guidance.)

---

## 2026-05-31 (43rd sync — interleaved multi-source dataloader)

Upstream merged in 1 commit (`221041490`).

- **[`221041490` — \[data\] Add weighted interleaved multi-source dataloader (#3063)](https://github.com/pytorch/torchtitan/pull/3063).**
  Pure additions: new `InterleavedHuggingFaceTextDataLoader`,
  `InterleavedChatDataLoader`, `HFDataSource`/`ChatDataSource`
  config wrappers, an `InterleavedDataset` weighted sampler under
  `torchtitan/hf_datasets/interleaved.py`, plus tests. Existing
  `HuggingFaceTextDataLoader` + `DATASETS` (both imported by
  `experiments/ezpz/datasets.py` and
  `experiments/ezpz/blendcorpus/blendcorpus_builder.py`) are
  unchanged. **No ezpz replay needed.** Imports smoke-tested green.

Side note: `git log HEAD..upstream/main` showed 8 unmerged commits,
but `git cherry -v` flagged 7 as patch-equivalent duplicates from
the 41st/42nd-sync bookkeeping (same situation we documented in
the 42nd-sync entry). `git merge` correctly applied only #3063 as a
file-changing commit and recorded the rest as a marker.

---

## 2026-05-29 (42nd sync — RoPE refactor + 5 smaller commits)

Upstream merged in 6 commits (`28483d0eb..065c2625d`).

- **[`28483d0eb` — RoPE refactor: Using model's max_sequence_length as the upper bound of Training.sequence_length (#3395)](https://github.com/pytorch/torchtitan/pull/3395).**
  Significant restructuring of model `update_from_config`:
  - `trainer_config` parameter renamed to `config`.
  - `seq_len > rope.max_seq_len` is now a hard `ValueError` (was a warning).
  - TP `n_heads`/`n_kv_heads` validation, MoE `deepep`/`hybridep`
    EP=1 guard, MoE `moe_force_load_balance` debug flag, and the
    `rope.max_seq_len` sync all moved from per-model overrides into
    `Decoder.Config.update_from_config`.
  - Added async out-of-bounds `_maybe_check_max_pos` inside
    `apply_rotary_emb_{complex,single_complex,cos_sin}`.
  - **Required ezpz replays**:
    - `experiments/ezpz/agpt/model.py` ([b52e64841](https://github.com/saforem2/torchtitan/commit/b52e64841)):
      rename `trainer_config`→`config`.
    - `experiments/ezpz/moe/model.py` ([b52e64841](https://github.com/saforem2/torchtitan/commit/b52e64841)):
      rename `trainer_config`→`config`, delegate base validation to
      `Decoder.Config.update_from_config`, drop the now-redundant
      rope/MoE/TP checks (kept the per-layer attention rope-field
      sync, the for_loop XPU fallback, the CP+MoE attention check,
      and `set_moe_sharding_config`). Dropped unused imports
      (`dataclasses`, `DeepEPTokenDispatcher`, `HybridEPTokenDispatcher`).
    - `experiments/ezpz/trainer.py` ([04199e522](https://github.com/saforem2/torchtitan/commit/04199e522)):
      same `trainer_config`→`config` rename at the
      `model_config.update_from_config(...)` callsite. Missed in the
      initial b52e64841 pass; caught by the 2N smoke.

### Smoke results (2026-05-29, alloc 12467655)

- `agpt_2b`: 50 steps clean in 154 s, peak 24.34 GiB (38.04%),
  ~5,850 TPS, 21.95% MFU. Matches the 2026-05-27 baseline.
- `moe_2b_ep` at LBS=2: 50 steps clean in 323 s, peak 26.99 GiB
  (42.18%), 3,135 TPS, 9.09% MFU, loss step 50 = 6.13. Matches the
  2026-05-27 baseline. Also surfaced a separate pre-existing miss
  from the 41st sync — see commit [88dbd916e](https://github.com/saforem2/torchtitan/commit/88dbd916e).

### Bonus catch-up from 41st sync

The 41st sync ([#3425](https://github.com/pytorch/torchtitan/pull/3425)
MoE shape-suffix rename) renamed `GroupedExperts` parameters from
`w1`/`w2`/`w3` to `w1_EFD`/`w2_EDF`/`w3_EFD`. We didn't smoke
`moe_2b_ep` after that sync landed, so three ezpz-side references
to the old names slipped through:

- `experiments/ezpz/moe/sharding.py`: `_GROUPED_EXPERTS_PARAM_LAYOUT` keys.
- `experiments/ezpz/moe/__init__.py`: `_depth_experts_init` keys.
- `experiments/ezpz/moe/experts.py`: `self.w[123]` reads in `_experts_forward`.

All three caught at trainer init / first forward by today's smoke
and fixed in [88dbd916e](https://github.com/saforem2/torchtitan/commit/88dbd916e).
Lesson: always smoke `moe_2b_ep` after a sync that touches
`GroupedExperts`.

- **[`92abc88e7` — Fix model test failure in #3395: rope refactor (#3448)](https://github.com/pytorch/torchtitan/pull/3448).**
  Three-file fix-forward for #3395: `common/decoder.py` TP validation
  now handles attention configs without an `n_kv_heads` field;
  `common/rope.py` accepts a pre-broadcast 4D RoPE cache; `qwen3_vl`
  signature tweak. Pure consumption — no ezpz replay.

- **[`065c2625d` — \[be\] remove redundant torch.use_deterministic_algorithms call (#3452)](https://github.com/pytorch/torchtitan/pull/3452).**
  One-line drop of a duplicate
  `torch.use_deterministic_algorithms(True)` call in
  `distributed/utils.py:set_determinism`. No ezpz impact.

- **[`3079bc32b` — \[Module\]\[Qwen3-VL\] Module-build conversion for vision encoder (#3446)](https://github.com/pytorch/torchtitan/pull/3446).**
  qwen3_vl only. No-op for ezpz.

- **[`9c94bda0f` — \[Module\]\[Flux\] Convert Flux modules to fully config-based (#3445)](https://github.com/pytorch/torchtitan/pull/3445).**
  flux only. No-op for ezpz.

- **[`c04f92fdd` — \[rl\] Add Batcher in RL Loop (#3347)](https://github.com/pytorch/torchtitan/pull/3347).**
  RL experiment only. No-op for ezpz.

### Side note on the merge bookkeeping

`git log HEAD..upstream/main` initially showed 7 unmerged commits,
but `git cherry -v HEAD upstream/main` flagged the 41st-sync MoE [8/n]
commit (`200100e7d`) as already present in our branch under a
different SHA (`56dc8e1d4`) — it had been re-applied via a previous
merge with different metadata. `git merge` correctly skipped it.

---

## 2026-05-28 (41st sync — MoE [8/n] shape-suffix rename)

Upstream merged in 1 commit (`200100e7d`).

- **[`200100e7d` — \[MoE\]\[8/n\] Use shape suffix for MoE (#3425)](https://github.com/pytorch/torchtitan/pull/3425).**
  Pure rename refactor applying the [Shazeer shape-suffix style](https://medium.com/@NoamShazeer/shape-suffixes-good-coding-style-f836e72e24fd)
  across MoE tensors (e.g. `x → x_BLD`, `routed_output → routed_output_RD`,
  `selected_experts_indices → topk_expert_ids_TK`). Touches
  `common/moe.py`, `token_dispatcher.py`, `deepseek_v3/`, `llama4/`,
  `qwen3/`, `gpt_oss/`, the optimizer, and the EP unit tests.
  Loss-comparator verified `--assert-equal` on llama4_debugmodel
  (TP=2 EP=2). Several method signatures change (e.g.
  `dispatch(x, top_scores, selected_experts_indices)` →
  `dispatch(x_TD, topk_scores_TK, topk_expert_ids_TK)`), but those
  are internal to upstream and not called from `experiments/ezpz/`.
  **No ezpz replay needed.** Imports smoke-tested green
  (`python3 -c "import torchtitan.experiments.ezpz.{agpt,moe.model}"`).

Upstream merged in 7 commits (`19c567f76..af33f7638`).

**Upstream commits (7):**

- **[`af33f7638` — \[Module\] Replace from_nn_module with native Module subclasses (#3398)](https://github.com/pytorch/torchtitan/pull/3398).**
  Deleted `models/common/{embedding,linear,rmsnorm}.py`; consolidated
  into a single `models/common/nn_modules.py` with native Module
  subclasses (`class Linear(nn.Linear, Module)`, etc.). The `Config`
  dataclass + constructor API is unchanged. **Required ezpz replay**
  ([`b052f29e4`](https://github.com/saforem2/torchtitan/commit/b052f29e4)):
  fix 3 import paths in `ezpz/agpt/__init__.py` + `ezpz/moe/model.py`.

- **[`7074b056a` — \[MoE\]\[SAC\] Use deterministic ops in MoE routing (#3146)](https://github.com/pytorch/torchtitan/pull/3146).**
  Commit message advertises `histc → bincount` swap in
  `TokenChoiceTopKRouter`/`TokenReorderer` plus `aten.topk.default`
  on the SAC save list — but **the merged diff only contains the
  save-list change**. Smoke-tested 2026-05-27
  ([report](experiments/moe/sunspot/20260527-smoke-n2-40th-sync.md)):
  `--debug.deterministic` on MoE+XPU **still fails** with the same
  `_histc_xpu` error from 2026-05-21. The `histc` call at
  `torchtitan/models/common/moe.py:262` is untouched. Verified via
  GitHub API that PR #3146's only file change is
  `activation_checkpoint.py`. Action item: file upstream issue.

- **[`7fcd9beac` — \[MoE\]\[7/n\] Keep 3D tensors through MoE, flatten inside GroupedExperts (#3423)](https://github.com/pytorch/torchtitan/pull/3423).**
  Continues the MoE refactor from PR #3386/#3389. Touches
  `models/common/moe.py`, `moe_sharding.py`, `gpt_oss/moe.py` only —
  not `deepseek_v3/model.py`. ezpz's `moe/model.py` doesn't expose
  the 2D-flatten seam directly (the MoE wrapper does it internally),
  so no replay needed. Inherits transitively.

- **[`58b034444` — Add FSDP symmetric memory configuration and related tests (#3105)](https://github.com/pytorch/torchtitan/pull/3105).**
  New `parallelism.enable_fsdp_symm_mem` config flag, plumbed
  through each model's `parallelize.py` as a new kwarg to
  `apply_fsdp`. ezpz has its own local `apply_fsdp` in
  `agpt/parallelize.py` and `moe/parallelize.py`, so the kwarg
  doesn't reach our path automatically. **Not blocking** — symm_mem
  is an optimization, and XPU's CCL likely doesn't support it
  anyway. Skip the replay; if we want it later, we wire the kwarg.

- **[`f39e12458` — Re-enable FlexAttention bitwise tests (#3331)](https://github.com/pytorch/torchtitan/pull/3331).**
  graph_trainer tests only. No-op for ezpz.

- **[`c59f8c9b2` — \[graph_trainer\] Use separate EP process groups for overlap (#3369)](https://github.com/pytorch/torchtitan/pull/3369).**
  graph_trainer only. No-op for ezpz.

- **[`78b08dd62` — \[graph_trainer\] Add DeepSeek V3 16B SDPA config (#3361)](https://github.com/pytorch/torchtitan/pull/3361).**
  graph_trainer registry entry. No-op for ezpz.

### Replays in ezpz

[**`b052f29e4` — fix(ezpz): replay PR #3398 — import Linear/RMSNorm from nn_modules**](https://github.com/saforem2/torchtitan/commit/b052f29e4).
Pure import-path swap; class API is unchanged.

### Smoke results (2026-05-27)

Job 12467455 on 2N Sunspot. Report:
[`docs/experiments/moe/sunspot/20260527-smoke-n2-40th-sync.md`](experiments/moe/sunspot/20260527-smoke-n2-40th-sync.md).

- `agpt_2b` clean (24.34 GiB, matches 2026-05-22 baseline).
- `moe_2b_ep` at new LBS=2 default clean (27.09 GiB, ~3,200 TPS,
  9.4% MFU — numerically identical to 2026-05-22).
- `moe_2b_ep` with `--debug.deterministic` **still fails**: PR #3146
  is incomplete (see PR #3146 note above).

### Action items

- File upstream issue on `pytorch/torchtitan` for the incomplete
  PR #3146 (commit message describes a `histc → bincount` swap that
  isn't in the diff).

---

## 2026-05-23 (39th sync — DebugMode numerics debugger)

Upstream merged in 1 commit (`19c567f76`).

- **[`19c567f76` — Debug Numerics with DebugMode (#3323)](https://github.com/pytorch/torchtitan/pull/3323).**
  Adds a DebugMode-based numerics debugger as `torchtitan/tools/numerics_debugging/{activation_tracer,compare_numerics}.py` (+~2 KLOC), with a corresponding `.claude/skills/numerics_debugging/` skill and a `make_fx_tracer.py` tweak under `experiments/graph_trainer/`. Captures per-op activations between two runs to spot bitwise/numeric drift (eager vs aot_fx_trace, FSDP vs no-FSDP, before vs after a refactor). **No ezpz replay needed** — pure tooling addition, doesn't change any code path ezpz exercises.

Side benefit: the new `numerics_debugging` skill is automatically picked up in this session and could be useful next time we need to bisect a silent loss-curve divergence (e.g. the kind of bug bf16-master RMSNorm-freeze was).

---

## 2026-05-22 (38th sync — MoE [6/n] dispatcher split + ChunkedCELoss/TP grad fix)

Upstream merged in 4 commits (`cfe97c605..c2a3771a4`).

**Upstream commits (4):**

- **[`da38566d3` — \[MoE\]\[6/n\] Extract local_reorder, split DeepEP/HybridEP
  dispatchers (#3389)](https://github.com/pytorch/torchtitan/pull/3389).**
  Direct continuation of PR #3386 (37th sync).
  - **Extract `local_reorder` helper** on `LocalTokenDispatcher` —
    deduplicates the histc/argsort/score-weighting block shared between
    `LocalTokenDispatcher.dispatch()` and
    `AllToAllTokenDispatcher.dispatch()`.
  - **Split `DeepEPTokenDispatcher` into `DeepEPTokenDispatcher` +
    `HybridEPTokenDispatcher`** — eliminates `comm_backend` string
    branching; config fields (`non_blocking_capacity_factor`,
    `pad_multiple`) are now class-specific. Callsites use `isinstance`
    instead of `getattr(..., "comm_backend", ...)`. The old `DeepEPMoE`
    wrapper class is gone entirely; the dispatcher classes now own that
    logic.
  - **Bundled DeepEP CUDA stream race fix** (#3413) — `torch.cuda.synchronize()`
    before `get_dispatch_layout`; XPU-irrelevant.

- **[`c2a3771a4` — \[loss\] Fix ChunkedCELoss + TP gradient placement
  mismatch (#3412)](https://github.com/pytorch/torchtitan/pull/3412).**
  Internal to `torchtitan/components/loss.py`. `GradAccumulator` used
  to wrap its buffer with the reference activation's placement
  (Replicate), but the buffer holds chunk gradients which can be
  `Partial(sum)` under TP/ColwiseParallel lm_head. Fix: capture
  `_placements` from the first added chunk. No ezpz replay needed.

- **[`b5852826b` — Fix imports for latest DeepEP (#3414)](https://github.com/pytorch/torchtitan/pull/3414).**
  Two-line change in `torchtitan/distributed/deepep/deepep.py`. XPU
  doesn't use DeepEP. **No-op for ezpz.**

- **[`3f721b4b5` — \[graph_trainer\] Fix fsdp_passes compat with
  BitsetAncestors from pytorch passes (#3416)](https://github.com/pytorch/torchtitan/pull/3416).**
  graph_trainer is a Meta-internal experiment that ezpz doesn't use.
  **No-op for ezpz.**

### Replays in ezpz

[**`d87729ad8` — fix(ezpz/moe): replay PR #3389 — isinstance dispatch on
token_dispatcher Config**](https://github.com/saforem2/torchtitan/commit/d87729ad8).
Mirror upstream's pattern in `experiments/ezpz/moe/model.py`:
- Import `DeepEPTokenDispatcher` and `HybridEPTokenDispatcher` from
  `torchtitan.models.common.token_dispatcher`.
- Replace `getattr(..., "comm_backend", "standard") in ("deepep", "hybridep")`
  with `isinstance(token_dispatcher_cfg, (DeepEPTokenDispatcher.Config,
  HybridEPTokenDispatcher.Config))`.
- Drop the dead `MoE → DeepEPMoE.Config` swap; `DeepEPMoE` no longer
  exists upstream.

ezpz doesn't actually exercise the deepep/hybridep paths on XPU (no
DeepEP kernels), but we keep the EP=1 guard so any CUDA-side ezpz
user who flips the dispatcher config to deepep gets the same error
semantics as upstream `deepseek_v3`.

### Smoke test results

Report:
[`docs/experiments/moe/sunspot/20260522-smoke-n2-38th-sync.md`](experiments/moe/sunspot/20260522-smoke-n2-38th-sync.md).

- `agpt_2b` (2N, LBS=1, GBS=24) — clean, 50 steps in 140 s, peak
  24.34 GiB, byte-comparable to the prior post-resync baseline.
- `moe_2b_ep` at LBS=1 — clean, peak 14.95 GiB vs the 37th-sync
  baseline of 15.03 GiB; TPS within 1.4%. Numerically equivalent.
- `moe_2b_ep` at LBS=2 — clean, peak 27.08 GiB, ~3,200 TPS, 9.4% MFU.
- `moe_2b_ep` at the previous registry-default LBS=16 OOMs on the
  bf16 vocab projection (`[16 × 8192, 256128] × 2 B ≈ 62.5 GiB`).
  Same pre-existing `_ep` vocab-projection OOM the 37th-sync
  follow-up flagged. Closed by pinning `moe_2b_ep` to LBS=2 in
  [`59354e43f`](https://github.com/saforem2/torchtitan/commit/59354e43f),
  mirroring
  [`f2cbc0327`](https://github.com/saforem2/torchtitan/commit/f2cbc0327)
  for `moe_debugmodel_ep`.

### Side issue surfaced

Stale `outputs/checkpoint/step-100` from a pre-PR-3159 (35th sync)
revision is no longer loadable post-merge (`Missing key in
checkpoint state_dict: layers.0.attention.qkv_linear.wk.weight.` —
Llama3 `qkv_linear` weight layout changed in PR #3159). Old checkpoint
backed up to `outputs/checkpoint-20260522-120005`; safe to delete.

---

## 2026-05-20 (37th sync — MoE clean DTensor boundaries + graph_trainer regional_inductor)

Upstream merged in `89987072b` (2 commits, `cfe97c605..963c20cba`).

**Upstream commits (2):**

- **`963c20cba` — [MoE][5/n] Refactor MoE to clean DTensor boundaries for
  shared/routed experts (#3386).** Substantial restructuring of how MoE
  TP/EP sharding is wired.
  - **Deleted:** `torchtitan/distributed/expert_parallel.py` (`ExpertParallel`,
    `TensorParallel` ParallelStyles), `ColwiseParallelWithGradPlacement`
    from `torchtitan/distributed/tensor_parallel.py`.
  - **New:** `torchtitan/models/common/moe_sharding.py` providing
    `set_moe_sharding_config(moe_cfg, *, enable_ep, enable_sp,
    expert_param_layout)` which populates `sharding_config` declarations
    on the MoE wrapper, router gate, shared experts (when present), and
    routed `GroupedExperts` — replacing the old
    `apply_moe_ep_tp(model, tp_mesh, ep_mesh)` parallelize-time pass.
  - **`GroupedExperts.parallelize`** is a new override that calls
    `super().parallelize(parallel_dims)` then
    `self.token_dispatcher.wire_meshes(ep_mesh=..., tp_mesh=...)` —
    keeping dispatch/combine mesh-aware at runtime under CooR precompile
    without an explicit pass.
  - **`MoE.forward` simplified.** Drops the explicit `isinstance(x,
    DTensor): x.to_local(grad_placements=Partial)` block at the
    top — replaced by the config-driven enter/exit redistribution
    declared on the MoE wrapper's `sharding_config`. Also splits the
    shared-experts addition out of `combine()`: shared experts run after
    `experts()` (or in parallel with DeepEP's async combine, then
    `sync_combine()` waits). Same math; different float reduction order.
  - **`GroupedExperts.forward`** drops the `shared_experts` kwarg
    accordingly.
  - **`parallelize_deepseekv3` simplified.** Old flow:
    ```
    if tp_enabled: model.parallelize(parallel_dims)
    if tp_enabled or ep_enabled: apply_moe_ep_tp(...)
    ```
    New flow:
    ```
    if tp_enabled or ep_enabled: model.parallelize(parallel_dims)
    ```
    No separate MoE pass — the config-based sharding handles both dense
    and MoE submodules in one call.
  - **`set_deepseek_v3_sharding_config`** gains `enable_ep: bool` and
    populates MoE submodule sharding configs unconditionally
    (`resolve_mesh` filters out disabled axes at runtime).
- **`83e490429` — [graph_trainer] Rework `full_inductor_compilation_pass`
  via `regional_inductor` + CPU attr migration (#3346).** Refactor of the
  graph_trainer inductor compilation pass. Touches
  `experiments/graph_trainer/` exclusively. No ezpz dependency.

**Replayed onto ezpz (PR #3386):**

| File | Change |
|------|--------|
| `experiments/ezpz/moe/parallelize.py` | Drop `apply_moe_ep_tp` function entirely + its imports (`ExpertParallel`, `TensorParallel`, `ColwiseParallelWithGradPlacement`). Replace the old "TP via configs / EP+TP via `apply_moe_ep_tp`" two-pass flow with the new single-pass `if parallel_dims.tp_enabled or parallel_dims.ep_enabled: model.parallelize(parallel_dims)`. Keep our local `apply_fsdp` (Aurora `ShardPlacementResult` workaround) and `disable_fsdp_gradient_division` (CCL backend) unchanged. |
| `experiments/ezpz/moe/sharding.py` | Add `enable_ep` kwarg to `set_moe_sharding_config` (avoids name collision with upstream's identically-named helper by importing the upstream one as `_set_moe_block_sharding_config`). Call upstream's helper on every MoE-enabled layer with `expert_param_layout = {"w1": Shard(1), "w2": Shard(2), "w3": Shard(1)}` (matches `EzpzGroupedExperts.{w1,w2,w3}` and upstream's `_GROUPED_EXPERTS_PARAM_LAYOUT` for deepseek_v3). |
| `experiments/ezpz/moe/model.py` | Pass `enable_ep=parallelism.expert_parallel_degree > 1` into our `set_moe_sharding_config` call from `update_from_config`. Update the surrounding comment. |
| `experiments/ezpz/moe/config_registry.py` | Stale-docstring scrub: drop the `apply_moe_ep_tp` mention from the 500M smoke-config docstring. |

**Replayed onto ezpz (PR #3346):** none. `experiments/graph_trainer/` only.

**Verification:** Smoke validated on Sunspot 2N, job 12467131:
- `moe_debugmodel` LBS=2 / 50 steps: loss 12.92 → 7.00 (Δ -0.01 vs 35th-sync
  baseline 7.01). Memory exactly matches baseline (16.99 GiB / 26.55%).
  TPS ~12,700.
- `moe_2b` LBS=1 / 50 steps: loss 12.95 → 6.11 (Δ -0.05 vs 35th-sync
  baseline 6.16). Memory 14.97 GiB (+0.5 GiB vs baseline 14.47 GiB,
  expected from new graph shape). TPS ~2,900.
- Both within ±0.05 nats of baseline at step 50 — fully consistent with
  PR #3386's documented behavior (graph reordering moves `shared_experts`
  add point, changing FP reduction order). `for_loop` expert backend
  fires the same warning count as baseline (5 + 17). No NaN/OOM. No
  recompilation events.

Full smoke report:
[`docs/experiments/moe/sunspot/20260520-smoke-n2-pr3386-replay.md`](experiments/moe/sunspot/20260520-smoke-n2-pr3386-replay.md).

---

## 2026-05-20 (36th sync — RL CI fixes only, no replay)

Upstream merged in `8b14712a8` (2 commits, `52a292d29..cfe97c605`).
Both touch `experiments/rl/` exclusively; ezpz does not subclass the
upstream RL actors.

**Upstream commits (2):**

- `cfe97c605` — [rl] use wandb=False in CI (#3408). README + integration
  test update to use `MetricsProcessor.Config(enable_wandb=True)` after
  the API change in #3391. Touches `experiments/rl/README.md` (+2) and
  `experiments/rl/tests/integration_tests.py` (+3). No ezpz dependency.
- `2057b5621` — [rl] fix CI timeout: vllm engine V2 teardown (#3365).
  Touches `experiments/rl/actors/generator.py` only (+5 −8). No ezpz
  dependency.

**Replayed onto ezpz:** none. Zero ezpz/{agpt,moe,qwen3} files touched
by these commits.

**Verification:** No code change required; no smoke needed. The build
state is identical to the 35th sync verification (which validated
agpt + moe end-to-end on Sunspot 2N on 2026-05-20).

---

## 2026-05-19 (35th sync — Full DTensor for Llama3 + graph_trainer churn + RL observability)

Upstream merged in `a14987132` (22 commits, `ee4e91a13..52a292d29`).

**Upstream commits touching ezpz-relevant core paths (2):**

- **`d64eabcce` — [Full DTensor] Config-based Full DTensor for Llama3
  (#3159).** Large refactor of the config-based sharding API.
  - **Breaking signature change:** `Module.parallelize(mesh)` →
    `Module.parallelize(parallel_dims)`. Each Module now self-resolves
    its SPMD submesh via `parallel_dims.get_module_mesh(axes)` from the
    axes referenced by its `NamedPlacement`s, instead of receiving a
    bare `tp_mesh` from the caller. Required for the new
    `--training.full_dtensor` mode where DP/CP/TP all participate in the
    Module's mesh.
  - `ShardingConfig` got new optional fields (`out_src_shardings`,
    `local_input_grad_placements`, `local_output_grad_placements`) —
    all default `None`, so existing callsites still construct the same
    shape.
  - `set_gqa_inner_attention_local_map` (which ezpz/agpt calls) is
    unaffected at the call site: arg-name changes (`xq/xk/xv` → `q/k/v`,
    `in_placements/out_placements` → `in_dst_shardings/out_src_shardings`)
    are internal to the helper.
  - `trainer.py` gained a `full_dtensor`-gated `parallelize_inputs` call
    and a `pred.to_local()` fallback for the `disable_loss_parallel`
    path. ezpz's `FaultTolerantTrainer` overrides `train_step` /
    checkpoint plumbing but does not override `_get_batch` or
    `forward_backward`, so it picks up both changes for free.
  - `apply_fsdp` gained an optional `dp_mesh_dims: DataParallelMeshDims`
    kwarg, only used under `full_dtensor`. ezpz/agpt's local `apply_fsdp`
    does not take the kwarg; that's fine since `full_dtensor=False` is
    the default and we don't enable it.
- **`a2a0d99e3` — RL: observability spans across trainer/generator/
  controller (#3234).** Adds `@sl.log_trace_span` decorators around RL
  actor methods. ezpz/rl uses its own `GRPOTask` registry and doesn't
  subclass the upstream RL actors, so this is a no-op for ezpz.

**Replayed onto ezpz:**

`experiments/ezpz/agpt/parallelize.py`:

- `model.parallelize(tp_mesh)` → `model.parallelize(parallel_dims)`.
  Async-TP plumbing still takes `parallel_dims.get_mesh("tp")` at the
  callsite. Module docstring updated.

`experiments/ezpz/moe/parallelize.py`:

- Same `model.parallelize(tp_mesh)` → `model.parallelize(parallel_dims)`
  swap on the dense-path TP application. `apply_moe_ep_tp` still takes
  the per-axis meshes directly (it doesn't go through
  `Module.parallelize`). Module docstring updated.

`experiments/ezpz/moe/model.py`: docstring reference to
`Module.parallelize(tp_mesh)` updated to `(parallel_dims)`.

**Other upstream commits in this batch (no ezpz impact):**

- `52a292d29` — [graph_trainer] Gate overlap_fsdp_ag_rs_pass behind a config flag (#3241).
- `8aa96acb2` — [graph_trainer] Fix eager SAC policy mm counter to reset at layer boundaries (#3397).
- `cf3c4312e` — [graph_trainer] Re-enable FlexAttention tests after upstream fix (#3394).
- `ebfceebe1` — [rl] Add TITO generator and gen metrics (#3391).
- `4238c3575` — Re-enable compile for gpt-oss integration tests (#3373).
- `6a1b334e8` — Fix optimizer state and module state coupling (#3356).
- `013890bf9` — [graph_trainer] Defer cudagraph compatibility check (#3355).
- `c9126af8a` — [graph_trainer] Add bucketing ops to precompile serialization filter (#3354).
- `9f9ae4d81` — [graph_trainer] Fix H100 CI failure from DeepEP compilation break (#3390).
- `a866d04a0` — Fix memory snapshot pickle protocol for memory visualizer compat (#3375).
- `cb7bf09ab` — ci: declare workflow-level `contents: read` on 2 workflows (#3367).
- `a670699ca` — [graph_trainer] Skip dense numerics tests due to upstream DTensor regression (#3372).
- `b64292ba1` — [graph_trainer] Remove fsdp_reshard_after_fwd_pass (#3370).
- `f0795f0d5` — [RL] - Enable experiment metrics (#3237).
- `8cdfdc236` — [rl] Better initial weight loading (#3318).
- `3781d1d2d` — Back out [graph_trainer] SAC remat fresh FakeTensor storage (#3358).
- `4614e3022` — [graph_trainer] Support multiple FSDP PGs in overlap_fsdp_ag_rs_pass (#3351).
- `d4a3c6349` — [graph_trainer] Generalize minimal_fx_tracer to module + optimizer roots (#3164).
- `cee49826b` — [graph_trainer] Fix SAC remat to produce fresh FakeTensor storage (#3343).
- `1690e0aea` — [cpu-offloading] Encode last consumer as dep arg in ao.wait (#3333).

**Verification:** `agpt/parallelize.py` and `moe/parallelize.py` import
cleanly via `.venv/bin/python -c "import ...parallelize"` post-replay;
both files round-trip the new `Module.parallelize(parallel_dims)`
signature.

**Compute-node smoke (2026-05-20, Sunspot 2N, job 12467124):** all four
configs ran 50 steps cleanly; no NaN/OOM, monotonic loss descent.

| Config              | LBS | Final loss | TPS/GPU | MFU    | Peak mem            | Report |
|---------------------|----:|-----------:|--------:|-------:|---------------------|--------|
| `agpt_debugmodel`   | 2   | 6.77       | ~37,500 | ~2.9%  | 2.60 GiB (4.06%)    | [link](experiments/agpt/sunspot/20260520-smoke-n2-postresync.md) |
| `agpt_2b` (LBS=1)   | 1   | 6.01       | ~6,100  | ~22.8% | 24.34 GiB (38.04%)  | [link](experiments/agpt/sunspot/20260520-smoke-n2-postresync.md) |
| `agpt_2b` (LBS=2)   | 2   | 6.12       | ~7,200  | ~27.0% | 44.73 GiB (69.91%)  | [link](experiments/agpt/sunspot/20260520-smoke-n2-postresync.md) |
| `moe_debugmodel`    | 2   | 7.01       | ~13,000 | ~9.0%  | 16.99 GiB (26.55%)  | [link](experiments/moe/sunspot/20260520-smoke-n2-postresync.md)  |
| `moe_2b` (LBS=1)    | 1   | 6.16       | ~2,900  | ~8.4%  | 14.47 GiB (22.62%)  | [link](experiments/moe/sunspot/20260520-smoke-n2-postresync.md)  |

`agpt_2b` at LBS=2 matches the historical [2026-04-25 n=2 baseline](experiments/agpt/sunspot/20260425-scaling-2b-venv-torch213.md)
(7,142 TPS / 27.6% MFU) within noise -- the resync did not perturb
steady-state throughput. The `for_loop` MoE expert backend (PR #13)
still fires correctly on XPU under the new parallelize signature.

Note: default `moe_2b()` is LBS=16, which OOMs on a 64 GiB Max 1550 tile
with a single 62.53 GiB allocation; LBS=1 is the safe per-GPU batch for
the for_loop path. This is a pre-existing XPU constraint, not caused by
the resync.

---

## 2026-05-13 (34th sync — RL vLLM v2 + repeat_interleave revert + graph_trainer AOT removal)

**Upstream commits (3 in batch):**

- `6f2fa2f9a` — [rl] switch to vllm v2 engine (#3330). Touches
  `experiments/rl/actors/generator.py`. ezpz/rl is unaffected — we
  don't subclass the upstream RL actors directly.
- `7b418ab30` — Revert "Avoid repeat_interleave output-size sync (#3274)"
  (#3335). Restores prior behavior in
  `models/common/token_dispatcher.py` after the optimization broke
  deepseek_v3 at TP=1 + PP=4 + EP=32 + AC=full. Pure revert; no new
  logic. ezpz/moe defers to upstream `LocalTokenDispatcher` so this
  silently restores correctness on any high-EP config.
- `1a22c2da1` — [graph_trainer] Remove deprecated AOT compile mode
  (#3327). Touches `experiments/graph_trainer/` only; no ezpz dependency.

**Replayed onto ezpz:** none. Zero ezpz/{agpt,moe,qwen3} files
touched by these commits.

**Verification:** `agpt_{debugmodel,2b,2b_real,20b,80b,80b_real}` and
`moe_{debugmodel,500m,10B_2B_sdpa}` all build cleanly post-merge.

---

## 2026-05-12 (33rd sync — `_grouped_mm` only path + graph_trainer churn)

**Upstream commits (12 in batch):**

- `b301dfa0` — **[MoE] Remove expert for-loop fallback (#3308).** Deletes
  `_run_experts_for_loop` and the `use_grouped_mm` config field from
  `models/common/moe.py`. `GroupedExperts._experts_forward` now always
  calls `torch._grouped_mm`. Upstream's argument is that
  `torch._grouped_mm` already provides a CUDA fallback path on pre-SM90
  hardware. **This breaks `experiments/ezpz/moe/model.py` which used
  `use_grouped_mm = False` as the XPU fallback** (XPU has no
  `_grouped_mm` kernel at all).
- `d57df092` — Make ChunkedCELoss support `torch.autograd.grad` (#3249).
- `5ca23a5d` — [GraphTrainer] Add Context Parallel support (#3305).
- `1a0fe3e3` — [graph_trainer] Refactor passes.py into focused modules (#3319).
- `e9dbff63` — [graph_trainer] Refactor selective activation remat to in-place (#3270).
- `2ceff82b` — [graph_trainer] Add log_timer utility for tracing step timing (#3311).
- `0fadde3b` — [graph_trainer] Fix AutoParallel input_fn to include positions tensor (#3315).
- `34801c00` — [graph_trainer] Improve SAC tagging and CPU offload pass metadata (#3321).
- `0b5e8998` — Fix precompile tests (#3316).
- `ca4c7f22` — [rl] Register customized config parser to vllm + less vllm config dependency (#3242).
- `7f602b98` — Add AGENTS.md symlinks for Codex usage (#3326).
- `7f070c93` — Enhance Lychee Link Checker (Resiliency & Performance) (#3203).

**Replayed onto ezpz:**

`experiments/ezpz/moe/`:

- New `experts.py` defining `EzpzGroupedExperts(GroupedExperts)` with a
  `compute_backend: Literal["for_loop", "grouped_mm"]` config field.
  Default `"grouped_mm"` defers to upstream; `"for_loop"` re-vendors
  the `_run_experts_for_loop` body that #3308 deleted, restoring the
  XPU / pre-SM90 path.
- New `make_ezpz_experts_config(...)` wrapper in `__init__.py` that
  calls upstream's `make_experts_config(...)` then re-wraps the result
  as `EzpzGroupedExperts.Config`. `_build_moe_layers` now threads a
  `compute_backend` kwarg (default `"grouped_mm"`) through to it.
- `model.py` `update_from_config` previously mutated
  `experts.use_grouped_mm = False` on pre-SM90 devices; that field no
  longer exists. Replaced with `experts_cfg.compute_backend = "for_loop"`
  guarded by `getattr(..., "compute_backend", "grouped_mm")` so the
  block is robust to future config-shape changes.

`experiments/ezpz/agpt/`: no replay needed; #3308's deletion was
MoE-only, and none of the other upstream commits in this batch touch
`models/llama3/` in a way ezpz/agpt depends on.

**Notes for downstream PRs:**

- Open PR #9 (Sam Wheeler — HSDP fix), #10 (Sam Wheeler —
  `batched_mm_padded` backend), and #11 (Nathan Nichols — MoE
  optimizations) all assume the pre-#3308 `GroupedExperts` shape
  (`use_grouped_mm` config field, `_run_experts_for_loop` importable
  from `models/common/moe.py`). They will need to rebase onto the
  resync'd `ezpz` and adapt to the `EzpzGroupedExperts` subclass.
  PR #10's `compute_backend` selector becomes a third option in
  `ExpertComputeBackend`; PR #11's expert-side optimizations layer
  onto the for-loop method here.

---

## 2026-05-05 (32nd sync — observability + MoE token-pad + CP fix + RL/graph_trainer churn)

**Upstream commits (11 in batch):**

- `b2cd149f` — Observability: structured logging + training instrumentation (#3176).
  Adds `torchtitan/observability/` module + `init_structured_logger()` in
  `Configurable.build()` + `@sl.log_trace_span(...)` decorators on hot
  paths in `trainer.py` and `validate.py`. Optional jsonl/database
  output for per-step timing spans.
- `d3414079` — [MoE] Pad token count to a multiple of `sp_size` in
  `AllToAllTokenDispatcher` (#3193). Internal correctness fix.
- `179d9e10` — CP AllGather on the wrong dimension (#3206). FlexAttention
  + Context Parallelism gather was on the wrong axis. Bug fix.
- `d3c96e80` — [mxfp8] Fix `MXFP8GroupedExpertsConverter` to actually swap
  `GroupedExperts` params (#3199). Quantization plumbing.
- `af8d2430` — [GraphTrainer] Skip identity-slice rewrite when start/end/step
  are dynamic Nodes (#3195).
- `706ed8d8` — [GraphTrainer] Annotate generated FX code with user source
  lines (#3194).
- `080c1d4c` — [GraphTrainer] Annotate loss region with `module_fqn` (#3207).
- `0b6a29e6` — [rl] Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  for monarch RDMA (#3221).
- `2ae13405` — [rl] add `import torch` to provisioner bootstrap (#3220).
- `0b148a2e` — [CI] Run integration tests in parallel (#3144).
- `f522db0e` — Fix commands in DSV3 readme (#3116).

**Impact on ezpz:**

- **Observability (#3176)** does NOT affect us at runtime — our
  `FaultTolerantTrainer.__init__` inlines the upstream `Trainer.__init__`
  body (FT-required) rather than calling `super().__init__()`, so the
  new `init_structured_logger()` and `@sl.log_trace_span` decorators
  on upstream `Trainer` methods don't propagate. Likewise, our
  `EzpzValidator.validate()` overrides `Validator.validate()` entirely,
  so the new `@sl.log_trace_span("eval")` decorator on the parent
  doesn't apply to us. Imports verified to still work after merge.
  If we want trace spans on the ezpz path we'd need to add the
  decorators ourselves; not blocking.
- **MoE token-pad (#3193)** — affects `AllToAllTokenDispatcher` only;
  our `moe_10b_2b_sdpa_ep` uses `comm_backend="standard"` →
  `All2AllTokenDispatcher` (different code path). Safe to take.
- **CP AllGather fix (#3206)** — ezpz never enables CP
  (`cp_degree` always 1 in our configs). Safe to take.
- All other commits scoped to `experiments/{rl,graph_trainer}/`,
  quantization, CI, or docs. ezpz doesn't depend.

**Replay into ezpz `agpt/` or `moe/`:** None needed. No
`models/llama3/`, `models/deepseek_v3/`, or `models/common/` changes
in this batch beyond the internal token_dispatcher fix.

Merge commit: `0690e67e`.

---

## 2026-05-04 (31st sync — precompile revert + PP refactor + CI baseline)

**Upstream commits:**

- `60650551` — Revert precompile PRs (#3107, #3178) to fix CI (#3212).
  Backs out the bucketing-pass + FlexAttention precompile bitwise
  deterministic-tests changes that were merged in the 2026-05-03 sync;
  the upstream PyTorch fix (pytorch/pytorch#181529) those changes
  depended on still hadn't landed on `viable/strict`.
- `db5da4b6` — Refactor pipeline parallel helpers for graph PP reuse
  (#2724). Extracts pipeline metadata + module splitting + PP
  rank-to-stage mapping out of `pipeline_llm` so graph PP can reuse
  it. Renames `build_pipeline_schedule`,
  `generate_llm_fqn_per_model_part`, and `pipeline_module_split` to
  private (underscore prefix) — they are no longer public API.
- `95ae6a00` — `ci: regenerate qwen3_moe_rocm_mi350x.txt baseline with
  actual MI350 losses (#3196)`. Loss-baseline file regen for ROCm
  MI350 CI; no production impact.

**Impact on ezpz:** None.

- The PP refactor (#2724) only renamed helpers used internally by
  `pipeline_llm`; ezpz doesn't import any of `build_pipeline_schedule`,
  `generate_llm_fqn_per_model_part`, or `pipeline_module_split`
  directly (verified via grep across `experiments/ezpz/`).
- The revert (#3212) only touches
  `experiments/graph_trainer/precompile_main.py`,
  `experiments/graph_trainer/tests/test_bitwise_deterministic.py`,
  and `experiments/transformers_modeling_backend/pipeline.py` — none
  of which ezpz depends on.
- The baseline regen is test data only.

Merge commit: `fc10014d`.

---

## 2026-05-03 (30th sync — graph_trainer only)

**Upstream commits:**

- `627126fe` — Enable bucketing pass in precompile path (#3107)
- `d27d0c36` — [GraphTrainer] Fix FlexAttention precompile bitwise
  deterministic tests (#3178)
- `14f6a75e` — [GraphTrainer][AutoDev] Fuse RMSNorm kernels via regional
  Inductor compilation (#3132). Adds `performance_passes.py` and a new
  test file.

**Impact on ezpz:** None. All 3 commits scoped to
`experiments/graph_trainer/`. ezpz doesn't depend.

**Replay status:** Clean fast-forward merge. ezpz imports verified.
No baseline re-check needed.

---

## 2026-05-01 (29th sync — RL vLLM compile-time + graph_trainer skill)

**Upstream commits:**

- `2e5f1371` — Improve compilation time (~50s → ~15s for vLLM) (#3145).
  Scoped to `experiments/rl/{generate,grpo,models}` + RL tests.
- `37fe579a` — [GraphTrainer] Add weekly report generator skill (#3200).
  One new file: `experiments/graph_trainer/.claude/weekly_report.md`.

**Impact on ezpz:** None.
- ezpz doesn't depend on `experiments/rl/` or `experiments/graph_trainer/`.

**Replay status:** Clean fast-forward merge. ezpz imports verified.
No baseline re-check needed.

---

## 2026-05-01 (28th sync — graph_trainer qwen3 + CI lint + FT llama3 attn_backend)

**Upstream commits:**

- `2b935fa3` — [GraphTrainer] Add Qwen3 MoE bitwise deterministic tests
  and fix weight-tying gradient bug (#3174). graph_trainer + qwen3 only.
- `70340f4e` — [CI] Use replace-imports-with-any (#3180). Removes
  `# pyrefly: ignore[missing-module-attribute]` comments now redundant
  with the new pyrefly config; lint-only.
- `9732db4a` — [ft] Forward attn_backend to llama3 config functions
  (#3182). 2-line change to `experiments/ft/llama3/__init__.py` —
  adds `attn_backend="sdpa"` parameter to that registry. We don't use
  `ft.llama3` (we have our own `ezpz.agpt.model_registry`).

**Impact on ezpz:** None. All three commits scoped to graph_trainer,
linter cleanups, or ft.llama3 (which we don't use).

**Replay status:** Clean fast-forward merge. ezpz imports verified.
No baseline re-check needed (no code path that affects agpt/moe changed).

---

## 2026-04-30 (27th sync — HybridEP comm_backend cleanup + autoparallel/deepseek_v3 deletion)

**Upstream commits (truly new — most others were patch-equivalent
duplicates of the ETP deprecation already replayed at `97e44a5a`):**

- `f7940d5b` — Remove stale `experiments/autoparallel/deepseek_v3/`
  (#2271). 5 files / 534 lines deleted.
- `0138bde8` — [HybridEP] Read comm_backend from model config instead
  of ParallelismConfig (#3177). Adds optional `non_blocking_capacity_factor`
  kwarg to deepseek_v3 model factory functions.
- `115f4c9c` — [HybridEP] Enable HybridEP with graph_trainer (#3007).
  graph_trainer + 1-line deepseek_v3/__init__.py change.

**Impact on ezpz:** None.
- ezpz/moe doesn't use `non_blocking_capacity_factor` (no HybridEP code path)
- We don't depend on `experiments/autoparallel/deepseek_v3/`

**Merge conflicts:** Two modify/delete conflicts on
`experiments/autoparallel/deepseek_v3/{config_registry,parallelize_deepseekv3}.py`
— ezpz had local mods to those files from a previous ETP-removal patch
sequence. Accepted upstream's deletion (we don't use the dir).

**Replay status:** Clean otherwise. ezpz imports verified.
No baseline re-check needed (no code path that affects agpt/moe changed).

---

## 2026-04-30 (26th sync — ETP deprecation + varlen window + CI)

**Upstream commits:**

- `c4b409af` — [MoE][4/n] deprecate expert tensor parallel (ETP) (#3167).
  Removes `ExpertTensorParallel` class, the `etp` mesh axis, the
  `expert_tensor_parallel_degree` and `expert_parallel_comm_backend`
  config fields, and all ETP references across models and experiments.
  `comm_backend` now lives on `moe.experts.token_dispatcher`, not on
  `parallelism`.
- `a2b5ee66` — varlen window size configurable (#3173). Adds
  `attention.window_size` plumbing for varlen attention; additive only.
- `47d3045f` — [CI] Move lychee link checker to nightly workflow (#3158).
- `efebe6de` — [GraphTrainer] Remove SAC peak-memory test from H100 CI
  (#3170).
- `4e48ebec` — Add MoE loss comparison guard to CI workflow (#3081).
- `6495ce57` — [GraphTrainer] Clean up precompile bitwise deterministic
  tests (#3169).

**Impact on ezpz:**
- `ezpz/moe/parallelize.py` imported `ExpertTensorParallel` (now deleted)
  and called `apply_moe_ep_tp` with `etp_mesh` / `ep_etp_mesh` kwargs that
  the upstream signature no longer accepts.
- `ezpz/moe/model.py` referenced `parallelism.expert_parallel_comm_backend`
  to decide between `MoE` and `DeepEPMoE`. That config field is gone;
  `comm_backend` now lives on the per-expert token_dispatcher config.
- `ezpz/agpt/`, `ezpz/qwen3/`, and the trainer don't touch ETP — no
  changes needed.
- `experiments/ezpz/moe_runs/*.json` snapshots still contain
  `"expert_tensor_parallel_degree": 1`. These are historical run records;
  not stripping. Re-running them through the current config parser would
  fail and require dropping that key.

**Replay (mirrors `c4b409af` deepseek_v3 changes):**
- `ezpz/moe/parallelize.py`:
  - Drop `ExpertTensorParallel` from the `expert_parallel` import.
  - `apply_moe_ep_tp(...)` signature: drop `etp_mesh` / `ep_etp_mesh`.
  - Drop the `etp_mesh`/`ep_etp_mesh` kwargs from the call inside
    `parallelize_moe`.
  - Collapse the `experts_mesh` / `experts_plan` selection to the two
    surviving cases (EP disabled → TP-shard experts; EP enabled →
    `ExpertParallel()`).
- `ezpz/moe/model.py`:
  - Read `comm_backend` from
    `layer_cfg.moe.experts.token_dispatcher` (matches upstream
    `deepseek_v3.model`).
  - Raise `ValueError` if `comm_backend in ("deepep","hybridep")` and
    `expert_parallel_degree == 1` (was previously implicit — now
    explicit, matching upstream).
  - Keep the `MoE → DeepEPMoE.Config` swap inside the same
    `comm_backend in ("deepep","hybridep")` branch.

**Verified:** Both modified files parse with `ast.parse`. No baseline
re-check needed — ezpz/moe doesn't run on Aurora MoE production right
now (MoE SIGABRT regression is still open from the 00b7f569 sync), so
there's nothing live to break. Will smoke when MoE work resumes.

---

## 2026-04-29 (25th sync — graph_trainer + VLM deletion + minor)

**Upstream commits:**

- `01a8b068` — [GraphTrainer] log_activation_memory_policy (#3062)
- `533795ee` — [graph_trainer] simple_fsdp unconditional for NGPU=1 (#3148)
- `a890192e` — [graph_trainer] Fix test_trace_module backends (#3155)
- `ef8e2820` — [graph_trainer] Async TP graph pass (#3129)
- `0ad6772a` — [VLM] deprecate vlm experiment (#3151) — deletes 18
  files / 2,248 lines from `experiments/vlm/`
- `a3a01604` — fix(hf_datasets): ChatDataset shuffle before split (#3131)
- `719085ae` — Use CrossEntropyLoss for torchcomms 3D compile tests (#3157)

**Impact on ezpz:** None.
- 4 commits scoped to `experiments/graph_trainer/`
- 1 commit deletes `experiments/vlm/` (ezpz doesn't depend on it)
- 1 commit touches `hf_datasets/text_datasets.py` for `ChatDataset`
  only — ezpz uses BlendCorpus or HuggingFaceFW streaming via
  `datasets.py`, not `ChatDataset`
- 1 commit is a single line in CI test config

**Replay status:** Clean fast-forward merge. ezpz imports verified.
No baseline re-check needed (no code path that affects agpt/moe changed).

---

## 2026-04-29 (24th sync — All2All token dispatcher consolidation)

**Upstream commits:**

- `20628f4e` — [MoE][3/n] consolidate EP=1 and EP>1 to all use
  `All2AllTokenDispatcher` (#3125). `AllToAllTokenDispatcher` now falls
  back to `LocalTokenDispatcher` behavior when `ep_mesh is None`.
  Default `comm_backend` changed from `None` to `"standard"`; the
  `None` → `LocalTokenDispatcher` path was removed entirely.
  `make_token_dispatcher_config` and `make_experts_config` now require
  a non-None `comm_backend`.
- `35c5d529` — [graph_trainer] Remove `apply_graph_ac` (#3147). No
  impact on ezpz (graph_trainer experiment only).

**Impact on ezpz:** `moe.model_registry()` and `_build_moe_layers()` both
defaulted `moe_comm_backend` to `None`, which is no longer valid. At
build time `make_experts_config(comm_backend=None)` raises
`ValueError: Unknown comm_backend: 'None'`.

**Replay:**
- `moe/__init__.py`: change both `moe_comm_backend: str | None = None`
  defaults to `moe_comm_backend: str = "standard"` (mirrors upstream).
  Drop the `if moe_comm_backend is not None` guard around the
  token-dispatcher rebuild loop in `model_registry` — the dispatcher is
  now always rebuilt with the user's chosen backend (or "standard" by
  default), and EP=1 is handled by the dispatcher's local-fallback path
  rather than by skipping the rebuild.

**Verified:** Both smoke configs build cleanly post-fix. Existing
`moe_debugmodel_ep` / `moe_7b_ep` configs that pass
`moe_comm_backend="standard"` explicitly continue to work (kwarg is
redundant but not wrong).

---

## 2026-04-29 (post-21st-sync regression: legacy `output.weight` checkpoint load)

**Symptom:** Both 20B continuation jobs (`8453664`, `8453665`) crashed at
checkpoint load with:

    RuntimeError: Missing key in checkpoint state_dict: lm_head.weight

The 2B continuation (`8453662`) didn't reach checkpoint load — segfaulted
on a bad node during `set_determinism()` — but would have hit the same
error.

**Root cause:** The 21st upstream sync (`b6c04698`) renamed
`Decoder.Config.output` to `Decoder.Config.lm_head`, replayed in ezpz
`03b9f486`. Production checkpoints saved before the rename
(2B step 33,700+, 20B step 4,100+) still have `output.*` keys on disk;
new code's state_dict has `lm_head.*`; DCP's strict matching crashes.

**Fix:** `experiments/ezpz/checkpoint_compat.py` monkey-patches
`CheckpointManager.dcp_load` to bridge the rename on the fly:
state_dict keys go `lm_head.*` -> `output.*` before `dcp.load`, then
back to `lm_head.*` before `model.load_state_dict`. Applied from
`train.py`, idempotent.

Verified by `utils/verify_checkpoint_compat.py` round-tripping the 20B
step-4100 `output.weight` ([256128, 5120] bf16): non-zero, finite,
sensible values.

**Lesson:** Field renames in `Decoder.Config` (and any upstream `Module`
attribute rename) need an explicit DCP backwards-compat plan. Going
forward, when replaying upstream renames, also save a fresh checkpoint
with the new naming on the next opportunity so the shim can be removed.

**Removal (2026-04-29):** Shim and verifier deleted. The bf16-tainted
production checkpoints were renamed to `*.bf16-norm-bug-20260429` and
will not be resumed from. The shim was unconditionally renaming
`lm_head` -> `output` in the load path, which BROKE auto-resume from
new-style checkpoints (the new restart writes `lm_head.*` keys; the
shim rewrote the load state_dict to ask for `output.*`, missed the
on-disk metadata). Files removed: `experiments/ezpz/checkpoint_compat.py`,
`experiments/ezpz/utils/verify_checkpoint_compat.py`. The
`patch_checkpoint_manager()` call removed from `train.py`.

---

## 2026-04-28 (23rd sync — graph_trainer experiment + ROCm CI only)

**Upstream commits:**

- `a364b4b4` — [GraphTrainer] Add full inductor compilation pass (#3141)
- `9ed1a028` — [graph_trainer] Joint graph bucketing + prefetching
  composes with SAC (#3056)
- `69761ca8` — [ROCm][CI] Re-disable experimental workflows for ROCm (#3140)

**Impact on ezpz:** None. All three commits are scoped to
`experiments/graph_trainer/` and `.github/workflows/`. No changes to
`models/`, `protocols/`, `distributed/`, `trainer.py`, or `components/`.

**Replay status:** Clean fast-forward merge. ezpz imports verified.
No baseline re-check needed (no code path that affects agpt/moe changed).

---

## 2026-04-28 (22nd sync — quantize-on-config, LocalMapInnerAttention removal, MeshAxisName rename)

**Upstream commits:**

- `6348d93d` — quantize on config instead of on model (#3127). Removes
  `protocols/model_converter.py`, drops `model_converters` from
  `JobConfig`, drops `model_converters` argument from all `parallelize_*`
  signatures. New pattern: pass `quantization=[Float8LinearConverter.Config(...)]`
  to `model_registry()`, which applies the converter to the model
  config at registry time. Also removes `FaultTolerantModelSpec` from
  `protocols/model_spec` (moved to `experiments/ft/config/job_config`).
- `b9e33527` — [Module] Remove LocalMapInnerAttention, use static
  LocalMapSpec (#2986). Replaces runtime DTensor detection in
  `LocalMapInnerAttention` with a static `LocalMapConfig` set on the
  inner-attention sharding_config via
  `set_gqa_inner_attention_local_map`. All inner attention types
  (SDPA, FlexAttention, Varlen) now inherit `Module` directly.
- `053dbf9a` — [Module] Rename MeshDimName → MeshAxisName (#3113).
  Transparent for ezpz: our sharding files use the helpers from
  `decoder_sharding`, which were updated upstream.
- + 6 minor (linter fixes, MATH backend revert, qwen3 RL cleanup,
  GraphTrainer CI, claude.md updates).

**Impact on ezpz:** Three breaking changes hit at import time:

- `from torchtitan.protocols.model_converter import ModelConvertersContainer` → gone
- `from torchtitan.models.common.attention import LocalMapInnerAttention` → gone
- `from torchtitan.protocols.model_spec import FaultTolerantModelSpec` → gone

**Replay:**

- `agpt/parallelize.py` — drop `model_converters` parameter and import.
- `moe/parallelize.py` — drop `model_converters` parameter and import.
- `agpt/__init__.py` — `LocalMapInnerAttention` → `Module` for the
  `SoftcappedFlexAttention` base class and `_ezpz_get_attention_config`
  return-type annotation. Re-import `FaultTolerantModelSpec` from its
  new location.
- `moe/model.py` — `LocalMapInnerAttention.Config` →
  `Module.Config` for `Attention.Config.inner_attention`.
- `agpt/sharding.py`, `moe/sharding.py` — add
  `set_gqa_inner_attention_local_map(layer_cfg.attention.inner_attention)`
  call so inner attention gets the static `LocalMapConfig` it now
  needs (replaces the runtime DTensor wrapper).
- `moe/__init__.py` — extend `model_registry` with `quantization`
  parameter; apply each converter to the config via `q.build().convert(config)`.
- `moe/config_registry.py` — `moe_671b()` re-registers via
  `model_spec=model_registry("671B", quantization=[...])` instead of
  setting `cfg.model_converters`.
- `ezpz/trainer.py` — drop the runtime model_converters build/convert,
  the `register_step_post_hook` post_optimizer_hook, the
  `model_converters=` kwarg from both `parallelize_fn` and `pipelining_fn`
  call sites, the `QuantizationConverter` import. Switch
  `has_quantization` to read from `model_config` via
  `torchtitan.components.quantization.utils.has_quantization`.

**Verified:** agpt + moe import cleanly, `model_registry()` returns
valid spec, `update_from_config` populates sharding_config including
the new `LocalMapConfig` on inner_attention.

---

## 2026-04-27 (21st sync — config-based DTensor sharding)

**Upstream commits:**

- `1786292d` — [Module][Full DTensor] Config-based sharding infrastructure with
  llama3 adoption (#2963). Replaces string-keyed plan dicts with `ShardingSpec`
  attached to `Module.Config`. New `protocols/sharding.py` and `protocols/module.py`.
- `8e820844` — [Module][Full DTensor] Config-based sharding for Qwen3, Llama4,
  DeepSeek V3, GPT-OSS (#2969). All models now use `Module.parallelize()`.
- `786e26f8` — ChunkedCELoss (#2937)
- `1ea5d511` — [AutoParallel] Use autoparallel_backend() for torch.compile (#3114)
- + 5 more (GraphTrainer, Qwen3VL, vLLM cache reset)

**Impact on ezpz:**

- **llama3/parallelize.py REWRITTEN** — old `parallelize_module()` API replaced
  with `Module.parallelize()`. The ezpz `agpt/parallelize.py` still uses the old
  API. **Needs replay** but deferred to avoid breaking running experiments.
- **New files:** `llama3/sharding.py`, `deepseek_v3/sharding.py`,
  `protocols/sharding.py`, `protocols/module.py`, `common/decoder_sharding.py`
- **trainer.py** — 53 lines changed (model initialization flow updated)

**Replay status (2026-04-28):**

- **agpt: DONE.** Three commits land the replay:
  - `03b9f486 fix(ezpz): unbreak imports after upstream loss/lm_head refactors`
    — drops `build_cross_entropy_loss` imports / `build_loss_fn=` kwargs
    (#2937 removed both); renames `output=Linear.Config(...)` to
    `lm_head=Linear.Config(...)` (Decoder.Config field rename); ezpz/trainer.py
    switches to `config.loss.build(compile_config=...)`.
  - `472f4743 refactor(ezpz/agpt): replay config-based DTensor sharding`
    — adds `agpt/sharding.py` and `agpt/model.py`. Rewrites
    `agpt/parallelize.py` as a thin orchestrator that calls
    `model.parallelize(tp_mesh)` instead of the old `parallelize_module()` plan.
    Preserves agpt-specific `disable_fsdp_gradient_division`
    (force_sum_reduction for CCL/XPU), the `capture_scalar_outputs=False`
    reset after compile, and the `[norm, lm_head]` joint FSDP grouping.
  - Smoke test: 2N debug-scaling pending.
- **moe: DONE.** Same shape of replay against deepseek_v3:
  - New `moe/sharding.py` mirrors `models/deepseek_v3/sharding.py` but
    binds against `experiments.ezpz.moe.model.Attention` (our MLA Attention
    is a separate class from upstream's, even though structurally identical).
  - `moe/model.py`: extends `moeModel.Config.update_from_config` to call
    `set_moe_sharding_config` after the existing rope/MoE sync logic.
  - `moe/parallelize.py`: rewritten as a thin orchestrator. The non-MoE TP
    plumbing (`apply_non_moe_tp` with manual ColwiseParallel/RowwiseParallel/
    SequenceParallel/PrepareModuleInput plans for attention + norms +
    dense FFN) is gone — replaced by `model.parallelize(tp_mesh)`.
    `apply_moe_ep_tp` is kept (mirrors upstream — MoE blocks are still
    parallelized at parallelize-time, not via sharding_config).
    `apply_fsdp` is still inlined locally (avoids `ShardPlacementResult`
    import which doesn't exist in Aurora's PyTorch) and includes the
    Shard(0) fallback for when expert hidden dim isn't FSDP-divisible.
    Per-block `block.compile(backend=...)` workaround kept (XPU can't do
    fullgraph=True for MoE routing).
  - Smoke build verified locally: imports + `update_from_config` +
    `Module.parallelize(1D mesh)` + meta `cfg.build()` all work on the
    moe `debugmodel` flavor.
- **qwen3: REMOVED.** ezpz/qwen3 had drifted significantly from upstream
  (single `layer:` template vs upstream's `layers: list`, custom
  `__init__(config, *, layer_id, dim, n_layers)` block constructor,
  `self.output` references, no `lm_head` slot in qwen3_configs entries).
  README marked it "still under development" and no production jobs ever
  used it. Removed via `git rm -r` rather than carry the replay debt
  for unused code. History retained — restore with
  `git checkout <parent-sha> -- torchtitan/experiments/ezpz/qwen3` if
  ever needed.

**Float8 tensorwise TP:** dropped from `agpt/parallelize.py` during the
replay. The new sharding API doesn't expose an equivalent yet
(`Float8ColwiseParallel` etc. were tied to the old plan API). We weren't
using it in production. Revisit when float8 lands in the new API upstream.

---

## 2026-04-27 (20th sync)

**Upstream commits:**

- `cca3be50` — Fix reproducible training resume across epoch boundaries for
  map and streaming datasets (#3008). Fixes two bugs in `HuggingFaceTextDataset`
  and `ChatDataset` related to checkpoint resume after epoch re-loop.
- `a7205469` — [rl] Env rollout based + controller refactor (#3073). Refactors
  upstream RL experiment (not our ezpz/rl).

**Changes required in ezpz:** None. Clean merge. Verified `_validate_dataset`
still exists and is compatible with our `datasets.py` monkey-patch.

**No replay needed:** Neither commit touches `llama3/`, `deepseek_v3/`, or
`models/common/`.

---

## 2026-04-25 (19th sync)

**Upstream commits:**

- `bfc2914b` — Use `current_accelerator` for device in AutoParallel calls to enable XPU (#3092)
- `eb518a1d` — Add fused QKV support to Qwen3-VL state_dict_adapter (#3102)
- `42b73643` — Fix SAC test compatibility with PyTorch indexed storage (#3098)
- + 11 more (GraphTrainer CPU offload, CI, ROCm)

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-24 (18th sync — torch 2.10 XCCL fixes + DTensor TP revert)

**Context:** Investigating and fixing training hangs on torch 2.10
(`aurora_frameworks-2025.3.1`) with the XCCL backend. Also fixing
80B TP=2 regression on both torch 2.10 and 2.13.

**Root causes identified:**

1. **Blendcorpus barrier hang (torch 2.10):** The XCCL C++ backend
   ignores `opts.device` for `barrier()` operations, defaulting all
   ranks to device 0. This causes hangs during blendcorpus dataset
   building which uses `barrier(group=mpu.get_data_parallel_group())`.

2. **TP=2 forward pass hang (torch 2.10):** Removing the IPEX import
   (`import intel_extension_for_pytorch`) in the 17th sync broke TP
   collectives on torch ≤2.10, because IPEX provides XPU operator
   overrides that the XCCL backend relies on.

3. **80B AC + compile crash (torch 2.13):** The `use_local_output=False`
   DTensor TP change (`fc3880c5`) causes `DeviceMesh` objects to leak
   into the AOT autograd saved state, triggering
   `AssertionError: expected all tensors_saved_with_vc_check to be Tensors`.
   This is a PyTorch bug — AC's version check doesn't handle non-Tensor
   objects from DTensor-parallelized modules.

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `blendcorpus/blendcorpus_builder.py` | Gloo barrier workaround: temporarily replace `dist.barrier` with a CPU-side gloo barrier during dataset building when `bound_device_id` is None | `312045b3` |
| `train.py` | Re-enable IPEX import gated on `torch.__version__ < "2.11"` | `312045b3` |
| `agpt/parallelize.py` | **Revert** `fc3880c5`: restore `use_local_output=enable_sp` (pre-DTensor-TP default). The full DTensor TP requires a newer torch that handles DeviceMesh in AC autograd context. | `8e9ebc23` |

**Verified on Sunspot (2 nodes, 24 XPU tiles):**

| Config | torch 2.10 | torch 2.13 |
|--------|-----------|-----------|
| agpt_2b (TP=1) | PASS | PASS |
| agpt_20b (TP=1) | PASS | PASS |
| agpt_80b (TP=2, compile) | PASS (22.5 tflops) | PASS w/o compile (49 tflops) |
| moe_7b | PASS | PASS |

**80B status by torch version:**

| Torch | Compile | AC | Result |
|-------|---------|-----|--------|
| 2.10 | ON | full | PASS (with IPEX, 22.5 tflops, 7.5% MFU) |
| 2.13 | OFF | full | PASS (49 tflops, 16.4% MFU) |
| 2.13 | ON | full | FAIL (DeviceMesh in AOT autograd — upstream bug) |

---

## 2026-04-23 (17th sync)

**Upstream commits:**

- `703b72ef` — [full DTensor] Use all DTensor for Qwen3 and llama4 at TP region (#2149)
- `95a25420` — fix(hf_datasets): shuffle HuggingFaceTextDataset on re-loop (#3023)
- `d52d2475` — [rl] Generator refactor (#3001)
- `a676793a` — [rl] Rename inference example (#3045)
- `0de35f96` — [profiler] Suppress Callable field from tyro CLI parsing (#3038)
- + 10 more (GraphTrainer, CI, ROCm)

**Breaking changes in `models/llama3/parallelize.py`:**

- `use_local_output=True` → `use_local_output=False` for embed_plan,
  norm_plan, and rowwise_output_plan. TP now keeps tensors as DTensors
  instead of converting to plain tensors.

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `agpt/parallelize.py` | Replay `use_local_output=False` for embed, norm, rowwise plans | `fc3880c5` |
| `agpt/parallelize.py` | **Reverted in 18th sync** — causes hangs on torch 2.10 and AC crash on 2.13 | `8e9ebc23` |

---

## 2026-04-20 (16th sync)

**Upstream commits:**

- `dd0cbe65` — [GraphTrainer] Remove compile_with_inductor annotation from qwen3 FlexAttention (#3019)
- `ac154e60` — [GraphTrainer] Remove unused standalone GraphTrainerConfig dataclass (#3018)
- `526c7de2` — [graph_trainer] Fix test_bitwise_deterministic AttributeError (#3028)
- `4a61bd87` — Update .md files to use --profiler (#3026)
- `a91f57bd` — [graph_trainer] Add MANIFESTO.md (#3014)
- `fdc71a30` — [Typing] Remove unused pyrefly ignores in token_dispatcher (#3027)

**Files changed:** `experiments/graph_trainer/`, docs, `models/common/token_dispatcher.py` (typing only).

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-20 (15th sync)

**Upstream commits:**

- `08da451f` — [Typing] Pyrefly: --remove-unused-ignores during pre-commit (#3010)

**Files changed:** 35 files across models/ and distributed/ — removing unused
`# pyrefly: ignore` comments. No functional changes.

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-18 (14th sync)

**Upstream commits:**

- `7cec1660` — [MoE][2/n] Move EP setup from trainer to config registry and model_registry params (#2960)
- `ca46729b` — Update models/README.md (#3012)
- `518d708f` — Todo debt tracker updates (#3011)
- `114fedc9` — fix CP n_tokens_seen overcounting (#2990)
- `de7fc7bd` — Feature/rfc 2408 compute comms overlap (#3020)
- `ab87f584` — ci: install torchvision in transformers backend workflow (#3002)
- `09ea7d8e` — [MoE][1/n] Introduce token dispatcher and replace token reorderer (#2842)
- `c88cfb03` — Add Qwen3-14B GRPO config and 14B_varlen model registry entry (#2941)
- `d2adfd99` — [graph_trainer] Add debug_graph_passes config (#3003)
- `ae4b0a7a` — Unbreak CI (#2999)
- `ad7a8653` — Fused QKV GQAttention implementation (#2878)
- `aa0214b8` — [ROCm][CI] Turn off ROCm CI on experimental workflows (#2874)
- `2359c2f5` — [rl] Remove test_bitwise_identity.py (#2997)
- `bdbd6582` — [graph_trainer] Copy forward metadata to backward subgraphs (#2875)
- `132683a2` — [graph_trainer] Add torch.no_grad() and graph-based SAC (#2766)
- `5e46f947` — [GraphTrainer] Enable FlexAttention bitwise deterministic tests (#2989)
- `d3918650` — [ez][graph_trainer] fix comment (#2996)
- `1c4e18b9` — [graph_trainer] Add CooR precompile support (#2975)
- `ea6a1cdf` — [GraphTrainer] Fix custom_codegen_pass hang (#2993)
- `dafd87a9` — [GraphTrainer] Disable custom_codegen_pass and clean up (#2992)
- `8b7a85cc` — Fix memory snapshot hang with aot_fx_trace codegen (#2991)
- `be09084b` — [GraphTrainer] Add custom codegen pass with dual-path profiling (#2955)

**Major breaking changes:**

1. **Attention backend abstraction:** `inner_attention`/`mask_type` params replaced
   with `attn_backend: str` + `get_attention_config()` helper
2. **Fused QKV:** `GQAttention.Config` now uses `qkv_linear: BaseQKVLinear.Config`
   instead of separate `wq`/`wkv`; `make_gqa_config()` takes `fuse_qkv` param
3. **Token dispatcher:** `TokenReorderer` removed from `moe.py`, replaced by
   `LocalTokenDispatcher` and subclasses in new `token_dispatcher.py`
4. **Profiler migration:** `torchtitan.tools.profiling` deleted, replaced by
   `torchtitan.tools.profiler` with `Profiler` class
5. **EP config refactor:** `score_before_experts` moved from `MoE.Config` to token
   dispatcher; `make_experts_config()` now requires `top_k` param

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `trainer.py` | Migrate `maybe_enable_profiling`/`maybe_enable_memory_snapshot` to `Profiler.build()` | `e9022648` |
| `agpt/__init__.py` | Replace `inner_attention`/`mask_type` with `attn_backend`/`fuse_qkv`; add `_ezpz_get_attention_config()` XPU-aware wrapper; remove deepcopy overlay functions | `8f6d5cad` |
| `agpt/parallelize.py` | Add `FusedQKVLinear` import and detection; branching TP plan for fused vs unfused QKV | `8f6d5cad` |
| `moe/__init__.py` | Replace `inner_attention`/`mask_type` with `attn_backend`; update `make_moe_config` (remove `score_before_experts`); update `make_experts_config` (add `top_k`, `comm_backend`) | `9d3f3823` |
| `moe/parallelize.py` | Remove `DeepEPExpertParallel`/`ReordererSequenceParallel` imports; remove `hybridep_non_blocking_expert_capacity_factor` reference; EP now handled by token dispatcher | `9d3f3823` |

---

## 2026-04-15 (13th sync)

**Upstream commits:**

- `98ec7b4f` — [rl] Add batched RL training with varlen sequence packing (#2906)

**Files changed:** `experiments/rl/` only (actors, types, config_registry).

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-15 (12th sync)

**Upstream commits:**

- `0610235b` — Add bf16 optimizer state support via step pre-hook (#2732)

**Files changed:** `components/optimizer.py`, `docs/bf16_optimizer_states.md`, tests.

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-15 (11th sync)

**Upstream commits:**

- `5242bdf7` — Enable per-layer compile with or without MoE (#2741)
- `74485ea3` — Update pytorch nightly to cu13 (#2945)
- `42170d8a` — Revert FlexAttn max_autotune default to True (#2964)

**Breaking changes:**

- `distributed/compile.py` — consolidated `apply_compile_dense` and
  `apply_compile_sparse` into single `apply_compile`. Unconditionally sets
  `torch._dynamo.config.capture_scalar_outputs = True`.

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `agpt/parallelize.py` | Update import from `apply_compile_dense` to `apply_compile`; reset `capture_scalar_outputs = False` after apply for dense models (prevents unbacked symbol crash in compiled loss with TP + loss_parallel) | `d09d9708`, `e8cbb8ef` |

---

## 2026-04-14 (10th sync)

**Upstream commits:**

- `b35ca339` — [GraphTrainer][AutoDev] Extract remove-noop graph passes into dedicated module (#2952)
- `6d8c7e90` — [GraphTrainer] Update bitwise hash (#2962)

**Files changed:** `experiments/graph_trainer/` only (pass refactoring).

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-14 (9th sync)

**Upstream commits:**

- `6f7a6a79` — [CI] Fix torchvision::nms error in RL integration tests (#2959)
- `4f73d027` — [AutoDev] Restrict agent to only read actionable board items (#2953)
- `f5ecda7e` — [GraphTrainer] Enable regional_inductor for GraphTrainer (#2869)
- `b245fcaa` — [RL] Two small fixes in `inference_example.py` (#2944)
- `c630d30f` — [rl] Add torchcomms installation to setup instructions and remove xformers (#2943)

**Files changed:** `experiments/graph_trainer/`, `experiments/rl/`, CI workflows only.

No changes to `models/`, `distributed/`, or `trainer.py`.

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-13 (8th sync)

**Upstream commits:**

- `878041cb` — [Bugfix] Reenable llvm with triton pin update (#2873) <!-- codespell:ignore-line -->

**Files changed:** `models/common/attention.py` — removed `DISABLE_LLVM_OPT=1`
env var workaround. The upstream Triton pin (pytorch/pytorch#179586) fixed
the LLVM change that caused FlexAttention failures.

**Changes required in ezpz:** None. We don't use FlexAttention on XPU.

---

## 2026-04-13 (7th sync)

**Upstream commits:**

- `5c02bb54` — Enable 2 tier compilation with flex attention (#2929)
- `9f055b43` — [AutoDev] Default FlexAttn max_autotune to False (#2935)

**Files changed in `models/common/`:**

- `models/common/attention.py` — `FlexAttention.inductor_configs` changed:
  `wrap_inductor_compiled_regions` True (was False),
  `max_autotune` False (was True),
  `coordinate_descent_tuning` False (was True).

**Changes required in ezpz:** None. Our agpt configs use
`XPUScaledDotProductAttention` (not FlexAttention), and MoE configs use
`ScaledDotProductAttention` via the `_sdpa` variants. FlexAttention is only
used by `moe_debugmodel_flex_attn` and `moe_10b_2b` (non-SDPA), which are
not run on XPU.

---

## 2026-04-12 (6th sync)

**Upstream commits:**

- `dba7154b` — [GraphTrainer][AutoDev] Add remove_identity_slice_pass graph pass (#2920)
- `b9e8d1d1` — [GraphTrainer][AutoDev] Add remove_identity_view_pass graph pass (#2919)
- `314577bc` — [GraphTrainer][AutoDev] Add remove_detach_pass graph pass (#2917)

**Files changed:** `experiments/graph_trainer/passes.py`, `experiments/graph_trainer/tests/test_passes.py` only.

No changes to `models/`, `distributed/`, or `trainer.py`.

**Changes required in ezpz:** None. Clean merge.

---

## 2026-04-11 (5th sync)

**Upstream commits:**

- `12979c66` — [Qwen3VL] add qwen3 vl (#2409)
- `ab598d9c` — Skip parallelize_fn for seed checkpoint creation (#2928)
- `a5a60cc2` — [DeepEP] hide buffer init from sac (#2794)
- `dd33cde0` — TODO Debt Tracker (#2887)
- `1f9c677a` — [GraphTrainer] Nightly scout hands off (#2933)
- `98ff51e0` — [rl] Update monarch version in README (#2930)

**Files changed in `models/llama3/` and `models/deepseek_v3/`:**

- `models/llama3/parallelize.py` — removed `gradient_divide_factor` param from
  `apply_fsdp`, `disable_fsdp_gradient_division` moved to `distributed/fsdp.py`
- `models/deepseek_v3/parallelize.py` — same: removed `gradient_divide_factor`

**Breaking changes in `distributed/`:**

- `distributed/parallel_dims.py` — removed `fsdp_gradient_divide_factor` property
- `distributed/fsdp.py` — added `disable_fsdp_gradient_division` function
  (previously each model had its own copy)

**Changes required in ezpz:**

| File | Change | Status |
|------|--------|--------|
| `moe/parallelize.py` | Remove `gradient_divide_factor` from `apply_fsdp` call | Done |
| `moe/parallelize.py` | Replace `apply_compile_sparse` with per-block compile without `fullgraph=True` — MoE routing dynamic shapes cause `FailOnRecompileLimitHit` after upstream `00b7f569` removed `maybe_enable_amp` context boundary | Done |
| `moe/__init__.py` | Add `_10b_2b_sdpa()` variant using SDPA instead of FlexAttention — FlexAttention triggers `torch.autocast(dtype=torch.float32)` in MoE router which XPU doesn't support | Done |
| `moe/config_registry.py` | Add `moe_10b_2b_sdpa()` config entry | Done |
| `agpt/parallelize.py` | No changes needed — doesn't use `gradient_divide_factor` | OK |

**Note on MoE compile breakage:**

Upstream `00b7f569` (merged in 4th sync) removed `maybe_enable_amp` from
`trainer.py`'s `forward_backward_step`. This changed how `torch._dynamo`
traces MoE models — the context manager previously provided a graph boundary
that prevented recompilation. Without it, `fullgraph=True` in
`apply_compile_sparse` hits the recompilation limit on MoE routing's dynamic
expert dispatch. Fixed by applying compile per-block without `fullgraph=True`
in the ezpz MOE parallelize.

**Note on FlexAttention + MoE on XPU:**

The `10B_2B` config uses `FlexAttention` which calls
`torch.autocast(device_type="xpu", dtype=torch.float32)` in the MoE router
(`torchtitan/models/common/moe.py:231`). XPU autocast only supports bf16/fp16,
not fp32, causing a crash. Added `10B_2B_sdpa` variant that uses SDPA with
causal masking instead.

**Verified working (2026-04-11):**

| Config | compile | Status |
|--------|---------|--------|
| `moe_debugmodel` | enabled | OK |
| `moe_debugmodel` | disabled | OK |
| `moe_10b_2b` | enabled | FAIL — FlexAttention fp32 autocast on XPU |
| `moe_10b_2b_sdpa` | enabled | Testing |

---

## 2026-04-10 (4th sync)

**Upstream commits:**

- `00b7f569` — [FSDP2] replace amp and replicate with fully_shard (#2900)
- `7ef10559` — add CITATION.cff file (#2925)
- `55658e93` — [RL] Make reference model and KL penalty optional (#2750)
- `6930593b` — [GraphTrainer] Add bitwise deterministic test to H100 CI (#2921)
- `e24e465c` — [GraphTrainer] Changed tagging flex_attn via graph_pass (#2924)

**Files changed in `models/llama3/` and `models/deepseek_v3/`:**

- `models/llama3/parallelize.py` — removed `apply_replicate`, removed
  `fsdp_enabled` / `dp_replicate_enabled` branching, always use `fully_shard`
- `models/deepseek_v3/parallelize.py` — same refactor as llama3

**Breaking changes in `distributed/` and `trainer.py`:**

- `distributed/utils.py` — removed `maybe_enable_amp()` function. AMP is now
  handled internally by `fully_shard`'s `MixedPrecisionPolicy`.
- `distributed/parallel_dims.py` — `_mesh_exist` now returns `True` for `"fsdp"`
  always, so FSDP mesh exists even at degree 1.
- `trainer.py` — removed `self.maybe_enable_amp` from `forward_backward_step`,
  breaking MoE compile with `fullgraph=True` (see note above).

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `agpt/parallelize.py` | Removed `apply_replicate`, always use `fully_shard` | `5930b392` |
| `moe/parallelize.py` | Same: removed `apply_replicate` import and usage | `5930b392` |
| `trainer.py` | Removed `maybe_enable_amp` references (2 locations) | `6a2a09ec` |

---

## 2026-04-10 (3rd sync)

**Upstream commits:**

- `00b7f569` — [FSDP2] replace amp and replicate with fully_shard (#2900)
- `7ef10559` — add CITATION.cff file (#2925)
- `55658e93` — [RL] Make reference model and KL penalty optional (#2750)
- `6930593b` — [GraphTrainer] Add bitwise deterministic test to H100 CI (#2921)
- `e24e465c` — [GraphTrainer] Changed tagging flex_attn via graph_pass (#2924)

**Files changed in `models/llama3/` and `models/deepseek_v3/`:**

- `models/llama3/parallelize.py` — removed `apply_replicate`, removed
  `fsdp_enabled` / `dp_replicate_enabled` branching, always use `fully_shard`
- `models/deepseek_v3/parallelize.py` — same refactor as llama3

**Breaking changes in `distributed/`:**

- `distributed/utils.py` — removed `maybe_enable_amp()` function. AMP is now
  handled internally by `fully_shard`'s `MixedPrecisionPolicy`.

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `agpt/parallelize.py` | Removed `apply_replicate`, removed `fsdp_enabled` branching, always use `fully_shard` | `5930b392` |
| `moe/parallelize.py` | Same: removed `apply_replicate` import and usage, always use `fully_shard` | `5930b392` |
| `trainer.py` | Removed `maybe_enable_amp` references (2 locations) | `6a2a09ec` |

---

## 2026-04-10 (2nd sync)

**Upstream commits:**

- `5470cc7e` — GQAttention: Combine `q_norm` and `k_norm` into `qk_norm` (#2872)
- `4b45999f` — [GraphTrainer] Add FlexAttention bitwise deterministic tests (#2903)

**Files changed in `models/llama3/` and `models/deepseek_v3/`:**

- Neither `models/llama3/` nor `models/deepseek_v3/` changed.

**Breaking changes in `models/common/`:**

- `models/common/attention.py` — `GQAttention.Config` renamed `q_norm` and
  `k_norm` fields to a single `qk_norm` field. Removed the `__post_init__`
  validation that checked both were set together.

**Changes required in ezpz:**

| File | Change | Commit |
|------|--------|--------|
| `qwen3/__init__.py` | Updated 12 config entries from `q_norm=..., k_norm=...` to `qk_norm=...` | `4fe7aa48` |

`agpt` and `moe` were unaffected — `agpt` doesn't use QK norms, and `moe` has
its own `q_norm` field on a custom `DeepSeekAttention` config (not `GQAttention`).

---

## 2026-04-10 (1st sync)

**Upstream commits:**

- `8328876d` — [RL] Fix RL h100 workflow + `enable_gqa` flag in attention (#2891)
- `3c811045` — [GraphTrainer] Document aot_fx_trace compilation mode (#2912)

**Files changed in `models/llama3/` and `models/deepseek_v3/`:**

- Neither changed.

**Changes in `models/common/`:**

- `models/common/attention.py` — added `enable_gqa` parameter to
  `FlexAttention.forward()` and `ScaledDotProductAttention.forward()`.
  The ezpz branch already had the `VarlenAttention` forwarding for
  `enable_gqa`, which matched the upstream addition — no conflict.

**Changes required in ezpz:**

- None. Clean merge.

## 2026-07-22 -- sync upstream/main (15 commits, clean merge)

Merged `upstream/main` into `ezpz` (merge-base fbceec07e). Auto-merged with ZERO
conflicts; the ezpz tree was untouched by the merge.

**Notable commits:**
- `cadbf3791` (#3950) -- **readline-import VLLMGenerator-hang fix.** The canonical
  upstream fix for the exact readline->tcsetattr->SIGTTOU bug we monkeypatched
  this session (stops Monarch's bg-spawned vLLM generators). Now in
  `experiments/rl/train.py` as a proactive readline-import. Next GRPO run can drop
  the ezpz monkeypatch.
- `0fb45d4ad` (#3894) -- override system allows kwargs from CLI + config
  (`config/override.py`, +271 lines).
- `5059f32c5` (#3937) -- [spmd_types] VarlenAttention: remove hardcoded spmd_types.
- `af35cfb15` (#2679) -- MoE support in the transformers_modeling_backend
  (experiments/transformers_modeling_backend/, NOT our path).
- `7463c1646` (#3732), `d93d7d03b` (#3962, transformers 5.9 tokenizer download),
  `7e3f2ebc2` (#3919 trainer to_dict), qwen3_5 / TPU-flops / CI: tangential.

**Replay (llama3->agpt, deepseek_v3->moe):**
- `models/llama3/`: NO changes -> no agpt replay.
- `models/common/attention.py`: NO change -> agpt attention untouched (important:
  the in-flight B3 SFT pretokenize is unaffected).
- `models/deepseek_v3/config_registry.py`: +37 lines = MXFP8 quantization
  (`deepseek_v3_debugmodel_mxfp8` + fused_swiglu override-naming). B200/sm_100
  CuTeDSL-kernel-specific; NOT applicable to XPU moe. No functional moe replay
  needed; noted only.

**Re-smoke:** the plan's Task 4 (2N SFT smoke @ 8192) is the natural re-smoke gate
on the merged code before the 8N B3 run (satisfies the smoke-after-pull rule).

## 2026-07-24 -- sync upstream/main (#3926 RL rename, clean merge + replay)

Merged upstream/main (1 commit: 725b995d3 "[rl] simple rename changes (#3926)").
Clean auto-merge, ezpz tree untouched by the merge itself. BUT #3926 renamed two
AsyncLoopConfig fields our RL overlay passes:
  - num_groups_per_train_step -> num_prompts_per_train_step
  - group_size                -> num_samples_per_prompt
REPLAY: renamed ONLY the kwargs passed to AsyncLoopConfig(...) in
reason_agpt/config_registry.py and alphabet_sort_agpt/config_registry.py (the
helper functions' own param names num_groups_per_train_step/group_size are kept
for minimal churn; they now map to the new kwarg names at the call site). Verified
by AST: merged controller.py AsyncLoopConfig accepts {num_prompts_per_train_step,
num_samples_per_prompt}; both overlay files now pass exactly those. Without this
replay the next GRPO run would fail with an unexpected-kwarg TypeError.

## Sync 2026-07-29 (aa0d9ca63) -- 2 commits, both low-relevance, clean

Merged upstream/main (was 2 behind). Both commits touch NOTHING on our XPU/dense-agpt path:
- `1c40dd26a` Fix AMD 8-GPU CI (#3896): the distributed/utils.py set_determinism change is
  GATED on `torch.version.hip is not None` (ROCm only) -- the else branch (XPU/CUDA) is
  byte-identical to before, so it's a no-op for us. + ROCm loss test fixtures.
- `b3a13eed9` MinimalAsyncEP int32 overflow fix in top-k kernels (#3969): MoE expert-parallel
  kernel; we run dense agpt-2b, not MoE -- irrelevant to current work, harmless hygiene.
Merge clean (5 files, zero ezpz files touched, zero conflicts). Now 0 behind upstream.

## Survey 2026-09-06 (966befce6) -- 64 commits pending, NOT merged; here is what to watch

Surveyed, not merged. Two 80B captures were mid-flight and folding in 64
commits would make any new failure ambiguous. Recording the analysis so the
merge is cheap when the machine is quiet.

Diverged at `6ee6d5d53` (2026-08-30); upstream tip `966befce6`.

**Zero upstream commits touch `experiments/ezpz`** -- `git diff --name-only
ezpz...upstream/main | grep -c experiments/ezpz` returns 0. So no conflicts in
our own code; the risk is entirely in core files we import from.

### Symbols we import that upstream changed

`torchtitan/components/loss.py` -- we import `BaseLoss`, `CrossEntropyLoss`,
`ChunkedLossWrapper`, `IGNORE_INDEX`. **All four still present.** The only
signature change is a method rename:

```
-    def typecheck_forward(
+    def spmd_typecheck(
```

`zloss.py` overrides only `__init__` and `__call__`, so it does not inherit
that rename -- checked, not assumed. A preserved NAME with a changed contract
is the dangerous case here, not a deleted one.

### The four to watch, in the order I would actually worry

1. **`#4398` [data] Compute valid-token counts during collation.** Rewrites the
   per-microbatch `IGNORE_INDEX` scan that used to run host-side in
   `Trainer.train_step`. That is the gradient-accumulation path -- the same one
   examined for the GAS work, where `local_valid_tokens` sums all microbatches
   before the all-reduce. Highest chance of a silent numerics shift.
2. **Checkpoint cluster `#4187` / `#4188` / `#4197` / `#4270` / `#4474`** --
   moves discovery and retention into `BaseCheckpointManager`, routes saves
   through a `torch_checkpointing` backend, adds retention exemptions, and
   fixes partially-initialized optimizer state. We subclass `CheckpointManager`.
   Relevant precedent: pinned prod clones already break on optim-statedict
   changes (see the pre-#3623 note), so this cluster deserves a resume test on
   a real checkpoint, not just an import check.
3. **`#4382` Preserve Adam first-step state during optimizer initialization.**
   Optimizer init, adjacent to the SophiaG/NaN work. Worth a numerics check
   with `--debug.seed=42 --debug.deterministic`.
4. **`#4328` refactor max_context_length.** I first called this the highest
   risk and that was wrong. `max_context_length` is UNCHANGED upstream --
   still `configs.py:51`, same 2048 default, with a validation guard added.
   The PR changes `seq_len` in model specs and config registries, not the
   `--training.max-context-length` flag our scripts pass. The one seam is
   `agpt/config_registry.py:291`, where our own `agpt(seq_len=...)` parameter
   assigns `cfg.training.max_context_length = seq_len`. Verify that line
   post-merge; do not assume the flag carries.

Also present but irrelevant to us: DeepSeek V4 (`#3634`), Kimi K3 EP
(`#4314`/`#4446`), Qwen3.8 (`#4355`), an MxFP8 overhaul (`#4203`), and Forge
deprecated under experimental (`#4456`).

### Recommended order when merging

Smoke at 2N first per the standing rule, then check in this order: a resume
from a real checkpoint (2), a seeded loss/grad_norm comparison (1 and 3), and
`config_registry.py:291` by inspection (4).

---

## Sync 84 addendum: installing the three new deps on ALCF

`renderers==0.1.11` and `torch_remat` became REQUIRED and are hard-imported on
paths ezpz reaches, so nothing imports until they are present. Two hazards:

**1. `torch_remat` declares `torch>=2.10.0`.** A plain
`pip install torch_remat` will happily resolve that by pulling **CUDA torch**
over the XPU build. Always:

```bash
uv pip install --no-deps --no-cache --link-mode=copy \
  'torch_remat @ git+https://github.com/meta-pytorch/remat.git@d302699b1c58f83fa2c7b03bc2593967e9530335'
python -c "import torch; print(torch.__version__)"   # verify AFTER, every time
```

It is **pure Python, zero compiled extensions** (verified: no `.so` in the
installed package), and `torch>=2.10.0` is satisfied by both the Polaris 2.10
floor and the Aurora 2.13 stack. So it can be vendored or copied into a venv
offline -- which matters because it is a **git pin, not a PyPI package**, and
the compute nodes have no outbound git.

**2. `renderers` drags in a transitive chain.** With `--no-deps` you get
`ModuleNotFoundError` one layer at a time. The full set:

```
renderers==0.1.11
  -> openai, prime-pydantic-config, openai-harmony, tiktoken, jinja2, numpy
```

None of these touch torch, so they are safe with ordinary resolution. The
import chain that reaches them is
`ezpz/trainer.py -> torchtitan/trainer.py -> components/validate.py ->
hf_datasets/text_datasets.py:14 -> renderers`.

**These deps MASK the sync-84 breaks.** Before they are installed every import
dies with `ModuleNotFoundError`, so installing them REVEALS the real breaks
rather than fixing anything. Do not read "it imports now" as "the sync is
done" -- that is what the 0/14 moe build result already punished once.

## Sync 2026-12-12 (FSDP -> storage_sharding) -- upstream/main 57b06f2e2, ezpz follow-up bbe566e52 -- smoke PASSED on Aurora, Sirius, Sunspot and Polaris (after seeding the pinned-utils cache)

Merged `upstream/main` (merge-base `670696006`, 52 commits, ~10.6k insertions,
no conflicts in `torchtitan/experiments/ezpz/**`) into `ezpz-upstream-sync-20261212`.
The blocking change for us is the FSDP rework in #5842 / #6010: `torchtitan.distributed.fsdp`
is gone in favor of `torchtitan.distributed.storage_sharding` (`FullyShardConfig` /
`FlexShardConfig` on `parallelism.storage_sharding`), `apply_fsdp_to_decoder` is gone,
`ParallelismContext.storage_sharding.clip_grad_norm_` replaces `dist_utils.clip_grad_norm_`.

**ezpz-side ports (bbe566e52, 10 files, +57/-74):**

| before | after |
|---|---|
| `dist_utils.clip_grad_norm_(...)` in `trainer.py` | `parallelism_context.storage_sharding.clip_grad_norm_(..., edp_mesh=..., pp_mesh=...)` |
| `torchtitan.distributed.full_dtensor` imports in `fsdp_compat.py` | deleted; `fsdp_compat` is now a thin pass-through to `distributed.fsdp.resolve_fsdp_mesh` / `resolve_sparse_fsdp_mesh` with the spmd_types guard kept |
| `parallelism.fsdp_reshard_after_forward` | `parallelism.storage_sharding.reshard_after_forward` |
| `fsdp_enable_cpu_offloading` | `storage_sharding.enable_cpu_offloading` (plus `unshard_in_current_stream` / `defer_gradient_reduction` / `reshard_after_forward` on `StorageShardingConfig`) |
| `moe/parallelize.py`: import + call of `apply_fsdp_to_decoder` | deleted; FSDP applied through the storage_sharding config instead |
| `tests/test_native_ddp_scope.py`, `tests/test_trainer_engine_contract.py`, `benchmark_agpt_replicated_tt.sh` | field renames to match |

**Smoke runs (2026-12-12):**

| system | job | result | notes |
|---|---|---|---|
| Aurora (x4009c6s3b0n0) | 9195995 | VERDICT: ok | 2N/24 ranks, debugmodel TP=1 + TP=2 + MoE, 6 steps; TP1 10.88->9.93, TP2 10.86->9.96; resume max_abs_diff=0 (3/3) |
| Sirius (x3200c0s13b1n0) | 34493 | VERDICT: ok | 2N/8 ranks, torch 2.15.0+cu132, 4 steps; resume max_abs_diff=0 (1/1) |
| Sunspot (x1922c6s5b0n0,x1922c6s6b0n0) | 12487677 | VERDICT: ok | 2N/24 ranks, xpu-torch216-sync-5a7a622f16, torch 2.16.0.dev20261015+xpu, 6 steps; TP1 10.88->9.93, TP2 10.86->9.96, MoE 12.94->10.98; resume max_abs_diff=0 (3/3); exit 0, walltime 00:06:19 |
| Polaris (x3001c0s13b0n0,x3001c0s1b0n0) | 8055176 | VERDICT: ok | 2N/8 ranks, cuda-torch215-cu132, torch 2.15.0+cu132, 6 steps; TP1 10.88->10.11, TP2 10.87->10.06, MoE 12.99->11.07; resume max_abs_diff=0 (3/3); exit 0, walltime 00:01:18 |

Both used the pre-tree smoke harness against this branch's worktree copy, with the
same venv the production sync smokes use (Aurora `xpu-torch216-sync-5a7a622f16`, Sirius
`/home/foremans/torchtitan/.venv`). DebugModel only; no production-sized run has been done on this tree.
Sunspot (2026-12-12 ~09:56 CST) used the same `xpu-torch216-sync-5a7a622f16` venv and the
branch worktree at `/lus/tegu/projects/datascience/foremans/scratch/sync-20261212-sync`
(HEAD `c45f7cb`); logs in `logs/ezpz-sync-smoke-x1922c6s5b0n0-12487677/`. The import probe
notes `torch 2.16.0.dev20261015+xpu has no torch.optim.preserve_state_dtype_on_load` --
the same pre-existing gap recorded for this build, not a new failure; the run proceeded.
Polaris needed a seeded pinned-utils cache. The first attempt (8055053) died at setup with `VERDICT: setup_failed (ezpz utils)` (raw.githubusercontent.com unreachable from compute nodes; the worktree's `.cache/ezpz-utils/` held only a 0-byte `.building-*` partial). The byte-identical pinned copy (sha256 `0702c990d8c635f49af08a4c8dcba69c641f85ce0dd53ec2b3e645e612569007`) at `/eagle/AuroraGPT/foremans/torchtitan-smoke/.cache/ezpz-utils/utils-96780300095045e05fdc101fe88e242931b83d7b.sh` was copied into `sync-20261212/.cache/ezpz-utils/`, and at the time of the re-run the venv's `attn-gym` had been upgraded 0.0.17 -> 0.0.21 with `uv` (0.0.17 lacks `attn_gym.linear.gdn.impl.warpdrive`, which the merged tree imports unconditionally; the first re-run 8055125 got past setup and then failed every config with `ModuleNotFoundError`). The third attempt (8055176) passed all three configs. Note the attn-gym bump is a venv-wide change, not scoped to the sync branch.

**Still not done / not verified:**

- Polaris smoke passed after the cache-seeding + attn-gym 0.0.21 fix described above; no further action needed for this smoke, but the Polaris venv now carries a newer attn-gym than the rest of the stack.
- No unit tests run locally (CPU-only box, no torch build). Syntax-checked only.
- `full_dtensor` mentions remaining in `agpt/config_registry.py` and `agpt/local_rmsnorm.py` are
  historical comments, not live references.
- `fsdp_compat.py`'s Polaris fallback (pre-spmd_types torch) is now dead weight on
  torch>=2.14; left in place to avoid mixing removal with the sync.
- Checkpoint compat: `dcp` load paths were not audited against the new layout. Resume of
  pre-sync checkpoints is **untested** and must not be assumed.
- Known risk: `ezpz` `trainer.py` still calls `super().optim_step()` then re-implements
  clipping; upstream's clip now lives under `storage_sharding` and takes `pp_mesh`/`edp_mesh`.
  The wiring compiles by inspection only.

**What upstream brought in that matters:** #5842/#6010 (FSDP -> storage_sharding, the real
break), #6449 (activation offload, fp8), #5740 (post-attention residual add fused into
`ffn_norm`, default-on), plus CI/labeler churn in `.github/`. `.github/labeler.yml` auto-merged
with the fork's `tests/unit_tests/rl/**` entry kept. (Not in this sync: there is no RMSNorm
fusion PR and no attention tanh-cap fuse PR in the range; #6151 is the graph_trainer
fusion_finder work, #6251 is a Muse Spark Open renderer change, and #6241 is unmerged.)

PR status at time of writing: smoke PASSED on Aurora, Sirius, Sunspot and Polaris (table above). Stays draft until merge is explicitly approved.

## Sync 2026-12-16 -- upstream/main 65e6abf2 -- smoke PASS on all four machines

Merged `upstream/main` (`65e6abf25`, `[rl] Generator: one pinned prefetch buffer`, #6535) into
`ezpz-upstream-sync-20261212` on 2026-12-16 in the sync worktree. 36 upstream commits, 167 files,
+6070/-1478. Merge was clean (no conflicts; `git merge-tree` reported a clean result). Local
import checks pass with the pinned 0.2.x toolchain (`torchtitan`, `ezpz.train`,
`ezpz.agpt.config_registry`, `ezpz.eval.convert_to_hf`) and `tests/test_convert_to_hf_schema.py`
passed 3/3 on a fresh Python 3.12 venv with `torch==2.15.0`.

Smoke results on the merged tree (`b403c69009659dd023be87ee9d652feacb2d0958`, 6 steps,
seeded, `--debug.deterministic`, XPU/CUDA as noted):

- **Sunspot** (job 12488366, 2026-12-16): PASS. All three rows
  (`agpt_debugmodel`, `agpt_debugmodel` TP=2, `moe_debugmodel`) rc=0; losses
  bit-identical to the 2026-12-12 pre-merge run; resume check `RESUME_OK`, `max_abs_diff=0`.
- **Aurora** (job 9218675, 2026-12-16, `debug-scaling`, 24 ranks,
  `torch 2.16.0.dev20261015+xpu`): PASS. `VERDICT: ok`; `agpt_debugmodel`
  10.88101 -> 9.93350, TP=2 row and `moe_debugmodel` rc=0; resume
  `max_abs_diff=0`, `RESUME_OK`.
- **Sirius** (job 34827, 2026-12-16, workq, 8 ranks, `torch 2.15.0+cu132`): PASS.
  First attempt (34824) failed with `EADDRINUSE` on the torch TCPStore port
  (`_get_free_port` returns a probed-then-released port); not a code defect.
  Re-run: `VERDICT: ok`, `RESUME_OK`, `max_abs_diff=0`.
- **Polaris** (job 8068655, 2026-12-17, `debug`, 8 ranks, `torch 2.15.0+cu132`): PASS.
  `VERDICT: ok`; losses 10.88036 -> 10.10732; resume `RESUME_OK`, `max_abs_diff=0`.
  Note: the first attempt (8068448) failed at setup with `curl: (7) Failed to connect to
  raw.githubusercontent.com` -- the harness re-downloads the pinned ezpz utils on compute
  nodes, which have no outbound network. The cache was seeded from Aurora's verified copy
  (sha256 0702c990d8c6...) and the rerun passed. Any fresh Polaris checkout needs the same
  seeding, or the download step moved into the login node.

The 2026-12-16 merge is smoke-clean on all four machines (Aurora, Sunspot,
Sirius, Polaris; all `VERDICT: ok`, resume `max_abs_diff=0`).

Update 2026-12-17: the branch was merged onto current `ezpz`
(`origin/ezpz` @ `5e4e1d6b15`, PR #144) to close the staleness called out in the
sync review. That brought in docs, `eval/plot_evals_combined.py` and the midtrain
pilot tree; no code paths that the 2026-12-16 smokes exercised were touched
(`agpt/`, `ezpz/train.py`, `torchtitan/distributed/`, `torchtitan/components/`
all unchanged). Post-merge smoke on Sunspot (job 12488473, 2026-12-16, merged
HEAD `760ad7e`): `VERDICT: ok`, all three rows rc=0, resume `RESUME_OK`,
`max_abs_diff=0`. The 2026-12-16 four-machine results and this post-merge run
together cover the merged tree; the other three machines have not re-run
post-merge.

Notable upstream work in the 36 commits (grouped by surface, not by merge order):

- RL/weight-sync path: #6535 (one pinned prefetch buffer), #6588 (no full GC inside the weight
  pull), #6656 (double-buffered reader for gpu_fetch load groups), #6624 + #6309 + #6623 + #6622
  (delta model-state-dict transport + XOR delta codec, wired through metadata), #6237 (GPU direct
  weight sync), #6769 (require torchmonarch >= 0.8.1, fixes a host memory leak per generate call).
- Models / graph trainer: new Inkling 2 (Mini) family #6495 (tied recurrent layers), Muse Glimmer
  `get_vision_embeds` #6773, Kimi-K2.7/K3 MoE and vision merge batching, `local_compile` now gates
  regions on a declared bitwise property (#6666), graph-trainer backward/optimizer capture
  (#5626, #6703/#6704/#6705/#6707), MoE router score multiplication compiled without changing
  dispatch order (#6320) plus a fix for its `local_compile` arguments (#6788).
- Optimizers: #6663 fixes optimizer hyperparameters when checkpoint and configs differ.
- Batch invariance / numerics: remat policy now controls Inkling 2 attention and checks HF parity
  offline (#6751); golden numerics for Qwen3.8-Flash-Next and Kimi K3 without a seed checkpoint
  (#6447).
- CI/ops: tokenizers capped at <1.0 (#6839, upstream `encode`/`token_to_id` move), GPU CI skips
  the unused HF-cache setup (#6276), golden-numerics CI runs without local_compile regions (#6695).
- MoE: expert outputs now summed in FP32 reusing the route permutation (#6326).

Interplay with the 2026-12-12 sync: (1) nothing here reverses the `storage_sharding` rename
landed in bbe566e52; (2) #6320 and #6326 touch the MoE dispatch path, which the 2026-12-12 doc
treats as semantics-preserving for dispatch order -- that claim is still valid for dispatch
order, but the FP32 accumulation change is a numerics delta for MoE and needs the same
loss-parity check the sync called out; (3) `.pre-commit-config.yaml` keeps the union of
excluded paths; hooks still pass.

Blockers / open before this can land:
- Polaris smoke green (see above). All four machines pass. Remaining before merge:
  rebase onto current `ezpz` (branch is behind; #144 landed on `ezpz` since) and reconcile the PR body.
- `ezpz` `trainer.py` still calls `super().optim_step()` and then re-implements clipping;
  upstream's clip now lives under `storage_sharding` (see the 2026-12-12 section). Unchanged.
- Checkpoint load of a pre-sync checkpoint is still untested end to end.
- torch_remat / activation recompute path exercised only by the Inkling 2 / attention change in
  #6751; not exercised by any agpt flavor.
- Golden numerics in this tree have drifted vs. the A10G/MI350X goldens (8/8 files in both
  a10g and mi350x were updated upstream). The ezpz smoke harness does not read those files, so
  this does not block a smoke, but anyone diffing XPU vs. GPU losses here needs to know the
  baselines moved.

Next step: rebase the branch onto `ezpz`, re-verify lint, then merge. Golden numerics vs.
A10G/MI350X still drift; the MoE FP32-accumulation change (#6326) and `storage_sharding` rework
have not had a loss-parity check.

## 2026-12-17 -- post-merge verification on the merged `ezpz` tip (4872c4217)

The 2026-12-16 smoke was run on the sync branch before it landed. After the merge
(`87bb326c7` + `222447a16` + `4872c4217`: upstream sync, v2 2B/20B configs, LR-finder fix),
the same smoke was re-run on the merged tip:

| Machine | Job | Tree | Result |
|---|---|---|---|
| Sunspot | 12488571 | `4872c4217` | VERDICT ok; all rows rc=0; resume `RESUME_OK` (`max_abs_diff=0`) |
| Aurora (x4217c1s5b0n0) | 9220934 | `4872c4217` | VERDICT ok; resume `RESUME_OK` (`max_abs_diff=0`) |
| Sirius | 34845 | `4872c4217` | VERDICT ok; resume `RESUME_OK` (`max_abs_diff=0`) |
| Aurora v2 configs (x4217c1s5b0n0) | 9221263 | `4872c4217` | all four v2 configs rc=0 at seq 512 / 3 steps; **loss diverged at step >=2** for 4B/10B/20B (e.g. 20B 12.02 -> 17.85 -> 19.32, grad_norm 2.9 -> 118 -> 124). Not a correctness pass; only shows the configs load, shard, and step. |
| Sunspot v2 configs | 12488572 | `4872c4217` | same four configs, rc=0, three steps; same qualitative pattern (20B 12.01 -> 15.88 -> 22.83). |
| Sirius / Polaris second GPU | -- | -- | not re-run for the v2 configs; debug-queue blocked on Polaris |

What the v2 runs do establish: the four `agpt_v2_*_4k_olmo_mix` configs build,
shard across 24 ranks, and complete 3 optimizer steps at 4K context on both
XPU and the smoke harness, and the 20B seat no longer OOMs (it now carries
`FullActivationRematConfig`). They do not establish an LR, convergence, or
any long-horizon behaviour. The LR-finder sweeps (10B `12488381`,
20B `12488382`, both GBS=192) have not been analysed yet; do not read
production LRs off them without a higher-GBS sweep.

The 2B v2 segfault at 4K is diagnosed: asynchronous oneCCL (`CCL_OP_SYNC` unset by the v2 umbrella) on the pinned seat tree; `CCL_OP_SYNC=1` avoids it ([report](experiments/agpt/sunspot/2026-12-19-v2-2b-4k-segfault.md)). The 20B seat's activation-remat change
is merged but the v2 umbrella job (`9203245`) remains held.
