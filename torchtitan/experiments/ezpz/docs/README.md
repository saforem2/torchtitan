---
author: Sam Foreman
date: 2026-03-15
---

# Pre-Training AuroraGPT with TorchTitan + 🍋 `ezpz`

> [!IMPORTANT]
> **New here? Start with [`AURORAGPT_STATE.md`](./AURORAGPT_STATE.md).** It is
> the single master document: state of every pre-training chain (v1 2B / 20B /
> 80B, v2 4B / 10B), post-training results, how to set up and launch
> everything, evals, performance, and open TODOs. Every claim links back
> into this tree, a code path, or a commit.

> Living documentation for the `experiments/ezpz/` work. Sections
> ordered by importance (live → reference → outbound). Within each
> section, rows are sorted newest first by last-commit date.
>
> **Looking for something specific?** See [`TREE.md`](./TREE.md)
> for a single-page annotated tree of every directory and file
> under `docs/`, with descriptions of what goes where.

## Recently Updated

The 25 most-recently-changed docs by git commit date (across all 370
docs, not just the curated tables below). Auto-generated -- do not edit
by hand; run `utils/refresh_docs_readme_table.py` (or `refresh_all.sh`).

<!-- BEGIN recently-updated (auto-generated) -->
| Modified | Doc |
|---------:|-----|
| 2026-12-03 | [Upstream Sync Log](./upstream-sync.md) |
| 2026-12-03 | [80th upstream sync: what works, what is deferred, what it costs](./upstream-sync-80th-status.md) |
| 2026-12-03 | [79th upstream sync -- 26 commits, four stacked defects, all from one PR](./upstream-sync-79.md) |
| 2026-12-03 | [ProcessGroupXCCL never overrides supportsSplitting()](./upstream-issues/xccl_split_group_unsupported.md) |
| 2026-12-03 | [train_timeout_seconds silently no-ops on XPU (xccl)](./upstream-issues/train_timeout_xpu_silent_noop.md) |
| 2026-12-03 | [DRAFT upstream issue: spmd_types yields plain tensors when every Shard axis is size 1](./upstream-issues/spmd-types-plain-tensor-issue.md) |
| 2026-12-03 | [ShardedTensor.device fallback hardcodes CUDA, breaking FSDP resume on XPU](./upstream-issues/sharded_tensor_device_cuda_hardcode.md) |
| 2026-12-03 | [moe_debugmodel_ep LBS=2 step-41 stall — transient, not reproducible](./upstream-issues/moe_ep_step41_hang.md) |
| 2026-12-03 | [Intel ticket: XPU graphs cannot capture oneCCL collectives](./upstream-issues/intel-xpu-graphs-cannot-capture-oneccl.md) |
| 2026-12-03 | [Intel ticket: ur_die: urEventWait must not be called for an internal event](./upstream-issues/intel-ur-die-urEventWait-a2a.md) |
| 2026-12-03 | [_dist_reduce skips mesh all_reduce on DTensor inputs, breaking loss reporting on TP > 1](./upstream-issues/dist_reduce_dtensor_skip.md) |
| 2026-12-03 | [CheckpointManager async-staging new_group(backend="gloo") fails on xccl-only PGs](./upstream-issues/checkpoint_async_gloo_on_xpu.md) |
| 2026-12-03 | [blendcorpus per-corpus index build/load race at small dataset sizes](./upstream-issues/blendcorpus_index_build_race.md) |
| 2026-12-03 | [blendcorpus index-cache race: atomic-rename fix landed (041d015f) + one follow-up TOCTOU bug](./upstream-issues/blendcorpus-atomic-rename-index-fix.md) |
| 2026-12-03 | [PR 1 (xccl Python dispatch fix) — empirical verification](./upstream-issues/VERIFY_pr1_dispatch_results.md) |
| 2026-12-03 | [StateDictStager raises KeyError: <class 'type'> on second stage() when state dict contains a class object](./upstream-issues/STATE_DICT_STAGER_ISSUE.md) |
| 2026-12-03 | [Upstream PR plan: xccl per-collective timeout enforcement](./upstream-issues/PLAN_xccl_timeout_upstream_pr.md) |
| 2026-12-03 | [DRAFT issue body — ProcessGroupXCCL missing supportsSplitting() override](./upstream-issues/ISSUE_xccl_supports_splitting.md) |
| 2026-12-03 | [Summaries](./summaries/README.md) |
| 2026-12-03 | [INCITE Quarterly Report — Q3 2026 (Jul 1 – Sep 30)](./summaries/2026-Q3-incite.md) |
| 2026-12-03 | [INCITE Quarterly Report — Q2 2026 (Apr 1 – Jun 30)](./summaries/2026-Q2-incite.md) |
| 2026-12-03 | [Ten days ending 2026-09-26](./summaries/2026-09-26.md) |
| 2026-12-03 | [Twelve days ending 2026-09-18](./summaries/2026-09-18.md) |
| 2026-12-03 | [Week ending 2026-09-06](./summaries/2026-09-06.md) |
| 2026-12-03 | [Two days ending 2026-08-31](./summaries/2026-08-31.md) |

<details>
<summary>Next 25 (#26-50)</summary>

| Modified | Doc |
|---------:|-----|
| 2026-12-03 | [Week ending 2026-08-29](./summaries/2026-08-29.md) |
| 2026-12-03 | [Week ending 2026-08-21](./summaries/2026-08-21.md) |
| 2026-12-03 | [Week ending 2026-08-14](./summaries/2026-08-14.md) |
| 2026-12-03 | [2026-07-26 to 2026-08-10 -- ~15-Day Summary](./summaries/2026-08-10.md) |
| 2026-12-03 | [2026-07-10 to 2026-07-26 -- ~16-Day Summary](./summaries/2026-07-26.md) |
| 2026-12-03 | [2026-07-06 to 2026-07-10 -- ~4-Day Summary](./summaries/2026-07-10.md) |
| 2026-12-03 | [2026-06-26 to 2026-07-06 -- ~10-Day Summary](./summaries/2026-07-06.md) |
| 2026-12-03 | [2026-06-12 to 2026-06-26 -- Two-Week Summary](./summaries/2026-06-26.md) |
| 2026-12-03 | [2026-06-05 → 2026-06-12 — One-Week Summary](./summaries/2026-06-12.md) |
| 2026-12-03 | [One-week summary — 2026-05-22 → 2026-05-29](./summaries/2026-05-29.md) |
| 2026-12-03 | [Two-week summary — 2026-05-08 → 2026-05-22](./summaries/2026-05-22.md) |
| 2026-12-03 | [Two-Week Summary: 2026-04-12 → 2026-04-27](./summaries/2026-04-27.md) |
| 2026-12-03 | [Session state before Claude restart -- 2026-09-15](./session-state/2026-09-15-handoff.md) |
| 2026-12-03 | [yeet-env Tarball Broadcast Scaling](./scaling/yeet_env/README.md) |
| 2026-12-03 | [MoE Model Scaling](./scaling/moe.md) |
| 2026-12-03 | [AuroraGPT-80B Scaling & Benchmarks](./scaling/agpt-80b.md) |
| 2026-12-03 | [AuroraGPT-2B Scaling](./scaling/agpt-2b.md) |
| 2026-12-03 | [AuroraGPT-20B Scaling](./scaling/agpt-20b.md) |
| 2026-12-03 | [Scaling Results](./scaling/README.md) |
| 2026-12-03 | [13 - SFT MCQ Template Probe Smoke (2N, 20 Steps, Grain Streaming)](./run-ledger/13-sft-mcq-smoke.md) |
| 2026-12-03 | [13 — Launches 2026-11-18 (Grain CPT Anneal + SFT MCQ Probe)](./run-ledger/13-launches-20261118.md) |
| 2026-12-03 | [13 — Grain CPT anneal smoke (2N)](./run-ledger/13-grain-cpt-smoke.md) |
| 2026-12-03 | [13 — Eval Harness Closeout (CoT 136800 Final + MMLU Flat + Live CPT)](./run-ledger/13-eval-harness-closeout.md) |
| 2026-12-03 | [13 — Aurora Grain CPT Anneal Smoke (2N PVC)](./run-ledger/13-aurora-smokes.md) |
| 2026-12-03 | [12 — SFT MCQ Template Probe (Template Adherence Before Correctness)](./run-ledger/12-sft-mcq-template-probe.md) |

</details>
<!-- END recently-updated (auto-generated) -->

## Production Training (live)

The canonical place for "what's training right now, and how is it
going?" Tracking is per-model and per-node-count.

| Page | Notes | Modified |
|------|-------|---------:|
| [Production Index](./production/README.md) | Top-level snapshot of every active trajectory | 2026-12-03 |
| [Umbrella `9094039`](./production/2026-11-16-umbrella-9094039.md) | 2346N/24h five-seat umbrella: 4B/10B reload vs idle watchdog, 20B-512 `step-10900` save segfault, 2B fork from `step-39900` | 2026-12-03 |
| [Dense (agpt) Production](./production/agpt/README.md) | 2B / 20B / 80B chains, v1-vs-v2 overlays | 2026-12-03 |
| [2B 256N](./production/agpt/2b/n256/README.md) | step-**92,859** (4.674T tokens, 100.0% of 4.67T), loss 2.6524. | 2026-12-03 |
| [2B 512N](./production/agpt/2b/n512/README.md) | step-**46429** (4.67T tokens, 100.0% of 4.67T), loss 2.6869. | 2026-12-03 |
| [20B 512N](./production/agpt/20b/n512/README.md) | step-**12,000** (12,000 x 12,288 x 8,192 = 1.2T tokens), loss 2.418. | 2026-12-03 |
| [20B 256N](./production/agpt/20b/n256/README.md) | step-**24,300** (24,300 x 6,144 x 8,192 = 1.2T tokens), loss 2.3883. | 2026-12-03 |
| [agpt 4B, OLMo-3, 4K](./production/agpt/4b/README.md) | Aurora 512N at step-20,700; per-chain `9091877` (Nov 18-19) never got past reloading it. Sirius 2N finished; Polaris queued. | 2026-12-03 |
| [agpt 10B, OLMo-3, 4K](./production/agpt/10b/README.md) | Aurora 512N at step-4,900 (123.3B tokens); umbrella seat stopped (reloads exceeded the idle watchdog). 768N diverged at step 1. Sirius 8N finished; Polaris queued. | 2026-12-03 |
| [agpt 80B](./production/agpt/80b/README.md) | **Blocked at scale by a high-dp NaN; root cause unknown.** Optimizer-independent (SophiaG 512N, mano 62N); the earlier "bf16 residual-stream overflow" diagnosis is refuted ([what we know](./guides/known-bugs/80b-nan-what-we-know.md)). fp32 activations prevent it at ~3.4x cost; fp32-residual alone still NaNs at dp=192; no live 80B production, fp32-residual work dormant. Wall 2 (256N init segfault) separate + open. | 2026-12-03 |
| [80B 512N NaN incident (2026-07-03)](./experiments/agpt/aurora/20260703-80b-512n-sophiag-nan.md) | Incident record of the 512N NaN + NaN-abort guard. NOTE: the SophiaG-Hessian attribution was later disproven (2026-07-14, task #21) -- the NaN is optimizer-independent; the follow-on residual-overflow diagnosis is also refuted, root cause unknown (see `guides/known-bugs/80b-nan-what-we-know.md`). | 2026-12-03 |
| [20B 1024N](./production/agpt/20b/n1024/README.md) | First attempt (8463183) crashed at startup; not retried | 2026-12-03 |
| [2B 1024N](./production/agpt/2b/n1024/README.md) | First attempt (8463182) crashed at startup; not retried | 2026-12-03 |
| [agpt 2B](./production/agpt/2b/README.md) | All 2B trajectories + v1-vs-v2 overlay | 2026-12-03 |
| [agpt 2B-MDS](./production/agpt/2b-mds/README.md) | Pre-torchtitan Megatron-DeepSpeed reference baseline | 2026-12-03 |
| [2B CPT (olmo x dolmino)](./production/cpt/README.md) | Continued-pretraining ratio sweep forked from the completed 2B base (step-92,859). 300B pilots done (dolmino-100 val 2.49, olmo50-50 val 2.60, both beat the olmo-100 plateau ~2.80); eval screen queued (8647850), winner scales to ~2.4T (MDS stage-2 match). | 2026-12-03 |
| [Production Scaling Report](./production/scaling-performance.md) | Apr 18-21 experiments (historical) | 2026-12-03 |

## Evaluation (lm-eval results)

The smoking gun for the bf16-master fix: v2 ARC-Easy / HellaSwag /
ARC-Challenge / Winogrande vs the (frozen-norm) v1 baseline.

| Page | Notes | Modified |
|------|-------|---------:|
| [agpt 2B evals](./evals/agpt/2b/README.md) | v2 256N async sweep step 36K-45.5K (plateau at ARC-Easy ~0.645). v2 512N sync sweep step 14K-25K. v2 512N full sweep step 1K-13K + 256N-vs-512N per-batch. v2 ARC-Easy **0.6115** at step-13K (+33pp vs v1). | 2026-12-03 |
| [agpt 20B evals](./evals/agpt/20b/README.md) | **🏁 20B 512N sync full sweep step 900-3,200: ARC-Easy 0.463→0.665 (+20pp), HellaSwag norm 0.296→0.574 (+28pp). Now beating 2B 256N async per token.** v1 vs v2 step 100-800 (ARC-Easy 0.27 → 0.44) + 256N-vs-512N comparator. | 2026-12-03 |
| [agpt 2B-MDS evals](./evals/agpt/2b-mds/README.md) | Pre-torchtitan reference scores | 2026-12-03 |
| [Eval Index](./evals/README.md) | Top-level eval landing page | 2026-12-03 |

## Big Findings (post-mortems and live workarounds)

Landmark issues that shape current production. Always check the
relevant guide before suggesting work that touches one of these.

| Page | Notes | Modified |
|------|-------|---------:|
| [Bad-node failover wrapper](./guides/bad-node-failover.md) | **🏁 v2 production-validated 2026-05-23** ([incident report 8505298](./experiments/agpt/aurora/20260523-failover-silent-hang-recovery-8505298.md)). Production submit scripts that request N+spare nodes, swap bad nodes for spares on crash, retry. Silent-hang watchdog (`--timeout=1800`) caught its first real production hang at step 37, blind-swapped, recovered cleanly. Test harness at [`tests/failover/`](../tests/failover/) — 9 fixtures, all passing. | 2026-12-03 |
| [Known Issues / Operational Notes](./guides/known-issues.md) | **Top entry (2026-05-23)**: `--checkpoint.async-mode=async` kills the cluster at 20B 512N+ — root cause of 3 weeks of lost persisted progress. Workaround: `CHECKPOINT_ASYNC_MODE=disabled`. | 2026-12-03 |
| [bf16-master RMSNorm freeze](./guides/training-dtype-bf16-norm-freeze.md) | Root cause of v1 → v2 restart; `dtype=float32` is now default | 2026-12-03 |
| [TP > 1 loss reporting off by `dp_world_size`](./guides/loss-reporting-tp-dist-reduce.md) | **Resolved upstream 2026-05-18** (PR #3159, commit `d64eabcce`). Doc preserved as historical context for affected 80B W&B traces. | 2026-12-03 |
| [XPU Attention Issues](./guides/xpu-attention-issues.md) | SDPA, FlexAttention, Triton on Intel Max 1550 | 2026-12-03 |

## Day-by-day Work

| Page | Notes | Modified |
|------|-------|---------:|
| [Development Journal](./journal.md) | Session-by-session log of what happened, with findings and incidents | 2026-12-03 |
| [AuroraGPT Sync Notes](./meeting-notes/agpt-sync.md) | Recurring agendas + action items | 2026-12-03 |
| [Meeting Notes Index](./meeting-notes/README.md) | Top-level meeting index | 2026-12-03 |
| [Summary 2026-04-12 → 2026-04-27](./summaries/2026-04-27.md) | 2-week retrospective | 2026-12-03 |
| [Periodic Summaries Index](./summaries/README.md) | Index of 2-week / monthly retros | 2026-12-03 |

## Setup & Reference

| Page | Notes | Modified |
|------|-------|---------:|
| [Aurora quickstart: frameworks/2026.1.0](./guides/aurora-quickstart-frameworks-rc.md) | **Start here for new setups.** Validation-queue recipe on the RC module -- no venv tarball, no relocation step. The four required exports (libglog on `LD_LIBRARY_PATH`, both proxies, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`) each cost a failed job to find. Carries the validated 5-corner matrix from job `8789506`: compiled agpt TP=2 works here (the June `.venv` cannot), moe TP>1 needs `6e4e1996f`. | 2026-12-03 |
| [Aurora quickstart: shared torch 2.13 tarball](./guides/aurora-quickstart-tarball.md) | The pre-RC path -- debug-scaling queue, shared venv tarball, `relocate-venv.sh`. Correct until the RC is the default module on your nodes. | 2026-12-03 |
| [Running with Newer PyTorch (≥ 2.10)](./guides/running-with-newer-pytorch.md) | torch 2.13 venv setup + at-scale yeet (8N → 4096N) | 2026-12-03 |
| [Reference Baselines](./baselines/README.md) | Training curves and benchmarks | 2026-12-03 |
| [Dense Model Configs](./configs/dense.md) | 2B / 20B / 50B / 80B | 2026-12-03 |
| [MoE Variants](./configs/moe.md) | 500M-10B | 2026-12-03 |

## Scaling Studies

| Page | Notes | Modified |
|------|-------|---------:|
| [Scaling Index](./scaling/README.md) | Top-level scaling landing page | 2026-12-03 |
| [agpt 2B scaling](./scaling/agpt-2b.md) | Per-N TPS / MFU | 2026-12-03 |
| [agpt 20B scaling](./scaling/agpt-20b.md) | Per-N TPS / MFU | 2026-12-03 |
| [agpt 80B scaling](./scaling/agpt-80b.md) | Per-N TPS / MFU | 2026-12-03 |
| [MoE scaling](./scaling/moe.md) | Per-N TPS / MFU | 2026-12-03 |
| [Per-run Experiment Reports](./experiments/README.md) | Raw smoke tests, LR-finder sweeps, benchmark logs | 2026-12-03 |

## Sandboxes / Side-channels

| Page | Notes | Modified |
|------|-------|---------:|
| [Optimizer Speedrun Competitions](./competitions/README.md) | [W&B link](https://api.wandb.ai/links/aurora_gpt/hda3milo) | 2026-12-03 |
| [RL (GRPO) Experiment](./production/rl/README.md) | TRL-based GRPO on XPU (experimental) | 2026-12-03 |

## Outbound (upstream)

| Page | Notes | Modified |
|------|-------|---------:|
| [Upstream Sync Log](./upstream-sync.md) | What we pulled from `pytorch/torchtitan` and replayed onto agpt/moe. Syncs 82 and 83 have both LANDED (`09b4ef235`, `609777a0e`). | 2026-12-03 |
| [`_dist_reduce` skips DTensor reduction (PR #3204)](./upstream-issues/dist_reduce_dtensor_skip.md) | **Closed as superseded 2026-06-12** — upstream landed `to_local()` fix via PR #3159 (commit `d64eabcce`, 2026-05-18). | 2026-12-03 |
| [`StateDictStager` bug](./upstream-issues/STATE_DICT_STAGER_ISSUE.md) | Repro for upstream filing | 2026-12-03 |

## Planning

| Page | Notes | Modified |
|------|-------|---------:|
| [TODO](./TODO.md) | Open work items. Audited 2026-08-31: the docs restructure and the 80B TP=2 OOM are done, the Aurora scaling study largely so; the 80B compile item and the production plan are superseded; MoE throughput is partly answered. The blendcorpus/Megatron aliasing item (the second `## 6.`) is the only fully open one. | 2026-12-03 |
