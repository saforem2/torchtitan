---
author: Sam Foreman
date: 2026-03-15
---

# Pre-Training AuroraGPT with TorchTitan + 🍋 `ezpz`

> [!IMPORTANT]
> **New here? Start with [`AURORAGPT_STATE.md`](./AURORAGPT_STATE.md).** It is
> the onboarding guide, with links to code, run records, and evidence.
> For current checkpoint heads and queue status, see [production](./production/README.md).
> For verified scores and charts, see [evals](./evals/README.md).

> Living documentation for the `experiments/ezpz/` work. Sections
> ordered by importance (live → reference → outbound). Within each
> section, rows are sorted newest first by last-commit date.
>
> **Looking for something specific?** See [`TREE.md`](./TREE.md)
> for a single-page annotated tree of every directory and file
> under `docs/`, with descriptions of what goes where.

## Recently Updated

The 25 most-recently-changed docs by git commit date (across all 394
docs, not just the curated tables below). Auto-generated -- do not edit
by hand; run `utils/refresh_docs_readme_table.py` (or `refresh_all.sh`).

<!-- BEGIN recently-updated (auto-generated) -->
| Modified | Doc |
|---------:|-----|
| 2026-12-19 | [INCITE Quarterly Report — Q3 2026 (Jul 1 – Sep 30)](./summaries/2026-Q3-incite.md) |
| 2026-12-19 | [Leftovers after #97-#112](./session-state/handoff-2026-11-19.md) |
| 2026-12-19 | [Session resume notes -- 2026-08-21](./session-state/SESSION-RESUME-2026-08-21.md) |
| 2026-12-19 | [Monitor snapshot -- 2026-09-15 19:10 UTC (ahead of a Claude Code update)](./session-state/MONITORS-restart-20260915.md) |
| 2026-12-19 | [Handoff -- Aurora, 2026-08-26](./session-state/HANDOFF-aurora-2026-08-26.md) |
| 2026-12-19 | [Handoff -- Polaris 20B chain, 2026-08-26](./session-state/HANDOFF-20b-polaris-2026-08-26.md) |
| 2026-12-19 | [Claude Session Log](./records/claude-sessions.md) |
| 2026-12-19 | [Production Training Runs — Aurora](./production/README.md) |
| 2026-12-19 | [80th upstream sync: what works, what is deferred, what it costs](./outbound/upstream-sync/upstream-sync-80th-status.md) |
| 2026-12-19 | [79th upstream sync -- 26 commits, four stacked defects, all from one PR](./outbound/upstream-sync/upstream-sync-79.md) |
| 2026-12-19 | [Stale-script audit, 2026-12-04](./ops/scripts-audit-2026-12-04.md) |
| 2026-12-19 | [Known Issues and Operational Notes](./guides/known-issues.md) |
| 2026-12-19 | [Evaluation Results](./evals/README.md) |
| 2026-12-19 | [docs/ tree map](./TREE.md) |
| 2026-12-19 | [TODO](./TODO.md) |
| 2026-12-19 | [Pre-Training AuroraGPT with TorchTitan + 🍋 ezpz](./README.md) |
| 2026-12-19 | [AuroraGPT: State of the Project and Onboarding Guide](./AURORAGPT_STATE.md) |
| 2026-12-18 | [One-week summary — 2026-05-22 → 2026-05-29](./summaries/2026-05-29.md) |
| 2026-12-18 | [SFT recipe: agpt-2b-v2-256n-step92859 x tulu_math_uc_mix](./production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) |
| 2026-12-18 | [Production SFT](./production/sft/README.md) |
| 2026-12-18 | [Historical: AuroraGPT v1 (bf16-master, tainted) training runs](./production/agpt/historical/v1-bf16/README.md) |
| 2026-12-18 | [Production Training — Dense (agpt) Models](./production/agpt/README.md) |
| 2026-12-18 | [Production Training — agpt 4B (4.64B), OLMo-3 tokenizer, 4K](./production/agpt/4b/README.md) |
| 2026-12-18 | [Production Training — agpt 2B @ 512 nodes](./production/agpt/2b/n512/README.md) |
| 2026-12-18 | [Production Training — agpt 2B @ 256 nodes](./production/agpt/2b/n256/README.md) |

<details>
<summary>Next 25 (#26-50)</summary>

| Modified | Doc |
|---------:|-----|
| 2026-12-18 | [Production Training — agpt 2B @ 1024 nodes](./production/agpt/2b/n1024/README.md) |
| 2026-12-18 | [Production Training — agpt 2B](./production/agpt/2b/README.md) |
| 2026-12-18 | [Production Training — agpt 20B @ 512 nodes](./production/agpt/20b/n512/README.md) |
| 2026-12-18 | [Production Training — agpt 20B @ 256 nodes](./production/agpt/20b/n256/README.md) |
| 2026-12-18 | [Production Training — agpt 20B @ 1024 nodes](./production/agpt/20b/n1024/README.md) |
| 2026-12-18 | [Production Training — agpt 20B](./production/agpt/20b/README.md) |
| 2026-12-18 | [Production Training — agpt 10B (9.48B), OLMo-3 tokenizer, 4K](./production/agpt/10b/README.md) |
| 2026-12-18 | [Midtrain pilot: evidence, fixes, and status](./midtrain-pilot/README.md) |
| 2026-12-18 | [Eval Harness Robustness and Scoring Strategy for agpt-2B Post-Training](./exploration/thread-c-eval-harness.md) |
| 2026-12-18 | [SFT on the completed v2 2B base (step-92,859): conversion + transfer + smoke](./experiments/agpt/sunspot/2026-07-06-sft-2b-v2-256n-base-prep.md) |
| 2026-12-18 | [agpt (Dense AuroraGPT) Benchmarks](./experiments/agpt/README.md) |
| 2026-12-18 | [Evaluation Results — agpt 2B](./evals/agpt/2b/README.md) |
| 2026-12-18 | [Evaluation Results — agpt 20B](./evals/agpt/20b/README.md) |
| 2026-12-17 | [Upstream Sync Log](./upstream-sync.md) |
| 2026-12-17 | [SFT recipe: AuroraGPT-2B-sophiag-138650 × tulu_math_uc_mix](./production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md) |
| 2026-12-17 | [GRPO on Intel XPU: TRL GRPOTrainer](./production/rl/trl.md) |
| 2026-12-17 | [GRPO+LoRA on XPU: Monarch + TorchStore + vLLM](./production/rl/history/2026-07-19_monarch-single-host-grpo.md) |
| 2026-12-17 | [RL bring-up + 2026-07-01 multi-node investigation (historical narrative)](./production/rl/history/2026-06-13-bringup-and-2026-07-01-desync.md) |
| 2026-12-17 | [GRPO recipe: AuroraGPT-2B-sft-tulu-mix x sum_digits arithmetic (8N)](./production/rl/grpo/aurora2b/sft_arithmetic/README.md) |
| 2026-12-17 | [RL (GRPO) on Intel XPU](./production/rl/README.md) |
| 2026-12-17 | [Production Training Runs -- Polaris (A100)](./production/polaris/README.md) |
| 2026-12-17 | [Continued Pre-Training (CPT) — 2B olmo x dolmino mixing-ratio sweep](./production/cpt/README.md) |
| 2026-12-17 | [Sirius hedge: agpt 5B and 10B on the OLMo-3 tokenizer (Nov 2026)](./production/agpt/sirius-olmo3-5b-10b.md) |
| 2026-12-17 | [AuroraGPT-2B post-training: complete status](./production/POST-TRAINING-2B.md) |
| 2026-12-17 | [20B fork chains -- status after umbrella 9155162 (2026-12-06)](./production/2026-12-06-20b-forks-status.md) |

</details>
<!-- END recently-updated (auto-generated) -->

## Production Training (live)

The canonical place for "what's training right now, and how is it
going?" Tracking is per-model and per-node-count.

| Page | Notes | Modified |
|------|-------|---------:|
| [Production Index](./production/README.md) | Checkpoint heads, observed trainer steps, evaluation status, and combined training charts. | 2026-12-18 |
| [Umbrella `9094039`](./production/2026-11-16-umbrella-9094039.md) | 2346N/24h five-seat umbrella: 4B/10B reload vs idle watchdog, 20B-512 `step-10900` save segfault, 2B fork from `step-39900` | 2026-12-04 |
| [Dense (agpt) Production](./production/agpt/README.md) | Dense production chains, cross-model charts, and historical v1 runs. | 2026-12-18 |
| [2B 256N](./production/agpt/2b/n256/README.md) | step-**92,859** (4.674T tokens, 100.0% of 4.67T), loss 2.6524. | 2026-12-07 |
| [2B 512N](./production/agpt/2b/n512/README.md) | step-**46429** (4.67T tokens, 100.0% of 4.67T), loss 2.6869. | 2026-12-07 |
| [20B 512N](./production/agpt/20b/n512/README.md) | step-**13,300** (13,300 x 12,288 x 8,192 = 1.339T tokens), loss 2.3873. | 2026-12-07 |
| [20B 256N](./production/agpt/20b/n256/README.md) | step-**26,800** (26,800 x 6,144 x 8,192 = 1.349T tokens), loss 2.3643. | 2026-12-07 |
| [agpt 4B, OLMo-3, 4K](./production/agpt/4b/README.md) | Aurora checkpoint at step 83,400 and cooldown fork at step 66,100. | 2026-12-17 |
| [agpt 10B, OLMo-3, 4K](./production/agpt/10b/README.md) | Aurora rolled back to step 32,400. The Sirius 8N hedge has no complete checkpoint. | 2026-12-17 |
| [agpt 80B](./production/agpt/80b/README.md) | **Blocked at scale by a high-dp NaN; root cause unknown.** Optimizer-independent (SophiaG 512N, mano 62N); the earlier "bf16 residual-stream overflow" diagnosis is refuted ([what we know](./guides/known-bugs/80b-nan-what-we-know.md)). fp32 activations prevent it at ~3.4x cost; fp32-residual alone still NaNs at dp=192; no live 80B production, fp32-residual work dormant. Wall 2 (256N init segfault) separate + open. | 2026-12-04 |
| [80B 512N NaN incident (2026-07-03)](./experiments/agpt/aurora/20260703-80b-512n-sophiag-nan.md) | Incident record of the 512N NaN + NaN-abort guard. NOTE: the SophiaG-Hessian attribution was later disproven (2026-07-14, task #21) -- the NaN is optimizer-independent; the follow-on residual-overflow diagnosis is also refuted, root cause unknown (see `guides/known-bugs/80b-nan-what-we-know.md`). | 2026-09-26 |
| [20B 1024N](./production/agpt/20b/n1024/README.md) | First attempt (8463183) crashed at startup; not retried | 2026-09-26 |
| [2B 1024N](./production/agpt/2b/n1024/README.md) | First attempt (8463182) crashed at startup; not retried | 2026-09-26 |
| [agpt 2B](./production/agpt/2b/README.md) | 2B v1 trajectories and the historical BF16-master comparison | 2026-12-04 |
| [agpt 2B-MDS](./production/agpt/2b-mds/README.md) | Pre-torchtitan Megatron-DeepSpeed reference baseline | 2026-12-03 |
| [2B CPT (olmo x dolmino)](./production/cpt/README.md) | Continued-pretraining ratio sweep forked from the completed 2B base (step-92,859). 300B pilots done (dolmino-100 val 2.49, olmo50-50 val 2.60, both beat the olmo-100 plateau ~2.80); eval screen queued (8647850), winner scales to ~2.4T (MDS stage-2 match). | 2026-12-07 |
| [Production Scaling Report](./production/scaling-performance.md) | Apr 18-21 experiments (historical) | 2026-09-26 |

## Evaluation (lm-eval results)

The eval comparisons show v1 ARC-Easy / HellaSwag /
ARC-Challenge / Winogrande vs the (frozen-norm) v1 baseline.

| Page | Notes | Modified |
|------|-------|---------:|
| [agpt 2B evals](./evals/agpt/2b/README.md) | Base-model sweeps. The [verified stage-2 scores](./evals/aurora-rope-stage2-backfill.csv) include step 47,492. | 2026-12-18 |
| [agpt 20B evals](./evals/agpt/20b/README.md) | Updated overview and [177 corrected RoPE scores](./evals/aurora-rope-stage2-backfill.csv). | 2026-12-18 |
| [agpt 2B-MDS evals](./evals/agpt/2b-mds/README.md) | Pre-torchtitan reference scores | 2026-12-07 |
| [Eval Index](./evals/README.md) | Combined eval overlay and verified score tables. | 2026-12-18 |
| [4B midtrain pilot](./midtrain-pilot/README.md) | Matched 4B-vs-4B midtraining pilot (control 0% vs treatment 2% reasoning), plus data-order replication. ARC-Easy regression and GSM8K-strict gain replicate; **not** a general capability gain. Full evidence, validator, contract and caveats. | 2026-12-12 |

## Big Findings (post-mortems and live workarounds)

Landmark issues that shape current production. Always check the
relevant guide before suggesting work that touches one of these.

| Page | Notes | Modified |
|------|-------|---------:|
| [Bad-node failover wrapper](./guides/bad-node-failover.md) | **🏁 v2 production-validated 2026-05-23** ([incident report 8505298](./experiments/agpt/aurora/20260523-failover-silent-hang-recovery-8505298.md)). Production submit scripts that request N+spare nodes, swap bad nodes for spares on crash, retry. Silent-hang watchdog (`--timeout=1800`) caught its first real production hang at step 37, blind-swapped, recovered cleanly. Test harness at [`tests/failover/`](../tests/failover/) — 9 fixtures, all passing. | 2026-12-04 |
| [Known Issues / Operational Notes](./guides/known-issues.md) | **Top entry (2026-05-23)**: `--checkpoint.async-mode=async` kills the cluster at 20B 512N+ — root cause of 3 weeks of lost persisted progress. Workaround: `CHECKPOINT_ASYNC_MODE=disabled`. | 2026-12-04 |
| [bf16-master RMSNorm freeze](./guides/training-dtype-bf16-norm-freeze.md) | Root cause of v1 → v2 restart; `dtype=float32` is now default | 2026-09-26 |
| [TP > 1 loss reporting off by `dp_world_size`](./guides/loss-reporting-tp-dist-reduce.md) | **Resolved upstream 2026-05-18** (PR #3159, commit `d64eabcce`). Doc preserved as historical context for affected 80B W&B traces. | 2026-09-26 |
| [XPU Attention Issues](./guides/xpu-attention-issues.md) | SDPA, FlexAttention, Triton on Intel Max 1550 | 2026-09-26 |

## Day-by-day Work

| Page | Notes | Modified |
|------|-------|---------:|
| [Development Journal](./journal.md) | Session-by-session log of what happened, with findings and incidents | 2026-12-12 |
| [AuroraGPT Sync Notes](./meeting-notes/agpt-sync.md) | Recurring agendas + action items | 2026-12-14 |
| [Meeting Notes Index](./meeting-notes/README.md) | Top-level meeting index | 2026-09-26 |
| [Summary 2026-04-12 → 2026-04-27](./summaries/2026-04-27.md) | 2-week retrospective | 2026-12-04 |
| [Periodic Summaries Index](./summaries/README.md) | Index of 2-week / monthly retros | 2026-09-30 |

## Setup & Reference

| Page | Notes | Modified |
|------|-------|---------:|
| [Aurora quickstart: frameworks/2026.1.0](./guides/aurora-quickstart-frameworks-rc.md) | **Start here for new setups.** Validation-queue recipe on the RC module -- no venv tarball, no relocation step. The four required exports (libglog on `LD_LIBRARY_PATH`, both proxies, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`) each cost a failed job to find. Carries the validated 5-corner matrix from job `8789506`: compiled agpt TP=2 works here (the June `.venv` cannot), moe TP>1 needs `6e4e1996f`. | 2026-09-26 |
| [Aurora quickstart: shared torch 2.13 tarball](./guides/aurora-quickstart-tarball.md) | The pre-RC path -- debug-scaling queue, shared venv tarball, `relocate-venv.sh`. Correct until the RC is the default module on your nodes. | 2026-12-04 |
| [Running with Newer PyTorch (≥ 2.10)](./guides/running-with-newer-pytorch.md) | torch 2.13 venv setup + at-scale yeet (8N → 4096N) | 2026-09-30 |
| [Reference Baselines](./baselines/README.md) | Training curves and benchmarks | 2026-12-04 |
| [Dense Model Configs](./configs/dense.md) | 2B / 20B / 50B / 80B | 2026-12-04 |
| [MoE Variants](./configs/moe.md) | 500M-10B | 2026-09-26 |

## Scaling Studies

| Page | Notes | Modified |
|------|-------|---------:|
| [Scaling Index](./scaling/README.md) | Top-level scaling landing page | 2026-12-04 |
| [agpt 2B scaling](./scaling/agpt-2b.md) | Per-N TPS / MFU | 2026-12-04 |
| [agpt 20B scaling](./scaling/agpt-20b.md) | Per-N TPS / MFU | 2026-12-04 |
| [agpt 80B scaling](./scaling/agpt-80b.md) | Per-N TPS / MFU | 2026-10-29 |
| [MoE scaling](./scaling/moe.md) | Per-N TPS / MFU | 2026-09-26 |
| [Per-run Experiment Reports](./experiments/README.md) | Raw smoke tests, LR-finder sweeps, benchmark logs | 2026-09-30 |

## Sandboxes / Side-channels

| Page | Notes | Modified |
|------|-------|---------:|
| [Optimizer Speedrun Competitions](./competitions/README.md) | [W&B link](https://api.wandb.ai/links/aurora_gpt/hda3milo) | 2026-09-26 |
| [RL (GRPO) Experiment](./production/rl/README.md) | TRL-based GRPO on XPU (experimental) | 2026-12-07 |

## Outbound (upstream)

| Page | Notes | Modified |
|------|-------|---------:|
| [Upstream Sync Log](./upstream-sync.md) | What we pulled from `pytorch/torchtitan` and replayed onto agpt/moe. Syncs 82 and 83 have both LANDED (`09b4ef235`, `609777a0e`). | 2026-12-17 |
| [`_dist_reduce` skips DTensor reduction (PR #3204)](./upstream-issues/dist_reduce_dtensor_skip.md) | **Closed as superseded 2026-06-12** — upstream landed `to_local()` fix via PR #3159 (commit `d64eabcce`, 2026-05-18). | 2026-09-26 |
| [`StateDictStager` bug](./upstream-issues/STATE_DICT_STAGER_ISSUE.md) | Repro for upstream filing | 2026-09-26 |

## Planning

| Page | Notes | Modified |
|------|-------|---------:|
| [TODO](./TODO.md) | Open work items. Audited 2026-08-31: the docs restructure and the 80B TP=2 OOM are done, the Aurora scaling study largely so; the 80B compile item and the production plan are superseded; MoE throughput is partly answered. The blendcorpus/Megatron aliasing item (the second `## 6.`) is the only fully open one. | 2026-12-04 |
