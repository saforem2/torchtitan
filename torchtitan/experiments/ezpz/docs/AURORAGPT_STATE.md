---
author: Sam Foreman
date: 2026-12-12
---

# AuroraGPT: State of the Project and Onboarding Guide

> Snapshot: **2026-12-12**, `ezpz` branch HEAD [`059f029cc`](https://github.com/saforem2/torchtitan/commit/059f029cc) (PRs #128 and #131 merged). One page covering
> pre-training, post-training, running, evals, performance, and open work.
> **Updated 2026-12-05** for: the merged-tree resume fixes (2.6), 20B MMLU-5 on
> Aurora (section 6), the oneCCL allgather bug (7.5), the private 2B releases (3.0),
> and the upstream sync ([PR #129](https://github.com/saforem2/torchtitan/pull/129), merged into PR #128 at `2cf5f180c`; Sunspot
> and Polaris smokes pass, 2.6).
> **Updated 2026-12-07** for: Aurora maintenance (login nodes unreachable, `9176336`/`9176668` unchanged and queued), the Sunspot/Polaris evidence for [PR #131](https://github.com/saforem2/torchtitan/pull/131) (upstream sync `6706960065`, Sunspot `12486774`, Polaris `7956150`/`7956172`/`7956271`/`7956877`; merged into `ezpz` as `059f029cc`) and [PR #130](https://github.com/saforem2/torchtitan/pull/130) (token-count metric; Sunspot re-run `12486882` against the exact PR head `43ca3282e`).
> **Updated 2026-12-12** for: umbrella `9176336` ran 2026-12-10 -> 12-11 to walltime (`Exit_status=-29`); seat 2 (4B cooldown fork) **complete** at `step-66100`; 10B seat stalled after a NaN-grad skip at step 32,554; `9176668` still `Q` on `large` as of 2026-12-12 (heads and heads table re-audited on disk 2026-12-12).
> **Updated 2026-12-06** for: the 20B one-step ~1000x loss spikes in `9155162` and the
> token-count backport ([PR #130](https://github.com/saforem2/torchtitan/pull/130), open) with its per-seat clone pins (8.4, 8.5), the
> backport smokes (`9176480`, `9176483`, `9176647`), the `9176336`/`9176668` relaunch pair
> (umbrella-20261206/20261207), and the `/lus/flare` quota re-measure (2,119,403,388,101 / 2,147,483,648,000 bytes).
> Built for a new postdoc who will work across the whole stack.
>
> **Citation convention.** Every claim carries a pointer:
>
> - doc links are relative to this file (`docs/`), e.g.
>   [production/README.md](./production/README.md)
> - code links go up one level, e.g. [run_train.sh](../run_train.sh)
> - commits are short SHAs, each checked with `git log -1 <sha>` when this was
>   written
>
> "**(inference)**" marks a conclusion the author drew rather than one a source
> states. "**(computed)**" marks a number derived here from committed artifacts.
>
> **Freshness.** Docs in this tree often contradict each other because later
> entries correct earlier ones ("RETRACTED", "SUPERSEDED", "CORRECTION"). This
> page always takes the newest source and records each conflict it found:
> sections 1.7, 3.8, 6.6, 8.7, and the cross-cutting list in 0.3. When this page
> and a primary doc disagree, re-check the primary doc and its `git log`.
>
> Refresh it by re-reading [production/README.md](./production/README.md) (chain
> heads), the head of [journal.md](./journal.md) (latest jobs, evals, smokes),
> and [TODO.md](./TODO.md).

## Verified status as of 2026-12-18

- Aurora checkpoint heads are 83,400 for 4B v2 (83,500 logged), 32,400
  for 10B v2 after rollback, and 26,800 and 13,300 for 20B v1 256N
  and 512N. The 4B v2 cooldown fork saved step 66,100.
  [Production status](./production/README.md)
- The 2B v1 stage-2 checkpoints at step 47,492 (256N) and step 23,746
  (512N) have verified endpoint evals from jobs `9224163` and `8880872`.
  Aurora added 177 corrected 20B v1 RoPE scores across 70 checkpoints and
  seven 2B v1 scores at step 47,492.
  [Eval report](./evals/README.md) · [184-score table](./evals/aurora-rope-stage2-backfill.csv) · [Combined chart](./evals/figures/all_production_evals.svg)
- The 4B v2 midtrain pilot, data-order replication, and independent-seed run
  are complete. ARC-Easy accuracy and normalized accuracy declined in all
  three runs after Bonferroni correction.
  [Three-run report](./midtrain-pilot/README.md)
- Sunspot GRPO job `12483252` failed preflight because `checkpoint-93-hf`
  was missing. [Post-training status](./production/README.md#post-training-stages-cpt--sft--rl)
- The OLMo-3, 4,096-token `v2` configs have production results for 4B and
  10B. The 2B and 20B v2 production runs are pending.
  [Model generations](./production/agpt/README.md)

The Dec 12 onboarding snapshot follows.

## Contents

- [0. Executive summary](#0-executive-summary)
  - [0.1 Production chains at a glance](#01-production-chains-at-a-glance)
  - [0.2 Ten things a newcomer must know](#02-ten-things-a-newcomer-must-know)
  - [0.3 Cross-cutting contradictions and stale pointers](#03-cross-cutting-contradictions-and-stale-pointers)
  - [0.4 Reading order for onboarding](#04-reading-order-for-onboarding)
  - [0.5 Glossary](#05-glossary)
- [1. Pre-training, first generation: 2B / 20B / 80B](#1-pre-training-first-generation-2b-20b-80b-rip)
- [2. Pre-training, second generation: agpt-v2 4B / 10B, Polaris, 30B](#2-pre-training-second-generation-agpt-v2-4b--10b-olmo-3-tokenizer-4k-other-dense-trajectories-polaris)
- [3. Post-training: CPT, SFT, RL results](#3-post-training-cpt-sft-rl----what-ran-outcomes-what-was-never-tried)
- [4. Running: environment, submission, pre-training runbook](#4-running-environment-setup-remote-submission-pre-training-launch-runbook)
- [5. Running post-training: CPT, SFT, RL, conversion](#5-running-post-training-cpt-sft-rl-and-checkpoint-conversion)
- [6. Evals](#6-evals)
- [7. Performance](#7-performance)
- [8. TODOs, open questions, loose ends, pain points](#8-todos-open-questions-loose-ends-side-experiments-pain-points)

---

## 0. Executive summary

### 0.1 Production chains at a glance

Heads are the last checkpoint dir with `.metadata` on Aurora as of 2026-12-12 (after umbrella `9176336`, 2026-12-10 -> 12-11; heads re-audited on disk 2026-12-12).
Every chain's budget is the olmo-mix-1124 token count, 4.674T. Sources:
[production/README.md](./production/README.md) "Status at a glance" and the
umbrella `9146603` table; details in sections 1.1 and 2.1.

| Chain | Generation | Head | Loss | Tokens (% of 4.67T) | State 2026-12-06 |
|---|---|---:|---:|---|---|
| [2B 256N](./production/agpt/2b/n256/README.md) | 2B/20B family, fp32 restart | `step-92859` | 2.652 | 4.674T (100%) | COMPLETE 2026-06-29 |
| [2B 512N](./production/agpt/2b/n512/README.md) | same | `step-46429` | 2.687 | 4.674T (100%) | COMPLETE 2026-08-13 |
| [2B 512N `-REAL-fixedpos` fork](./production/agpt/2b/n512/README.md) | same | `step-46429` | 2.682 | fork (4.674T at head) | **COMPLETE** 2026-12-05 (`9155162`) |
| [20B 256N `fixedpos`](./production/agpt/20b/n256/README.md) | same | `step-25800` | 2.377 | 1.299T (27.8%) | idle (walltime `9176336`); `9176668` queued |
| [20B 512N `fixedpos`](./production/agpt/20b/n512/README.md) | same | `step-12900` | 2.397 | 1.299T (27.8%) | idle (walltime `9176336`); `9176668` queued |
| [4B (agpt-v2, OLMo tokenizer, 4K)](./production/agpt/4b/README.md) | agpt-v2 | `step-70000` | 2.464 | 1.762T (37.7%) | idle (walltime `9176336`); `step-70100` empty; `9176668` queued |
| [4B cooldown fork](./production/2026-12-06-seat2-replacement-options.md) | agpt-v2 | `step-66100` | 2.427 | 1.663T (100% of its 10,000-step schedule; 35.6% of 4.674T) | **complete** 2026-12-10 14:02 UTC (`9176336` seat 2, rc 0) |
| [10B (agpt-v2)](./production/agpt/10b/README.md) | agpt-v2 | `step-32500` | 2.422 | 0.818T (17.5%) | stalled in `9176336`: one NaN-grad step at 32,554 (grad skipped), no steps logged after 2026-12-10 ~19:47 UTC; `9176668` queued |
| [80B](./production/agpt/80b/README.md) | 2B/20B family | -- | NaN | -- | **blocked**: high-dp NaN, root cause unknown (section 1.3.3) |
| [2B stage-2 dolmino (256N / 512N seeds)](./production/agpt/2b/README.md) | CPT | 28,032 / 22,384 | 2.469 / 2.481 | -- | idle since 2026-08-26 (section 3.1) |
| [Polaris 20B (A100)](./production/polaris/README.md) | 2B/20B family | `step-6800` | -- | -- | idle, nothing queued (section 2.8) |

Umbrella `9155162` (2346 nodes, `large`) ran 2026-12-05 12:10 -> 12-06 12:13 UTC to walltime
([write-up](./production/2026-12-06-umbrella-9155162.md)). 20B `step-3000` fork head after `9155162`: `step-4300`.
Umbrella `9176336` (2346 nodes, `large`) ran 2026-12-10 00:30 -> 2026-12-11 00:30 UTC to walltime
([write-up](./production/2026-12-12-umbrella-9176336.md)). Heads after `9176336`: 20B-512 `step-12900`, 20B-256 `step-25800`, 4B cooldown fork `step-66100` (**complete**, rc 0, 2026-12-10 14:02 UTC), 4B `step-70000` (`step-70100` empty), 10B `step-32500` (stalled after a NaN-grad skip at 32,554), `from3000` fork `step-4700`.
Relaunch `9176081`/`9176087` was replaced 2026-12-06 18:23 UTC by `9176336` (`Q`, `large`) and continuation `9176337` (`H`, `afterany:9176336`) running `umbrella-20261206.pbs` (branch `ezpz-followups-20261204`, not merged). **The continuation was replaced again at ~22:05 UTC that day**: `9176337` was `qdel`'ed and **`9176668`** (`H`, `afterany:9176336`) now runs `umbrella-20261207.pbs` (branch `ezpz-followups-20261204`, not merged), identical except the three 20B seats run the token-count backport clones (`8a0369541` seats 0 and 5, `a930ae5b2` seat 1); `9176336` (which ran 2026-12-10/11) was unchanged and ran the uninstrumented pins, so the backport has still not seen production. That script: seat 2 is now a 4B v2 WSD cooldown fork from 4B `step-56100` into `agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100`; that fork finished at `step-66100` on 2026-12-10 14:02 UTC (rc 0) ([seat 2 replacement](./production/2026-12-06-seat2-replacement-options.md)).

Post-training (section 3): the 2B deliverables are lineage B's
`agpt2b-stage4-metamath-alpha65` for math (385/1,319 = 29.19% full GSM8K vs B2
`checkpoint-93` 238/1,319 = 18.04% on the same harness, `12486539` /
`12486538`, p = 3e-17) and lineage-B stage-1 step 600 for general instruct
(IFEval prompt-strict 0.268 with the AGPT template, tied with `checkpoint-900`
at 0.274, p = 0.85, `12486545`), decided 2026-12-04
([experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md](./experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md));
see 3.0. GRPO perfected the format but moved B2 accuracy only from
0.205 to 0.215, which is noise. Between about 2026-11-19 and the 2026-12-04
deciding evals the journal has no SFT, RL or CPT training entries (3.7).

Evals (section 6): the best base numbers are from 20B-256 at step 23,600:
HellaSwag 0.708, ARC-C 0.481, ARC-E 0.722 ([journal.md](./journal.md)
2026-12-03). MMLU tells us nothing for every base model: always answering "D"
scores 0.2689 ([evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md)).
20B MMLU-5 now runs on Aurora at batch 1; all 20 checkpoints scored 0.246-0.281
([evals/2026-12-04-20b-mmlu-aurora-oom.md](./evals/2026-12-04-20b-mmlu-aurora-oom.md),
[chart](./evals/agpt/20b/figures/mmlu5_letter.svg)).

Performance (section 7): median production throughput, computed from
[production/metrics/](./production/metrics/README.md):

| Chain | MFU |
|---|---:|
| [20B 256N](./production/agpt/20b/n256/README.md) | 20.6% |
| [20B 512N](./production/agpt/20b/n512/README.md) | 17.5% |
| [2B 256N](./production/agpt/2b/n256/README.md) | 9.9% |
| [2B 512N](./production/agpt/2b/n512/README.md) | 9.2% |
| [10B 512N](./production/agpt/10b/README.md) | 9.4% |
| [4B 512N](./production/agpt/4b/README.md) | 7.1% |

That is about 2x below the bench numbers (2B bench: 18.77% at 256N, [scaling/agpt-2b.md](./scaling/agpt-2b.md) L27), and no
source explains the gap.

### 0.2 Ten things a newcomer must know

1. **"agpt-v2" is the 4B/10B generation:** OLMo tokenizer, 4K sequence
   length, AdamW, Grain streaming (`agpt_v2_*` configs). The `v2` in 2B/20B
   identifiers (`2b_v2_512`, `runs/agpt-2b-v2`) is only part of the name. See 2.0.
2. **Production runs from umbrella PBS jobs, not the autoretry scripts.** One
   multi-seat job runs each seat from its own pinned worktree on
   `frameworks/2026.1.0` plus a uv overlay. The newest umbrella scripts
   ([`umbrella-20261120.pbs`](../submit/aurora/umbrella-20261120.pbs), [`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs)) came in through [PR #119](https://github.com/saforem2/torchtitan/pull/119)
   (merge [`0d0ad90f74`](https://github.com/saforem2/torchtitan/commit/0d0ad90f74), into `ezpz` with [PR #127](https://github.com/saforem2/torchtitan/pull/127)). See 4.0 and 2.10.
3. **The replica-aware checkpoint load is merged, but production runs a
   backport of it.** The fix for the 6144-rank reload stall
   ([`replica_aware_load.py`](../replica_aware_load.py)) came in through [PR #118](https://github.com/saforem2/torchtitan/pull/118) (merge [`924b3b80f7`](https://github.com/saforem2/torchtitan/commit/924b3b80f7));
   on HEAD the 2B/20B/4B/10B configs build with `ReplicaAwareCheckpointManager`.
   The production v2 seats run the backport on pin [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac). See 2.5 and
   8.2.
4. **Never use async checkpointing at scale, and never use `keep-latest-k>0`.**
   Async saves killed 20B 512N+ runs and lost weeks of progress
   ([guides/known-issues.md](./guides/known-issues.md)). The scripts hard-code
   `keep-latest-k=0`. See 1.5.1 and 4.6.
5. **Pass the correct RoPE flavor.** The 2B/20B checkpoints switched RoPE
   flavor mid-chain. Converting or evaluating with the wrong `--model_flavor`
   silently corrupts the scores
   ([guides/known-bugs/rope-flavor-mismatch.md](./guides/known-bugs/rope-flavor-mismatch.md)).
   See 1.2.4 and 6.3.
6. **The failure mode here is a silent no-op that exits 0.** Many tools and jobs
   "succeed" while doing nothing: eval converters, empty charts ([`e8dc11890b`](https://github.com/saforem2/torchtitan/commit/e8dc11890b)),
   `train_timeout_seconds` on xccl
   ([upstream-issues/train_timeout_xpu_silent_noop.md](./upstream-issues/train_timeout_xpu_silent_noop.md)).
   Check for fresh job-specific artifacts, not exit codes. See 8.5.
7. **The merged tree is not fully proven on Aurora.** The two smoke failures
   from `9155226` are fixed: the 10B resume is bit-exact after the device syncs
   [`269f12d37`](https://github.com/saforem2/torchtitan/commit/269f12d37) and [`29fadfb0f`](https://github.com/saforem2/torchtitan/commit/29fadfb0f), and the 4B torch.compile `EBADF` is fixed
   by [`b31863343`](https://github.com/saforem2/torchtitan/commit/b31863343). No 20B checkpoint load has finished on the merged tree yet
   (a 4N test with a gloo DCP group is pending). See 2.6.
8. **The 80B is dead until someone finds the cause of the high-dp NaN.** The
   SophiaG theory and the bf16-overflow theory were both refuted. fp32
   activations avoid the NaN at about 3.4x the cost
   ([guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md)).
   See 1.3.3.
9. **Don't gate on MMLU, and run 20B MMLU-5 at batch 1 on Aurora** (batch 8 overflows a tile; 6.0, 6.3).
10. **Smoke before production, with compile ON.** Run a 2N smoke and check
    bit-exact resume before any large job (4.5). Production keeps compile on
    at 512N, although `known-issues.md` says to disable it; that conflict is in
    7.6.

### 0.3 Cross-cutting contradictions and stale pointers

The section drafts each found these on their own.

> **Resolution status, 2026-12-04 ([PR #127](https://github.com/saforem2/torchtitan/pull/127)).** Rows 1-8,
> 10, 11 and 13 are fixed in the primary docs:
>
> | Rows | Commit |
> |---|---|
> | 1, 3 | [`57df6c2345`](https://github.com/saforem2/torchtitan/commit/57df6c2345), [`740895af60`](https://github.com/saforem2/torchtitan/commit/740895af60) |
> | 2 | [`89daad60af`](https://github.com/saforem2/torchtitan/commit/89daad60af) |
> | 4, 5, 6 | [`06e28ea598`](https://github.com/saforem2/torchtitan/commit/06e28ea598) |
> | 7, 8 | [`20b9b665a2`](https://github.com/saforem2/torchtitan/commit/20b9b665a2) |
> | 10 | [`0b3cea6267`](https://github.com/saforem2/torchtitan/commit/0b3cea6267) |
> | 11 | [`96ee077f35`](https://github.com/saforem2/torchtitan/commit/96ee077f35) |
> | 13 | [`08bd81fb06`](https://github.com/saforem2/torchtitan/commit/08bd81fb06) |
>
> Row 12 is fixed in [`be43809ded`](https://github.com/saforem2/torchtitan/commit/be43809ded) (the budget is 185,719 steps for both 4B and 10B), row 14 in [`dffc44439d`](https://github.com/saforem2/torchtitan/commit/dffc44439d), and row 15 in [`84e0d07ebd`](https://github.com/saforem2/torchtitan/commit/84e0d07ebd) (scripts no longer default to `agpt_debugmodel_local`; the config itself still raises). Row 9 is a
> real open question, not a stale doc; see 8.1. This page's body is still the
> 2026-12-04 pre-fix snapshot, so where it disagrees with a primary doc, trust
> the primary doc. Exception: the 2B post-training decision (3.0, 3.8 C1/C2/C9)
> is current as of the 2026-12-04 deciding evals.

| # | Conflict | Newer / better-supported reading | Where |
|---|---|---|---|
| 1 | [production/README.md](./production/README.md) calls the 80B failure a "grad-path overflow" | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) says it is **not** an overflow; the cause is unknown | 1.7, 8.7 |
| 2 | [`dcp-load-stall-6144-ranks.md`](./guides/known-bugs/dcp-load-stall-6144-ranks.md) says "fix in testing" | Production runs the fix (614 s load at 512N); merged via [PR #118](https://github.com/saforem2/torchtitan/pull/118) ([`924b3b80f7`](https://github.com/saforem2/torchtitan/commit/924b3b80f7)) | 2.5, 7.8, 8.7 |
| 3 | The 4B/10B READMEs show heads `step-20700` / `step-4900` | [production/README.md](./production/README.md): `step-43500` / `step-27100` | 2.1, 7.1 |
| 4 | [`production/README.md`](./production/README.md) says the 2B CPT-FWE run is still running at 143,200 | The 2026-12-02 repo-root handoff says it finished at 190,734 (`12485861`) | 3.7, 8.7 |
| 5 | "60/40" CPT mix label and folder `owm60-edu40` | The code runs 60% FineWeb-Edu / 40% open-web-math, the reverse | 3.8, 5.1 |
| 6 | [`monarch.md`](./production/rl/monarch.md) says the Aurora RL gate is pending | The journal records a passing 2-host Aurora smoke, `9089138` | 3.8, 5.3 |
| 7 | [guides/bad-node-failover.md](./guides/bad-node-failover.md) says use the autoretry scripts | Production moved to umbrella PBS jobs | 4.0 |
| 8 | [`known-issues.md`](./guides/known-issues.md): disable compile at 512N+ | The production v2 seats run compiled | 2.12, 7.6 |
| 9 | 30B optimizer comparison: SophiaG diverged in 4 of 4 runs | The 2B/20B production chains run SophiaG | 2.9, 8.1 |
| 10 | [`experiments/mup/README.md`](./experiments/mup/README.md): "Nothing implemented" | Its own §5.7 and the journal record a passing coordinate check and a 30B run | 8.7 |
| 11 | [`configs/dense.md`](./configs/dense.md): 20B FFN ~13312, LBS 1 | The code says FFN 14336; the chain pages say LBS 2 | 1.7 |
| 12 | The umbrella script's 10B step budget is 123,806 | That is the old 768N GBS; at GBS 6144 it is 185,710 | 1.7, 2.12 |
| 13 | [`.claude/CLAUDE.md`](../.claude/CLAUDE.md) (ezpz) says to convert with `--model_flavor 2b` | The flag is now required, and the right value depends on the checkpoint step | 5.4, 6.6 |
| 14 | `submit_agpt_{2b,80b}_autoretry.sh` pass `--training.local-batch-size/--global-batch-size/--seq-len` | HEAD's `TrainingConfig` no longer has those fields | 4.4 |
| 15 | `agpt_debugmodel_local()`, the macOS local path | Raises `NotImplementedError` on HEAD while its Grain port is pending | 4.1 |

### 0.4 Reading order for onboarding

| Day | Read | Why |
|---|---|---|
| 1 | This page, sections 0, 2.0 and 4.0 | Vocabulary and what production actually runs |
| 1 | [production/README.md](./production/README.md) | Live heads and jobs |
| 1 | [guides/known-issues.md](./guides/known-issues.md) and [guides/known-bugs/](./guides/known-bugs/) | The traps that cost weeks |
| 2 | Section 4 here, then [guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md) | Get a 2N smoke running |
| 2 | [upstream-sync.md](./upstream-sync.md) and [upstream-sync-80th-status.md](./upstream-sync-80th-status.md) | How the fork tracks `pytorch/torchtitan` and what each sync costs |
| 3 | Sections 3 and 5, then [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) and [exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) | Post-training state and recipes |
| 3 | Section 6, then [evals/README.md](./evals/README.md) and [evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md) | How to read eval numbers |
| 4 | Sections 7 and 8, then [TODO.md](./TODO.md) | Pick a problem |
| Ongoing | [journal.md](./journal.md), newest first | Ground truth for what happened |

### 0.5 Glossary

| Term | Meaning | Pointer |
|---|---|---|
| `N` (e.g. 256N) | Node count; Aurora has 12 XPU tiles per node, so 512N = 6,144 ranks | 1.1, [scaling/README.md](./scaling/README.md) |
| chain / leg | A chain is one training trajectory carried across many PBS jobs; a leg is one of those jobs | [production/README.md](./production/README.md), 2.10 |
| umbrella / seat | One large PBS job that runs several chains ("seats") on disjoint node subsets | 2.10, [production/2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md) |
| `fixedpos` | Forks that restore the correct BlendCorpus data position on resume ([PR #66](https://github.com/saforem2/torchtitan/pull/66)) | 1.5.2, [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md) |
| `-REAL` | 2B 512N fork suffix; never defined in docs, probably the cos_sin RoPE flavor (inference) | 1.7 |
| agpt-v2 | The 4B/10B generation: OLMo tokenizer, 4K seq, AdamW, Grain | 2.2 |
| [2B-MDS](./production/agpt/2b-mds/README.md) | Megatron-DeepSpeed 2B reference model, the base for most post-training | 1.3.4, [production/agpt/2b-mds/](./production/agpt/2b-mds/README.md) |
| lineage A / B | Two separate 2B-MDS post-training lines (TRL SFT on `gs138650`; Grain SFT on `gs154391`) | 3.0 |
| B2, ckpt-729, ckpt-900 | Post-training checkpoints: two-stage SFT `checkpoint-93`, the metamathqa SFT, and the OpenMathInstruct-2 SFT (general-instruct fallback since 2026-12-04) | 3.2, 3.0 |
| BlendCorpus / Grain | The legacy Megatron-style blended loader, and the Grain streaming pipeline that is replacing it | 1.2.2, 2.2 |
| olmo-mix / dolmino | Pre-training corpus (olmo-mix-1124) and the mid-training/CPT mix | 1.2.2, 3.1 |
| yeet | `ezpz yeet`: broadcasts a venv tarball to node-local storage | 4.1, [scaling/yeet_env/README.md](./scaling/yeet_env/README.md) |
| autoretry / failover | Swapping out bad nodes and retrying a training launch | [guides/bad-node-failover.md](./guides/bad-node-failover.md), 4.3 |
| `partial_dtensor` | The SPMD backend every ezpz config is pinned to ([`b2ff09632`](https://github.com/saforem2/torchtitan/commit/b2ff09632)) | [guides/spmd-backend-status.md](./guides/spmd-backend-status.md), 7.6 |

---



---

## 1. Pre-training, first generation: 2B, 20B, 80B (RIP)

> Scope: the dense AuroraGPT 2B / 20B / 80B models trained with the `ezpz`
> torchtitan fork on Aurora (Intel Max 1550, 12 tiles/node), plus the
> Megatron-DeepSpeed 2B reference. The OLMo-3-tokenizer 4B/10B models are
> covered in section 2; they appear here only in the comparison in 1.4.
>
> Link convention: doc links are relative to `torchtitan/experiments/ezpz/docs/`
> (so [`./production/README.md`](./production/README.md) = `docs/production/README.md`); code links use
> `../` from `docs/`. Status is as of `production/README.md` "Last updated:
> 2026-12-03" plus [`journal.md`](./journal.md) 2026-12-03 entry. Anything marked
> **(inference)** was derived, not read.

---

### 1.1 Status board (2026-12-03)

Budget for every chain is olmo-mix-1124 = **4,673,780,159,710 tokens**
(`TRAIN_TOKENS` in [submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L116; 46,429 steps at GBS 12,288, 92,859 at GBS 6,144, confirmed in commit [`b08fccfd1`](https://github.com/saforem2/torchtitan/commit/b08fccfd1)).
Tokens = step x GBS x 8,192.

| Trajectory | Ckpt dir (under `outputs/checkpoints/`) | State | Persisted head | Logged tip / loss | Tokens (% of 4.67T) | Last job | Pointer |
|---|---|---|---|---|---|---|---|
| [**2B 256N** (async)](./production/agpt/2b/n256/README.md) | `agpt-2b-sophiag-olmo-mix-1124-n256-gbs6144` | **COMPLETE** 2026-06-29 | `step-92859` | 92,859 / 2.652 | 4.674T (100%) | `8558531` (cont12), exit 0 | [production/agpt/2b/n256/README.md](./production/agpt/2b/n256/README.md) |
| [**2B 512N** (sync, canonical)](./production/agpt/2b/n512/README.md) | `agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288` | **COMPLETE** 2026-08-13 19:11 UTC | `step-46429` (6,144 shards + `.metadata`) | 46,429 / 2.68687 | 4.6737T (100%) | umbrella `8744247` t0, `FAILOVER STOP: success` | [production/agpt/2b/n512/README.md](./production/agpt/2b/n512/README.md) header |
| [2B 512N const-LR `from9200`](./production/agpt/2b/n512/README.md) | `...-n512-gbs12288-constlr-from9200` | idle | `step-38300` | 38,363 / 2.693 | 3.86T (fork) | umbrella seats, Aug-Sep | [production/README.md](./production/README.md) footnote `[^head]`, "256N / forks" |
| [2B 512N const-LR `-REAL-fixedpos`](./production/agpt/2b/n512/README.md) | `...-constlr-from9200-REAL-fixedpos` | **COMPLETE** 2026-12-05 16:38 UTC (`Training completed`, rc 0) | `step-46429` | 46,429 / 2.682 | 4.674T (fork) | `9155162` seat 2 | [2026-12-06-umbrella-9155162.md](./production/2026-12-06-umbrella-9155162.md) |
| [2B 512N stage-2 dolmino](./production/agpt/2b/README.md) | `agpt-2b-stage2-dolmino-n512-gbs12288` | idle since 08-26 | 22,384 | 22,384 / 2.481 | 2.253T = 94.3% of a 2.39T stage-2 | umbrellas `8756070`/`8756957` | [production/README.md](./production/README.md) "Status at a glance" |
| [2B 256N stage-2 dolmino](./production/agpt/2b/README.md) | `agpt-2b-stage2-dolmino-n256-gbs6144` | idle since 08-26 | 28,032 (store tip) | 28,032 / 2.469 | n/a | same | same; **conflict**: [production/agpt/2b/README.md](./production/agpt/2b/README.md) says persisted head 41,300 (verified 2026-09-30) -- see Section 7 |
| [4B v2 cooldown fork](./production/2026-12-06-seat2-replacement-options.md) | `agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100` | **complete** 2026-12-10 14:02 UTC (`Training completed`, rc 0) | `step-66100` | 66,100 / 2.427 | 1.663T (100% of its 10,000-step schedule; 35.6% of 4.674T) | `9176336` t2 | [2026-12-06-seat2-replacement-options.md](./production/2026-12-06-seat2-replacement-options.md) |
| [**20B 512N** (canonical; `fixedpos`)](./production/agpt/20b/n512/README.md) | `agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000-fixedpos` | idle (walltime `9176336`) | `step-12900` | 12,938 / 2.397 | 1.299T (27.8%) | `9176336` t0; `9176668` queued | [production/README.md](./production/README.md) |
| [**20B 256N** (`fixedpos`)](./production/agpt/20b/n256/README.md) | `agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos` | idle (walltime `9176336`) | `step-25800` | 25,882 / 2.377 | 1.299T (27.8%) | `9176336` t1; `9176668` queued | [production/README.md](./production/README.md) |
| [20B `from3000` fork](./production/agpt/20b/README.md) | `...-n256-gbs12288-from3000-fixedpos` | idle (walltime `9176336`) | `step-4700` | 4,736 / 2.530 | ~0.47T at step 4,700 **(inference: 4,700 x 12,288 x 8,192)** | `9176336` t5; `9176668` queued | [journal.md](./journal.md) 2026-12-12 |
| [2B](./production/agpt/2b/n1024/README.md) / [20B 1024N](./production/agpt/20b/n1024/README.md) | `...-n1024-gbs24576` (never created) | crashed at init 2026-05-04, never retried | -- | -- | -- | `8463182` / `8463183` | [production/agpt/2b/n1024/README.md](./production/agpt/2b/n1024/README.md), [production/agpt/20b/n1024/README.md](./production/agpt/20b/n1024/README.md) |
| [**80B**](./production/agpt/80b/README.md) | none viable | **blocked** (high-dp NaN, Section 4) | -- | nan | -- | `8574385` (SophiaG, 510N, NaN step 18) | [production/agpt/80b/README.md](./production/agpt/80b/README.md) |

Nothing is training as of 2026-12-12: umbrella `9176336` (`umbrella-20261206.pbs`, branch `ezpz-followups-20261204`, not merged) ran 2026-12-10 00:30 -> 2026-12-11 00:30 UTC to walltime (`Exit_status=-29`). Its continuation `9176668` (`umbrella-20261207.pbs`, same branch) is `Q` on `large`; `9176337` was replaced by `9176668`, which replaced the `qdel`'ed `9176081`/`9176087`. Each seat resumes from its last
`.metadata`-bearing `step-*` dir and from the checkpoint's stored
`consumed_samples`, not the `RESUME_SAMPLES_*` constants
([production/README.md](./production/README.md) "Active Runs", L12-14).
Umbrella `9143762` (queued 2026-11-30 per [journal.md](./journal.md) 2026-11-30)
is not mentioned again; `9146603` is its successor or replacement
**(inference; no doc links the two IDs)**.

Recent 20B evals (journal 2026-12-03): 20B-512 step 12,000 HellaSwag 0.691,
ARC-C 0.463, ARC-E 0.710; 20B-256 step 23,600 HellaSwag 0.708, ARC-C 0.481. MMLU-5
crashed every step with XPU `UR_RESULT_ERROR_OUT_OF_RESOURCES`. 2B
`-REAL-fixedpos` step 45,900: HellaSwag 0.550, MMLU 0.2457 (chance), GSM8K
strict 0.0106 ([journal.md](./journal.md) 2026-12-03 "Docs and metrics store").

---

### 1.2 Configuration (2B / 20B / 80B)

#### 1.2.1 Architecture

All three are Llama-style decoders (SwiGLU, RMSNorm pre-norm, GQA, untied
`lm_head`) built by `_build_agpt_config` in
[agpt/__init__.py](../agpt/__init__.py) (`agpt_configs` dict).

| | **2B** (`"2B"`/`"2b"`) | **20B** (`"20B"`/`"20b"`) | **80B** (`"80B"`) |
|---|---|---|---|
| params | 1.99B | 20.7B | 80.8B ([historical/v1-bf16](./production/agpt/historical/v1-bf16/README.md) "Model" rows) |
| `dim` | 2048 | 5120 | 9216 |
| layers | 12 | 64 | 84 |
| heads / kv heads | 16 / 4 | 40 / 8 | 72 / 12 |
| head dim | 128 **(inference: dim/heads)** | 128 | 128 |
| FFN hidden | 11008 | `compute_ffn_hidden_dim(5120, multiple_of=1024)` = **14336** **(inference: computed from [models/common/feed_forward.py](../../../models/common/feed_forward.py) `int(8*5120/3)=13653`, rounded up to 1024)** | 25600 |
| vocab | 256,128 | 256,128 | 256,128 |
| RoPE theta | 50,000 | 500,000 | 500,000 |
| RoPE backend | complex default; `agpt_2b_real` = cos_sin (see 2.4) | same; `agpt_20b_real` | complex (`agpt_80b`) |
| attention | SDPA (XPU-aware `_default_inner_attention`) | SDPA | SDPA |
| max context in flavor | 131,072; trained at 8,192 | same | same |

[configs/dense.md](./configs/dense.md) lists 20B FFN as "~13312"; the code
gives 14,336. **Contradiction -- trust the code.** dense.md also says 20B
"Local batch size 1", which contradicts the 20B pages (LBS=2) and the umbrella
(`LBS=2; GAS=1`, [umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L110).
So dense.md is partly stale **(inference)**.

#### 1.2.2 Tokenizer and data

| Item | Value | Pointer |
|---|---|---|
| Tokenizer | `google/gemma-7b`, vocab 256,128, bos=2, eos=1; HF assets `./assets/hf/gemma-7b` | `agpt()` default `hf_assets_path` in [agpt/config_registry.py](../agpt/config_registry.py); [production/agpt/2b-mds/README.md](./production/agpt/2b-mds/README.md) "Setup" |
| Loader | `blendcorpus` (Megatron-style indexed, pre-tokenized, `single` `MegatronPretrainingSampler`) | `agpt()` sets `cfg.dataloader.dataset = "blendcorpus"`; [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md) "Mechanism" |
| Stage-1 mix | [`data-lists/aurora/olmo-mix-1124.txt`](../data-lists/aurora/olmo-mix-1124.txt): 1,438 weighted shards under `/flare/AuroraGPT/datasets/olmo-mix-1124/data_fused_gemma_eod/` | [data-lists/aurora/olmo-mix-1124.txt](../data-lists/aurora/olmo-mix-1124.txt); umbrella `dfl_name=olmo-mix-1124` |
| Stage-2 mix (2B only) | [`dolmino-mix-1124.txt`](../data-lists/aurora/dolmino-mix-1124.txt) (324 shards), pure dolmino, mirrors MDS `train_aGPT_2B_sophiag_stage2.sh` | [experiments/agpt/aurora/20260816-umbrella-8756070.md](./experiments/agpt/aurora/20260816-umbrella-8756070.md) "The headline" |
| Sunspot default | `books.txt` (smoke only; not production) | [scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh) L164-165 |
| Seq len | 8,192 | `agpt(seq_len=8192)`; umbrella `SEQ_LEN=8192` |
| Validator | blendcorpus validation split (5%), `--validator.freq=100 --validator.steps=10` in umbrella | [umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L691-692; `_base_config` comment |

olmo-mix-1124 is 94.8% DCLM; the 2B's MMLU sits at chance at the full 4.674T
budget and is called "data-limited, not token-limited"
([production/agpt/2b/n512/README.md](./production/agpt/2b/n512/README.md) eval block; [production/README.md](./production/README.md) CPT row).

#### 1.2.3 Batch, parallelism, optimizer, schedule

| | 2B 256N | 2B 512N | 20B 256N | 20B 512N | 80B (last prod attempt `8574385`) |
|---|---|---|---|---|---|
| nodes x tiles | 256 x 12 | 512 x 12 | 256 x 12 | 512 x 12 (moved to **256N** nodes with GBS kept 12,288 from umbrella `9107532`, 2026-11-20) | 510 x 12 |
| LBS / GAS | 2 / 1 | 2 / 1 | 2 / 1 | 2 / 1 (at 512N); GAS 2 at 256N **(inference: 12,288 / (3,072 x 2))** | 1 / 4 |
| GBS (seqs) | 6,144 | 12,288 | 6,144 | 12,288 | 6,120 |
| tokens/step | 50.3M | 100.7M | 50.3M | 100.7M | 50.1M **(inference)** |
| total steps | 92,859 | 46,429 | 92,859 | 46,429 | -- |
| parallelism | FSDP over all ranks, TP=PP=CP=1 | same | same | same | TP=4, FSDP |
| optimizer | SophiaG, LR 2.28e-5 | same | same | same | SophiaG 1e-6 |
| warmup | 200 (`_base_config`) | 200 | 200 | 200 | 4,650 |
| decay | linear, `decay_ratio=0.8`, `min_lr_factor=0` (torchtitan default inherited) -- **decay starts at 20% of steps** | same; decay onset ~step 9,087-9,200 | intended constant; never reached onset 18,373 before fix | was decaying from ~9,087; forked to constant at step 9,000 | `decay_ratio=0` |
| master dtype | fp32 (bf16 mixed-precision compute, fp32 reduce) | same | same | same | fp32 master, bf16 activations |
| AC | **none** (`ezpz_agpt_2b` = `agpt("2b", activation_checkpoint_mode="none")`) | none | full (`agpt("20b")` default) | full | full |
| compile | on | on | on | on | **off** |
| ckpt interval / keep | 100 / keep all (`keep_latest_k=0`) | 100 / all | 100 / all | 100 / all | -- |
| ckpt async | async (stable at 256N) | **sync** from `8506221` | sync in umbrellas | **sync** from `8505258` | -- |

Pointers: batch/steps/ckpt dirs from the "Field | Value" tables in
[2b/n256](./production/agpt/2b/n256/README.md), [2b/n512](./production/agpt/2b/n512/README.md),
[20b/n256](./production/agpt/20b/n256/README.md), [20b/n512](./production/agpt/20b/n512/README.md);
LR/schedule/AC from `agpt()`, `_base_config`, `ezpz_agpt_2b`, `agpt_20b` in
[agpt/config_registry.py](../agpt/config_registry.py); the decay-onset arithmetic
(`round(46429*0.8)=37143` decay steps, stable ends step 9,087; 20B-256 onset 18,373)
from commit [`b08fccfd1`](https://github.com/saforem2/torchtitan/commit/b08fccfd1); the 2B fork point at step 9,200 "right before decay begins"
from [experiments/agpt/aurora/20260817-2b-512-constant-lr-fork.md](./experiments/agpt/aurora/20260817-2b-512-constant-lr-fork.md);
80B row from the `agpt_80b_sophiag` docstring; 20B-512 at 256N from [journal.md](./journal.md)
2026-11-20 ("20B-512 moved to 256N (`NNODES_20B512=256`, GBS still 12288)").

A from-scratch 20B-256 duplicate (`8661913`) resolved to
`decay_ratio=0.8, warmup_steps=200, lr=2.28e-5`, which is the default
schedule any chain gets when the fields are omitted
([journal.md](./journal.md) L4228-4236). The canonical 2B-512 chain ran the decaying
schedule to its end; the 2B forks and both 20B chains are constant-LR.

Current umbrella forks resume with `OPTIMIZER=sophiag LR=2.28e-5
DECAY_RATIO=0.0 MIN_LR_FACTOR=1.0`, `--lr-scheduler.warmup-steps=20`,
`--checkpoint.no-initial-load-model-only` (full optimizer state),
`--checkpoint.async-mode=disabled`
([umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L110-116, L653-654, L682-687).

#### 1.2.4 RoPE flavor is a per-checkpoint property

- `agpt_2b_real` / `agpt_20b_real` use cos_sin RoPE so inductor can compile
  it; the complex default falls back to eager. The autoretry scripts switched
  2B/20B to `_real` on **2026-06-25**; 80B stayed on complex `agpt_80b`
  ([journal.md](./journal.md) 2026-06-25 entry; [agpt/config_registry.py](../agpt/config_registry.py) `agpt_2b_real` docstring).
- Complex and cos_sin pair Q/K channels differently. Each chain crossed the
  switch at a different step: 20B-512 @9000 and 20B-256 @10369 trained `_real`;
  2B-512 @21307 and 2B-256 @9500 were **complex**, yet were launched as `_real`
  by one global `CONFIG_SUFFIX`. Fixed per seat in [`efcae5419`](https://github.com/saforem2/torchtitan/commit/efcae5419)
  ([journal.md](./journal.md) 2026-08-20/21, L3346-3362).
- Consequence: the live chains are RoPE-mixed across their history, and any
  DCP->HF conversion must use the flavor of the checkpoint (`2b` vs `2b_real`).
  The 2B evals of the `-REAL` fork use `outputs/evals/2b-real/`
  ([journal.md](./journal.md) 2026-12-03). The `-REAL` suffix itself is not
  defined in any doc read; the umbrella launches that seat as `agpt_2b_real`
  ([umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L631-634),
  so it plausibly marks the cos_sin flavor **(inference)**.

#### 1.2.5 Launch scripts (what actually ran, in order)

| Era | Script | Notes | Pointer |
|---|---|---|---|
| May-Jun 2026 | `scripts/legacy/failover-bash-2026-06/submit_agpt_{2b,20b,80b}_aurora_venv_failover.sh` | torch 2.13 `.venv` + yeet-env tarball; bash [`failover_lib.sh`](../scripts/failover_lib.sh) preflight + spare swap; LBS=2. Legacy, retained | [2b/n512 README](./production/agpt/2b/n512/README.md) "Field" table + NOTE |
| Jun-Aug 2026 | `scripts/submit_agpt_{2b,20b,80b}_autoretry.sh` | `ezpz launch --auto-retry` (added [`8c5856f2d`](https://github.com/saforem2/torchtitan/commit/8c5856f2d), 2026-06-24); GBS computed from active ranks; `CHECKPOINT_ASYNC_MODE` default `disabled` | [scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh) L137-186, L260 |
| Aug 2026 -> now | `submit/aurora/umbrella-*.pbs` (multi-seat, ~2,098-2,346N, `large`) | one PBS job, 5-6 seats, pinned worktrees, `frameworks/2026.1.0` overlays; supervisor relaunches dead seats; only [`umbrella-20261116.pbs`](../submit/aurora/umbrella-20261116.pbs) (`9094039`) is committed -- [`umbrella-20261120.pbs`](../submit/aurora/umbrella-20261120.pbs) / [`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs) are named in the journal but not in git **(verified with `git ls-files`)** | [submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs); [journal.md](./journal.md) 2026-11-20, 2026-11-30 |

Interactive (from an allocation): `scripts/train_agpt_{2b,20b,80b}_venv.sh`.

---

### 1.3 Per-model history

#### 1.3.1 2B

**Stage 1, two independent trajectories (different GBS, different ckpt dirs):**

- **256N / GBS 6,144 / async** -- W&B `lytjeegk`. Started `8459818`
  (2026-05-01, NODE_FAIL @2070), ran mostly at ~1,000 TPS/GPU / ~3.8% MFU in
  May, ~3,400 TPS/GPU / ~13% in June, finished at 92,859 by `8558531`
  (2026-06-29, exit 0). Async saves stayed stable at 256N. Base for CPT and
  SFT. ([2b/n256 README](./production/agpt/2b/n256/README.md) progress table.)
- **512N / GBS 12,288 / sync** -- W&B `i252kps9` -> `d4hlr8qe`. ~2,700 TPS/GPU,
  ~10% MFU. Pinned at step 13,300 for two weeks by the async-save cascade
  (Section 5.1); sync-mode `8506221` (2026-05-24) unblocked it. ~10-day
  `small`-queue stall at 30,500 (2026-05-30 -> 06-07). Finished at 46,429 in
  umbrella `8744247` on 2026-08-13. Final evals (job `8754664`): MMLU 0.2511,
  HellaSwag 0.4753, ARC-E 0.6006, GSM8K 0.0; flat within noise from step 41,000
  -- "the final 500B tokens bought nothing measurable".
  ([2b/n512 README](./production/agpt/2b/n512/README.md) header + progress table.)
- 256N learns more per token, 512N more per wall-clock ([2b/n256 README](./production/agpt/2b/n256/README.md) "Earlier runs").
- sqrt(2)-LR fork (`8467141`/`8467142`, LR 3.22e-5 at GBS 12,288, dir
  `gbs12288-lr3.22e-5`): 200 steps, abandoned ([2b README](./production/agpt/2b/README.md) snapshot).

**Forks of 2B-512 (none add tokens to the completed chain):**

| Fork | Seed | Purpose / result | Pointer |
|---|---|---|---|
| [`constlr-from9200`](./production/agpt/2b/n512/README.md) | step-9200 (before decay onset) | LR held at 2.28e-5. Within +0.001..+0.008 nats of the decaying canonical chain over 12k-21k; tip 38,363, loss 2.693 vs canonical 2.687 at 46,429 | [20260817-2b-512-constant-lr-fork.md](./experiments/agpt/aurora/20260817-2b-512-constant-lr-fork.md); [production/README.md](./production/README.md) |
| [`constlr-from9200-REAL`](./production/agpt/2b/n512/README.md) | same lineage | NaN'd at step 39,943 in `8855988`, which wrote NaN ckpts `step-42500..44600` (2,241 NaN steps) | [production/2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md) L67 |
| [`-REAL-fixedpos`](./production/agpt/2b/n512/README.md) | `step-39900` (last finite), `BLENDCORPUS_RESUME_CONSUMED_SAMPLES=100442112` | NaN again at 43,071 in `9107532` (resume from `step-43000`); `9146603` reached 45,953 / 2.683, so the NaN did not recur on that leg **(inference from tip > 43,071)** | [journal.md](./journal.md) 2026-11-30; [production/README.md](./production/README.md) L55 |
| [stage-2 dolmino 512N](./production/agpt/2b/README.md) | model-only from `step-46429` | pure dolmino, SophiaG LR 2.17e-5 constant, Hessian restarts (optimizer not loaded). Step 1 loss 2.6004 (< stage-1 end 2.687). Tip 22,384 / 2.481, 94.3% of a 2.39T stage-2 budget | [20260816-umbrella-8756070.md](./experiments/agpt/aurora/20260816-umbrella-8756070.md); [production/README.md](./production/README.md) |
| [stage-2 dolmino 256N](./production/agpt/2b/README.md) | model-only from `step-92859` | same recipe at GBS 6,144 | same; [2b/n256 README](./production/agpt/2b/n256/README.md) |

Do not confuse the stage-2 dolmino chains with the July 300B CPT pilots
(`olmo50-dolmino50`, `dolmino-100`) on [production/cpt/README.md](./production/cpt/README.md);
that page says so in its banner.

**1024N** (`8463182`, GBS 24,576): died after 221 s with `std::bad_alloc` in
`torch.distributed.broadcast` during `set_determinism` at 12,288 ranks. Not
retried ([2b/n1024 README](./production/agpt/2b/n1024/README.md)).

#### 1.3.2 20B

**512N canonical chain** (W&B `9tsyx5us` early; ~355 TPS/GPU, ~17.8% MFU at 512N sync):

| Window | What happened | Pointer |
|---|---|---|
| 2026-05-01 -> 05-22 | `8460302`/`8463628` to step 863; then every dispatch died at its first async save; 0 ckpts past step-800 for 3+ weeks | [20b/n512 README](./production/agpt/20b/n512/README.md) "Recovery" |
| 05-23 -> 05-29 | sync mode (`8505258` onward), +~600 steps/12h, to step 4,419 | same, progress table |
| 05-29 -> 07-05 | stuck at 4,400: queue starvation, `std::bad_alloc` at init, empty `step-4500/` placeholder from a PBS kill mid-save, renamed `.bak-empty-20260606-170503` | same, "Issues in the 2026-05-29 -> 2026-06-09 window" |
| 07-05 -> 08-20 | native auto-retry (`8638793`/`8638795`), 16N `capacity` bridge (GAS 32), then ~2,098N umbrellas seat t1, to 10,699 | same, progress table |
| 2026-08-19 | discovered the chain had been decaying since ~9,087; forked from `step-9000` to `constlr-from9000` | commit [`b08fccfd1`](https://github.com/saforem2/torchtitan/commit/b08fccfd1) |
| 09-25 | head `step-11100` (1,117.4B tokens); `step-11200` empty | [20b/n512 README](./production/agpt/20b/n512/README.md) "Previous status (2026-09-30)" |
| 10-18/19 | umbrella `8938159`: NaN every step 11,101-11,148, optimizer corrupted | same; [journal.md](./journal.md) L952 |
| 10-20 | root cause traced to data replay (Section 5.2); `fixedpos` fork from `step-10800`, `RESUME_SAMPLES=15482880` | [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md); [PR #66](https://github.com/saforem2/torchtitan/pull/66) merge [`a0a4ed9b3c`](https://github.com/saforem2/torchtitan/commit/a0a4ed9b3c) |
| 11-14 -> 11-19 | every save of `step-10900`/`step-10810` segfaults at 6,144 ranks (11 attempts, 3 jobs) | [guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md](./guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md) |
| 11-20 -> 12-03 | seat moved to 256N nodes, GBS 12,288; `9107532` 10,801 -> 11,470; `9146603` to 12,075, ckpt `step-12000` | [journal.md](./journal.md) 2026-11-20, 2026-11-30, 2026-12-03 |

The chain resumed 73 times, each from sample 0 before the fix; ~89% of its
tokens are replays. First loss spike at step 4,410; oscillation from ~6,000
([journal.md](./journal.md) 2026-11-20 "Why `step-3000`"). The 4,410 spike is the complex -> cos_sin RoPE switch at step 4,401, not replay ([production/2026-12-06-20b-forks-status.md](./production/2026-12-06-20b-forks-status.md)).

**`from3000` fork** (seat 5 since umbrella `9107532`): 20B-512 independent
chain re-seeded at `step-3000`, before the replay damage. 256N, GBS 12,288,
pin [`dc6c150`](https://github.com/saforem2/torchtitan/commit/dc6c150), `RESUME_SAMPLES_20B3K=10653696`. Step 3001 loss 6.028, grad
norm 19.5, recovered to 2.650 by 3,447 -- "Not explained yet". Reached
`step-4000` in `9146603`. Step-3200 HellaSwag 0.563 ([journal.md](./journal.md) 2026-11-20, 2026-11-30, 2026-12-03).
An earlier 2026-09-29 attempt to restore `step-3000` on current code failed on
schema (`qkv_linear.wqkv.weight` vs historical `wq/wk/wv`) and on SophiaG
lazy-state OOM at 2N ([20b/n512 README](./production/agpt/20b/n512/README.md) "2026-09-29 isolated step-3,000 fork gate").

**256N chain** (W&B `r1yyxbmt`; 328 TPS/GPU, 16.4% MFU on `frameworks/2026.1.0`):
`8463659` NODE_FAIL at 364; gloo timeouts (`8470102`/`03`); spmd_types
missing from the venv tarball (fixed 2026-06-16); relocated to its own clone
`runs/agpt-20b-n256` 2026-06-12; a 16N bridge corrupted `step-6200`/`6300` by
co-writing with an umbrella (quarantined); umbrellas from 2026-08-05; healthy
17,501 -> 20,987 in `8938159`; `fixedpos` fork from `step-20900` with
`RESUME_SAMPLES=10002432`. NaN at step 22,741 in `9092662`: `step-22800` is
poisoned (quarantined), resume from `step-22700`. `9146603` reached 24,393
([20b/n256 README](./production/agpt/20b/n256/README.md); [journal.md](./journal.md) 2026-11-30;
[umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L77-93).

**1024N** (`8463183`): SIGSEGV after 211 s in `set_determinism` at 12,288
ranks ([20b/n1024 README](./production/agpt/20b/n1024/README.md)).

**Eval headline:** at step 4,400 (~442B tokens) the 20B-512 chain beat the
2B-256 plateau on every benchmark (HellaSwag 0.635, ARC-E 0.664)
([2b README](./production/agpt/2b/README.md) "Per-token efficiency note"; [20b README](./production/agpt/20b/README.md) Headline).

#### 1.3.3 80B (RIP)

"RIP" is this doc's label; the repo says **blocked**
([production/README.md](./production/README.md) L173: "blocked (dp wall)").

**Config of record.** `agpt_80b` = `agpt("80B", tensor_parallel_degree=2)` and
inherits `lr=8e-4`, **~1000x past stable** at 80B; a post-CLI guard
`_assert_80b_lr_is_survivable` now raises at `lr >= 1.36e-6`
([agpt/config_registry.py](../agpt/config_registry.py) `agpt_80b` docstring,
`_assert_80b_lr_is_survivable`; commits [`c4422f24f`](https://github.com/saforem2/torchtitan/commit/c4422f24f), [`e29bcbcb0`](https://github.com/saforem2/torchtitan/commit/e29bcbcb0)). The
production submit scripts never used 8e-4: [`submit_agpt_80b_aurora_venv_failover.sh`](../scripts/legacy/failover-bash-2026-06/submit_agpt_80b_aurora_venv_failover.sh)
sets `LR="${LR:-1e-6}"` since [`431c5989a`](https://github.com/saforem2/torchtitan/commit/431c5989a)
([experiments/80b-dp-bracket-12474802.md](./experiments/80b-dp-bracket-12474802.md) note).
The autoretry script defaults to TP=4 / LBS=1 / AdamW 1e-6 and warns when
`dp = NGPUS/TP > 186` ([`.claude/CLAUDE.md`](../.claude/CLAUDE.md) of the experiment; [production/agpt/80b/README.md](./production/agpt/80b/README.md)).

**Hard constraints.**
- Memory floor: 88.94% at 4N/TP=2, 70.25% at 4N/TP=4 (job `12472452`). 2N
  results are void ([production/agpt/80b/README.md](./production/agpt/80b/README.md) blocked banner).
- `compile + AC + TP` crashes on torch 2.13 (DeviceMesh in saved tensors);
  torch 2.10 hangs at step 1. 80B runs compile OFF. The RC stack
  (`2.13.0a0+gitcf30153`) fixes the TP=4 compile regression but not the NaN
  ([production/agpt/80b/README.md](./production/agpt/80b/README.md) 2026-08-14 callout).
- torch.compile at 512N OOMs on CPU for 80B ([production/README.md](./production/README.md) "Known Issues" #3).

**LR findings at GBS~6,144** (2026-06-27): AdamW usable ceiling ~7e-7, NaN
onset 1.36e-6 (so 1e-6 is past the last stable point); mano ~3e-6 safest;
SophiaG ~1e-6 lowest loss; Muon NaN from step 7 at any LR (Newton-Schulz
bf16 at dim 9216); SophiaG NaN'd at GBS=192 but runs at 6,144
([production/README.md](./production/README.md) "Known Issues" #4-5;
[experiments/lr-finder/agpt/README.md](./experiments/lr-finder/agpt/README.md)).

**Timeline of the wall.**

| Date | Event | Pointer |
|---|---|---|
| 2026-05-05 | 4N smoke `12466025`: TP=2, AC full, compile off, AdamW 1e-6, loss 12.98 -> 10.46 in 20 steps, ~17.8% MFU | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) L2466 |
| 2026-06-28 | first production submissions (SophiaG, constant LR, 512/1024/2048N brackets); 2048N SIGSEGV in `set_determinism` at 24,864 ranks; 1024N (`8574386`) never got nodes | [production/README.md](./production/README.md) superseded 80B block; [production/agpt/80b/README.md](./production/agpt/80b/README.md) Wall 2 |
| 2026-07-03 | `8574385` (510N, TP=4, LBS=1, GAS=4, GBS 6,120, SophiaG 1e-6, warmup 4,650, compile off) NaN at step 14-18; ~6,100 node-hours burned | `agpt_80b_sophiag` docstring; [production/README.md](./production/README.md) L251-257 |
| 2026-07 | mano `8661293` at 62N (dp~186) NaN step 17 -> **optimizer-independent** | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) "What is established" |
| 2026-07-14 | diagnosed as "bf16 residual-stream overflow" (based on `8537349`, n32) -- **later refuted** | [production/agpt/80b/README.md](./production/agpt/80b/README.md) Wall 1 |
| 2026-08 | fp32-residual add NaNs at dp=192 step 19 (`8671243`) and full depth step 37 (`8673658`) | what-we-know "What is refuted" #1 |
| 2026-08-14 | bf16 at dp=192 on RC: NaN step 30 (`12473142`). **fp32 activations (`--training.mixed-precision-param=float32`) clean 120/120 steps, loss 12.95 -> 8.098 (`12473149`), 3.4x slower (16 vs 54 tps), 57% vs 32% memory** | [production/agpt/80b/README.md](./production/agpt/80b/README.md) 2026-08-14 callout |
| 2026-08-31 | jobs `12474403`/`12474423` ran at the 8e-4 default; three conclusions published and withdrawn | what-we-know "Investigation log" |
| 2026-09-06/08 | per-tensor capture fixed ([`3c17d3b55`](https://github.com/saforem2/torchtitan/commit/3c17d3b55)); `lm_head.weight` gradient 44x the next tensor; clipping fires 100% of steps; skew rises with dp (94 at dp=12 -> 273 at dp=192, pre-registered at [`aa12e8d77`](https://github.com/saforem2/torchtitan/commit/aa12e8d77)); GBS does not change structure | what-we-know; [experiments/80b-skew-vs-dp-prediction.md](./experiments/80b-skew-vs-dp-prediction.md); [experiments/80b-gbs-vs-dp-separation.md](./experiments/80b-gbs-vs-dp-separation.md) |
| 2026-10-01 | status note: root cause unknown; 80B not in the ConfigLoader migration matrix; no 80B ckpt restored on current software | [production/agpt/80b/README.md](./production/agpt/80b/README.md) NOTE |

**What is known (latest, 2026-09-06/08 rewrite):** real, reproducible,
dp-sensitive (clean only to dp~186 / ~62N at TP=4; dp=372 NaNs; gap
unbracketed), optimizer-independent, **not** an overflow (bf16 and fp32
share the 8-bit exponent; `qk_q_absmax` 61.2, `grad_absmax` 0.03), prevented
by fp32 activations at 3.4x cost. `8574385` died at an effective LR of
3.87e-9. A valid 25-step reproduction of its LR trajectory at dp=96 ran clean
(`12474765`), so the failure is not a function of LR/GBS/optimizer/step
alone. Site unmeasured. ([guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md))

**Refuted:** residual-stream overflow; "bf16 masks true grad_norms of
21K-79K"; reliance on `8537349` (ran at n32, inside the clean region); the
"accelerating RATE" page ([guides/known-bugs/80b-nan-rate-not-overflow.md](./guides/known-bugs/80b-nan-rate-not-overflow.md), withdrawn);
the "SophiaG Hessian overflow" framing ([production/README.md](./production/README.md) L243-248).

**Wall 2 (256N init segfault):** the 80B README calls it "RETIRED" (bad-node
cascade in `8505222`, 3 of 6 spares bad) and, in its "Fixes" paragraph of the
same banner, "a separate, still-open blocker". **Internal contradiction**;
the RETIRED reading is the more detailed one. The `set_determinism`
`bad_alloc` is intermittent (also hit 20B at 512N, `8466848`)
([production/agpt/80b/README.md](./production/agpt/80b/README.md) Wall 2).

**Why it stays dead (inference from the above):** the only clean config at
production dp costs 3.4x throughput; no checkpoint worth continuing exists;
80B is absent from every umbrella; and the remaining fix candidates in code
(`agpt_80b_fp32res*`, `agpt_80b_qknorm`, `agpt_80b_softcap`,
`agpt_80b_zloss` in [agpt/config_registry.py](../agpt/config_registry.py)) bound
attention scores inside the blocks, while the measured gradient mass sits in
`lm_head` (what-we-know "What is open").

#### 1.3.4 2B-MDS reference baseline (Megatron-DeepSpeed)

| Field | Value |
|---|---|
| Stack | Megatron-DeepSpeed, not torchtitan; predates the migration |
| Model | AuroraGPT-2B, same 2048/12L/16H shape, gemma tokenizer (vocab 256,128) |
| Optimizer | SophiaG LR 2.17e-5 (continuation of an AdamW-trained parent) |
| Batch | GBS 6,144 x 8,192 |
| Data stages | `ntok4673B` (first 4.673T), `ntok7064B` (+2.391T), `ntok7770B` (+0.706T); val loss drops at iter ~95K (2.65 -> 2.45) and ~134K (2.40 -> 2.05) |
| Source | `/flare/AuroraGPT/AuroraGPT-v1/Experiments/AuroraGPT-2B/optimizer-experiments/Megatron-DeepSpeed/checkpoints/...` |

Pointer: [production/agpt/2b-mds/README.md](./production/agpt/2b-mds/README.md).
Torchtitan reads it as flavor `"2b-mds"` (vocab **256,000**, not 256,128) in
[agpt/__init__.py](../agpt/__init__.py). It is the base for post-training: SFT
`tulu_math_uc_mix` (729 steps) and `_full` (deliverable ckpt-900) start from
it, and the FineWeb-Edu/OWM CPT seeds from `gs138650/step-0`
([production/README.md](./production/README.md) "Post-training stages").

**Step-count contradiction:** the MDS page says "140,000 steps / ~7.77T".
140,000 x 6,144 x 8,192 = 7.05T, not 7.77T. The journal records 154,391 rows
and `154391*6144*8192 == 7,770,753,466,368` matching W&B
`consumed_train_tokens` exactly ([journal.md](./journal.md) 2026-08-20/21, MDS
bullet). Trust **154,391 steps**; post-training names (`mds154391`) agree.

Converting or forking MDS weights with the `"2b"` flavor instead of `"2b-mds"`
would mismatch the embedding/head shape (256,000 vs 256,128 rows)
**(inference from the two flavor definitions)**.

---

### 1.4 First generation (2B/20B/80B) vs the agpt-v2 generation (4B/10B)

| | 2B / 20B | agpt-v2 4B / 10B | Pointer |
|---|---|---|---|
| config | `agpt_2b(_real)`, `agpt_20b(_real)` | `agpt_v2_4b_4k_olmo_mix`, `agpt_v2_10b_4k_olmo_mix` | [agpt/config_registry.py](../agpt/config_registry.py) |
| geometry | 2048x12 / 5120x64, GQA 16/4, 40/8 | 4B: `5B_olmo2tok_dp12` dim 3072, 40L, 24/8 heads, FFN 8448 (4.64B); 10B: `10B_olmo2tok_dp12` dim 4096, 48L, 32/8, FFN 11520 (9.48B) | [agpt/__init__.py](../agpt/__init__.py); `agpt_v2_4b_4k` docstring |
| tokenizer | gemma-7b, vocab 256,128 | OLMo-3 (== OLMo-2-1124), vocab 100,352, assets `OLMo-2-1124-7B` | same |
| data path | pre-tokenized blendcorpus shards (`data_fused_gemma_eod`) | raw olmo-mix-1124 JSON streamed through Grain + HF, tokenized on the fly; `olmo-mix-dp6144.txt` manifest | `_agpt_v2_4k_olmo_mix` docstring; umbrella L149-152 |
| seq len | 8,192 | 4,096 | `_agpt_v2_4k` |
| GBS | 6,144 / 12,288 seqs (50M / 100M tok) | 6,144 seqs (25.2M tok) | umbrella L122-126 |
| parallelism | pure FSDP over all ranks | HSDP: `dp_shard=12` (per node), `dp_replicate=nnodes` | umbrella L588-589 |
| AC | 2B none, 20B full | none | `_agpt_v2_4k_olmo_mix` |
| optimizer / LR | SophiaG 2.28e-5 | AdamW 1e-4 (4B), 7e-5 (10B) -- labelled "UNVERIFIED production LRs" | umbrella L155-160 |
| warmup / decay | 200 / linear 0.8 (now constant via forks) | 2,000 / constant (`decay_ratio=0.0`) | umbrella L161, L177-178 |
| steps for 4.67T | 46,429 / 92,859 | 185,710 at GBS 6,144 x 4,096 for both. The umbrella comment ("UNVERIFIED token budget") says 10B = 123,806, which is 4.67T / (9,216 x 4,096), i.e. the old 768N GBS **(inference: stale comment from the 768N 10B attempt)** | umbrella L163-166 |
| resume position | env `BLENDCORPUS_RESUME_CONSUMED_SAMPLES` (fixedpos forks) | Grain stores its own position in the checkpoint | umbrella L180-182 |
| status 12-03 | 20B ~26% | 4B 1.095T (23.5%), 10B 0.684T (14.6%) | [production/README.md](./production/README.md) |

---

### 1.5 Incidents that shaped the chains

#### 1.5.1 Async checkpoint saves killed by bad-node crashes (May 2026)

With `--checkpoint.async-mode=async`, a node crash during the background
write left `step-N00/` without `.metadata` / `.distcp` shards. At 512N every
dispatch from 2026-05-11 to 05-23 trained ~100 steps and died at the next save:
2B-512 pinned at 13,300 for two weeks, 20B-512 at 800 for three weeks. 256N
was unaffected. Fix: `CHECKPOINT_ASYNC_MODE=disabled` (`8506221` for 2B,
`8505258` for 20B); sync is now the default in autoretry and umbrella scripts
([production/README.md](./production/README.md) "Known Issues" #7;
[2b/n512 README](./production/agpt/2b/n512/README.md) "Recovery";
[20b/n512 README](./production/agpt/20b/n512/README.md) "Recovery").
Related: the preflight 120 s DDP-init timeout did not scale to 6,144 ranks
(`8506215`); default raised to 600 s + `--train-iters 5` (same pages).
20B-512 sync saves cost ~21 min each, so a 12h slot covers ~600 steps
([20b/n512 README](./production/agpt/20b/n512/README.md) "Walltime is the proximate killer").
Empty placeholders must be moved aside or resume blocks on them (`step-4500`
2026-06-06; `step-43522`/`step-27173` quarantined 2026-12-03).

#### 1.5.2 BlendCorpus resume position and the `fixedpos` forks (Oct 2026)

`MegatronPretrainingSampler` iterates from `consumed_samples`, and the pinned
20B clones ([`086ff996`](https://github.com/saforem2/torchtitan/commit/086ff996), [`f1c20ee7`](https://github.com/saforem2/torchtitan/commit/f1c20ee7)) stored 0 in every checkpoint, so every
restart replayed from sample 0: 89.2% replay for 20B-512, 92.0% for 20B-256.
Fix on `origin/ezpz` in [`0f7f0c7f53`](https://github.com/saforem2/torchtitan/commit/0f7f0c7f53) (2026-09-21) but not in the pinned
clones; the chains were forked as `*-fixedpos` with a GBS-aligned
"first-unseen + 5%" resume offset passed via
`BLENDCORPUS_RESUME_CONSUMED_SAMPLES` ([PR #66](https://github.com/saforem2/torchtitan/pull/66), [`a0a4ed9b3c`](https://github.com/saforem2/torchtitan/commit/a0a4ed9b3c)). The NaN from
11,101 on 20B-512 is attributed to this replay
([guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md);
[journal.md](./journal.md) L952; [umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L77-89).
20B-256 `step-21100` onward stores a nonzero counter
([20b/n256 README](./production/agpt/20b/n256/README.md) Nov 9-11 bullet).
The `-REAL-fixedpos` 2B fork uses `RESUME_SAMPLES_2B=100442112` (longest leg
7,784 steps x 12,288 x 1.05). The `from3000` 20B fork exists because the
512N chain's first 3,000 steps predate most of the replay.

#### 1.5.3 `step-10900` DCP save segfault at 6,144 ranks (Nov 2026)

`dcp.save` dies in the save-plan `scatter_object_list` (oneCCL/MPICH
`PMPI_Wait`) ~40 min after "Saving the checkpoint"; `.metadata` is ~1.25 GB;
the September stack saved the same plan. 11 failed attempts across `9076330`,
`9094039`, `9093715`. Gloo planning is not viable (stalls at 3,072 ranks).
Tracked as [#115](https://github.com/saforem2/torchtitan/issues/115), **open** ([guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md](./guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md)).
**Contradiction:** [production/README.md](./production/README.md) L168 says
the segfault "is worked around by the fork (resume from `step-10800`)". The
`fixedpos` fork predates the segfault and itself could not save. What
actually unblocked saving is running the seat on **256N (3,072 ranks)** from
`9107532` (saves at `step-11400`, `step-12000`) **(inference from
[journal.md](./journal.md) 2026-11-20 and 2026-11-30)**.
Companion bug: 6,144-rank checkpoint **loads** print nothing and can exceed
the idle watchdog ([guides/known-bugs/dcp-load-stall-6144-ranks.md](./guides/known-bugs/dcp-load-stall-6144-ranks.md); 4B 512N load 614 s, [journal.md](./journal.md) 2026-11-30).

#### 1.5.4 Silent LR decay on the 20B chains (Aug 2026)

Umbrella TRAINERS rows for 20B omitted `decay_ratio`; the launcher only
passed it when non-empty, so torchtitan's 0.8 applied. 20B-512 was ~1,200
steps into decay (LR 2.28e-5 -> 2.22389e-5 by 10,200) and was forked at
`step-9000` (`constlr-from9000`); 20B-256 was still flat and only needed the
field set. An omitted `decay_ratio` now aborts the seat. PBS snapshots the
script at `qsub`, so the fix did not reach the already-queued `8764675`
(commit [`b08fccfd1`](https://github.com/saforem2/torchtitan/commit/b08fccfd1); [journal.md](./journal.md) 2026-08-20/21).

#### 1.5.5 RoPE flavor mislabel (Aug 2026)

See 2.4. Two 2B seats were launched with cos_sin on complex weights; the
`constlr-from9200` fork trained under the wrong flavor and now exports as
`2b_real`, so its comparison with the complex parent carries RoPE as a
confound ([journal.md](./journal.md) 2026-08-20/21, "matched-pair eval").

#### 1.5.6 Warmup clamp voids short reproductions

torchtitan clamps `warmup_steps` to `total_steps` and only warns; the banner
prints the unclamped value. A 25-step "reproduction" of `8574385` with
`warmup=4650` became warmup 25 (186x faster ramp). Fix: rescale peak LR and
warmup together (`5.376344e-09` / 25 == `1e-6` / 4650 at every step)
([guides/known-bugs/warmup-clamp-silently-voids-short-reproductions.md](./guides/known-bugs/warmup-clamp-silently-voids-short-reproductions.md);
[experiments/80b-lr-ceiling-sweep-12474740.md](./experiments/80b-lr-ceiling-sweep-12474740.md);
[experiments/80b-rescaled-reproduction-12474761.md](./experiments/80b-rescaled-reproduction-12474761.md)).

#### 1.5.7 80B default LR ~1000x too high

See 3.3. `agpt()` shares `lr=8e-4` across sizes; two 80B jobs ran at it on
2026-08-31 and their blow-ups were misread as depth and batch effects
(`agpt_80b` docstring; what-we-know "Investigation log").

#### 1.5.8 Mid-chain NaNs (Nov 2026)

- 20B-256: grad norm NaN at step 22,740 (loss still 2.41462) in `9092662`;
  `step-22800` written after the NaN -> quarantined; data order is
  deterministic (2.40919 at 22,701 every attempt), so the NaN "may recur".
  `9146603` passed it (tip 24,393).
- 2B `-REAL-fixedpos`: NaN at 43,071 in `9107532`; `step-43000` clean.
- The umbrella supervisor stops a seat on NaN (`NAN_STOP_STEPS`;
  `trainer-<idx>.nan-stop` file).
([journal.md](./journal.md) 2026-11-30; [umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L19.)

#### 1.5.9 Scale and infrastructure

| Issue | Effect | Pointer |
|---|---|---|
| 1024N init (12,288 ranks) | `bad_alloc`/SIGSEGV in `set_determinism`; never retried; 2048N 80B same at 24,864 ranks | [2b/n1024](./production/agpt/2b/n1024/README.md), [20b/n1024](./production/agpt/20b/n1024/README.md) |
| intermittent 6,144-rank `bad_alloc` | killed 20B-512 seats repeatedly (`8466848`, `8514610`, `8828612`) | [20b/n512 README](./production/agpt/20b/n512/README.md) |
| `signal 9` NODE_FAIL near walltime | 2B-256 `8459818`, 2B-512 `8460301`, 20B `8460302`, `8463659`; mitigated by `keep_latest_k=0` | [production/README.md](./production/README.md) "Known Issues" #2 |
| pals-RPC launch failures | exit 127, not recoverable by node swap (`8507196`, `8508977`) | [2b/n512 README](./production/agpt/2b/n512/README.md) "Recovery" |
| queue starvation | 2,098N umbrella `8784460` sat 101h+ (Aug 2026); 93h with no checkpoint advance in Sep; re-`qsub` resets priority | [production/README.md](./production/README.md) "Queue starvation" |
| CXI `cxi0` I/O errors | killed the 4B seat 4x in `9146603` | [production/README.md](./production/README.md) L56 |
| ezpz 0.21 progress regex | matched `step=` vs torchtitan `step: `, so seats were killed as `stuck_pre_training` (`8773440`); fixed in ezpz 0.27.3 | [2b/n512 README](./production/agpt/2b/n512/README.md) header |
| historical ckpt schema | fused `qkv_linear.wqkv` in current code vs `wq/wk/wv` in 20B ckpts broke DCP->HF eval conversion until repaired (`8880564`) | [20b/n512 README](./production/agpt/20b/n512/README.md) "Previous status" |

---

### 1.6 Where to look next

- Live numbers: [production/README.md](./production/README.md), per-umbrella
  seat outcomes in [production/dispatch-log.md](./production/dispatch-log.md),
  per-step data in [production/metrics/README.md](./production/metrics/README.md)
  (regenerate on Aurora with [`utils/export_ground_truth.py`](../utils/export_ground_truth.py)).
- Throughput scaling: [production/scaling-performance.md](./production/scaling-performance.md),
  [scaling/README.md](./scaling/README.md) (not read for this section).
- Evals: [evals/agpt/2b/README.md](./evals/agpt/2b/README.md),
  [evals/agpt/20b/README.md](./evals/agpt/20b/README.md).

---

### 1.7 Contradictions and open uncertainties found while drafting

1. **20B FFN width**: dense.md "~13312" vs code 14,336.
2. **20B LBS**: dense.md "1" vs per-chain pages and umbrella "2".
3. **2B-MDS steps**: "140,000" on the MDS page vs 154,391 (journal, W&B-exact).
4. **20B-512 save workaround**: production README credits the `fixedpos` fork;
   evidence points to the move to 256N.
5. **20B-512 page internals**: "Latest checkpoint: step-12,000 ... disk-audited
   2026-11-17" sits next to "head `step-10800`" (2026-11-19). The `step-12000`
   head was produced by `9146603` (Dec 1-3), so the 2026-11-17 date is stale
   ([20b/n512 README](./production/agpt/20b/n512/README.md) "Latest checkpoint").
   [20b/README.md](./production/agpt/20b/README.md) "Last updated 2026-11-17" also
   lists "12,000 (remote disk verified 2026-09-21)" and "24,300 (verified
   2026-09-21)" -- impossible dates for those heads.
6. **2B-256 stage-2 head**: production README 28,032 (metrics-store tip) vs
   [2b/README.md](./production/agpt/2b/README.md) / [2b/n256](./production/agpt/2b/n256/README.md)
   persisted step 41,300 (verified 2026-09-30). The store may be missing
   umbrella `8870515`'s leg **(inference)**.
7. **80B wording**: production README "grad-path overflow at dp>~186" vs
   what-we-know "NOT an overflow". The 80B README's Wall 2 is both "RETIRED"
   and "still-open" in the same banner.
8. **Umbrella IDs**: `9143762` (queued 11-30) vs `9146603` (ran 12-01..03);
   no doc links them. The `umbrella-20261120/20261130.pbs` scripts are not in git.
9. **`-REAL` suffix**: meaning undocumented; likely the cos_sin flavor.
10. **agpt-v2 10B step budget**: the umbrella comment's 123,806 matches GBS
    9,216 (768N), not the current 6,144 (which gives 185,710).
11. **RoPE**: the 2B-512 canonical chain was complex at 21,307 and `_real` at
    46,429 per the 2026-08-20 audit, so the switch happened mid-chain; the
    exact step is not recorded in the docs read.


---

## 2. Pre-training, second generation: agpt-v2 4B / 10B (OLMo-3 tokenizer, 4K), other dense trajectories, Polaris

> Scope: the 4.64B and 9.48B "agpt-v2" models on Aurora (plus their Sirius and
> Polaris hedges), the 30B experiments, the Polaris 20B production chain, the
> umbrella-job pattern that runs all Aurora chains, and the metrics/charts
> pipeline. The 2B/20B chains themselves are covered in the previous section;
> they appear here only as the baseline that v2 differs from and as co-tenants
> of the same umbrella jobs.
>
> Snapshot date: 2026-12-04. Freshest sources: [production/README.md](./production/README.md)
> (updated 2026-12-03) and [journal.md](./journal.md) entry `2026-12-03` (L3-L35).
> All link targets below are relative to `torchtitan/experiments/ezpz/docs/` (the master
> document's location), not to `_master_drafts/`.

### 2.0 Naming

"agpt-v2" (configs `agpt_v2_*`) is a model family: OLMo-2/OLMo-3 vocab (100,352),
4096-token sequences, raw olmo-mix-1124 text tokenized on the fly by Grain
([../agpt/config_registry.py](../agpt/config_registry.py) block comment above `_agpt_v2_4k`).
Metrics-store keys `4b_v2_512` and `10b_v2_512` are agpt-v2; `2b_v2_512` and `20b_v2_256` are
the 2B/20B chains ([production/metrics/README.md](./production/metrics/README.md)).
The 4B is also called "5B" in some places: `5b_olmo2tok` is its geometry name, and
[production/agpt/5b/README.md](./production/agpt/5b/README.md) is only a redirect to the 4B page.

---

### 2.1 Status at a glance (Aurora rows as of 2026-12-06)

| Chain | Machine | Config | Shape | Head on disk (`.metadata`) | Logged tip / loss | Tokens (% of 4.67T) | Latest job | State |
|---|---|---|---|---|---|---|---|---|
| [4B](./production/agpt/4b/README.md) | Aurora | `agpt_v2_4b_4k_olmo_mix` | 512N, GBS 6144 | `step-70000` | 70,100 / **2.464** | 1.762T (37.7%) | umbrella `9176336` seat 3 | idle (walltime); cooldown fork (seat 2) finished `step-66100`; `9176668` queued |
| [10B](./production/agpt/10b/README.md) | Aurora | `agpt_v2_10b_4k_olmo_mix` | 512N, GBS 6144 | `step-32500` | 32,500 / **2.422** | 0.818T (17.5%) | umbrella `9176336` seat 4 | stalled: NaN-grad skip at 32,554, no steps logged after 2026-12-10 ~19:47 UTC; `9176668` queued |
| [4B](./production/agpt/4b/README.md) | Sirius (H100) | `agpt_5b_olmo3_polaris` | 2N/8 GPU, GBS 8 | `step-7400` per 4B README; store tip 9,200 | ~5.85-6.07, not converging | ~0.24-0.30B | `33525` | finished (walltime); Sirius unreachable since |
| [10B](./production/agpt/10b/README.md) | Sirius (H100) | `agpt_10b_olmo3_polaris` | 8N/32 GPU, GBS 32 | `step-100` (corrupt) | 200 / ~6.3 | -- | `33537` | dead: every attempt stops at step 200 |
| [4B](./production/agpt/4b/README.md) / [10B](./production/agpt/10b/README.md) | Polaris (A100) | `agpt_{5b,10b}_olmo3_polaris` | 16N / 32N | none | -- | -- | `7832130`-`7832133` | queued since 2026-11-09 |
| [20B](./production/polaris/README.md) | Polaris (A100-40GB) | `agpt_20b` via [`submit_agpt_20b_autoretry.sh`](../scripts/submit_agpt_20b_autoretry.sh) | 128N, GBS 1024 | `step-6800` | 6,859 / **2.05** | 57.0B (no target) | `7753580` | idle since 2026-10-18; Nov re-arms died pre-training |

Sources: 4B/10B Aurora rows: [production/README.md](./production/README.md) "Umbrella `9146603`" and "v2" tables;
[journal.md](./journal.md) 2026-12-03 (L9-L19); metric tips from
[production/metrics/4b_v2_512.csv](./production/metrics/4b_v2_512.csv) (row 43500: loss 2.49609, lr 1e-4, 601.7 tps, 6.58% MFU) and
[production/metrics/10b_v2_512.csv](./production/metrics/10b_v2_512.csv) (row 27173: loss 2.45491, lr 7e-5, 432.3 tps, 9.42% MFU).
Sirius/Polaris v2: [production/agpt/4b/README.md](./production/agpt/4b/README.md), [production/agpt/10b/README.md](./production/agpt/10b/README.md).
Polaris 20B: [production/polaris/README.md](./production/polaris/README.md) header and "Status at a glance".

Notes on the table:

- The 4B metrics-store tip is step 43,522 with logged loss `0.000276`. That row is the
  resuming leg that wrote the empty `step-43522`; it is an artifact, not a loss
  ([production/README.md](./production/README.md) "Status at a glance" preamble; CSV tail).
- Two cut-off dirs were quarantined to `outputs/checkpoints-quarantine-20261203/`:
  4B `step-43522` and 10B `step-27173` (both empty, no `.metadata`)
  ([production/README.md](./production/README.md) callout; [journal.md](./journal.md) L19).
- The 4B/10B per-model READMEs' Status tables are stale: they still show heads `step-20700` / `step-4900`
  even though their "Last updated" line says 2026-12-03 ([production/agpt/4b/README.md](./production/agpt/4b/README.md) "Status",
  [production/agpt/10b/README.md](./production/agpt/10b/README.md) "Status"). Use [production/README.md](./production/README.md).

---

### 2.2 Configuration: 4B and 10B on Aurora (exact)

#### 2.2.1 Model geometry

| | 4B | 10B | Source |
|---|---|---|---|
| Params | 4.64B | 9.48B | docstrings of `agpt_5b_olmo2tok`, `agpt_10b_olmo2tok` in [../agpt/config_registry.py](../agpt/config_registry.py) |
| Production flavor | `5b_olmo2tok_dp12` | `10b_olmo2tok_dp12` | `agpt_v2_4b_4k_olmo_mix`, `agpt_v2_10b_4k_olmo_mix` in [../agpt/config_registry.py](../agpt/config_registry.py) |
| `dim` | 3072 | 4096 | `"5B_olmo2tok_dp12"`, `"10B_olmo2tok_dp12"` in [../agpt/__init__.py](../agpt/__init__.py) |
| `n_layers` | 40 | 48 | same |
| `n_heads` / `n_kv_heads` | 24 / 8 (GQA, head_dim 128) | 32 / 8 (GQA, head_dim 128) | same |
| FFN `hidden_dim` | **8448** (canonical 8192) | **11520** (canonical 11264) | same; dp12 widths make w13 `[2, F, D]` divisible by 24 for FSDP (comment above `"5B_olmo2tok_dp12"`) |
| `vocab_size` | 100,352 | 100,352 | same |
| `rope_theta` | 500,000 | 500,000 | same |
| RoPE backend | `complex` (builder default) | `complex` | `_build_agpt_config(..., rope_backend="complex")` default in [../agpt/__init__.py](../agpt/__init__.py); the v2 flavors are not wrapped by `_as_cos_sin` |
| Attention | `sdpa` | `sdpa` | `_build_agpt_config` default `attn_backend="sdpa"` |
| QK-norm / softcap | off / off | off / off | `_build_agpt_config` defaults `qk_norm=False`, `logit_softcap=None` |
| TP | 1 (n_heads=32 rules out TP=12 for 10B; TP in {2,4,8} possible but unused) | 1 | `agpt_10b_olmo2tok` docstring; umbrella passes no TP flag |

Checkpoints from the dp12 flavors are shape-incompatible with the canonical `5b_olmo2tok` /
`10b_olmo2tok` (8192 / 11264) flavors used on Sirius/Polaris (comment above `"5B_olmo2tok_dp12"` in
[../agpt/__init__.py](../agpt/__init__.py); FFN values in [production/agpt/sirius-olmo3-5b-10b.md](./production/agpt/sirius-olmo3-5b-10b.md) "Setup").
So the Aurora and Sirius/Polaris chains of the "same" model cannot exchange checkpoints (inference from the shapes).

#### 2.2.2 Tokenizer and data

| Item | Value | Source |
|---|---|---|
| Tokenizer | OLMo-3 == `OLMo-2-1124-7B` `tokenizer.json` (byte-identical), loaded from `assets/hf/OLMo-2-1124-7B` | `_agpt_v2_4k_olmo_mix` docstring and block comment in [../agpt/config_registry.py](../agpt/config_registry.py); `--hf-assets-path=$workdir/assets/hf/OLMo-2-1124-7B` in [../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) `launch_v2_trainer` |
| Corpus | full raw olmo-mix-1124 JSON (24,576 files), streamed by `HuggingFaceStreamingSource(path="json")`, tokenized at runtime by Grain `TextProcessor`. No pre-tokenized corpus. | `_agpt_v2_4k_olmo_mix`, `_olmo_mix_raw_files`, `_OLMO_MIX_RAW_COLUMNS` in [../agpt/config_registry.py](../agpt/config_registry.py); [production/agpt/4b/README.md](./production/agpt/4b/README.md) "Aurora" table |
| File manifest | `$AGPT_V2_DATA_MANIFEST` = `/flare/AuroraGPT/foremans/scratch/umbrella-v2-manifests/olmo-mix-dp6144.txt` (**sorted**). Rank `r` reads files `r, r+6144, ...` (4 files/rank). Umbrella refuses to start if file count is not divisible by dp. | `_olmo_mix_raw_files` docstring; `MANIFEST_V2_4B/10B` and the divisibility check in [../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) (L148-L152, L271-L288) |
| Schema fix | every top-level column declared `string` so heterogeneous subsets cast (job `9055219` failed without it) | `_OLMO_MIX_RAW_COLUMNS` comment; commit [`6ad208b3c2`](https://github.com/saforem2/torchtitan/commit/6ad208b3c2) "declare olmo-mix raw columns as strings" |
| HF cache | `HF_DATASETS_CACHE=/tmp/hf-datasets-<job>-seat<N>` (node-local). Before this, 6144 ranks waited ~6 min (4B) and 9216 ranks ~53 min (10B) on one `/home` lock | [production/2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md) "3."; `launch_v2_trainer` |

**Data-order caveat (curriculum).** The sorted manifest feeds subsets in path order: quarter 1 of the
file list is algebraic-stack 16 / arxiv 20 / dclm 6108 files; quarters 2-3 are pure dclm; quarter 4 holds
dclm 5240 + starcoder 863 + pes2o/open-web-math/wiki. No rank sees code until its fourth file. A seed-0
shuffled manifest `olmo-mix-dp6144-shuf0.txt` exists, but both chains stay on the sorted file because
their Grain cursor indexes into that order ([production/2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md) "6.";
umbrella comment L150-L151). At 23.5% (4B) / 14.6% (10B) of 4.67T the chains are still in the
dclm-dominated first quarter of files (inference: file-quarter vs token-fraction is approximate because
files differ in size). Expect a distribution shift (code-heavy) near ~75% of the budget (inference).

#### 2.2.3 Batch, parallelism, precision, compile

| Item | Value | Source |
|---|---|---|
| Seq len | 4096 (`seq_len=4096` in config; `--training.max-context-length=4096`) | `_agpt_v2_4k_olmo_mix`; `V2_SEQ_LEN=4096` in umbrella |
| Nodes / ranks | 512N x 12 tiles = 6144 ranks, +10 spares per seat | `NNODES_V2_*`, `SPARES_V2_*` in [../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) L125-L136 |
| Parallelism | **HSDP**: `dp_shard=12` (PPN), `dp_replicate=512` (nnodes); TP=PP=CP=1 | `launch_v2_trainer` flags `--parallelism.data-parallel-shard-degree="$PPN" --parallelism.data-parallel-replicate-degree="$nnodes"` |
| LBS / GAS / GBS | LBS 1 (`num-tokens-per-microbatch-per-dp-rank=4096`), GAS 1, GBS 6144 seq = **25,165,824 tok/step** | `launch_v2_trainer`; [production/agpt/4b/README.md](./production/agpt/4b/README.md) "Batch" |
| Master dtype | fp32 master (`dtype="float32"` default in `agpt()`); bf16 compute via FSDP mixed precision | `agpt()` signature and comment in [../agpt/config_registry.py](../agpt/config_registry.py) |
| Activation recompute | **none** (`activation_checkpoint_mode="none"` -> `activation_remat=None`) | `_agpt_v2_4k_olmo_mix`; `agpt()` body. The `_agpt_v2_4k` comment (2026-11-05) says remat was bypassed because `aurora_frameworks-2026.1.0`'s `torch_remat` was incompatible (job `9043941`) |
| torch.compile | **on** (`agpt()` default `compile=True`; `launch_v2_trainer` passes no `--compile` flag) | `agpt()`; umbrella. Consistent with the 4B smoke dying "in torch.compile" ([journal.md](./journal.md) L24) |
| Checkpointing | sync (`--checkpoint.async-mode=disabled`), every 100 steps, `keep-latest-k=0` (keep all) | `launch_v2_trainer`; `CKPT_INTERVAL=100` (umbrella L128) |
| Validator | off (`--validator.no-enable`) | `launch_v2_trainer` |
| Runtime | node-local `/opt/aurora` `frameworks/2026.1.0` image + Lustre uv overlay venv `torchtitan-v2-frameworks-2026.1.0-zstd`; not yeeted; pinned utils SHA-checked | umbrella L141-L147, L313-L319, comment above `launch_v2_trainer` |
| Source pin | [`6ad208b`](https://github.com/saforem2/torchtitan/commit/6ad208b) (Nov 9-17); [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) (replica-aware load backport) from umbrella-20261120 on | umbrella-20261116 `EXPECTED_HEAD_V2`; [journal.md](./journal.md) 2026-11-20 "Umbrella `9107532`"; commit [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) ([`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs), `EXPECTED_HEAD_V2=e106d3aac...`) |

Contradiction: [production/README.md](./production/README.md) "Known Issues" item 3 still says
"Use `--compile.no-enable` for 512+ node jobs". The v2 seats run compiled at 512N per the code above
(inference from the launch argv; I found no log line in the docs confirming compile was active at 512N).

Throughput: 781 TPS/GPU, 8.5% MFU, ~5.2 s/step, 36.5 GiB/tile (57%) on the first 4B leg
([production/agpt/4b/README.md](./production/agpt/4b/README.md) "Aurora" logged table); 601.7 TPS / 6.58% MFU at step 43,500
(4B CSV); 10B 432 TPS / 9.42% MFU at 27,173 (10B CSV). 4B/10B saves took 250-347 s vs 907-941 s for 20B
([journal.md](./journal.md) 2026-11-30, L72).

#### 2.2.4 Optimizer and LR schedule

| | 4B | 10B | Source |
|---|---|---|---|
| Optimizer | AdamW | AdamW | `--optimizer=adamw` in `launch_v2_trainer` |
| Peak LR | **1e-4** | **7e-5** | `LR_V2_4B`, `LR_V2_10B` (umbrella L159-L160); confirmed in CSV `lr` column at the tips |
| Warmup | 2000 steps linear | 2000 | `V2_WARMUP_STEPS=2000` |
| Decay | **none**: `decay_ratio=0.0`, `min_lr_factor=1.0` -> constant after warmup | | trainer-table rows `...||0.0|1.0|...` (umbrella L177-L178) |
| `training.steps` | 4.67T / (6144 x 4096) = 185,710 | 185,710 at GBS 6144 | `TRAIN_TOKENS_V2=4673780159710`; formula in `launch_v2_trainer` |
| Base-config defaults overridden | `agpt()` / `_base_config` default AdamW `lr=8e-4`, warmup 200, linear decay_ratio 0.8 | | `_base_config` in [../agpt/config_registry.py](../agpt/config_registry.py) |

The umbrella's comment says the 10B needs 123,806 steps. That equals 4.67T / (9216 x 4096), the
GBS of the abandoned 768N layout; at GBS 6144 both models need 185,710 (arithmetic; comment at
umbrella L163-L165 is stale).

**How the LRs were chosen.** The scripts label both values "UNVERIFIED production LRs" (umbrella L155-L158):

1. GBS=6144 LR-finder campaign, 2026-09-18..26, seq 4096, `agpt_{5,10,30}b_olmo2tok`
   ([experiments/lr-finder/agpt/2026-09-18-olmo2tok-ladder-gbs6144-nexteval.md](./experiments/lr-finder/agpt/2026-09-18-olmo2tok-ladder-gbs6144-nexteval.md)):
   - 5B AdamW job `12478508`: basin minimum `6.58e-4` (basin ~4e-4..9e-4); detector output `7.17e-5` (= crossing / 10).
   - 10B AdamW job `12478509`: basin minimum `4.64e-4`; detector `4.16e-5`.
   - SophiaG sweeps (`12478624`, `12478569`) are not usable ([experiments/lr-finder/agpt/5b/README.md](./experiments/lr-finder/agpt/5b/README.md), [10b/README.md](./experiments/lr-finder/agpt/10b/README.md) "Status").
2. 5B fixed-LR validation, 100 updates, GBS 6144, seq 4096, LBS 2 / GAS 4, seed 42
   ([experiments/lr-finder/agpt/5b/README.md](./experiments/lr-finder/agpt/5b/README.md) "AdamW fixed-LR validation"):

   | LR | job | step-100 loss |
   |---:|---|---:|
   | 1e-5 | `12479010` | 6.84922 |
   | **1e-4** | `12478890` (rerun `12478895` reproduced exactly) | **5.70206** |
   | 3e-4 | `12478891` | 6.23678 |
   | 1e-3 | `12478892` | 6.89134 |
   | 3e-3 | `12478893` | 7.15027 |
   | 1e-2 | `12478894` | 14.96573 |

   4B LR = 1e-4 is the best 100-step endpoint. The page itself still says "Production LR: open".
3. 10B: no fixed-LR matrix. 7e-5 = 1e-4 x (4.64e-4 / 6.58e-4) = 7.05e-5, i.e. scaled from the two basin
   minima (umbrella comment L156-L158 says "scaled from its finder basin"; arithmetic is mine).
   [production/agpt/10b/README.md](./production/agpt/10b/README.md) "Aurora" table: "not validated at a fixed LR".
4. AdamW rather than Mano: the 30B optimizer comparison recommends Mano for constant-LR fixed budgets but
   AdamW "if the run has a decay phase or must be unattended", and AdamW was the only arm with zero
   grad-norm excursions ([experiments/optimizer-comparison/README.md](./experiments/optimizer-comparison/README.md) "Which optimizer to run").
   No doc states this was the reason AdamW was picked for v2 (inference). Note the v2 runs are constant-LR
   with no decay phase configured.

GBS=128 sweeps on Sirius (H100, 2026-11-11..15) are for the Polaris/Sirius batch, not Aurora:
5B AdamW `2.48e-4` (`33429`), 10B AdamW `1.28e-4` (`33430`), Mano 1.81e-4 / 2.25e-4, Muon 6.54e-4 / 1.06e-3;
SophiaG degenerate/incomplete. 5B AdamW GBS ladder: GBS 32 -> 3.49e-5, 128 -> 2.48e-4, 512 -> 5.36e-4;
GBS 2048 blocked by the Grain json.gz data path (NCCL 300 s timeouts, `33630`/`33656`)
([experiments/lr-finder/agpt/5b/README.md](./experiments/lr-finder/agpt/5b/README.md) "OLMo-3-1K GBS=128" and "GBS scaling law";
[experiments/lr-finder/agpt/2026-11-12-olmo3-gbs128-sirius.md](./experiments/lr-finder/agpt/2026-11-12-olmo3-gbs128-sirius.md)).
Raw CSVs `muon-10b-33543.csv`, `sophiag-5b-33542.csv` sit untracked in `sirius-lrf-20251115/`.
[`scripts/preflight_lrf_gbs.sh`](../scripts/preflight_lrf_gbs.sh) / [`preflight_lrf_gbs_10b.sh`](../scripts/preflight_lrf_gbs_10b.sh) are local-only (no PBS) validators for the
Sirius GBS ladder scripts: check `LRF_MAX_LR=1e-1`, the smoke config exists, GBS 32/512/2048 and GAS are
world-size compatible ([../scripts/preflight_lrf_gbs.sh](../scripts/preflight_lrf_gbs.sh) header).

---

### 2.3 What distinguishes agpt-v2 from the 2B/20B production chains

Compared against the 2B/20B seats in the same umbrella ([../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs)
`launch_trainer`, L109-L116, L680-L700) and flavors `"2B"` / `"20B"` in [../agpt/__init__.py](../agpt/__init__.py):

| Axis | 2B / 20B | 4B / 10B (agpt-v2) |
|---|---|---|
| Vocab / tokenizer | 256,128, gemma-7b (`assets/hf/gemma-7b`) | 100,352, OLMo-2-1124-7B == OLMo-3 |
| Data path | BlendCorpus over pre-tokenized (gemma) olmo-mix-1124 data list [`data-lists/aurora/olmo-mix-1124.txt`](../data-lists/aurora/olmo-mix-1124.txt) | raw olmo-mix-1124 JSON, Grain + HF streaming, tokenized on the fly |
| Seq len | 8192 | 4096 |
| LBS | 2 | 1 |
| GBS (seq) | 12,288 (512N) / 6,144 (256N) | 6,144 (512N) |
| Tokens/step | 100.7M / 50.3M | 25.2M |
| Optimizer / LR | SophiaG 2.28e-5 constant | AdamW 1e-4 / 7e-5, 2000 warmup, constant |
| RoPE | `_real` suffix -> cos_sin (`agpt_${model}_real`) | complex (default) |
| `rope_theta` | 50,000 (2B), 500,000 (20B) | 500,000 |
| GQA | 16/4 heads (2B), 40/8 (20B) | 24/8, 32/8 |
| Parallelism | FSDP over world (2B `step-42200` has 2049-6100 chunks/tensor) | HSDP 12 x 512 (12 chunks/tensor) |
| Act. recompute | `agpt()` default `full` | none |
| Validator | on (`freq=100, steps=10`) in umbrella-20261116 | off |
| Resume position | `BLENDCORPUS_RESUME_CONSUMED_SAMPLES` / stored `consumed_samples` | Grain stream state in checkpoint |

Sources for less obvious rows: 2B chunk count from [journal.md](./journal.md) 2026-11-19 "[#114](https://github.com/saforem2/torchtitan/issues/114)" table (L212-L218);
gemma corpus is "data_fused_gemma_eod" per `agpt_5b_olmo2tok` docstring; Grain vs BlendCorpus from the two
launch functions.

What is **not** different: none of these flavors enable QK-norm or logit softcap (QK-norm exists only in
competition configs, e.g. `full_2b_adamw_qknorm`, imported at the bottom of [../agpt/config_registry.py](../agpt/config_registry.py));
both families use GQA, SDPA, RMSNorm, SwiGLU-style w13 FFN, fp32 master weights.

Why the vocab change: OLMo-2's 100,352 vocab tied Llama-3.1 on fertility (225,749 vs 225,539 tok/MB) with
a 22% smaller vocab; at dim 3072 gemma's 256,128 vocab would be ~34% of parameters vs ~14% with OLMo-2
(comments above `"30B_olmo2tok"` and `"5B_olmo2tok"` in [../agpt/__init__.py](../agpt/__init__.py);
[production/agpt/30b-exp/exp07-custom-tokenizer-feasibility.md](./production/agpt/30b-exp/exp07-custom-tokenizer-feasibility.md)).
Why 4B/10B at all: fill the 2B (dim 2048) -> 20B (dim 5120) gap and make 5B/10B/20B/30B a scaling series on one tokenizer
(`agpt_5b_olmo2tok`, `agpt_10b_olmo2tok` docstrings). The `agpt_5b_olmo2tok` docstring's "NOT RUNNABLE ON
AURORA AS WRITTEN" warning (OLMo-2 assets absent, corpus gemma-tokenized) predates the agpt-v2 path, which
solved both by staging the tokenizer per worktree (umbrella checks `assets/hf/OLMo-2-1124-7B`, L274-L275) and tokenizing raw text.

---

### 2.4 Aurora history: 4B and 10B leg by leg

All on 512N/GBS 6144 unless noted. Checkpoint dirs under `torchtitan-ezpz/outputs/checkpoints/`:
`agpt-v2-4b-4k-olmo-mix-n512-20261109/` and `agpt-v2-10b-4k-olmo-mix-n512-20261111/`
(the 768N dir `agpt-v2-10b-4k-olmo-mix-n768-20261109/` is empty). W&B: 4B `uqrribs1` (first legs),
later `qvoynx28`; 10B `21detr4f`, later `tygtm2rs`; failed 768N 10B `12fv8yur`, `8qp5o62y`, `uzp907ru`, `znmzohyl`
([production/agpt/4b/README.md](./production/agpt/4b/README.md), [production/agpt/10b/README.md](./production/agpt/10b/README.md), [journal.md](./journal.md) L30).

| Dates | Job | 4B | 10B | Notes / source |
|---|---|---|---|---|
| Nov 9-11 | umbrella `9053470` (2088N, placeholder job `test.sh`) | `1 -> 2698`, loss 12.002 -> 3.311, saved `step-2600` | **768N / 9216 ranks / GBS 9216**: step-1 loss 17788, 24202, 38478, then oneCCL `atl_comm->wait fails`, `FAILOVER STOP: deterministic_failure` | PBS killed the whole job after 4h26m: `x4415c5s5b0n0` `grf_fatal_singlesubslice_error` in the 10B slice. [production/2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md) |
| -- | `9055264` (2N) | -- | step-1 loss 11.99 (normal) | same doc "2." |
| Nov 14-15 | per-seat `9076358` / `9076371` | `2601 -> 8989`, -> 2.727, `step-8900` (1677 s load) | fresh at 512N, `1 -> 5000`, -> 2.837, `step-4900` | 12h walltime each. [production/agpt/4b/README.md](./production/agpt/4b/README.md), [10b/README.md](./production/agpt/10b/README.md) |
| Nov 16-17 | umbrella `9094039` (2346N, 24h, `IDLE_TIMEOUT=3600`) | first reload 9305 s, killed `rc=124`; relaunch trained from 8979, reached `step-20700` by walltime | three `step-4900` reloads killed by watchdog (`rc=143` after 4819/4723/4656 s); `trainer-4.nan-stop` set | [production/2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md); heads from [journal.md](./journal.md) 2026-11-18 (`step-20800`/`step-5000` partial) |
| Nov 18-19 | per-chain `9091877` / `9091888` | 10 attempts, no step: stuck loading `step-20700` | 5 attempts, no step; PBS `-14` after 3h32m | [production/README.md](./production/README.md) "Prior -- per-chain jobs" |
| Nov 19-20 | [#114](https://github.com/saforem2/torchtitan/issues/114) diagnosis + load ladder | -- | -- | see 2.5 |
| Nov 22-23 | umbrella `9107532` (2346N, 24h) | `20701 -> 34557` (walltime) | `4901 -> 14200` (walltime) | v2 seats on [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac). [journal.md](./journal.md) 2026-11-30 (L44-L58) |
| Nov 30 | umbrella `9143762` queued ([`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs)) | resume `step-34500` (`step-34558` quarantined) | resume `step-14100` (`step-14200` quarantined) | [journal.md](./journal.md) L74-L80; commit [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) |
| Dec 1-3 | umbrella `9146603` (2346N, `large`, 24h) | died on CXI `cxi0` I/O errors (`OFI poll failed`, rank 6132 aborted); retries 2-4 crashed in `torch.compile`/DCP load; head `step-43500` | walltime, head `step-27100` | [production/README.md](./production/README.md) "Umbrella `9146603`"; [journal.md](./journal.md) L9-L19 |
| Dec 5-6 | umbrella `9155162` (2346N, `large`, 24h) | `43501 -> 56151` (walltime), head `step-56100`; empty `step-56152` quarantined | `27101 -> 32500`, seat died ~03:30 UTC (mass segfault), head `step-32500` | [production/2026-12-06-umbrella-9155162.md](./production/2026-12-06-umbrella-9155162.md) |
| Dec 10-11 | umbrella `9176336` (2346N, `large`, 24h) | cooldown fork `56101 -> 66100` **complete** (rc 0, 2026-12-10 14:02 UTC); constant-LR seat `56101 -> 70,100`, head `step-70000` (`step-70100` empty) | seat stalled after one NaN-grad skip at 32,554; no steps logged after 2026-12-10 ~19:47 UTC; head `step-32500` | [production/2026-12-12-umbrella-9176336.md](./production/2026-12-12-umbrella-9176336.md) |
| Dec 6 | umbrella `9176081` queued; `9176087` held (`afterany`) | queued | queued | same |
| Dec 6 18:23 | `9176336` queued, `9176337` held (`umbrella-20261206.pbs` (branch `ezpz-followups-20261204`, not merged)); `9176081`/`9176087` deleted | queued (seat 3), plus cooldown fork from `step-56100` (seat 2) | queued | [2026-12-06-seat2-replacement-options.md](./production/2026-12-06-seat2-replacement-options.md) |
| Dec 6 ~22:05 | `9176668` held on `afterany:9176336` (`umbrella-20261207.pbs` (branch `ezpz-followups-20261204`, not merged)); `9176337` `qdel`ed | same | same, 20B seats on token-count backport clones | this file |
| Dec 12 | `9176668` still `Q` on `large` (`Not Running: Not enough free nodes available`; est. start 2026-12-12 22:21 UTC, read 2026-12-12; PBS estimate, not a commitment) | seat 2 already done (cooldown complete in `9176336`); seat 3 resumes from `step-70000` | seat 4 stalls on the NaN-skip from `9176336`; head `step-32500` | this file |

Gap: no doc records what `9143762` did. The metrics store has a 4B gap 20,800 -> 41,101 and a 10B gap
5,000 -> 18,201 ([journal.md](./journal.md) L28), and `9146603`'s 4B console fallback covers 41,101-43,522
([production/README.md](./production/README.md) glance preamble). So 4B steps 34,501-41,100 and 10B 14,101-~18,200
were trained by a job between `9107532` and `9146603` -- most likely `9143762`, or `9146603` is its
re-ID (inference; unverified).

First-leg 4B loss curve (logged, `9053470` seat 3): step 250 6.58, 500 5.72, 1000 4.70, 1500 4.01,
2000 3.74, 2698 3.31 ([production/agpt/4b/README.md](./production/agpt/4b/README.md) "Aurora" step table).

Downstream evals (lm-eval, 2026-12-03 jobs `9156527` 4B, `9156528` 10B; [journal.md](./journal.md) L33-L34):

| Model / step | HellaSwag | ARC-C | ARC-E | Winogrande | PIQA | MMLU-5 | GSM8K-5 strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| [4B](./production/agpt/4b/README.md) / 5000 | 0.465 | 0.294 | 0.513 | 0.519 | 0.700 | 0.2594 | -- |
| [4B](./production/agpt/4b/README.md) / 35000 | 0.661 | 0.445 | 0.679 | 0.643 | 0.760 | 0.2522 | 0.0258 |
| [10B](./production/agpt/10b/README.md) / 5000 | 0.489 | 0.317 | 0.556 | 0.541 | 0.701 | 0.268 | -- |
| [10B](./production/agpt/10b/README.md) / 25000 | 0.686 | 0.488 | 0.724 | 0.653 | 0.784 | 0.254 | 0.0265 |

MMLU stays at chance (0.25 four-way floor) for both, as it did for every 2B/20B chain
([production/agpt/30b-exp/README.md](./production/agpt/30b-exp/README.md) "1.1"; [journal.md](./journal.md) L33-L34).

---

### 2.5 Failure modes specific to these chains

#### Checkpoint reload stall vs idle watchdog (#114) -- root-caused, fixed on a branch

- Symptom: 6144-rank DCP loads print nothing; at `IDLE_TIMEOUT=3600` (umbrella-20261116 was submitted with
  `-v IDLE_TIMEOUT=3600`; script default 1800) the supervisor kills them mid-load, then relaunches into the same
  stall. Per-rank read 1.4 MB/s (4B), 2.4 MB/s (10B); co-tenant seats fell to ~4% MFU (20B-256 3.9%, 2B 0.4-0.7%)
  ([production/2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md) "4B/10B reloads vs `IDLE_TIMEOUT`").
- Contention ruled out as the whole story: per-chain jobs `9091877`/`9091888` stalled alone
  ([guides/known-bugs/dcp-load-stall-6144-ranks.md](./guides/known-bugs/dcp-load-stall-6144-ranks.md) "Problem").
- Root cause (2026-11-19): **HSDP read amplification**. Each tensor has 12 chunks and every one of the 512
  replicas reads its own copy: 4B `step-20700` 56.85 GB x 512 = ~29 TB per load; 10B `step-4900`
  115.57 GB -> ~59 TB. At ~8.6 GB/s aggregate that is ~56 min for the 4B. The 2B (FSDP over the world) reads 25.2 GB.
  The `.metadata` sizes (17 MB vs 147 MB) ruled out the plan-exchange theory ([journal.md](./journal.md) L212-L220).
- Fix: [`replica_aware_load.py`](../replica_aware_load.py) (`ReplicaAwareLoadPlanner`, `replica_aware_dcp_load`, `ReplicaAwareCheckpointManager`):
  only `dp_replicate=0` ranks read replicated DTensors, others receive by broadcast. Branches
  `ezpz-dcp-gloo-planning` and `ezpz-replica-aware-load-6ad208b` ([`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac), backport onto the production pin)
  ([journal.md](./journal.md) L222). Load ladder from production `step-20700`: 64N 147 s (control ~318 s),
  128N 197 s, 256N 346 s, **512N 614 s** (`9107456`, trained 20701/20702 at loss 2.58163/2.58191)
  ([journal.md](./journal.md) 2026-11-20 L114-L124, 2026-11-30 L84-L87).
- Status: `e106d3aac` is **not** an ancestor of `ezpz` HEAD and `replica_aware_load.py` does not exist on HEAD
  (`git merge-base --is-ancestor e106d3aac HEAD` -> false). Production runs from the pinned worktree
  `torchtitan-v2-olmomix-e106d3aac` (commit [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)). Any move of the v2 seats to the merged `ezpz` tree
  would lose the fix (inference). The known-bug page still reads "fix in testing" (stale).
- Dataloader state does not restore when DP degree changes; `--checkpoint.exclude-from-loading dataloader`
  works around it for ladder tests ([journal.md](./journal.md) L124).

#### Other

| Issue | Evidence | Status |
|---|---|---|
| 10B at 768N (9216 ranks): step-1 loss 17788-38478, oneCCL scale-out allreduce failure | `9053470` seat 4 | unverified inference: oneCCL broken at 9216 ranks on this stack; 10B moved to 512N ([production/2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md) "2.") |
| CXI `cxi0` I/O errors (`OFI poll failed`) kill the 4B seat | `9146603` seat 3, 4 attempts | node/interconnect, not numerics ([production/README.md](./production/README.md) callout) |
| Walltime cuts leave empty `step-N` dirs | 4B `step-34558`, `step-43522`; 10B `step-14200`, `step-27173` | quarantined (`outputs/checkpoints-quarantine-20261130/`, `-20261203/`); completeness test is `.metadata`, not shard count ([journal.md](./journal.md) L76-L80; [production/polaris/README.md](./production/polaris/README.md) "Walltime-kill") |
| One node failure kills all seats of an umbrella | `9053470` | led to per-seat jobs, then back to umbrellas with `-r y` + tolerate failures ([production/2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md) "1."; [production/README.md](./production/README.md) "Umbrella `9146603`") |
| oneCCL "pending requests" dumps keep logs fresh, so the watchdog misses collective hangs | `9094039` 2B/20B-512 seats | open ([production/2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md)) |

---

### 2.6 Smoke status of the merged tree (2026-12-03/04)

Merged tree: PRs [#125](https://github.com/saforem2/torchtitan/pull/125) ([`71be5f9f4`](https://github.com/saforem2/torchtitan/commit/71be5f9f4)) and [#126](https://github.com/saforem2/torchtitan/pull/126) ([`39474cff7`](https://github.com/saforem2/torchtitan/commit/39474cff7)), smoked at [`b830fc453`](https://github.com/saforem2/torchtitan/commit/b830fc453) + [`09c1caea0`](https://github.com/saforem2/torchtitan/commit/09c1caea0)
([journal.md](./journal.md) L5-L26; [production/README.md](./production/README.md) callout).

| Machine | Job | Rows | Verdict |
|---|---|---|---|
| Sunspot 2N | `12486354` | tp2, cp2, moeep, 2b, **4b**, **10b** | all `VERDICT: ok`, `max_abs_diff=0`, resume bit-exact |
| Sunspot 8N | `12486357` | 20B | ok, bit-exact |
| Aurora | `9155212` | 2b / tp2 / moeep | 2b ok; tp2 and moeep `rc=137` after training, resume still bit-exact |
| Aurora | `9155226` | **4b** / **10b** / cp2 | **4b**: resume leg crashed in torch.compile (`OSError: [Errno 9] Bad file descriptor`, rank 9 SIGKILL), resume never checked. **10b**: `RESUME_MISMATCH`, `max_abs_diff=0.21546` (cont 10.54936 vs 10.33390). cp2 ok |
| Polaris | `7911685`, `7911713`, `7911714`, `7911715` | 2b, tp2, cp2, moe-ep | all ok, bit-exact (cp2/moe-ep finished 2026-12-04) |
| Polaris | `7911951` + 10B row | 4b, 10b | 4b queued (`preemptable`, "would conflict with reservation or top job"); 10b blocked |
| Sirius | -- | -- | unreachable from Aurora, Sunspot, mbph |

Read: 4B/10B on Aurora are **unproven** on the merged tree; the same rows pass on Sunspot. The production
v2 seats do not run the merged tree (they run [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac)), so this gates a future pin move, not the
`9176668` backport relaunch (inference from the pins in 2.2.3).

**Update 2026-12-05.**
- **10B resume:** fixed. A device sync before the loop ([`269f12d37`](https://github.com/saforem2/torchtitan/commit/269f12d37)) and one after
  the first microbatch fetch ([`29fadfb0f`](https://github.com/saforem2/torchtitan/commit/29fadfb0f)) make resume bit-exact at float32 on Aurora
  (`9163078`, `9163398`; [journal.md](./journal.md) 2026-12-04 "Item 2").
- **4B `Errno 9`:** fixed. torch 2.16 hashes about 2,500 source files on a background
  thread from the first `torch.compile()`. The Level Zero driver's stale `close()`
  calls during oneCCL init hit those descriptors. [`b31863343`](https://github.com/saforem2/torchtitan/commit/b31863343) finishes the hash before
  the first collective ([guides/known-bugs/inductor-ebadf-build-code-hash.md](./guides/known-bugs/inductor-ebadf-build-code-hash.md)).
- **20B load on the merged tree:** no 20B load has finished at any node count.
  - Three XCCL failures (`9165204`, `9167096`, `9167394`) all died in DCP's post-read
    `all_gather`. That gather moves a few bytes, so the oneCCL unaligned-allgather bug (7.5)
    does not explain them; the likelier cause is ranks waiting 27+ min in one XCCL
    collective for the replica that reads (inference).
  - Tested, then reverted on the followups branch (`4e6728763`, 2026-12-06; independent PR #128 review): it replaced the XCCL path that loads at 64N-512N in production, and has only loaded and continued at 2N. It continues on `ezpz-20b-xccl-diag`. Was: DCP coordination on a gloo group with a 2 h timeout ([`48aa946e8`](https://github.com/saforem2/torchtitan/commit/48aa946e8), [`7ed0d88bd`](https://github.com/saforem2/torchtitan/commit/7ed0d88bd)).
    `9171318` passed planning but hit gloo's default 30 min timeout. With the 2 h timeout, `9171491` (4N) **loaded `step-24300` in 4,065 s**, then segfaulted at step 1 in the FSDP pre-forward all-gather on 24 ranks; no step logged. The FSDP groups are >= 32 MiB but 4-byte aligned (35.4 MB per block, 164 MB embeddings per rank at shard 16, computed), so the unaligned bug probably isn't the cause. Diagnostic rerun with the oneCCL ring overrides: `9171801`.
  - Write-up: [production/2026-12-04-umbrella-on-merged-tree.md](./production/2026-12-04-umbrella-on-merged-tree.md).
- **Upstream sync:** upstream `main` at `a6a82b012` is merged into the followups branch
  ([PR #129](https://github.com/saforem2/torchtitan/pull/129) -> [`2cf5f180c`](https://github.com/saforem2/torchtitan/commit/2cf5f180c), PR #128), and landed in `ezpz` with PR #128 on 2026-12-06 (merge [`2e5f5edeb`](https://github.com/saforem2/torchtitan/commit/2e5f5edeb)). The next sync (upstream `6706960065`, 21 commits) is on `ezpz-upstream-sync-20261206`; see [upstream-sync.md](./upstream-sync.md). Smoke at `2cf5f180c`:
  - Sunspot 2N `12486731`: tp2, cp2, moeep, 2b, 4b, 10b all `VERDICT: ok`, resume bit-exact. All rows except 10b match `12486354` loss for loss.
  - The 10b difference is the first-step sync, not the merge. Sunspot `12486741`: two reruns of `b830fc453` disagree from step 1, and every tree from `269f12d37` through both merge parents gives the same 10 losses.
  - Polaris `7953991`, `7953998`, `7954022`, `7954388`: 2b, moeep, tp2, cp2 all ok, resume bit-exact, losses identical to 2026-12-03. The first cp2 try, `7954055`, lost its resume leg to a node port conflict (`EADDRINUSE`).
  - 20B bisect `9172766` (communicators warmed before the load): the load did not finish within 6,625 s and the job was SIGTERMed; inconclusive.
- **20B step-1 segfault, narrowed (`9173081`):** after the 5,658 s gloo load, memory is fine (20 of 64 GiB allocated). Then a **2 KB** `all_gather_into_tensor` on `dp_shard` segfaults on 26 ranks. The crash is the first XCCL collective on that group after ~94 min with no XCCL traffic, not FSDP or memory. A standalone repro with a 5,700 s gloo-only idle and no load passes in every arm (`9174906`), so the load itself, not the idle, breaks XCCL. Load-phase probes (`9175992`) pin it to `dcp.load`: the first `dp_shard` gather after it segfaults before the replica broadcast runs, with XCCL or gloo broadcast alike. The merged tree does not run 20B in production, so this gates a 20B pin move only.

---

### 2.7 Sirius and Polaris hedges for 4B / 10B

Motivation: Polaris `7832130` (18N, `small`) could not place from 2026-11-09, so Sirius ran the same models
([production/agpt/sirius-olmo3-5b-10b.md](./production/agpt/sirius-olmo3-5b-10b.md) "Why").

| | 4B (`agpt_5b_olmo3_polaris`) | 10B (`agpt_10b_olmo3_polaris`) | Source |
|---|---|---|---|
| Flavor | canonical `5b_olmo2tok` (FFN 8192) | canonical `10b_olmo2tok` (FFN 11264) | `agpt_5b_olmo3_polaris`, `agpt_10b_olmo3_polaris` in [../agpt/config_registry.py](../agpt/config_registry.py) |
| LR | AdamW **6.58e-4** (GBS=6144 basin minimum) | AdamW **4.64e-4** | same |
| Seq / LBS / GAS | 4096 / 1 / 1; GBS = #GPUs | same | [../scripts/submit_agpt_olmo3_polaris.sh](../scripts/submit_agpt_olmo3_polaris.sh) (L104-L115) |
| Sirius shape | 2N, 8 GPUs, GBS 8 (32.8K tok/step) | 8N, 32 GPUs, GBS 32 | Sirius report "Setup" |
| Polaris shape | 16N GBS 64 / 32N GBS 128 | same | 4B/10B READMEs "Polaris" |
| Ckpt | async, every 100, `checkpoints/agpt-${MODEL}-n${NNODES}-gbs${GBS}` (DCP does not reload across world sizes) | | submit script; Sirius report |
| Token budget in script | `TRAIN_TOKENS=4.0e12` (not 4.67T) | | submit script L114 |

**Data contradiction.** Docs and the config docstrings say "Dolma raw JSON via Grain". The code wires
`_polaris_dolma_grain(cfg)` to `HuggingFaceStreamingSource(path="json", data_dir=_olmo_mix_subset_dir("wiki"))`,
i.e. the **olmo-mix-1124 wiki subset** precached under `/home/foremans/.cache/huggingface/hub/datasets--allenai--olmo-mix-1124`;
its own docstring says "only the wiki subset is currently cached (expand via additional precache for production)"
([../agpt/config_registry.py](../agpt/config_registry.py) `_polaris_dolma_grain`, `_OLMO_MIX_CACHE`, `_olmo_mix_subset_dir`).
The 5B GBS-ladder notes also say "on the wiki subset" ([experiments/lr-finder/agpt/5b/README.md](./experiments/lr-finder/agpt/5b/README.md)).
Trust the code: Sirius/Polaris v2 runs are on wiki text only (unless a Sirius-side script overrides it; none is in the repo).
The script comment "Polaris A100 needs sync checkpointing" contradicts its own `--checkpoint.async-mode=async` flag.

Sirius results:

- 4B: jobs `33376`, `33456`, `33460`, `33471` (2900 -> 5058), `33487` (5058 -> 7092, good ckpt `step-7000`),
  `33525` (7001 -> 8551). 409-416 TPS/GPU, 4.2-4.27% MFU. **Not converging**: loss ~6 for 5,000 steps,
  grad-norm 10-100 from step ~800 (Aurora: 0.35). Untested inference in the doc: LR 6.58e-4 came from GBS 6144 and this run is GBS 8
  ([production/agpt/4b/README.md](./production/agpt/4b/README.md) "Sirius"). GBS-128 finder says 2.48e-4 and GBS-32 says 3.49e-5,
  so 6.58e-4 at GBS 8 is ~20x above the measured small-batch value (arithmetic from 2.2.4 sources; inference). The wiki-only data (above) is a second candidate (inference).
- Metrics store `4b_sirius_2` tip is step **9,200** (loss 5.846, grad-norm 186.4) per the CSV and
  [production/metrics/README.md](./production/metrics/README.md), but the 4B README says head `step-7400` and last leg 7001 -> 8551. Contradiction, unresolved.
- 10B: seven attempts (`33469`, `33488`, `33526`-`33529`, `33537`); every complete one stops at **step 200** in the async
  checkpoint path (`_wait_for_saving` -> DCP `save` -> Gloo `gather_object`: `Connection closed by peer`); `step-100` left
  without `.metadata`, so each restart is fresh. 182-186 TPS/GPU, 3.8% MFU. Proves FSDP2 at 32 GPUs shards the
  canonical 10B without the uneven-sharding error ([production/agpt/10b/README.md](./production/agpt/10b/README.md) "Sirius").
- Allocation: `AuroraGPT` on Sirius exhausted 2026-11-14; `-A datascience` backfill used. [`submit_agpt_olmo3_polaris.sh`](../scripts/submit_agpt_olmo3_polaris.sh) fails on
  Sirius (`Unknown machine: sirius`); the `submit_agpt_olmo3_sirius.sh` named in the journal is not in the repo
  ([production/agpt/sirius-olmo3-5b-10b.md](./production/agpt/sirius-olmo3-5b-10b.md) "Setup", "Open").

Polaris 4B/10B production: `7832130`/`7832131` (4B 16N/32N) and `7832132`/`7832133` (10B) queued since Nov 9
with "Not enough free nodes" as of 2026-12-03 03:18 UTC ([production/agpt/4b/README.md](./production/agpt/4b/README.md),
[10b/README.md](./production/agpt/10b/README.md) "Status").

---

### 2.8 Polaris 20B production line (A100-40GB)

| Field | Value | Source |
|---|---|---|
| Hardware | NVIDIA A100-SXM4-40GB, 4 GPU/node, job IDs `72xxxxx`-`79xxxxx` | [production/polaris/README.md](./production/polaris/README.md) intro |
| Chain | [`agpt-20b-sophiag-dolma-n128-gbs1024`](./production/polaris/README.md), ckpt `outputs/checkpoints/agpt-20b-sophiag-dolma-n128-gbs1024` (234 GB/ckpt) | "20B" table |
| Script | [`scripts/submit_agpt_20b_autoretry.sh`](../scripts/submit_agpt_20b_autoretry.sh) (native `ezpz launch --auto-retry`) | same |
| Shape | 128N (+2 spare, `select=130`), 512 GPUs | same; [HANDOFF-20b-polaris-2026-08-26.md](./HANDOFF-20b-polaris-2026-08-26.md) "Live state" |
| Batch | **LBS 1, GAS 2, GBS 1024**, seq 8192 (LBS 2 OOMs on 40 GB; GAS 2 keeps per-GPU effective batch equal to Aurora's LBS 2) | "Bring-up" |
| Optimizer | SophiaG 2.28e-5 | "20B" table |
| AC | full | same |
| Checkpointing | **`CHECKPOINT_ASYNC_MODE=async` required** (sync save deadlocked at 512 ranks, job `7237697`); XPU default stays `disabled` | "Known issues" |
| Dataset | `dolma` data list = `/eagle/datasets/dolma/data_v1.7_Llama2Tokenizer` (**Llama-2-tokenized**) | "Evaluation" |
| Tokenizer mismatch | model config declares vocab 256,128 (gemma) but data are Llama-2 ids; eval with the **Llama-2** tokenizer (`bos=1`, `eos=2`). Gemma-tokenizer evals are at chance; corrected results in `results-llama2tok/` | "Evaluation"; [guides/known-bugs/polaris-20b-tokenizer-mismatch.md](./guides/known-bugs/polaris-20b-tokenizer-mismatch.md) |

Progress: 22 trained legs, `7237948` (0 -> 400, 12.95 -> 3.38) through `7753580` (6501 -> 6859, aborted by the grad-norm guard
at 28.9x vs 20x threshold); head `step-6800`, loss 2.05, 57.0B tokens. Three zero-step jobs in Aug (`7560196` FQDN failover bug,
`7560197` blind rotation, `7567541` stuck_pre_training). Re-arms `7803246` (Nov 1, `No module named 'torch_remat'`) and
`7803247` (Nov 2, unknown Lmod module) both `FAILOVER STOP: stuck_pre_training`. **Nothing 20B is queued on Polaris**
([production/polaris/README.md](./production/polaris/README.md) header, "Trajectory").
Contradiction inside that page: the "Status at a glance" row and "Chain continuation" section still say "Queued 7803246 Q / 7803247 H"; the 2026-12-03 header supersedes them.

Evals (vLLM TP=4, Llama-2 tokenizer, job `7274538`) stop at step 2,400: ARC-E 0.487, PIQA 0.665, HellaSwag 0.397, BoolQ 0.564;
4,400 steps behind the head; `plot_polaris_20b_evals.py:174` hardcodes the step list. 20B charts are stale (rendered at ~2,499 steps)
([production/polaris/README.md](./production/polaris/README.md) "Evaluation", "Charts").
Polaris 2B: n128 GBS 512, head `step-5300`, loss 2.36, ~22.6B tokens, idle since `7228272` (same page, "2B").

Operational lessons from bring-up: 20B OOMs at 2N on Polaris (13.1 GiB shard/rank at 8 GPUs) -> smoke at >= 10N; a
bit.ly 429 broke env bootstrap -> local `.ezpz-utils-cache/ezpz-utils.sh` ("Bring-up"). Zombie GPUs left by foreign
jobs defeat spare rotation (ALCF ticket 2026-08-30; [HANDOFF-20b-polaris-2026-08-26.md](./HANDOFF-20b-polaris-2026-08-26.md) status note).
Two clones on Polaris: the chain runs from `/eagle/AuroraGPT/foremans/projects/saforem2/torchtitan` (handoff "Live state").

---

### 2.9 30B experiments (Sunspot, not production)

| Item | Result | Source |
|---|---|---|
| Proposal | one ~30B dense model on ~10T tokens of a rebuilt mix, gated by a 1B proxy; argued from 2B MMLU at chance through 4.674T | [production/agpt/30b-exp/README.md](./production/agpt/30b-exp/README.md) "0." |
| Flavors | `30B` (gemma, 28.1B), `30B_llama3tok` (26.5B), `30B_olmo2tok` (26.2B), `30B_olmo2tok_dp12` (FFN 16128); `agpt_v2_30b_4k` uses the dp12 flavor | [../agpt/__init__.py](../agpt/__init__.py); [../agpt/config_registry.py](../agpt/config_registry.py) |
| exp05 (2N) | 466 tps / 27.89% MFU at LBS 3; TP hurts (TP=4: 340 -> 151 tps); HSDP fails at this size | [EXPERIMENTS.md](./production/agpt/30b-exp/EXPERIMENTS.md) |
| exp06 (64N) | 25.54% MFU; 1.42% MFU lost per doubling vs 13.96% for the 2B | same |
| exp07 | custom 64k tokenizer 2.5% worse than gemma, 5.9% worse than Llama-3 | same |
| exp08 | 2000/2000 steps, loss 12.028 -> 2.115, ~28% MFU, compiled resume works on `partial_dtensor` (`12473515`, `12473545`); eval `12473637` +4.81 sigma over random | same; [exp08-convergence.md](./production/agpt/30b-exp/exp08-convergence.md) |
| Optimizer comparison | GBS 960, seq 4096, constant LR: Mano beats AdamW by 0.143 nats at 10B tokens and 0.075 at 23.59B (2.43889 vs 2.51357); SophiaG diverged 4/4 replicates (steps 1048, 1176, 1071, ~1550); AdamW 0 excursions in 5,747 steps | [experiments/optimizer-comparison/README.md](./experiments/optimizer-comparison/README.md) |
| SophiaG half-LR fix | claimed then **RETRACTED** within the hour (diverged at 4163, peak grad-norm 4,341) | [guides/known-bugs/sophiag-stochastic-divergence-30b.md](./guides/known-bugs/sophiag-stochastic-divergence-30b.md) |
| 30B LR finder umbrella | `8775285` ran 1h32m, exit 0 | [production/agpt/README.md](./production/agpt/README.md) |

Note the tension: the 20B/2B production chains run SophiaG, which this experiment disqualifies at 30B
(the 20B chains have had their own NaN episodes, e.g. 20B-256 NaN at 22,741 and 2B `-REAL` at 39,943 / 43,071 --
[journal.md](./journal.md) 2026-11-30; [production/2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md)).

---

### 2.10 The umbrella-job pattern and chain continuation

**What an umbrella is.** One PBS job on `large` (2088-2346 nodes, 24h) whose head node slices the nodefile into
disjoint per-seat hostfiles and runs one `ezpz launch --auto-retry --spare-nodes N --timeout $IDLE_TIMEOUT` per seat
([../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs)). Reasons it exists: Aurora `small`
(256-1024N) caps walltime at 12h, 512N jobs starved ~20 days in `small` in June, and >2048N jobs get a Monday
large-run boost ([production/2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md) "Resubmission";
[production/queue-wait-analysis.md](./production/queue-wait-analysis.md) "TL;DR"; [journal.md](./journal.md) 2026-11-20 L136).

Mechanics (from umbrella-20261116.pbs unless noted):

- Trainer table `model|nnodes|port|workdir|ckpt|data|lr|init|decay|minlr|tokens|spares|resume_samples|gbs` (L171-L178); each seat has its own pinned worktree and SHA check (`EXPECTED_HEAD_V2`, L144, L262).
- `DRY_RUN=1` validates source, seeds, allocation and disjoint slices on the login node; `SMOKE=1` refuses production checkpoint paths (L30-L47, L200-L209).
- `supervise_trainer` relaunches a dead seat unless `trainer-<idx>.nan-stop` exists or < `SEAT_RELAUNCH_MIN_LEFT=2700` s remain (L753-L804); a NaN-stop kills a seat whose last `NAN_STOP_STEPS` are all NaN (added after `8855988` wrote NaN checkpoints `step-42500..44600`, L734-L742).
- Since `9146603`: all seats `-r y` with `tolerate_node_failures=all`, resume from the newest dir with `.metadata`, and resume position from the checkpoint's stored `consumed_samples`; the `RESUME_SAMPLES_*` constants are fallback-only (loader logs `Ignoring resume_consumed_samples=...`) ([production/README.md](./production/README.md) "Umbrella `9146603`"; [journal.md](./journal.md) L19).

Umbrella lineage for the v2 seats:

| Umbrella | Script | Nodes | v2 seats |
|---|---|---|---|
| `9053470` (Nov 9-11) | [../submit/aurora/umbrella-2088n-20261109.pbs](../submit/aurora/umbrella-2088n-20261109.pbs) via `launch-umbrella-in-placeholder.sh` | 2088 | [4B 512N](./production/agpt/4b/README.md), [10B 768N](./production/agpt/10b/README.md) |
| per-seat `9076330/46/58/71` (Nov 14-15) | [../submit/aurora/seat-autoretry-20261111.pbs](../submit/aurora/seat-autoretry-20261111.pbs) + [submit-seats-20261111.sh](../submit/aurora/submit-seats-20261111.sh) (dry-run, `SUBMIT=1`, 300 s apart) | 520-522 each | [4B](./production/agpt/4b/README.md), [10B](./production/agpt/10b/README.md) (512N) |
| `9094039` (Nov 16-17) | [../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs) | 2346 | 5 seats |
| `9107532` (Nov 22-23) | [`umbrella-20261120.pbs`](../submit/aurora/umbrella-20261120.pbs) (commit [`6440648685`](https://github.com/saforem2/torchtitan/commit/6440648685), merged via [PR #119](https://github.com/saforem2/torchtitan/pull/119) [`0d0ad90f74`](https://github.com/saforem2/torchtitan/commit/0d0ad90f74)) | 2346 | 6 seats incl. [20B `from3000` fork](./production/agpt/20b/README.md) |
| `9143762` (queued Nov 30) / `9146603` (Dec 1-3) / `9155162` (Dec 5-6) / `9176081` + `9176087` (queued Dec 6, deleted before start) | [`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs) (commit [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36), same branch) | 2346 | 6 seats |
| `9176336` (ran 2026-12-10/11) + `9176337` (queued Dec 6, `qdel`ed) | `umbrella-20261206.pbs` (branch `ezpz-followups-20261204`, not merged) | 2346 | 6 seats; seat 2 = 4B cooldown fork (completed `step-66100`) |
| `9176668` (continuation, replaces `9176337`, queued Dec 6) | `umbrella-20261207.pbs` (branch `ezpz-followups-20261204`, not merged) | 2346 | 6 seats; 20B seats on token-count backport clones |

`umbrella-20261206.pbs` (`1c65f3f15`) and `umbrella-20261207.pbs` (`37dfa98cb`) live on branch
`ezpz-followups-20261204`; they are not on `ezpz` yet. The repo [`.claude/CLAUDE.md`](../.claude/CLAUDE.md) "Production Training Status" names `umbrella-20261206.pbs` / `9176336` + continuation `9176668` as current (updated 2026-12-06).

Single-chain path (not what production runs): `scripts/submit_agpt_{2b,20b,80b}_autoretry.sh` (native `--auto-retry`;
`NHOSTS_TRAIN` + `select=active+spare`, `--spare-nodes auto`). The bash [`failover_lib.sh`](../scripts/failover_lib.sh) /
`*_aurora_venv_failover.sh` wrappers are archived in `scripts/legacy/failover-bash-2026-06/` (2026-12-04), kept for reproducing old runs; `failover_lib.sh` stays as the failure-taxonomy reference
([guides/bad-node-failover.md](./guides/bad-node-failover.md) status box; [../scripts/FAILOVER.md](../scripts/FAILOVER.md)).
First real silent-hang recovery: `8505298` (2026-05-23) ([production/README.md](./production/README.md) "Active Runs").

Related pointers:

- [production/dispatch-log.md](./production/dispatch-log.md): per-slot outcome of every umbrella through Sep 2026 (`8663177`..`8879474`) plus a failure-cause table (`bad_alloc` at init, idle-watchdog kill during silent load, ckpt-key renames, PBS `-14`). Its reading rule: logged steps are not persisted; take heads from disk. The Nov/Dec umbrellas are not in its table (gap).
- [production/queue-wait-analysis.md](./production/queue-wait-analysis.md): `small` contention and `at_queue` limits; do not re-`qsub` a starved job (resets `eligible_time`).
- [production/2026-10-29-20b-restart.md](./production/2026-10-29-20b-restart.md): `8951415` failed pre-training; canaries `8984401`/`8984481` gate a 20B restart (20B-only, superseded by later umbrellas).
- [production/followup-umbrella-boost-20261020.md](./production/followup-umbrella-boost-20261020.md): Oct follow-up umbrella notes (not read for this section).

---

### 2.11 Metrics store and charts pipeline

| Piece | What it does | Source |
|---|---|---|
| [../utils/trajectories.py](../utils/trajectories.py) | single source of truth: chain -> W&B run ids, checkpoint dirs, `.o`/console-log fallbacks. 9146603 run ids registered 2026-12-03 (4B `qvoynx28`, 10B `tygtm2rs`) | [journal.md](./journal.md) L30; header of [../scripts/refresh_all.sh](../scripts/refresh_all.sh) |
| [../utils/export_ground_truth.py](../utils/export_ground_truth.py) | freezes W&B + `.o`-log union into a store; must run **on Aurora** (`.o` fallbacks live there); `--verify` round-trip | module docstring; [production/metrics/README.md](./production/metrics/README.md) |
| Full store | `/flare/AuroraGPT/foremans/production-metrics/` (55.32 MB, 331,509 rows, 16 chains), backup `production-metrics.bak-20261203` | metrics README "Two tiers"; [journal.md](./journal.md) L31 |
| Summary store | [production/metrics/](./production/metrics/README.md): per-chain CSVs (all `olog` rows + ~2,000-point backbone, 3.07 MB) + `manifest.json` (`exported_at 2026-12-03T14:51:05+0000`) | metrics README |
| [../scripts/refresh_all.sh](../scripts/refresh_all.sh) | login-node script: [`check_stale_docs.sh`](../scripts/check_stale_docs.sh) -> [`fill_trajectory_fields.py`](../utils/fill_trajectory_fields.py) -> [`update_all_charts.sh`](../scripts/update_all_charts.sh) -> summary -> conventional commit (pull-first, no push unless `--push`); `--fast`, `--model`, `--dry-run` | script header |
| Charts | `production_*`, `tokens_vs_time_*`, `training_diagnostics_*`, `all_production_training.*` regenerated 2026-12-03 ~15:11 UTC on Aurora | [production/README.md](./production/README.md) callout |

v2-relevant CSVs: [`4b_v2_512.csv`](./production/metrics/4b_v2_512.csv) (tip 43,522; gap 20,800 -> 41,101), [`10b_v2_512.csv`](./production/metrics/10b_v2_512.csv) (27,173; gap 5,000 -> 18,201),
[`4b_sirius_2.csv`](./production/metrics/4b_sirius_2.csv) (9,200), [`10b_sirius_8.csv`](./production/metrics/10b_sirius_8.csv) (200), [`20b_polaris_128.csv`](./production/metrics/20b_polaris_128.csv) ([journal.md](./journal.md) L28;
[production/metrics/README.md](./production/metrics/README.md)). Rule from the metrics README: use the store for curve shape and
`olog` rows, take heads from disk, take status from [production/README.md](./production/README.md).
Polaris charts are not wired into the catch-all; regenerate with [`plot_polaris_20b.py`](../utils/plot_polaris_20b.py) from the Polaris repo
([production/polaris/README.md](./production/polaris/README.md) "Charts are not wired into the catch-all").

---

### 2.12 Open questions a newcomer inherits

1. 4B/10B LRs are explicitly unverified; 10B was never fixed-LR tested (umbrella L155-L158).
2. Constant LR with no decay is configured for a 4.67T budget; when/whether to decay is undecided (trainer table `decay=0.0`; no doc found).
3. Sorted-manifest curriculum: code arrives only in the last quarter of files (2.2.2).
4. Replica-aware load: production runs the [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) backport; HEAD has it since [PR #118](https://github.com/saforem2/torchtitan/pull/118) ([`924b3b80f7`](https://github.com/saforem2/torchtitan/commit/924b3b80f7)); Aurora 4B resume crashes and 10B resume is not bit-exact on the merged tree (2.5, 2.6).
5. What job trained 4B 34,501-41,100 / 10B 14,101-~18,200 is undocumented (2.4).
6. Sirius 4B non-convergence: LR-vs-GBS mismatch or wiki-only data (2.7); Sirius 10B step-200 async-save death.
7. Polaris 20B needs a working env (`torch_remat` module) before any re-arm; evals 4,400 steps stale (2.8).


---

## 3. Post-training: CPT, SFT, RL -- what ran, outcomes, what was never tried

> Scope: everything built on top of a pre-trained AuroraGPT checkpoint: continued pre-training (CPT), supervised fine-tuning (SFT), and RL (GRPO). Nearly all of it is on the **2B**. Paths are relative to `torchtitan/experiments/ezpz/docs/`, code paths are relative to that directory too (`../rl/...`). Snapshot date: 2026-12-04. Anything not re-checked since its source doc was written carries that doc's date.

### 3.0 Read this first: two lineages, one decision

There are **two separate 2B post-training lineages**. The 2026-12-04 deciding evals put both on one GSM8K harness and one IFEval harness and picked lineage B ([experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md](./experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md); [production/POST-TRAINING-2B.md "Two post-training lineages"](./production/POST-TRAINING-2B.md#two-post-training-lineages-read-first-2026-12-04), [`6db3ad71a`](https://github.com/saforem2/torchtitan/commit/6db3ad71a)).

| Lineage | Base | SFT stack | Status page | Best artifact (2026-12-04) |
|---|---|---|---|---|
| **A. "gs138650 / B-series"** (Jun-Nov 2026) | MDS stage-3 `global_step138650` | TRL `SFTTrainer` + HF `datasets` ([../rl/train_sft.py](../rl/train_sft.py), [../rl/datasets_sft.py](../rl/datasets_sft.py)) | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) | B2 `checkpoint-93`: GSM8K 238/1,319 = 18.04% (`12486538`); `checkpoint-900`: IFEval 0.274 with the AGPT template (`12486545`), the general-instruct fallback |
| **B. "MDS154391"** (Sep 2026) | MDS final `stage3-mix/global_step154391` (7.771T tokens) | native TorchTitan Grain streaming SFT ([production/rl/grpo/torch214-reproduction.md#next-full-weight-sft-campaign-from-mds-step-154391](./production/rl/grpo/torch214-reproduction.md)) | [experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md), [journal.md#L1991](./journal.md) | **math deliverable** `agpt2b-stage4-metamath-alpha65`: GSM8K **385/1,319 = 29.19%** (`12486539` reproduced the Sep score exactly); **general-instruct deliverable** stage-1 step 600: IFEval **0.268** with the AGPT template (`12486545`) |

- **Math:** alpha65 vs B2 on the same 1,319 items: 229 vs 82 discordant, exact McNemar p = 3e-17 (stage-4 eval script at `65b7e175e5`, stop IDs `[1, 107]`, fp32 vLLM).
- **General instruct:** step 600 0.268 vs `checkpoint-900` 0.274 (56 vs 53 discordant, p = 0.85). Step 600 is picked so both deliverables share one base and SFT stack. The IFEval controls reproduce July (base 0.1701 vs 0.179, `checkpoint-900` 0.2551 vs 0.253).
- **`checkpoint-900-hf` exists**: re-exported 2026-11-04, weights SHA-256 `001cccc6...`; a fresh merge of `checkpoint-900/` matches it (`12486542`). Under the AGPT template it answers briefly and correctly; torch214-reproduction.md's "semantically malformed" verdict (2026-09-23) covers the alphabet-sort task only.
- **Not deliverables:** B2 and the stage-7 reanchor `agpt2b-stage7-reanchor900-alpha65` (= alpha65 on IFEval, 14 vs 14 discordant, and on GSM8K, 386 vs 385).
- No single model wins both: alpha65 is 6.5 pp below step 600 on IFEval with the template (p = 0.002).
- **Released privately 2026-12-05** to `argonne-private/AuroraGPT-2B-Math-alpha65` and `argonne-private/AuroraGPT-2B-Instruct-SFT600` on the HF Hub; no public upload. The two 2B bases (MDS `global_step154391`, 7.771T, the base of both releases; TorchTitan 2B-512 `step-46429`, 4.674T) are private at `argonne-private/AuroraGPT-2B-Base-MDS` and `argonne-private/AuroraGPT-2B-Base-TT` (space freed by archiving the old DPO weights to Flare) ([production/2b-posttrain-release-20261204.md](./production/2b-posttrain-release-20261204.md)).

---

### 3.1 Continued pre-training (CPT)

#### 3.1.1 olmo x dolmino ratio sweep on the 2B-256N base (Aurora, Jul 2026)

Base: 2B-256N `step-92859` (4.674T tokens), which had plateaued at HellaSwag 0.560 / ARC-Easy 0.651 / val loss ~2.80 ([production/cpt/README.md#motivation](./production/cpt/README.md)). Fork was model-only, with a fresh optimizer, re-warm to peak LR 2.28e-5, GBS 6144, and ~300B tokens (5,960 steps) per arm ([production/cpt/README.md#method](./production/cpt/README.md)).

| Arm | Jobs | Final val loss | HellaSwag | ARC-Easy | PIQA |
|---|---|---:|---:|---:|---:|
| olmo-100 (base plateau) | -- | ~2.80 | 0.560 | 0.651 | 0.733 |
| dolmino-100 | `8638977`+`8638979` | 2.492 | 0.486 (-7.4pp) | 0.547 (-10.4pp) | 0.687 |
| olmo50-dolmino50 | `8638978`+`8638980` | 2.601 | 0.491 (-6.9pp) | 0.610 (-4.1pp) | ~0.69 |
| olmo25-dolmino75 | never ran | -- | -- | -- | -- |

Source: [production/cpt/README.md#result-pilot-complete-2026-07-05](./production/cpt/README.md), eval job `8647850`.

- **Lower loss came with worse benchmarks.** The doc identifies two damage modes. One is an immediate HellaSwag drop that does not depend on the ratio, hypothesized to come from the LR re-warm shock. The other is an ARC-Easy bleed that does depend on the ratio, and keeping olmo in the mix prevents it ([production/cpt/README.md](./production/cpt/README.md) "Two distinct damage modes").
- Gentle-LR retry (dolmino-100 @ constant 2e-6, `8648114`/`8662867`): stopped at step-1200, **never evaluated**. The LR-shock hypothesis is still open ([production/cpt/README.md](./production/cpt/README.md)).
- **No CPT checkpoint from this sweep was ever scored on MMLU** ([production/cpt/README.md](./production/cpt/README.md), IMPORTANT box).

#### 3.1.2 Stage-2 dolmino chains (Aurora umbrella)

| Chain | Seed | Head | Loss | Status | Source |
|---|---|---:|---:|---|---|
| `olmo50-dolmino50` const 2e-6 (`8663177`) | 2B-256 `step-92859` | step-6,600 of ~47,500 | -- | stopped 2026-07-18; **steps 3801-6600 NaN-poisoned** | [production/cpt/README.md#stage-2-launched-2026-07-10](./production/cpt/README.md) |
| 2B 512N stage-2 dolmino | 2B-512 `step-46429` | 22,384 | 2.481 | idle since 08-26 | [production/README.md](./production/README.md) (L174) |
| 2B 256N stage-2 dolmino | 2B-256 `step-92859` | 28,032 | 2.469 | idle since 08-26 | [production/README.md](./production/README.md) (L175) |

- The 512N stage-2 initially ran with a 2.96x-too-large token budget (7.06T instead of 2.39T). This was harmless under constant LR because the budget only moves the stopping point ([production/dispatch-log.md](./production/dispatch-log.md) "2026-08-16: t0 stage-2 token budget was 2.96x too large").
- No downstream eval of either stage-2 dolmino chain was found (grep `stage2_dolmino`, `stage-2 dolmino` in `docs/evals`, `production/`). (inference) Their benchmark effect is unknown.

#### 3.1.3 MDS anneal-schedule A/B + data-mix experiment (Sunspot, Jul-Aug 2026)

Base: MDS `global_step138650`. 32N, ~1,600 steps (~10B tokens) per arm, decided on disjoint held-out NLL ([experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md](./experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md)).

| Question | Answer |
|---|---|
| Flat LR vs WSD decay-to-0 | **Flat wins on both bases** (MDS FineMath 1.8039 vs 1.8183). Schedule is not the lever (jobs `12471859`/`12471885`). |
| Data mix (const LR 2e-6) | **owm75/edu25 wins**: FineMath 1.8089 (owm-100 1.8039), wikitext 2.6597. edu-100 forgets math (+0.308 nats). |
| Wave 3: owm75/cosmo25 (science) | **Refuted**: peS2o +0.0017 (no gain), FineMath +0.0148 (`12472766`). |

#### 3.1.4 FineWeb-Edu / open-web-math kind-shift CPT on 2b-mds (Sunspot, Nov 2026)

| Field | Value | Source |
|---|---|---|
| Config | `agpt_2b_mds_mix_owm_edu_6040`: **owm 0.40 / FineWeb-Edu 0.60** | [../agpt/config_registry.py](../agpt/config_registry.py) L1348-1359 |
| Base / batch | `gs138650/step-0`, 4N, PPN 8, GBS 64, seq 8192; 100B tokens = 190,734 steps | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-15 |
| Rationale | SmolLM2 / FineWeb-Edu MMLU precedent; olmo-mix is 94.8% DCLM | [production/sft/fineweb-edu-60-40-kind-shift.md](./production/sft/fineweb-edu-60-40-kind-shift.md) |
| Last recorded frontier | **step-143,200 (75.1%)** at 2026-11-17 03:45 UTC; continuation `12484193` started 03:39 | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) header |
| Train loss | 2.068 -> 1.856 (step 10,108) -> ~1.93 | [run-ledger/01-cpt-frontier.md](./run-ledger/01-cpt-frontier.md) |
| Val loss | 12.53 flat: a validator divisor bug, not a plateau | [exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) §1 |
| Throughput | MFU 15.8-18%, ~4.6k tps | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) |

Downstream ladder (79 HF converts, 1k -> 136,800):

| Step | MMLU (`max(CF,MCF)`) | GSM8K-CoT acc / format / unclosed |
|---:|---:|---|
| 1k | 0.302 | 0.0 / 0.0 / 200 |
| 10k | 0.295 | 0.0 / 0.0 / 200 |
| 50k | 0.307 | -- |
| 100k | 0.314 | 0.0 / 0.0 / 200 |
| 136,800 | 0.317 | 0.0 / 0.0 / 200, mean_gen_len 1527 (job `12484889`) |

Source: [run-ledger/12-cot-136800-eval.md](./run-ledger/12-cot-136800-eval.md), [run-ledger/11-eval-matrix.md](./run-ledger/11-eval-matrix.md) §3.

- Ledger conclusion: CPT alone cannot install the CoT envelope, and MMLU moved +0.015 over 135k steps ([run-ledger/12-cot-136800-eval.md](./run-ledger/12-cot-136800-eval.md) "What this proves"; [production/POST-TRAINING-PLAN.md](./production/POST-TRAINING-PLAN.md) 2026-11-18 update).
- **The doc's arithmetic is wrong.** The ledgers call 0.302-0.317 "inside band 0.2295-0.2689", but every value is *above* that band's ceiling ([run-ledger/12-sft-mcq-template-probe.md](./run-ledger/12-sft-mcq-template-probe.md) §1). Also, step-1k at 0.302 is higher than the MDS 7.771T reference at 0.2463 ([run-ledger/11-eval-matrix.md](./run-ledger/11-eval-matrix.md) §3a). (inference) That points to a metric or format difference (CF vs MCF), not a real 5pp knowledge gain. Treat the CPT-FWE MMLU column as unverified.
- **No commonsense (HellaSwag/ARC/PIQA) numbers for the CPT-FWE ladder appear in any doc.** The ledgers only point at `outputs/evals/cpt-fwe/step-*/results/results_0shot*.json` ([run-ledger/11-eval-matrix.md](./run-ledger/11-eval-matrix.md) §3d). So the 150k gate (HS within -2pp, ARC-E within -3pp, [exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) §5) has no recorded verdict.
- **The mix contradicts the earlier experiment.** CPT-FWE is 60% edu / 40% math, while the July data-mix experiment recommended 75% math / 25% edu and found edu-heavy mixes forget math ([experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md](./experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md)). The CPT-FWE docs do not reconcile the two. The checkpoint folder name `agpt-2b-mds-mix-owm60-edu40` is also the reverse of the actual weights ([../agpt/config_registry.py](../agpt/config_registry.py) L1359).
- Ops incident: on 2026-11-18, `12484882` resumed a stale Tegu `step-71800` (trained 71,800 -> 74,451) while the real chain was at 143,400. Fixed in [`afafc7e93`](https://github.com/saforem2/torchtitan/commit/afafc7e93) ([journal.md#L273](./journal.md)). [run-ledger/13-launches-20261118.md](./run-ledger/13-launches-20261118.md) misreports this job as the live chain "at 75,210".
- **Last known state:** no CPT-FWE progress past 143,400 is recorded after 2026-11-18 (grep `cpt-fwe|190734|CPT-FW` in `journal.md` entries 11-19..12-03). (inference) The chain is stalled or unmonitored. A manual 12h hop is required per [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) "Next chain action".

#### 3.1.5 Grain CPT anneal / curriculum (Nov 2026)

- Design: `agpt_2b_grain_cpt_anneal`, olmo/FineWeb-Edu/cosmopedia going from 70/20/10 to 20/50/30 over 100B tokens, on MDS `global_step138650`, LR 2e-6. Grain tokenizes on the fly with no pre-tokenize step ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md), [run-ledger/13-grain-cpt-smoke.md](./run-ledger/13-grain-cpt-smoke.md)).
- Smokes ran 2026-11-19 on Sunspot 2N, **from random init** ([journal.md#L183](./journal.md)):
  - `12484916` failed: cosmopedia has no default config.
  - `12484918` failed: Hub `429`.
  - `12484922` passed: 200 steps.
  - `12484924` passed: loss 12.93 -> 10.19, 13.1% MFU.
- Merged as [#104](https://github.com/saforem2/torchtitan/pull/104) ([`5d4ccbf79`](https://github.com/saforem2/torchtitan/commit/5d4ccbf79)). Frozen HF manifests ([`hf_manifest.py`](../hf_manifest.py)) replace Hub listing ([journal.md#L183](./journal.md)).
- **The full 4N 100B anneal was never launched** (no job ID in any doc after the smokes).

---

### 3.2 SFT

#### 3.2.1 Lineage A: gs138650 (TRL `SFTTrainer`)

| Run | Data | Scale / hparams | Outcome | Source |
|---|---|---|---|---|
| `tulu_math_uc_mix` (metamathqa swap), **ckpt-729** | tulu-3 0.65 / metamathqa 0.15 / ultrachat 0.20, seq 1024 | 32N, GBS 6144, 3 ep, ~4.5B tok, loss 0.77 | IFEval prompt-strict 0.1645 -> **0.2440** (~4-5 sigma); base-LM unchanged; GRPO smoke 0.117 -> 0.922 | [production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md), [.../evals/ifeval.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/ifeval.md) |
| `tulu_math_uc_mix_full` | tulu 0.65 / **OpenMathInstruct-2** 0.15 / ultrachat 0.20; 53.3M packed seqs @1024 | 8N (32N page-faults), 1 ep = 8,672 steps, LR 2e-5 cosine | **ckpt-900**: IFEval 0.253, HS 0.592, ARC-E 0.640. **ckpt-8672**: HS 0.273, ARC-E 0.298, IFEval 0.168 (forgot) | [production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md) |
| Stage-1 cold-start smoke | `gsm8k-r1cot` from ckpt-900 | 8N, 16 steps | format 0.00 -> 0.955, acc 0.15 -> 0.16 | [production/rl/plans/cot.md#results-so-far-2026-07-20](./production/rl/plans/cot.md) |
| **B2 = ckpt-93** | ckpt-900 -> `gsm8k-r1cot` (7.4k ex) | 2N, 93 steps, 3 ep, LR 2e-5 cosine | **0.205** CoT, format 0.985, gen_len 282 | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) "2026-07 -- B2" |
| B3 | tulu + OpenR1 0.25 in one SFT, seq 8192 | 8N | **0.05** | [production/sft/agpt/2b-mds/b3-instruct-cot-mix/design.md](./production/sft/agpt/2b-mds/b3-instruct-cot-mix/design.md) |
| B4a | B2 finishing stage on B3 base | 2N | **0.02**, format 0.26, 133/200 unclosed | [production/sft/agpt/2b-mds/b4-finish-and-reweight/README.md](./production/sft/agpt/2b-mds/b4-finish-and-reweight/README.md) |
| B4b | gsm8k-r1cot reweighted to 0.40 + length filter, seq 4096 | 8N | **0.065**, format 0.86, gen_len 611 | same |
| B2v2 ep3 / ep6 | ckpt-900 -> gsm8k-r1cot, GBS 384 | 2N, 6/12 steps, W&B `xakno7kg`/`ur6pqqhp`; train `12482423`/`12482485`, eval `12482572`/`73` | **0.09 / 0.105** | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-04; [journal.md#L695](./journal.md) |
| Narrow SFT on CPT-FWE 17k | gsm8k-r1cot, LR 2e-5, 3 ep | 2N | **0.015** (format collapse) | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-12 |
| `cpt34k-gsm8k-3ep` / `cpt34k-distill-broad-4n` | narrow / broad on CPT-34k | 1N / 4N | 0.025 acc, 0.505 fmt / **0.000** | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-14 |
| 2B-256N `tulu_math_uc_mix` | tulu 0.65 / metamathqa 0.15 / ultrachat 0.20 on 2B-256N `step92859` | 2N smoke green (2.08 -> 1.7, `12470086`); 32N `12470254/258/262` deterministic oneCCL GPU fault | **NOT DELIVERED**, zero checkpoints | [production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md](./production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) |

Notes:

- **ckpt-8672 root cause:** LR stayed above 1e-5 through step ~4,350, and the collapse falls between steps 1,500 and 4,500 ([production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md)). The rule that came out of it: "cap full-mix SFT at O(1000) steps or drop LR" ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)).
- **Disk state:** `checkpoint-900-hf` was absent on 2026-08-30 and was re-exported on 2026-11-04 (weights SHA `001cccc6...`); the 96-shard `checkpoint-900/` reproduces it (`12486542`; [production/sft/README.md](./production/sft/README.md), [deciding evals](./experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md#checkpoints-verified-on-disk-2026-12-04)).
- **IFEval baselines disagree:** 0.1645 ([.../tulu_math_uc_mix/evals/ifeval.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/ifeval.md)) vs 0.179 ([.../tulu_math_uc_mix_full/evals/README.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md)), for the same base. (inference) These are separate eval runs.
- **B2 re-score drift:** "B2 0.165 on preserved `ep3-ckpt93-b2` vs old 0.205 harness variance" ([production/POST-TRAINING-PLAN.md](./production/POST-TRAINING-PLAN.md) Eval suite; [production/rl_guardrail_note.md](./production/rl_guardrail_note.md)). The 200-problem SE at 0.20 is about 0.028 ([run-ledger/11-eval-matrix.md](./run-ledger/11-eval-matrix.md)).
- **"B2's stage-1 was never scored on GSM8K-CoT"** ([exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) §3 A1) **is wrong.** ckpt-900 scored acc 0.15 with format 0.00 ([production/rl/plans/cot.md](./production/rl/plans/cot.md)).

**Distill CoT mix (OpenThoughts), pretokenized but not trained on the intended base**

| Field | Value | Source |
|---|---|---|
| Definition (code) | `distill_cot_mix` = **0.50 OpenThoughts-114k-decontam + 0.50 OpenR1-Math-220k-decontam**, 13-gram + exact GSM8K-test decontam | [../rl/datasets_sft.py](../rl/datasets_sft.py) L1260-1307 |
| Pretok | job `12483443`: 91,481 rows -> 36,934 packed @8192, 3.4G, mix cache `cba5c64`. 6 prior segfaults fixed by `NPROC=1` | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-12 |
| Location | `/tegu/datasets/datasets/agpt2b-distill-cot-mix-len8192` | [production/sft_distill_cot_4n_verification.md](./production/sft_distill_cot_4n_verification.md) §1 |
| Consumer | [../scripts/sft_distill_cot_4n.sh](../scripts/sft_distill_cot_4n.sh), default `BASE_MODEL=checkpoint-900-hf` (exists since 2026-11-04, see the notes above) | [production/sft_distill_cot_4n_verification.md](./production/sft_distill_cot_4n_verification.md) §2 |
| Status | **"No training launched"** (2026-11-16 gate check). Parked behind CPT milestones | same; [run-ledger/08-sft-broad-distill-unpark.md](./run-ledger/08-sft-broad-distill-unpark.md) |

- **Doc/code mismatch.** The header of [../scripts/sft_distill_cot_4n.sh](../scripts/sft_distill_cot_4n.sh) (L19), [production/README.md](./production/README.md), [production/rl_guardrail_note.md](./production/rl_guardrail_note.md) and [run-ledger/11-eval-matrix.md](./run-ledger/11-eval-matrix.md) §5 all say the second half is `gsm8k-r1cot`. The code says OpenR1-Math-220k. 91,481 rows is below either 50/50 interleave of the 114k + 220k sources unless the `DISTILL_MAX_THINK_CHARS=16000` filter drops many rows. (inference) The artifact's actual composition needs the A0 audit ([exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) E7 A0), which has not been run.
- Earlier attempt: the streaming TRL path hit a multi-rank HF arrow-cache race, and a 93M-row re-tokenize needed ~8.5h of walltime (`12470281` killed). The mix was shelved 2026-11-04 ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-05).
- `12483807` ran `sft_distill_cot_4n.sh` on the CPT 74000 HF ([run-ledger/02-hf-conversion.md](./run-ledger/02-hf-conversion.md) L139). Its eval is not recorded. (inference) `cpt34k-distill-broad-4n = 0.000` is the only scored broad-mix SFT.

**MCQ template probe (native Grain SFT), smoke only**

- Config `agpt_2b_mds_sft_mcq_template_probe_streaming`: 40 CoT (OpenThoughts + OpenR1) / 30 tulu / 20 MCQ (`cais/mmlu` `auxiliary_train`) / 10 math ([../agpt/sft_data.py](../agpt/sft_data.py) L551-642; [run-ledger/13-sft-mcq-smoke.md](./run-ledger/13-sft-mcq-smoke.md)).
- Smokes 2026-11-19, **from random init**, not the CPT-136800 base the plan called for ([journal.md#L183](./journal.md)):
  - `12484917` failed: CLI flag.
  - `12484919`/`20` hit walltime: the MMLU filter dropped 100% of rows.
  - `12484923` passed: 20 steps, loss 12.95 -> 8.42.
  - [#109](https://github.com/saforem2/torchtitan/pull/109) ([`85de4fba0`](https://github.com/saforem2/torchtitan/commit/85de4fba0)) parquet row-group sharding cut startup from 958 s to 66 s.
- **No probe on a real base and no format_hit_rate result exist.**

#### 3.2.2 Lineage B: MDS154391 (native TorchTitan Grain SFT, Sep 2026)

| Stage | Run | Result | Source |
|---|---|---|---|
| Diagnosis | Historical ckpt-900 export defects; MDS 154391 base coherent but not instruction-tuned | ckpt-900 rejected | [production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md) |
| Alphabet-sort SFT-100 / robust v2 / **robust v3** | targeted SFT from MDS 154391 | v3: 8/8 clean, 8/8 adversarial. 3-step GRPO canary rejected (3/8 correct, reward 0.758 -> 0.698) | same, "Robust-SFT-v3" sections |
| Stage-1 broad SFT | tulu/OpenMath/UltraChat 65/15/20, Grain online packing @1024, 8N cap, GBS 6144, 900 steps (`12478562`/`12478590`, loss 1.025) | GSM8K-200 (no envelope): step300 23.5%, **step600 26.0%**, step900 24.0% | [journal.md#L1991](./journal.md) |
| Stage-2 | step600 -> gsm8k-r1cot, 93 steps (`12478614`; `12478612` mis-configured at 12 steps, cancelled) | **43/200 = 21.5%**, format 98.5% (`12478618`). Full test: 269/1,319 = 20.39% | [journal.md#L2021](./journal.md); [experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md) |
| Stage-2 repeat control | +32 low-LR steps on the same GSM8K data (`12478731`) | 43/38/44/43 per 200; misses the 47 bar | [experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md) |
| Stage-3 STaR | self-sampled 59,784 traces -> 4,294 accepted (57.46%), 0 leakage; SFT 100 steps LR 5e-6 (`12478715`) | **37/200** vs 43/200, McNemar p=0.405. **Rejected** | [experiments/2026-09-25-mds154391-stage3-star.md](./experiments/2026-09-25-mds154391-stage3-star.md) |
| **Stage-4 MetaMath distill** | MetaMathQA `GSM_AnsAug`+`GSM_Rephrased` 160k rows -> 17,844 packed @2048 (`12478740`); 100 steps LR 5e-6 (`12478743`) | step75: 58/200, full test 375/1,319 = 28.43% | [experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md) |
| **Interpolation** | `broad_step600 + alpha*(math_step75 - broad)` | **alpha=0.65: 385/1,319 = 29.19%**, 8/8 bounded on the broad sanity set. **Accepted** | same; [../scripts/eval/interpolate_hf_checkpoints.py](../scripts/eval/interpolate_hf_checkpoints.py) |

- **Lineage B's finding contradicts lineage A's headline.** The focused stage-2 "taught the answer envelope but did not improve the broad checkpoint's 26.0% exact-answer accuracy" ([journal.md#L2036](./journal.md)). Lineage A credits two-stage structure for the accuracy ("Structure beats mix", [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)). Lineage B says stage-2 bought format, not accuracy, and that new augmented data (MetaMath) plus weight interpolation was what moved accuracy.
- Lineage B also confirms that stage-1 must stop early: it is capped at 900 steps because 8,672 was destructive ([production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md) "Next full-weight SFT campaign").

#### 3.2.3 2B-256N-base SFT oneCCL crash

- 32N SFT on the 2B-256N base hits a deterministic, scale-only oneCCL GPU fault (`12470254/258/262`). 2N is green ([production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md](./production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md)). Nothing has been queued since July (re-checked 2026-08-30).
- The later scale bisect found **2/4/8 nodes stable, 12/16/32 failing** ([production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md) "Next full-weight SFT campaign"). (inference) The v2-256n recipe was never retried at the 8N cap that worked for lineages A and B.

#### 3.2.4 LoRA SFT

- No evidence found. The SFT launchers in [../rl/scripts/sft/](../rl/scripts/sft/) and [../rl/train_sft.py](../rl/train_sft.py) have no `lora`/`peft` (grep). LoRA appears only in GRPO (`rl_grpo_lora_agpt_2b*`, [production/rl_guardrail_note.md](./production/rl_guardrail_note.md)).

---

### 3.3 RL (GRPO)

#### 3.3.1 Stacks

| Stack | Status | Last validated | Source |
|---|---|---|---|
| TRL `GRPOTrainer` + `trl vllm-serve` | works to 3N/24 ranks; **deprecated** | 2026-07-06 (none submitted since) | [production/rl/trl.md](./production/rl/trl.md) |
| TRL `.generate()` per rank | slow fallback | -- | [production/rl/README.md](./production/rl/README.md) |
| Monarch + TorchStore + vLLM (single host, 2-tile) | ran every agpt-2b LoRA run + the CoT campaign | 2026-07-19 | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) RL section; [production/rl/history/2026-07-19_monarch-single-host-grpo.md](./production/rl/history/2026-07-19_monarch-single-host-grpo.md) |
| **Monarch multi-host (Sunspot)** | **validated** `12478711` (3 updates, 40/40 rollouts, Gloo) and `12479177` (2026-09-30, auto->Gloo) | [PR #26](https://github.com/saforem2/torchtitan/pull/26) [`c7605bf1ca`](https://github.com/saforem2/torchtitan/commit/c7605bf1ca) | [production/rl/monarch.md#current-status](./production/rl/monarch.md); [experiments/2026-09-25-sunspot-multihost-rl-validation.md](./experiments/2026-09-25-sunspot-multihost-rl-validation.md) |
| Monarch 2-host after upstream sync | 3-step LoRA GSM8K, exit 0 on Sirius `33518`, Sunspot `12483743`, **Aurora `9089138`** | 2026-11-14 | [journal.md#L416](./journal.md) |
| Aurora `prod` gate (`rl/xpu_trial/`, Qwen3-0.6B) | **pending**: `xpu-smoke-sunspot`/`aurora` queued | [PR #69](https://github.com/saforem2/torchtitan/pull/69) [`66744493dc`](https://github.com/saforem2/torchtitan/commit/66744493dc) | [production/rl/README.md](./production/rl/README.md) (2026-12-03) |

- **Aurora status disagrees across docs.** [production/rl/monarch.md](./production/rl/monarch.md) says Aurora still needs its multi-host gate, but the journal records a passing 2-host Aurora job (`9089138`, 3 steps, loss 0.017/0.082/0.11). (inference) That run was a smoke and not the formal gate contract.
- **Cross-host transport:** only TorchStore `Gloo` is validated. `MonarchRDMA` segfaulted (`12478722`) and auto mode stalled (`12478720`) ([journal.md#L2097](./journal.md)). XPU weight fetch takes ~73 s per sync vs 3.9 s on CUDA ([journal.md#L416](./journal.md)).
- **Multinode TRL root cause (2026-07-06):** two problems were misread as a "desync hang". One was a rank-0 SIGSEGV from an unset `CCL_ATL_TRANSPORT` (mpi default). The other was an AVG->SUM FSDP patch rebound at the wrong import site ([production/rl/2026-07-06_multinode-grpo-root-cause.md](./production/rl/2026-07-06_multinode-grpo-root-cause.md)).

#### 3.3.2 Runs and results

| Run | Base | Task | Result | Source |
|---|---|---|---|---|
| `sft_arithmetic` 8N, 1000 steps, TRL, LR 1e-6 | ckpt-729 | `sum_digits` | accuracy_reward ~0.4 -> ~0.9 | [production/rl/grpo/aurora2b/sft_arithmetic/README.md](./production/rl/grpo/aurora2b/sft_arithmetic/README.md) |
| SFT-vs-baseline smoke | ckpt-729 vs base | `sum_digits` | last-10 0.922 vs 0.117 | [production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/grpo-smoke.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/grpo-smoke.md) |
| ckpt-900 GRPO | ckpt-900 | `sum_digits` | 0.31 -> ~0.74 in ~20 steps; hit the 6h walltime at ~step 20, never converged | [production/sft/agpt/2b-mds/tulu_math_uc_mix_full/README.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix_full/README.md) L182; [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) Next steps |
| v4/v5/v6 difficulty study | -- | `alphabet_sort` | lever is task difficulty, not LR | [production/rl/history/grpo-lora-agpt2b-repro.md](./production/rl/history/grpo-lora-agpt2b-repro.md) |
| beat-v5 sweep (lr 5e-5 / rank 32 / 16 groups) | -- | `alphabet_sort` | all plateau ~0.24-0.25 mean | [production/rl/grpo/beat-v5-sweep.md](./production/rl/grpo/beat-v5-sweep.md) |
| ceiling-attack (shaped reward) | -- | `alphabet_sort` | **0.667**, cross-scored on v5's metric: +168% | [production/rl/grpo/ceiling-attack.md](./production/rl/grpo/ceiling-attack.md) |
| CoT stage-2 GRPO on a weak cold-start | ckpt-16 cold-start | GSM8K CoT | **reward hacking**: reward 0.118 -> 0.217, acc 0.16 -> 0.105, format 0.955 -> 0.635 | [production/rl/plans/cot.md#stage-2-result-2026-07-21](./production/rl/plans/cot.md) |
| Gated-reward run `12471366` | same | GSM8K CoT | reward -> 0.000; 95% of rollouts had no `<think>`, 20% echoed the exemplar `\boxed{5}` | same |
| **Gated GRPO on B2**, 100 steps (`12471432`, LR 2e-6, gs 4) | B2 | GSM8K CoT | format 0.985 -> **1.000**; acc **0.205 -> 0.215** (noise) | [production/rl/plans/cot.md#2026-07-22](./production/rl/plans/cot.md) |
| 400-step `cot-long` (re-scored from 6,337 rollouts) | -- | GSM8K CoT | acc 0.069 -> ~0.17 by ~120 steps, then flat; held-out 0/20 -> 5/20; the "collapse" was a scorer artifact | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) Appendix; [../rl/scripts/score_rollouts.py](../rl/scripts/score_rollouts.py) |
| MDS154391 stage-2 GRPO smoke, 20 steps (`12478621`) | lineage-B stage-2 | GSM8K | stack valid; merged eval `12478627` = 43/200, identical to base | [journal.md#L2045](./journal.md) |
| B2 GRPO `12483252` (gs 8, LR 5e-6, 100 steps, 3N) | B2 | GSM8K CoT | **launched 2026-11-11, no result recorded** | [production/README.md](./production/README.md) L191; [run-ledger/05-infra-rl-storage.md](./run-ledger/05-infra-rl-storage.md) |

- **Reasoning_content split:** vLLM moves `<think>` into `reasoning_content`, and `ThinkFormatReward` read only `content`. That produced fake format collapse ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) Appendix).
- **Missing AGPT stop ID:** the default renderer omitted AGPT `<end_of_turn>` id 107, so all 100 rollouts truncated at 700 tokens and got zero reward. Fixed in [`5e3da9fc6b`](https://github.com/saforem2/torchtitan/commit/5e3da9fc6b) ([journal.md#L2045](./journal.md)).
- **bf16 landmine:** `generator.model_dtype=float32` is mandatory. In bf16, agpt-2b emits gibberish through vLLM ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) RL NOTE).
- **Sum_digits final number disagrees.** [production/README.md](./production/README.md) says "acc **0.76**" and the run README says "~0.4 -> ~0.9". No doc sources the 0.76.
- **Multiply / countdown / word_sort:** the tasks exist ([../rl/tasks/](../rl/tasks/)) but no results doc exists ([production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/grpo-smoke.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/grpo-smoke.md): "unverified"). `rl/tasks/multiply_shaped.py` and `rl/scripts/grpo/grpo_multiply_{baseline,shaped}.pbs` (Qwen3-0.6B, dense digit reward) are **untracked local files** with no results (git status).
- **RL gate status:** "GATED -- do not launch RL jobs" until broad-CoT and B3 re-verification are scored (2026-11-15, [production/rl_guardrail_note.md](./production/rl_guardrail_note.md)). The plan rule is not to start RL on CPT-derived SFT until CoT > 0.15 ([production/POST-TRAINING-PLAN.md](./production/POST-TRAINING-PLAN.md) Phase 3).
- **No LoRA adapter has been promoted to production** ([production/rl/README.md](./production/rl/README.md)).

---

### 3.4 Datasets used in post-training

| Dataset | HF source | Size (as documented) | Used in | Pretokenized / staged at |
|---|---|---|---|---|
| tulu-3-sft-mixture | `allenai/tulu-3-sft-mixture` | -- | SFT stage-1 (A, B), B3 | via mix cache `EZPZ_SFT_MIX_CACHE_DIR=/tegu/datasets/datasets/ezpz_sft_mixes` ([production/sft_distill_cot_4n_verification.md](./production/sft_distill_cot_4n_verification.md)) |
| OpenMathInstruct-2 | `nvidia/OpenMathInstruct-2` | ~14M rows ([../rl/datasets_sft.py](../rl/datasets_sft.py) L863) | `tulu_math_uc_mix_full` | 53,276,203 seqs @1024. Original packed set gone; the 1.12 TB source mix survives on `/tegu`; MDS154391 rebuild `/tegu/datasets/datasets/agpt2b-mds154391-tulu-math-uc-mix-len1024` abandoned and quarantined ([production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md)) |
| ultrachat_200k | `HuggingFaceH4/ultrachat_200k` | ~208k ([../rl/datasets_sft.py](../rl/datasets_sft.py) L903) | stage-1 | mix cache |
| MetaMathQA | `meta-math/MetaMathQA` | ~400k ([../rl/datasets_sft.py](../rl/datasets_sft.py) L589) | ckpt-729 mix, 2B-256N mix | mix cache |
| MetaMath GSM subsets (`metamath-gsm-distill`) | `GSM_AnsAug` + `GSM_Rephrased` | 160k rows -> 17,844 packed @2048 | lineage-B stage-4 | job `12478740` ([experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md)) |
| gsm8k-r1cot | `openai/gsm8k` reformatted to `<think>/<answer>\boxed{}` | 7,473 train ([experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md)) | B2, B2v2, B4, stage-2 (B) | built on the fly ([../rl/datasets_sft.py](../rl/datasets_sft.py) L401) |
| OpenR1-Math-220k (-decontam) | `open-r1/OpenR1-Math-220k` | 220k | B3 (0.25), distill mix, MCQ probe | inside `agpt2b-distill-cot-mix-len8192` |
| OpenThoughts-114k (-decontam) | `open-thoughts/OpenThoughts-114k` | 114k | distill mix, MCQ probe | same |
| distill_cot_mix | the two above, 50/50 | 91,481 rows -> 36,934 @8192, 3.4G | not trained on the intended base | `/tegu/datasets/datasets/agpt2b-distill-cot-mix-len8192` (job `12483443`) |
| stage3-star | self-sampled from lineage-B stage-2 | 4,294 rows | stage-3 (rejected) | `.../stage3/star-full-12478713` ([experiments/2026-09-25-mds154391-stage3-star.md](./experiments/2026-09-25-mds154391-stage3-star.md)) |
| MMLU `auxiliary_train` | `cais/mmlu` | -- | MCQ probe (smoke only) | streaming ([../agpt/sft_data.py](../agpt/sft_data.py)) |
| FineWeb-Edu | `fineweb-edu-100BT` `sample/100BT` | 140 parquet, 16 shards | CPT-FWE, data-mix, Grain anneal | local parquet on Tegu ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-15) |
| open-web-math | -- | -- | CPT-FWE (0.40), data-mix | BlendCorpus / local parquet |
| cosmopedia | `HuggingFaceTB/cosmopedia` | -- | Wave-3 data-mix, Grain anneal | frozen HF manifests ([journal.md#L183](./journal.md)) |
| olmo-mix-1124 / dolmino-mix-1124 | AllenAI | -- | dolmino sweep, stage-2 chains, Grain anneal | blendcorpus data-lists ([`utils/build_cpt_mixes.py`](../utils/build_cpt_mixes.py), [production/cpt/README.md#method](./production/cpt/README.md)) |
| RL tasks | synthetic (`sum_digits`, `alphabet_sort`, `multiply`, `word_sort`, `countdown`, `arithmetic`) + GSM8K | 100k streaming pool default | GRPO | generated ([journal.md#L5744](./journal.md)) |

---

### 3.5 What the results indicate

1. **Early stopping matters most in SFT.** Every long or extra-epoch SFT on narrow data degraded while training loss looked healthy: ckpt-8672, B2v2, the stage-2 repeat control, Stage-3 STaR ([.../tulu_math_uc_mix_full/evals/README.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md); [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-04; [experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md); [experiments/2026-09-25-mds154391-stage3-star.md](./experiments/2026-09-25-mds154391-stage3-star.md)).
2. **Format and accuracy are separate levers.**
   - The CoT envelope is learned in about 16 SFT steps (0.00 -> 0.955) without moving accuracy ([production/rl/plans/cot.md](./production/rl/plans/cot.md)).
   - Lineage B's stage-2 lowered exact-answer accuracy (26.0% -> 21.5%) while installing the format ([journal.md#L2036](./journal.md)).
   - Read 0.2 GSM8K-CoT as a format-gated score, not a reasoning ceiling. (inference)
3. **New, broader math data raised the ceiling; recipe shuffling did not.**
   - MetaMath GSM augmentation plus interpolation lifted full-test GSM8K from 20.39% to 29.19% ([experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md)).
   - B3/B4a/B4b/B2v2 (mix and epoch variants of the same data) stayed at 0.02-0.105 ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)).
   - This undercuts lineage A's "~0.2 is near this base's ceiling" claim.
4. **Weight interpolation trades narrow and broad skill cheaply.** alpha=0.65 recovered 8/8 bounded broad generations and cost 6 GSM8K answers vs alpha=0.60 ([experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md)).
5. **RL has not moved held-out GSM8K accuracy on any 2B checkpoint.** B2 went 0.205 -> 0.215 ([production/rl/plans/cot.md](./production/rl/plans/cot.md)); lineage-B GRPO 43 -> 43/200 ([journal.md#L2045](./journal.md)); alphabet canary 3/8, rejected ([production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md)). The stated mechanism: at a ~20% solve rate with group_size 4, 41% of groups are all-wrong and give zero advantage ([exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) §2 rank 6).
6. **Reward shape matters more than optimizer knobs.** LR, rank and batch all plateau at 0.25, while a componentized reward reaches 0.667 on the same metric ([production/rl/grpo/ceiling-attack.md](./production/rl/grpo/ceiling-attack.md)). Always re-score a shaped reward on the original metric (same doc).
7. **Weak cold-starts reward-hack; strong ones do not.** Down-weighting format removed a guardrail that SFT had been holding up ([production/rl/plans/cot.md](./production/rl/plans/cot.md) 2026-07-21).
8. **Training loss is not evidence of downstream gains in CPT.** Dolmino loss 2.80 -> 2.49 came with HS -7.4pp ([production/cpt/README.md](./production/cpt/README.md)). CPT-FWE NLL 2.07 -> 1.86 has no commonsense verdict ([exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) §1).
9. **In mid-training, the data mix matters and the LR schedule does not.** Flat beats WSD; 75/25 math/edu is the sweet spot; pure edu forgets math ([experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md](./experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md)).
10. **Most "model" regressions here were harness or export bugs.** Examples:
    - the reasoning_content split ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) Appendix)
    - the missing stop ID 107 ([journal.md#L2045](./journal.md))
    - ckpt-900 HF export defects ([production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md))
    - the bf16 vLLM gibberish ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md))
    - the MMLU letter prior, where constant-D 0.2689 beats every 2B ([evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md))

---

### 3.6 Tried vs NOT tried

"No evidence" means a grep across `docs/`, `rl/`, `agpt/` and `scripts/` returned nothing relevant (terms listed).

| Technique / axis | Status | Evidence |
|---|---|---|
| Full-weight SFT, 2B MDS (gs138650 and 154391) | **Tried** extensively | §3.2 |
| SFT on 2B-256N base (`step92859`) | **Tried, blocked** at 32N; never retried at 8N | [production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md](./production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) |
| SFT on 4B / 10B / 20B bases | **Not tried.** No SFT recipe dir exists outside `2b-mds`/`2b-v2-256n` ([production/sft/README.md](./production/sft/README.md) index). Those chains are still pre-training (4B at 43,522, 10B at 27,173, 20B at 24,400/12,075; [production/README.md](./production/README.md)) | grep `sft.*(4b|10b|20b)` |
| SFT on CPT-FWE checkpoints | **Tried, small probes only**: 17k -> 0.015, 34k -> 0.025/0.000 | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) |
| LoRA SFT | **No evidence** | grep `lora|peft` in [`rl/train_sft.py`](../rl/train_sft.py), `rl/scripts/sft/` |
| Self-distillation / STaR | **Tried, rejected** (37/200 vs 43/200) | [experiments/2026-09-25-mds154391-stage3-star.md](./experiments/2026-09-25-mds154391-stage3-star.md) |
| Live-teacher distillation | **Not tried.** Only pre-distilled HF R1 traces; `scripts/distill/gen_cot_traces.py` is "dormant" | [production/rl/plans/cot.md](./production/rl/plans/cot.md) "What we deliberately did NOT choose" |
| Model merging / weight interpolation | **Tried, accepted** (alpha 0.65) | [experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md) |
| GRPO (TRL, Monarch, LoRA) | **Tried** | §3.3 |
| R1-Zero (RL with no SFT) | **Not run.** Planned only as a falsifiable control | [production/rl/plans/cot.md](./production/rl/plans/cot.md) "Falsifiable control" |
| GRPO with group_size 8-16 / LR 5e-6-1e-5 on B2 | **Launched once (`12483252`), no result** | [production/README.md](./production/README.md) L191 |
| DPO / preference tuning | **Not tried.** Only mentioned as a future follow-up "(would need a preference dataset)" | [production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/ifeval.md](./production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/ifeval.md) L72-77; grep `-w DPO` |
| KTO / ORPO / SimPO | **Not tried.** KTO named once as possible future work | [production/rl/history/2026-06-13-bringup-and-2026-07-01-desync.md](./production/rl/history/2026-06-13-bringup-and-2026-07-01-desync.md) L503; grep `-w KTO|ORPO|SimPO` |
| RLHF / learned reward models / PPO | **Not tried.** All rewards are rule-based. "reward modeling" appears only as future work in the same June doc | grep `-w RLHF|PPO`, `reward model` |
| Long-context extension (>8192) | **No evidence.** SFT max length is 8192 (distill mix); YaRN appears only in the MoE flavors / upstream sync | [upstream-sync.md](./upstream-sync.md) L353; grep `long-context|context extension|YaRN` |
| Tool use / function calling / retrieval | **Not tried.** search_r1 was explicitly dropped (needs a retrieval server on XPU) | [production/rl/plans/cot.md](./production/rl/plans/cot.md) "What we deliberately did NOT choose" |
| Code SFT / code evals (HumanEval, MBPP) | **Not tried.** Deferred "until instruct" | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) L40 |
| MATH / MATH-500 eval | **No evidence** of any run | grep `MATH-500|MATH500|hendrycks_math|minerva` |
| Safety / refusal tuning, red-teaming | **No evidence** in post-training docs | grep `safety|red-team|refusal` (hits are infra-only) |
| Multi-turn chat eval (MT-Bench etc.) | **No evidence** | grep `MT-Bench|mtbench|alpaca_eval` |
| Special `<think>` tokens | **Rejected by design** (embedding resize breaks DCP/HF reload) | [production/rl/plans/cot.md](./production/rl/plans/cot.md) |
| CPT data mix (dolmino, FWE, owm/edu/cosmo) | **Tried** | §3.1 |
| CPT gentle-LR (2e-6) dolmino | **Started, never evaluated** | [production/cpt/README.md](./production/cpt/README.md) |
| olmo25-dolmino75 | **Never ran** ([`cpt_olmo25_dolmino75_4n.sh`](../scripts/cpt_olmo25_dolmino75_4n.sh) wired in [`685ce083b`](https://github.com/saforem2/torchtitan/commit/685ce083b), no job) | [production/cpt/README.md](./production/cpt/README.md); [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-05 |
| Grain CPT anneal curriculum | **Smoke only** (random init) | [journal.md#L183](./journal.md) |
| MMLU on dolmino CPT checkpoints | **Not tried** | [production/cpt/README.md](./production/cpt/README.md) IMPORTANT box |
| LR x steps sweep on narrow SFT (SYNTHESIS E4-E6) | **Not run.** No job IDs | [exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) §3 |
| Larger / math-pretrained base for SFT | **Not tried.** Recommended as the next lever | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) "Findings" |

---

### 3.7 Queued / in-flight / parked post-training work (last known state)

| Item | Job / artifact | Last known state | Date | Source |
|---|---|---|---|---|
| CPT-FWE 4N chain | `12484193` (Sunspot) | started at step 143,200; **no later update** | 2026-11-17 | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md); [journal.md#L273](./journal.md) |
| B2 GRPO (gs 8, LR 5e-6) | `12483252` | launched, **no result recorded** | 2026-11-11 | [production/README.md](./production/README.md) L191 |
| Broad distill SFT on ckpt-900 | [`sft_distill_cot_4n.sh`](../scripts/sft_distill_cot_4n.sh) | **parked**: "No training launched"; base `checkpoint-900-hf` exists (re-exported 2026-11-04) | 2026-11-16 | [production/sft_distill_cot_4n_verification.md](./production/sft_distill_cot_4n_verification.md) |
| Grain CPT anneal 4N 100B | `agpt_2b_grain_cpt_anneal` | smokes passed (`12484922`/`24`); full run not launched | 2026-11-19 | [journal.md#L183](./journal.md) |
| MCQ template probe on CPT-136800 | `agpt_2b_mds_sft_mcq_template_probe_streaming` | random-init smoke passed (`12484923`); real-base probe not run | 2026-11-19 | same |
| Aurora `prod` RL gate | `rl/xpu_trial/` `xpu-smoke-*` | queued | 2026-12-03 | [production/rl/README.md](./production/rl/README.md) |
| RL launches in general | -- | **GATED** pending broad-CoT eval | 2026-11-15 | [production/rl_guardrail_note.md](./production/rl_guardrail_note.md) |
| 2B-256N SFT | -- | blocked, nothing queued | 2026-08-30 | [production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md](./production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) |
| Stage-2 dolmino chains (Aurora) | -- | idle since 08-26 | 2026-12-03 audit | [production/README.md](./production/README.md) |
| `ezpz-cpt111k-eval-sft` branch | Sirius checkout | "20+ commits not on `ezpz`"; "commits need a PR" | 2026-11-30 | [journal.md#L104](./journal.md) |

Recent journal entries (11-19 .. 12-03) cover pre-training umbrellas and evals only, with no post-training activity ([journal.md#L3](./journal.md), [journal.md#L42](./journal.md), [journal.md#L116](./journal.md)). (inference) No post-training run has trained since about 2026-11-19. The only post-training jobs since are the 2026-12-04 deciding evals (`12486538`, `12486539`, `12486542`, `12486545`; 3.0).

---

### 3.8 Contradictions to resolve before acting

| # | Conflict | Sides | Suggested tie-break |
|---|---|---|---|
| C1 | Best 2B artifact | B2 0.205 ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)) vs `alpha65` 29.19% ([experiments/2026-09-26-agpt2b-stage4-metamath.md](./experiments/2026-09-26-agpt2b-stage4-metamath.md)) | **Resolved 2026-12-04:** same harness, alpha65 385/1,319 vs B2 238/1,319 (`12486539` / `12486538`, p = 3e-17); alpha65 is the math deliverable ([deciding evals](./experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)) |
| C2 | ckpt-900 usability | "general-instruct deliverable" ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)) vs "rejected", export defects ([production/rl/grpo/torch214-reproduction.md](./production/rl/grpo/torch214-reproduction.md)) | **Resolved 2026-12-04:** `checkpoint-900-hf` exists (SHA `001cccc6...`, `12486542`); IFEval 0.2551 raw reproduces July, 0.2736 with the AGPT template (`12486545`); the torch214 verdict covers alphabet-sort only. It ties lineage-B step 600 (p = 0.85) and is the general-instruct fallback ([deciding evals](./experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)) |
| C3 | Why two-stage works | structure ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)) vs stage-2 = format only, accuracy 26.0% -> 21.5% ([journal.md#L2036](./journal.md)) | Lineage B has the stage-1 accuracy measurement; lineage A never took one with a lenient extractor |
| C4 | `distill_cot_mix` second half | gsm8k-r1cot (script header, README, guardrail note) vs OpenR1-Math-220k ([../rl/datasets_sft.py](../rl/datasets_sft.py) L1270) | Code wins; audit the artifact (A0) |
| C5 | CPT-FWE MMLU "inside band" | 0.302-0.317 vs band ceiling 0.2689 ([run-ledger/12-sft-mcq-template-probe.md](./run-ledger/12-sft-mcq-template-probe.md)) | Re-read `results.json` group `mmlu` + `mmlu_continuation` separately |
| C6 | CPT mix choice | 60 edu / 40 math (CPT-FWE) vs 75 math / 25 edu recommendation ([experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md](./experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md)) | Undocumented rationale; needs a commonsense + FineMath read of the CPT-FWE ladder |
| C7 | Aurora RL gate | pending ([production/rl/monarch.md](./production/rl/monarch.md)) vs 2-host Aurora `9089138` exit 0 ([journal.md#L416](./journal.md)) | Treat `9089138` as a smoke; the formal gate is still pending |
| C8 | sum_digits final | 0.76 ([production/README.md](./production/README.md)) vs ~0.9 ([production/rl/grpo/aurora2b/sft_arithmetic/README.md](./production/rl/grpo/aurora2b/sft_arithmetic/README.md)) | Run README (has W&B `7ktk55uz`) |
| C9 | B2 score | 0.205 (original) vs 0.165 re-score ([production/POST-TRAINING-PLAN.md](./production/POST-TRAINING-PLAN.md)) | Both are 200-item scores (SE ~0.028). Quote the full-set 238/1,319 = 18.04% (`12486538`, [deciding evals](./experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)); the first 200 items are easier for B2 (46/200 on that harness) |
| C10 | [`POST-TRAINING-PLAN.md`](./production/POST-TRAINING-PLAN.md) provenance | described as an "untracked local file" never committed ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-15) | Resolved: it was later committed in [`5c4fcf4237`](https://github.com/saforem2/torchtitan/commit/5c4fcf4237) (phase 12), so the 2026-11-15 note is stale |


---

## 4. Running: environment setup, remote submission, pre-training launch runbook

> Links are relative to `torchtitan/experiments/ezpz/docs/` (this file is a draft
> in `_master_drafts/`; links resolve once merged at `docs/`). Code paths are
> `../<path>` from `docs/`. Commit SHAs are from `saforem2/torchtitan` unless
> prefixed `ezpz@`. Flags for the `ezpz` CLI were checked against the local
> `ezpz` source at `ezpz@4fb34b60` (`__version__ = 0.38.4`); production venvs pin
> older ezpz (`0.29.2` in the retired 20B archive, per the umbrella runtime
> comment in [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)). Status as of 2026-12-04.

### 4.0 Orientation: what production actually runs

| Path | Status | Pointer |
|---|---|---|
| `submit/aurora/umbrella-*.pbs` -- one multi-seat PBS job, each seat on `frameworks/2026.1.0` + a uv overlay venv, each seat from its own pinned worktree, `ezpz launch --auto-retry` per seat | **current production** (last ran `9176336`, 2026-12-10/11; continuation `9176668` queued) | [production/README.md](./production/README.md), [journal.md](./journal.md) 2026-12-12 |
| `scripts/submit_agpt_{2b,20b,80b}_autoretry.sh` -- single chain, native `ezpz launch --auto-retry`, yeets `.venv.tar.gz` | works; used for Polaris chains and CPT forks; not what Aurora production runs | [guides/bad-node-failover.md](./guides/bad-node-failover.md), [production/polaris/README.md](./production/polaris/README.md) |
| `scripts/legacy/failover-bash-2026-06/submit_agpt_*_aurora_venv_failover.sh` + [`scripts/failover_lib.sh`](../scripts/failover_lib.sh) | archived 2026-12-04 (bash failover wrappers; [`failover_lib.sh`](../scripts/failover_lib.sh) stays in `scripts/` for `tests/failover/`) | [guides/bad-node-failover.md](./guides/bad-node-failover.md), [../scripts/FAILOVER.md](../scripts/FAILOVER.md) |
| `submit/{aurora,sunspot}/*.sh` | legacy (torch 2.10 conda) -- do not use | [../submit/README.md](../submit/README.md) |

**Contradiction to know about:** [guides/bad-node-failover.md](./guides/bad-node-failover.md)
(status line dated 2026-06-26) says "new runs should use" the autoretry scripts;
the production page and journal show production moved to umbrella PBS jobs
([production/README.md](./production/README.md), [journal.md](./journal.md)
2026-11-20 / 2026-11-30 / 2026-12-03). Treat the umbrella as current.

**The latest umbrella scripts are now in the tree.** Jobs `9107532`, `9143762`,
`9144388` and `9146603` ran [`umbrella-20261120.pbs`](../submit/aurora/umbrella-20261120.pbs) and
[`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs) ([journal.md](./journal.md)). Both came in through
[PR #119](https://github.com/saforem2/torchtitan/pull/119) (merge [`0d0ad90f74`](https://github.com/saforem2/torchtitan/commit/0d0ad90f74), 2026-12-04):
[../submit/aurora/umbrella-20261130.pbs](../submit/aurora/umbrella-20261130.pbs).
[`umbrella-20261116.pbs`](../submit/aurora/umbrella-20261116.pbs) ([`1e0ec42d50`](https://github.com/saforem2/torchtitan/commit/1e0ec42d50)) is the previous generation.

---

### 4.1 Environment setup per system

#### Universal rules

- Compute nodes have no direct egress; set the ALCF proxy before any `curl`/`pip`/HF access ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md), [guides/polaris-fresh-venv.md](./guides/polaris-fresh-venv.md)).
- XPU nodes are 6 cards x 2 tiles; `ZE_FLAT_DEVICE_HIERARCHY=FLAT` exposes 12 devices, COMPOSITE exposes 6 and every 12-rank launch fails ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md), [../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md)).
- **Never `pip install torch` or anything that resolves it on XPU** -- a resolver can pull a CUDA build over the XPU one while every line prints `ok` ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md), [guides/aurora-quickstart-tarball.md](./guides/aurora-quickstart-tarball.md)). Polaris (CUDA) is exempt: torch installs from the PyTorch index there ([guides/polaris-fresh-venv.md](./guides/polaris-fresh-venv.md)).
- After any install, assert `torch.__version__` and `torch.xpu.device_count()` explicitly ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md)).
- The ezpz shell utilities are sourced from `https://bit.ly/ezpz-utils` ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md), [../run_train.sh](../run_train.sh)) or `https://ezpz.cool/utils.sh` ([../scripts/sync_smoke_alcf.sh](../scripts/sync_smoke_alcf.sh)). bit.ly rate-limited a Polaris job (HTTP 429) and left every `ezpz_*` function undefined; the submit scripts prefer `$PBS_O_WORKDIR/.ezpz-utils-cache/ezpz-utils.sh` when present ([production/polaris/README.md](./production/polaris/README.md), [../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh)).

Standard XPU runtime exports used by the autoretry scripts and the newer-PyTorch guide ([../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh), [guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md)):

```bash
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export CCL_PROCESS_LAUNCHER=pmix
export CCL_OP_SYNC=1
export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
export TORCH_CPP_LOG_LEVEL=ERROR
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128
export ftp_proxy=http://proxy.alcf.anl.gov:3128
export no_proxy="localhost,127.0.0.1,*.alcf.anl.gov,*.aurora.alcf.anl.gov"
```

On the `frameworks/2026.1.0` seats the umbrella does the opposite for oneCCL:
it **unsets** `CCL_PROCESS_LAUNCHER CCL_OP_SYNC CCL_ATL_SYNC_COLL CCL_KVS_MODE
CCL_SYCL_KERNEL_SYNC` before `module load frameworks/2026.1.0`, keeping only
`ZE_FLAT_DEVICE_HIERARCHY=FLAT` (`setup_frameworks_env` in [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) and in
[../submit/aurora/umbrella-20261116.pbs](../submit/aurora/umbrella-20261116.pbs)).
`CCL_KVS_MODE=pmi` is set by some Sunspot probes and the LR finder
([../scripts/run_lr_finder.sh](../scripts/run_lr_finder.sh),
[../scripts/sync_dcp_resume_sunspot.sh](../scripts/sync_dcp_resume_sunspot.sh))
but is **not documented in `docs/`**; the rationale exists only in operator notes
(uncited). Do not add CCL tuning vars to frameworks seats without a measured reason.

#### Aurora -- option A: `frameworks/2026.1.0` module + project venv (interactive / dev)

From [guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md) (validated 2026-08-28, job `8789506`, validation queue):

```bash
module load frameworks/2026.1.0
FW=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0
export LD_LIBRARY_PATH="$FW/lib:$LD_LIBRARY_PATH"   # libglog.so.0, else every `import torch` dies
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
source <(curl -fsSL https://bit.ly/ezpz-utils) && ezpz_setup_env
python3 -c 'import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.device_count())'
# torch 2.13.0a0+gitcf30153 | xpu True | 12 devices
uvi "git+https://github.com/saforem2/blendcorpus@feat/remove-deepspeed"
uvi "git+https://github.com/saforem2/ezpz"
```

- `ezpz_setup_env` layers a venv at `venvs/aurora/torchtitan-ezpz-aurora_frameworks-2026.1.0/` on the module's torch ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md)).
- In batch jobs, **activate the overlay venv before `ezpz_setup_env`**: otherwise `ezpz_setup_env` creates an empty `venvs/aurora/<workdir>-aurora_frameworks-*` venv (job `9055134` died on `No module named 'grain'`) (comment above `setup_frameworks_env` in [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)).
- `libglog`: [guides/known-bugs/fw-rc-libglog-not-on-loader-path.md](./guides/known-bugs/fw-rc-libglog-not-on-loader-path.md) is the referenced write-up ([guides/frameworks-rc-validation.md](./guides/frameworks-rc-validation.md) "BLOCKER" section).

#### Aurora -- option B: production overlay venvs (umbrella seats)

All seats load node-local `frameworks/2026.1.0` and activate a Lustre uv overlay; nothing is yeeted ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36), runtime block):

| Var | Default | Used by |
|---|---|---|
| `FW20_VENV` | `/flare/AuroraGPT/foremans/venvs/torchtitan-20b-frameworks-2026.1.0` | 2B / 20B blendcorpus seats |
| `V2_VENV` | `/flare/AuroraGPT/foremans/venvs/torchtitan-v2-frameworks-2026.1.0-zstd` | 4B / 10B Grain seats |
| `V2_UTILS` (+ `V2_UTILS_SHA` sha256 check) | `.../runtime-artifacts/ezpz-utils-20261109.sh` | pinned ezpz utils, all seats |

The previous 20B runtime (torch `2.13.0.dev20260428`, py3.14, ezpz `0.29.2` archive) hung/segfaulted in first collectives on the 26.181.0 stack (jobs `9054998`, `9055075`, `9055190`) and was replaced by this overlay (`422adebb36` comment).

#### Aurora -- option C: shared torch 2.13 tarball (`relocate-venv.sh`)

[guides/aurora-quickstart-tarball.md](./guides/aurora-quickstart-tarball.md) (last tested 2026-08-11):

```bash
source <(curl -fsSL https://bit.ly/ezpz-utils) && ezpz_setup_env
cp /lus/flare/projects/Aurora_deployment/foremans/share-torch213/torchtitan-venv-torch2.13-py3.14.tar.gz .venv.tar.gz
tar xzf .venv.tar.gz
bash /lus/flare/projects/Aurora_deployment/foremans/share-torch213/relocate-venv.sh "$PWD/.venv"
source .venv/bin/activate
python3 -c 'import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.device_count())'
```

`relocate-venv.sh` rewrites absolute paths (shebangs, `pyvenv.cfg`) baked in at build time ([guides/aurora-quickstart-tarball.md](./guides/aurora-quickstart-tarball.md)).

#### Aurora -- option D: image-independent torch 2.15 venv (`prod` queue)

[guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md) (validated 2026-09-30). This guide says **do not** load `frameworks/2026.1.0` with this venv (different torch runtime) -- this is a per-recipe rule, not a contradiction with option B, which uses the module's own torch.

```bash
cd /flare/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
source <(curl -fsSL https://bit.ly/ezpz-utils)
ezpz_setup_job
VENV_ROOT=/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz
source "${VENV_ROOT}/.venv/bin/activate"
ezpz yeet --src "${VENV_ROOT}/.venv.tar.gz"
deactivate
source /tmp/.venv/bin/activate
export LD_LIBRARY_PATH="${VIRTUAL_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
```

Its preflight asserts exact versions (`grain==0.2.18`, torch `2.15.*+xpu`, [`pytorch#181519`](https://github.com/pytorch/pytorch/pull/181519) present) rather than a nearby import; a borrowed venv with `spmd-types 0.2.1` passed an import-only preflight and crashed all 12 jobs of an LR sweep ([guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md) section 4). Intel's `impi-rt` pulled by the XPU nightly resolver shadows site MPICH/PMIx (`PMIX_Init returned -25` during `ezpz yeet`); uninstall and rebuild ([guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md) failure table).

#### Venv broadcast: `ezpz tar-env` + `ezpz yeet`

```bash
ezpz tar-env                 # builds .venv.tar.gz next to .venv
ezpz yeet --src .venv.tar.gz # extracts to /tmp/.venv on every node in PBS_NODEFILE
source /tmp/.venv/bin/activate
```

- Commands: `tar-env`, `yeet`, `yeet-env` are registered in `ezpz@4fb34b60:src/ezpz/cli/__init__.py`; workflow in [guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md) "Running at Large Scale".
- Tarball broadcast is sub-linear: 8N 70 s, 256N 133 s, 512N 175 s, 1024N 255 s, 4096N 751 s ([scaling/yeet_env/README.md](./scaling/yeet_env/README.md), [guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md)).
- `ezpz tar-env` **silently skips an existing tarball** (logs `already exists, skipping creation`, exits 0). Move the old one aside and verify the artifact contents ([production/polaris/README.md](./production/polaris/README.md) failover section).
- The Lustre `.venv` is not what runs after a yeet; patching site-packages ships nothing until the tarball is rebuilt ([production/polaris/README.md](./production/polaris/README.md)).
- `ezpz launch --auto-retry` does not broadcast the venv; yeet to the whole (un-split) nodefile first so spares have `/tmp/.venv` ([guides/bad-node-failover.md](./guides/bad-node-failover.md)).

#### Sunspot

- Multi-node training runs from a pinned checkout under `/lus/tegu/projects/datascience/foremans/projects/saforem2/`, with logs/outputs/checkpoints on `/lus/tegu`, not `$HOME` ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) rule 12).
- Default smoke venv: `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16` (torch `2.16.0.dev20261015+xpu`) ([upstream-sync.md](./upstream-sync.md), 2026-11-11 pre-sync gate table).
- RC recipe on Sunspot (module provides oneAPI only; venv supplies torch) ([guides/frameworks-rc-validation.md](./guides/frameworks-rc-validation.md)):

```bash
module use /opt/aurora/26.181.0/modulefiles
module load frameworks/2026.1.0
source venvs/fw-2026.1-rc2/bin/activate
unset PYTHONPATH
python3 -c 'import torchtitan.experiments.ezpz.agpt.config_registry'   # gate on this, not `import agpt`
```

- Sunspot `agpt_2b_real` hits intermittent Level Zero `ur_die: urEventWait must not be called for an internal event` at step 1 (8/11 control launches); `SYCL_UR_USE_LEVEL_ZERO_V2=1` gave 0/13 ([journal.md](./journal.md) 2026-11-20).

#### Polaris (A100-40GB)

Fresh standalone venv ([guides/polaris-fresh-venv.md](./guides/polaris-fresh-venv.md), verified 2026-07-26 with `torch 2.13.0+cu129`): uv-managed CPython 3.12, no conda, torch from the cu129 index, ezpz/torchtitan/blendcorpus, then `mpi4py` **last**, built from source against Cray MPICH. Use the guide's "All-in-one" block; key steps:

```bash
export http_proxy="http://proxy.alcf.anl.gov:3128"
export https_proxy="http://proxy.alcf.anl.gov:3128"
export no_proxy="localhost,127.0.0.1,*.alcf.anl.gov,*.anl.gov"
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null
uv venv --python 3.12 --python-preference only-managed --no-project .venv
source .venv/bin/activate
```

- The old Polaris prod `.venv` is `torch 2.10.0+cu128` and cannot import HEAD (`DataParallelMeshDims` needs 2.13) ([guides/perlmutter-debug-host.md](./guides/perlmutter-debug-host.md)).
- Smoke venv: `/eagle/AuroraGPT/foremans/venvs/cuda-torch215-cu132` (`2.15.0+cu132`) ([upstream-sync.md](./upstream-sync.md)).
- Two clones with separate `outputs/checkpoints/`: `/eagle/AuroraGPT/...` is the live 20B chain, `/eagle/datascience/...` held smokes; `-A AuroraGPT` goes with the AuroraGPT clone ([HANDOFF-20b-polaris-2026-08-26.md](./HANDOFF-20b-polaris-2026-08-26.md)).
- After any venv rebuild, run `scripts/install_polaris_failover_patterns.sh` before `ezpz tar-env`, or failover reverts to blind rotation ([production/polaris/README.md](./production/polaris/README.md), [../scripts/install_polaris_failover_patterns.sh](../scripts/install_polaris_failover_patterns.sh)).
- Polaris CUDA shims (`MPICH_GPU_SUPPORT_ENABLED=0`, `PALS_TRANSFER=0`, `mpi-compat`, `libmpi.so.12` symlink) are applied by the smoke harness after module loads ([../scripts/sync_smoke_alcf.sh](../scripts/sync_smoke_alcf.sh)); scope `mpi-compat` to ranks via `mpiexec --env`, never `export` it globally (stack smashing in coreutils) ([../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md)).

#### Sirius (H100)

- Smoke venv `/home/foremans/torchtitan/.venv` (`2.15.0+cu132`); wrapper headers `-A datascience -q workq -l filesystems=home:tegu` ([upstream-sync.md](./upstream-sync.md), [../scripts/sync_smoke_sirius.sh](../scripts/sync_smoke_sirius.sh)).
- Resume smokes need `--comm.train-timeout-seconds=600` (2N/4N) or `1800` + `--comm.init-timeout-seconds=1800` (20B): step-3 save to `/home` outlasts the 100 s watchdog ([journal.md](./journal.md) 2026-11-20, 2026-11-30).
- Nodes `x3200c0s13`, `s31`, `s37` failed `torch.cuda.set_device` (busy/unavailable) ([journal.md](./journal.md) 2026-11-20). Sirius was unreachable from all hosts on 2026-12-03 ([production/README.md](./production/README.md)).

#### Perlmutter (debug host only)

```bash
module load pytorch/2.13.0          # -> 2.13.0+cu130
python3 torchtitan/experiments/ezpz/tests/test_attn_unflatten.py
```

For tensor-semantics reproductions only: no torchtitan env, no corpora, checkpoints are on Polaris `/eagle`. Push over SSH (`git remote set-url origin git@github.com:saforem2/torchtitan.git`), using the forwarded agent; never put a token on a shared FS ([guides/perlmutter-debug-host.md](./guides/perlmutter-debug-host.md)). `ezpz submit` needs `--gpus-per-node` on Perlmutter or the job gets no GPU (`ezpz@4fb34b60:src/ezpz/cli/submit_cmd.py`).

#### macOS local (CPU)

- Mechanism: `TORCH_DEVICE=cpu` + `--config agpt_debugmodel_local`; MPS has no c10d backend so a real FSDP step cannot run on MPS ([../local_device_compat.py](../local_device_compat.py), [summaries/2026-07-26.md](./summaries/2026-07-26.md) section 12).
- **Broken on HEAD:** `agpt_debugmodel_local()` now raises `NotImplementedError` ("c4_test needs porting to GrainDataLoader after the 80th sync") ([../agpt/config_registry.py](../agpt/config_registry.py)). Use the fake-PG dry run for config validation instead (inference: needs a torch that imports HEAD):

```bash
NGPU=32 COMM_BACKEND=fake ./torchtitan/experiments/ezpz/run_train.sh
```

(`COMM_BACKEND=fake` runs one process with `--comm.backend=fake --training.steps 1` -- [../run_train.sh](../run_train.sh). Note `run_train.sh` still sources ezpz utils over the network first.; on macOS it also fails in ezpz `setup_torch` without `mpi4py` installed, so it was not confirmed working on 2026-12-04.)

#### HF datasets at scale

Streaming large HF datasets from 96+ ranks exceeds HF's 1000 req / 5 min per-IP quota (429, or a misleading `FileNotFoundError` on `hf://`). Snapshot a sub-config to Lustre (`HF_HOME=/lus/...`) and register it as a local dataset passed to `--dataloader.dataset <name>` ([guides/hf-dataset-offline-cache.md](./guides/hf-dataset-offline-cache.md)). v2 seats put `HF_DATASETS_CACHE` on node-local `/tmp/hf-datasets-${JOBID}-seat${idx}` because all ranks serialized on one `/home` builder lock (~53 min per 10B attempt) ([../submit/aurora/seat-autoretry-20261111.pbs](../submit/aurora/seat-autoretry-20261111.pbs) header, [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) `launch_v2_trainer`).

---

### 4.2 Software versions per system

| System | Runtime | torch | Python | Comm / module | Other pins | Role | Source |
|---|---|---|---|---|---|---|---|
| Aurora | `frameworks/2026.1.0` + `FW20_VENV` / `V2_VENV` overlays | `2.13.0a0+gitcf30153` (module-bundled) | 3.12.12 | oneAPI 2026.1.0, oneCCL `26.181.0` | ezpz utils pinned by sha256 | **production** (umbrella seats) | [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36); [guides/frameworks-rc-validation.md](./guides/frameworks-rc-validation.md) |
| Aurora | `/flare/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16` | `2.16.0.dev20261015+xpu` | -- | -- | -- | upstream-sync smokes; HEAD | [upstream-sync.md](./upstream-sync.md) |
| Aurora | image-independent `.venv` (`runs/agpt-2b-v2`) | `2.15.0.dev20260919+xpu` | 3.14.2 (uv) | oneAPI 2026.1 default image | `spmd-types 0.2.5`, `grain 0.2.18`, needs [`pytorch#181519`](https://github.com/pytorch/pytorch/pull/181519) | experimental / LR-finder | [guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md) |
| Aurora | shared tarball `share-torch213` | torch 2.13 | 3.14 | -- | -- | legacy interactive | [guides/aurora-quickstart-tarball.md](./guides/aurora-quickstart-tarball.md) |
| Aurora | retired 20B archive (`f7deda7`) | `2.13.0.dev20260428` | 3.14 | -- | ezpz `0.29.2` | retired (hung on 26.181.0) | [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) comment |
| Aurora (evals) | `frameworks/2026.1.0` | -- | -- | -- | vLLM 0.26 XPU | eval/RL | [production/README.md](./production/README.md) (SFT B2v2 row) |
| Sunspot | `xpu-torch216-sync-5a7a622f16` | `2.16.0.dev20261015+xpu` | -- | -- | -- | smokes | [upstream-sync.md](./upstream-sync.md) |
| Sunspot | `venvs/fw-2026.1-rc2` (RC4 conda env) | `2.13.0a0+gitcf30153`, build `pytorch_2.13.0_patched_08_02_2026` | 3.12.12 | `frameworks/2026.1.0` (oneAPI only) | -- | RC validation | [guides/frameworks-rc-validation.md](./guides/frameworks-rc-validation.md), [guides/known-bugs/fw-rc-compile-sdpa-backward-tp4.md](./guides/known-bugs/fw-rc-compile-sdpa-backward-tp4.md) |
| Polaris | `cuda-torch215-cu132` | `2.15.0+cu132` | -- | Cray MPICH | -- | smokes | [upstream-sync.md](./upstream-sync.md) |
| Polaris | fresh `.venv` (guide) | `2.13.0+cu129` | 3.12 (uv) | Cray MPICH, `mpi4py` from source | -- | documented build | [guides/polaris-fresh-venv.md](./guides/polaris-fresh-venv.md) |
| Polaris | old prod `.venv` | `2.10.0+cu128` | -- | -- | -- | cannot import HEAD | [guides/perlmutter-debug-host.md](./guides/perlmutter-debug-host.md) |
| Sirius | `~/torchtitan/.venv` | `2.15.0+cu132` | -- | -- | -- | smokes / hedge runs | [upstream-sync.md](./upstream-sync.md) |
| Perlmutter | `module load pytorch/2.13.0` | `2.13.0+cu130` | -- | -- | -- | debug host | [guides/perlmutter-debug-host.md](./guides/perlmutter-debug-host.md) |

Floors and fixes:

- **HEAD `ezpz` needs torch >= 2.16** on XPU: post-sync `ezpz` crashes on the torch 2.13 venv (`torch.distributed.set_timeout`), so production seats stay pinned to older worktrees until a node-local 2.16 runtime exists ([journal.md](./journal.md) 2026-11-16, lines ~373 and ~414).
- **torch >= 2.13** for `DataParallelMeshDims` ([`agpt/parallelize.py`](../agpt/parallelize.py)) ([guides/perlmutter-debug-host.md](./guides/perlmutter-debug-host.md)).
- **[`pytorch#181519`](https://github.com/pytorch/pytorch/pull/181519)** (`_resolve_spmd_types_for_storage`) required for plain-`weight` FSDP with `dp_mesh_dims` ([guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md)).
- **PP**: `ValueError: Expecting N arg_mbs but got 1` is a torch version floor (upstream `PipelineSchedule.step()` gained `arg_mbs`), not a torchtitan bug ([summaries/2026-08-10.md](./summaries/2026-08-10.md) item 15, [journal.md](./journal.md) ~line 3968).
- **RC4 fixes compiled TP=4**: build `patched_08_02_2026` trains clean at TP=4 (job `12472578`, 2N; `12472582`, 4N); identify the build by patch tag, not the unchanged `cf30153` hash ([guides/known-bugs/fw-rc-compile-sdpa-backward-tp4.md](./guides/known-bugs/fw-rc-compile-sdpa-backward-tp4.md)).
- **MoE at TP>1** needs [`6e4e1996f`](https://github.com/saforem2/torchtitan/commit/6e4e1996f) (SDPA wrapper re-flatten) ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md)).
- **Compile + AC + TP=2 at 80B family on torch 2.13**: `tensors_saved_with_vc_check` assertion; run 80B with compile off ([guides/known-issues.md](./guides/known-issues.md) "torch.compile + AC + TP crashes").
- **Torch nightly 2.13**: last confirmed-functional wheel `torch==2.13.0.dev20260519+xpu` (nightlies after had missing symbols as of 2026-06-09) ([guides/running-with-newer-pytorch.md](./guides/running-with-newer-pytorch.md)).

---

### 4.3 Remote submission and job control

#### `ezpz submit` (from mbph/mbpr)

Flags verified in `ezpz@4fb34b60:src/ezpz/cli/submit_cmd.py`: `-N/--nodes`, `-t/--time`, `-q/--queue` (default `debug`), `-A/--account`, `--filesystems` (default `home`), `--job-name`, `--env`, `--env-setup-script`, `--module-load/--module/--ml`, `--dry-run`, `--remote HOST`, `--backend {auto,ssh,iri}`, `--workdir DIR`, `--launch/--no-launch`, `--strict/--no-strict`, `--copper*`, `--scheduler`, SLURM-only `--gpus-per-node`, `--ntasks-per-node`, `-C/--constraint`.

Generated-script mode (ezpz writes the PBS script and wraps your command in `ezpz launch`):

```bash
uvx --from "git+https://github.com/saforem2/ezpz" ezpz submit --remote aurora --backend ssh \
-N 2 -t 00:30:00 -q debug -A AuroraGPT --filesystems home:flare \
--workdir /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz \
--dry-run -- python3 -m torchtitan.experiments.ezpz.train --module ezpz.agpt --config agpt_debugmodel --training.steps 5 --checkpoint.no-enable
```

Script mode (submit an existing `.pbs`/`.sh` as-is) ([ezpz docs `docs/cli/submit.md`], `ezpz@4fb34b60`):

```bash
uvx --from "git+https://github.com/saforem2/ezpz" ezpz submit job.pbs \
--remote aurora --backend ssh \
--workdir /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz --dry-run
```

- Script mode runs a bare `qsub <script>`: all resources must be `#PBS` directives (incl. `-o`), there is **no `-v`**, every knob needs an in-script default, and `--nodes/--time/--queue/--account/--filesystems/--job-name`, env and `--copper*` flags are rejected with a usage error (`ezpz@4fb34b60:docs/cli/submit.md`). The local file is piped to `~/.ezpz-remote-job.sh` and submitted from `--workdir` (becomes `PBS_O_WORKDIR`).
- Backend: [../.claude/CLAUDE.md](../.claude/CLAUDE.md) says pass `--backend ssh` because `auto` tries IRI first on Aurora; ezpz 0.38.4 docs say script mode always uses SSH and rejects `--backend iri`. Passing `--backend ssh` is correct either way.
- **Umbrella jobs depend on `-v` (`MULTI_ONLY`, `SMOKE`, `DRY_RUN`, ...)**, so they are submitted with plain `qsub` on an Aurora login node, not script-mode `ezpz submit` (inference from the two bullets above plus [../submit/aurora/submit-seats-20261111.sh](../submit/aurora/submit-seats-20261111.sh), which uses `qsub ... -v MULTI_ONLY=$s`).

#### `ezpz status` / `fetch` / `logs` / `cancel`

```bash
ezpz status aurora --backend ssh          # positional host == --remote aurora
ezpz status aurora --watch --interval 60  # notifies on Q->R / R->F
ezpz fetch 9155162 --remote aurora --lines 40 --out both
ezpz logs 9155162 --remote aurora -n 200
ezpz cancel aurora 9155162                # do NOT cancel jobs you didn't start
```

Options from `ezpz@4fb34b60:src/ezpz/cli/status_cancel_cmd.py` and `fetch_cmd.py` (`--historical`, `--limit`, `--queue`, `--owner`, `--states` are IRI-list only; `--all-users`, `--json`, `--watch`, `--interval`, `--once`, `--no-notify`). Positional-host sugar: `ezpz@4fb34b60:docs/cli/submit.md`. Over SSH, `status` lists every user's jobs; `--owner` is IRI-only ([../.claude/CLAUDE.md](../.claude/CLAUDE.md)). Rule: never kill jobs without explicit confirmation ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) rule 8).

#### `ezpz launch` flags used by production

From `ezpz@4fb34b60:src/ezpz/cli/flags.py` and the scripts:

| Flag | Meaning |
|---|---|
| `--nproc N` / `--nproc_per_node 12` | active ranks / ranks per host |
| `--hostfile <slice>` | per-seat node slice (umbrella) |
| `--auto-retry` | split nodefile into active + spare, scrape bad-node signatures, swap, retry |
| `--spare-nodes auto\|N` | `auto` = total nodes - active hosts |
| `--timeout S` | idle-output watchdog (no stdout/stderr for S s -> SIGTERM, exit 124); defaults to 1800 with `--auto-retry` |
| `--max-failover-retries N` | cap retries (pass as two argv tokens; build it as a bash array) ([../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh)) |

`STUCK_PRE_TRAINING` guard: auto-retry bails without burning spares if init crashes twice with zero training progress ([guides/bad-node-failover.md](./guides/bad-node-failover.md)). Spare rule of thumb: ~2%, min 4 (512N -> 10 spares, `select=522`) ([guides/bad-node-failover.md](./guides/bad-node-failover.md)).

#### Preflight for hand-written PBS scripts

```bash
torchtitan/experiments/ezpz/.agents/skills/alcf-job-preflight/submit.sh <worktree> <venv> <machine> <job.sh>
```

`submit.sh` runs `preflight.sh` and refuses to `qsub` on failure; `bash preflight.sh ...; qsub ...` ignores the exit code and already submitted a job against a stale worktree ([../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md)). Rule 0 of that skill: copy [`scripts/sync_smoke_alcf.sh`](../scripts/sync_smoke_alcf.sh), do not write a script from scratch. Checks: `#!/bin/bash --login`, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, `activation-checkpoint:none` as a subcommand, small context for smokes, shared-FS paths (not `/tmp`), source SHA via `check_source.sh <worktree> <full SHA>` ([../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md)). The experiment-level golden rule 0 makes this mandatory before any PBS/Slurm submission ([../.claude/CLAUDE.md](../.claude/CLAUDE.md)).

House form for PBS scripts ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) "Environment Setup", [journal.md](./journal.md) 2026-11-20):

```bash
#!/bin/bash --login
#PBS -A AuroraGPT
#PBS -l walltime=00:30:00
#PBS -l filesystems=home:flare
#PBS -l select=2
#PBS -q debug-scaling
#PBS -j oe
set -o pipefail      # never set -u: venv activate + lmod have unbound vars
ulimit -c 0          # a crashing 20B rank dumps ~45 GB to $HOME
```

(`ulimit -c 0` rationale: [../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh) header.) `-- /bin/bash wrapper.sh` drops the `--login` shebang (no `module`, no proxy) and cost three Sirius batches and two Sunspot jobs ([journal.md](./journal.md) 2026-11-20). `ezpz submit` never emits `set -u` (`ezpz@4fb34b60:src/ezpz/cli/submit_cmd.py` `--strict` help).

#### Bad-node failover

- Native (current): `ezpz launch --auto-retry` (ezpz >= 0.17.1, [PR #170](https://github.com/saforem2/ezpz/pull/170)) ([guides/bad-node-failover.md](./guides/bad-node-failover.md)).
- Legacy bash: [../scripts/failover_lib.sh](../scripts/failover_lib.sh) (`failover_init`, `failover_yeet_all`, `failover_swap_in`, `failover_swap_one_blind`, `failover_run`) + [../scripts/scrape_bad_nodes.py](../scripts/scrape_bad_nodes.py) ([../scripts/FAILOVER.md](../scripts/FAILOVER.md)).
- Taxonomy: `shepherd died from signal 9` -> swap host; `Connection closed by peer [IP]` -> reverse-resolve, swap; `set_determinism std::bad_alloc` -> blind-rotate; silent hang (watchdog 124) -> blind-rotate; exit 143 -> do not retry, chain a continuation. `signal 11/15` are not matched (cascades) ([guides/bad-node-failover.md](./guides/bad-node-failover.md)).
- Umbrella extras: per-host health probe trims bad hosts out of spare budgets; supervisor relaunches dead seats unless `logs/multi-autoretry-<job>/trainer-<idx>.nan-stop` exists; `NAN_STOP_STEPS` (default 20) kills a seat whose last N logged losses are NaN ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36); [../.claude/CLAUDE.md](../.claude/CLAUDE.md) production section).
- The oneCCL `N pending requests in pool 0` warning dumps keep a hung seat's log fresh, so the idle watchdog never fires on a seat hung in a collective ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) "Operational facts").

---

### 4.4 Pre-training launch examples

All chains, heads and states: [production/README.md](./production/README.md) "Status at a glance" (2026-12-03).

#### 4.4.1 Umbrella (current production: 20B-512 fork, 20B-256, 4B cooldown fork, 4B, 10B, 20B step-3000 fork)

Seats in `umbrella-20261206.pbs` (branch `ezpz-followups-20261204`, not merged) (`9176336`; `select=2346` default). It is [`umbrella-20261130.pbs`](../submit/aurora/umbrella-20261130.pbs) ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)) with seat 2 replaced:

| Idx | Chain | Active N / GBS | Spares | Config | Pinned worktree head |
|---|---|---|---|---|---|
| 0 | 20B `n512-gbs12288-constlr-from9000-fixedpos` (runs at 256N, GAS 2) | 256 / 12288 | 4 | `agpt_20b_real` | [`dc6c150`](https://github.com/saforem2/torchtitan/commit/dc6c150) |
| 1 | 20B `n256-gbs6144-fixedpos` | 256 / 6144 | 4 | `agpt_20b_real` | `151f305` |
| 2 | 4B v2 cooldown fork from 4B `step-56100` (`...-n512-20261109-cooldown-from56100`; AdamW 1e-4 -> 0 over 10,000 steps, saves every 250). Was 2B `constlr-from9200-REAL-fixedpos` (complete) | 512 / 6144 | 10 | `agpt_v2_4b_4k_olmo_mix` | [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) (`torchtitan-v2-olmomix-e106d3aac-4bcool`) |
| 3 | 4B v2 OLMo-3 4K | 512 / 6144 | 10 | `agpt_v2_4b_4k_olmo_mix` | [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) |
| 4 | 10B v2 OLMo-3 4K | 512 / 6144 | 10 | `agpt_v2_10b_4k_olmo_mix` | [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) |
| 5 | 20B fork from 512N `step-3000` | 256 / 12288 | 4 | `agpt_20b_real` | [`dc6c150`](https://github.com/saforem2/torchtitan/commit/dc6c150) |

Why seat 0 runs at 256N: at 6144 ranks every 20B save segfaults in DCP save planning ([#115](https://github.com/saforem2/torchtitan/issues/115)); 3072 ranks saves (`422adebb36` header). Why seat 5: 20B-512 resumed 73 times restarting data at sample 0 (~89% replayed tokens) ([journal.md](./journal.md) 2026-11-20, [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md)).

Submit (Aurora login node, from `REPO=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz`):

```bash
cd /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
P=torchtitan/experiments/ezpz/submit/aurora/umbrella-20261206.pbs
# 1. validate on the login node against a fake nodefile (no mkdir, no launches)
seq -f "fake%04g" 1 2346 > /tmp/fake.nodes
DRY_RUN=1 PBS_NODEFILE=/tmp/fake.nodes PBS_JOBID=dry PBS_O_WORKDIR=$PWD bash --login "$P"
# 2. submit (queue/walltime via -l; #PBS defaults are prod / 24h)
qsub -q prod -l select=2346 -l walltime=24:00:00 "$P"
# subset of seats
qsub -q prod -l select=520 -v MULTI_ONLY=0,1 "$P"
```

The `DRY_RUN=1` invocation pattern is the one [../submit/aurora/submit-seats-20261111.sh](../submit/aurora/submit-seats-20261111.sh) uses; `DRY_RUN=1` "validates source, checkpoint seed, allocation and disjoint slices, then exits" (umbrella header). `DRY_RUN=1 passed on the login node before qsub` for `9143762` ([journal.md](./journal.md) 2026-11-30). The script must exist at that path on the Aurora checkout (it is on `origin/ezpz-umbrella-20261120`, not `ezpz`).

Env vars the umbrella reads (all have in-script defaults; `422adebb36`):

| Var | Default | Notes |
|---|---|---|
| `MULTI_ONLY` | `0,1,2,3,4,5` | seat subset; validated regex |
| `SMOKE` | `0` | `1` = fresh-init functional test; refuses any ckpt dir under `outputs/checkpoints/` |
| `DRY_RUN` | `0` | validate then exit |
| `NNODES_<SEAT>` / `GBS_<SEAT>` / `SPARES_<SEAT>` / `SPARES` | per table | `<SEAT>` in `20B512 20B256 2B V2_4B V2_10B 20B3K` |
| `IDLE_TIMEOUT` | `1800` | per-seat `ezpz launch --timeout` |
| `CKPT_INTERVAL` | `100` | |
| `NAN_STOP_STEPS` / `NAN_POLL_SECS` | `20` / `120` | |
| `CLI_DIALECT` | `legacy` | `legacy` passes `--training.local-batch-size/--global-batch-size/--seq-len` (pinned worktrees); `tokens` passes the token-count flags (newer source) |
| `RESUME_SAMPLES_20B512/20B256/2B/20B3K` | constants | exported as `BLENDCORPUS_RESUME_CONSUMED_SAMPLES` per seat; **fallback only** (see below) |
| `INITIAL_LOAD_<SEAT>`, `WORKDIR_<SEAT>`, `EXPECTED_HEAD_<SEAT>`, `EXPECTED_HEAD`, `EXPECTED_PARENT` | pinned paths/SHAs | source identity guards |
| `FW20_VENV`, `V2_VENV`, `V2_UTILS`, `V2_UTILS_SHA` | see 4.1 | runtime |
| `LR_V2_4B` / `LR_V2_10B` / `V2_WARMUP_STEPS` | `1e-4` / `7e-5` / `2000` | marked UNVERIFIED in the script |
| `TRAIN_TOKENS` / `TRAIN_TOKENS_V2` | `4673780159710` | sets `--training.steps` |

Resume semantics:

- The trainer **ignores `--checkpoint.initial-load-path` whenever `checkpoint.folder` exists**, so the umbrella seeds each fork dir with a symlink to its explicit initial step; a fork that already has its own `step-*` resumes from its latest (`422adebb36`, comment before the seed loop).
- `RESUME_SAMPLES_*` constants are stale fallbacks: the loader reads stored `consumed_samples` from the checkpoint and logs `Ignoring resume_consumed_samples=...` ([journal.md](./journal.md) 2026-12-03; [production/README.md](./production/README.md)). The env var path exists because pinned launchers cannot pass new CLI flags ([../blendcorpus/blendcorpus_builder.py](../blendcorpus/blendcorpus_builder.py) `_env_resume_consumed_samples`).
- A resume picks the newest `step-*`; quarantine poisoned or empty dirs first (moved to `outputs/checkpoints-quarantine-<date>/`): NaN 20B-256 `step-22800`, empty 4B `step-34558` / `step-43522`, 10B `step-14200` / `step-27173` ([journal.md](./journal.md) 2026-11-30, 2026-12-03).
- Completeness = `.metadata` present, not shard count ([production/polaris/README.md](./production/polaris/README.md) known issues).

Older single-seat-per-job variant (a dead node kills only one seat): [../submit/aurora/seat-autoretry-20261111.pbs](../submit/aurora/seat-autoretry-20261111.pbs) via

```bash
bash torchtitan/experiments/ezpz/submit/aurora/submit-seats-20261111.sh                 # dry runs only
SEATS="0 3" SUBMIT=1 bash torchtitan/experiments/ezpz/submit/aurora/submit-seats-20261111.sh
```

(staggers qsubs by `STAGGER=300` s for HF/Lustre startup load -- [../submit/aurora/submit-seats-20261111.sh](../submit/aurora/submit-seats-20261111.sh)).

#### 4.4.2 Single-chain autoretry (2B / 20B / 80B; Aurora, Sunspot, Polaris)

```bash
# Aurora, 512 active + 10 spare
qsub -l select=522 -l walltime=12:00:00 -v NHOSTS_TRAIN=512 \
torchtitan/experiments/ezpz/scripts/submit_agpt_20b_autoretry.sh
# Sunspot: override #PBS defaults
qsub -A datascience -q workq -l filesystems=tegu:home \
-l select=14 -l walltime=12:00:00 -v NHOSTS_TRAIN=12 \
torchtitan/experiments/ezpz/scripts/submit_agpt_20b_autoretry.sh
# 80B: TP=4/LBS=1/AdamW default; keep dp_degree<=186
qsub -l select=64 -l walltime=12:00:00 -v NHOSTS_TRAIN=62,MAX_FAILOVER_RETRIES=2,GAS=2 \
torchtitan/experiments/ezpz/scripts/submit_agpt_80b_autoretry.sh
```

Source: [guides/bad-node-failover.md](./guides/bad-node-failover.md), script headers. Env knobs ([../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh), [../scripts/submit_agpt_20b_autoretry.sh](../scripts/submit_agpt_20b_autoretry.sh)):

| Var | Default | Notes |
|---|---|---|
| `NHOSTS_TRAIN` | required | active nodes; `select = NHOSTS_TRAIN + spares` |
| `NGPU_PER_HOST` | `12` | |
| `CONFIG_SUFFIX` | `_real` | config = `agpt_${MODEL}${CONFIG_SUFFIX}`; set empty for the complex-RoPE flavor |
| `MODEL` | `2b` (fixed) / `20b` | |
| `SEQ_LEN`, `TP`, `PP`, `CP`, `LBS`, `GAS` | `8192, 1, 1, 1, 2, 1` | GBS = active ranks x LBS x GAS / (TP x PP x CP) |
| `TRAIN_TOKENS` / `TRAINING_STEPS` | `4673780159710` / derived | |
| `OPTIMIZER` / `LR` | `sophiag` / `2.28e-5` | |
| `DECAY_RATIO` | `0.0` (20B) | |
| `DFL_NAME` | `olmo-mix-1124` on Aurora, `books` elsewhere | **Polaris needs `DFL_NAME=dolma`** (inference: the `case` maps every non-Aurora machine to `books`; Polaris chains use the `dolma` list per [production/polaris/README.md](./production/polaris/README.md)) |
| `DATASET` (20B) | `blendcorpus` | or `<hf-org>/<repo>` for HF streaming |
| `CKPT_DIR` | `checkpoints/agpt-<model>-<opt>-<dfl>-n<N>-gbs<GBS>` | production dirs are under `outputs/checkpoints/` -- set `CKPT_DIR` explicitly when resuming one |
| `CKPT_INTERVAL` | `100` | |
| `CKPT_KEEP_LATEST_K` | hardcoded 0; script errors if set non-zero | |
| `CHECKPOINT_ASYNC_MODE` | `disabled` | Polaris 20B requires `async` |
| `VALIDATOR_ENABLE` / `VALIDATOR_FREQ` / `VALIDATOR_STEPS` | on / `100` / `10` | |
| `IDLE_TIMEOUT` | `1800` | |
| `MAX_FAILOVER_RETRIES` | unbounded | |
| `GRAD_NORM_ABORT` (20B) | `20.0` | |
| `EXTRA_ARGS` | -- | whitespace-split extra trainer flags (qsub cannot forward `"$@"`) |

**Contradiction:** `submit_agpt_2b_autoretry.sh` and [`submit_agpt_80b_autoretry.sh`](../scripts/submit_agpt_80b_autoretry.sh) still pass `--training.local-batch-size`, `--training.global-batch-size`, `--training.seq-len`; HEAD's `TrainingConfig` has no such fields (`num_tokens_per_microbatch_per_dp_rank`, `num_tokens_per_train_step`, ... in [`torchtitan/config/configs.py`](../../../config/configs.py) at [`0548cdd830`](https://github.com/saforem2/torchtitan/commit/0548cdd830)), and tyro rejected them in the smoke harness for months ([journal.md](./journal.md) ~line 2985, fixed [`a3069ea00`](https://github.com/saforem2/torchtitan/commit/a3069ea00)). `submit_agpt_20b_autoretry.sh` was migrated to the token flags (its comment block maps LBS -> `num-tokens-per-microbatch-per-dp-rank = LBS*SEQ_LEN`, GBS -> `num-tokens-per-train-step = GBS*SEQ_LEN`, seq-len -> `max-context-length`). Running the 2B/80B scripts against HEAD will fail at arg parsing (inference); they only work on older pinned checkouts (same reason the umbrella has `CLI_DIALECT=legacy`).

#### 4.4.3 Finished / idle chains (for reference or a restart)

| Chain | How it was launched | Pointer |
|---|---|---|
| 2B 256N async (COMPLETE step 92,859) | umbrella seat (`8558531`) | [production/README.md](./production/README.md), [production/agpt/2b/n256/README.md](./production/agpt/2b/n256/README.md) |
| 2B 512N (COMPLETE step 46,429, 4.674T) | umbrella `8744247` t0 | [production/agpt/2b/n512/README.md](./production/agpt/2b/n512/README.md) |
| 2B 512N `from9200` const-LR fork (idle, 38,363) | umbrella seat | [production/agpt/2b/n512/README.md](./production/agpt/2b/n512/README.md) |
| 20B 256N / 512N pre-umbrella | [`scripts/legacy/failover-bash-2026-06/submit_agpt_20b_aurora_venv_failover.sh`](../scripts/legacy/failover-bash-2026-06/submit_agpt_20b_aurora_venv_failover.sh) (legacy) | [production/agpt/20b/n256/README.md](./production/agpt/20b/n256/README.md) |
| 80B | blocked (dp wall at dp > ~186) | [production/agpt/80b/README.md](./production/agpt/80b/README.md) |

#### 4.4.4 Stage-2 dolmino (2B 256N / 512N, idle since 08-26)

Model-only fork from the stage-1 head with fresh optimizer/LR, run in a reclaimed umbrella slot via per-trainer overrides in [`scripts/legacy/umbrella-2026-08-10/submit_agpt_multi_autoretry.sh`](../scripts/legacy/umbrella-2026-08-10/submit_agpt_multi_autoretry.sh) (`dfl_name|lr|initial_load_path|decay_ratio|min_lr_factor|train_tokens`) ([production/cpt/README.md](./production/cpt/README.md)). Pilot recipe on the single-chain script:

```bash
qsub -l select=266 -l walltime=12:00:00 \
-v NHOSTS_TRAIN=256,CHECKPOINT_ASYNC_MODE=disabled,DFL_NAME=<cpt-mix>,TRAINING_STEPS=5960,CKPT_DIR=outputs/checkpoints/agpt-2b-cpt-<mix>-n256-gbs6144,EXTRA_ARGS="--checkpoint.initial-load-path=/abs/path/step-92859 --lr-scheduler.warmup-steps=200" \
torchtitan/experiments/ezpz/scripts/submit_agpt_2b_autoretry.sh
```

Recipe facts (`initial-load-path` + default model-only load, 256N LBS 2 -> GBS 6144, LR 2.28e-5, 200-step re-warm, `decay_ratio=0.8`, `TRAINING_STEPS=5960`, `CHECKPOINT_ASYNC_MODE=disabled`, `EXTRA_ARGS`) are from [production/cpt/README.md](./production/cpt/README.md) "Method"; the stage-2 continuation used constant LR 2e-6 (`--lr-scheduler.decay-ratio=0.0 --min-lr-factor=1.0 --warmup-steps=20`) and ckpt dir `outputs/checkpoints/agpt-2b-stage2-olmo50dolmino50-const2e6-n256-gbs6144` (same page). The exact `qsub` line above, `select=266` (10 spares) and `DFL_NAME` value are assembled by me (inference); data lists come from [`utils/build_cpt_mixes.py`](../utils/build_cpt_mixes.py) ([production/cpt/README.md](./production/cpt/README.md)). The 2B script's legacy batch flags (4.4.2) apply.

#### 4.4.5 Polaris 20B (idle at step 6800)

```bash
cd /eagle/AuroraGPT/foremans/projects/saforem2/torchtitan
qsub -A AuroraGPT -l select=130 -l walltime=12:00:00 -l filesystems=home:eagle \
-v NHOSTS_TRAIN=128,LBS=1,GAS=2,CHECKPOINT_ASYNC_MODE=async,DFL_NAME=dolma \
torchtitan/experiments/ezpz/scripts/submit_agpt_20b_autoretry.sh
qsub -W depend=afterany:<prev> ...   # keep one +1 continuation held
```

Facts: script [`submit_agpt_20b_autoretry.sh`](../scripts/submit_agpt_20b_autoretry.sh), SophiaG 2.28e-5, `NHOSTS_TRAIN=128`, `LBS=1, GAS=2` (LBS 2 OOMs A100-40GB), GBS 1024, ckpt `outputs/checkpoints/agpt-20b-sophiag-dolma-n128-gbs1024`, `CHECKPOINT_ASYNC_MODE=async` required (sync save deadlocked at 512 ranks, job `7237697`), chained `afterany` ([production/polaris/README.md](./production/polaris/README.md)); `select=130` (128+2 spare) and `-A AuroraGPT` from the AuroraGPT clone ([HANDOFF-20b-polaris-2026-08-26.md](./HANDOFF-20b-polaris-2026-08-26.md)). `filesystems=home:eagle` is the `#PBS` default of the Polaris wrappers ([../scripts/sync_smoke_polaris.sh](../scripts/sync_smoke_polaris.sh), [../scripts/submit_agpt_olmo3_polaris.sh](../scripts/submit_agpt_olmo3_polaris.sh)); whether `submit_agpt_20b_autoretry.sh` already sets `LBS/GAS/DFL_NAME` for Polaris is unverified -- pass them. The last two re-arms (`7803246`, `7803247`) stopped before training with `No module named 'torch_remat'` and an unknown Lmod module; nothing is queued ([production/polaris/README.md](./production/polaris/README.md) 2026-12-03). Fix the venv before re-arming.

Polaris OLMo-3 5B/10B: `qsub -l select=18 -v NHOSTS_TRAIN=16,MODEL=5b_olmo3_polaris torchtitan/experiments/ezpz/scripts/submit_agpt_olmo3_polaris.sh` ([../scripts/submit_agpt_olmo3_polaris.sh](../scripts/submit_agpt_olmo3_polaris.sh) header; [production/agpt/4b/README.md](./production/agpt/4b/README.md)).

#### 4.4.6 Interactive launch (inside an allocation)

```bash
ezpz launch python3 -m torchtitan.experiments.ezpz.train \
--module ezpz.agpt --config agpt_2b_real \
--dataloader.dataset=blendcorpus \
--dataloader.dataset-path=torchtitan/experiments/ezpz/data-lists/$(ezpz_get_machine_name)/books.txt \
--debug.print-config
```

Interactive helpers: `scripts/train_agpt_{2b,20b,80b}_venv.sh` (not PBS submitters) and [../run_train.sh](../run_train.sh) (`MODEL`, `MODULE`, `CONFIG`, `DFL`, `NGPU`, `COMM_BACKEND` env; passes `--training.dataset_path`, `--checkpoint.folder aGPT-...`) ([../.claude/CLAUDE.md](../.claude/CLAUDE.md), [../run_train.sh](../run_train.sh)). Note [../run_train.sh](../run_train.sh) and the quickstarts pass the legacy `--training.dataset_path`; [../train.py](../train.py) `_LEGACY_KEY_REMAP` rewrites it to `--dataloader.dataset-path` (underscores are normalized to dashes by `_canonicalize_option`). Production scripts use `--dataloader.dataset-path` directly; prefer that.

---

### 4.5 How config works

- Entry: `python3 -m torchtitan.experiments.ezpz.train --module <mod> --config <fn> [--section.field value ...]`. Defaults are `--module ezpz.agpt --config ezpz_agpt_2b` when omitted ([../train.py](../train.py) `DEFAULT_MODULE`/`DEFAULT_CONFIG`).
- `--module ezpz.<name>` resolves under `torchtitan.experiments.ezpz` (e.g. `ezpz.agpt`, `ezpz.moe`); `--config` names a function in that module's `config_registry.py` returning `FaultTolerantTrainer.Config` ([../config_manager.py](../config_manager.py) docstring, [../agpt/config_registry.py](../agpt/config_registry.py)).
- ezpz keeps the pre-removal tyro `ConfigManager`; upstream's `ConfigLoader` accepts only `--module/--config/--override/--output-dir/--comm-backend/--resume-step/--print-config`, but every ezpz launcher uses `--section.field value` ([../config_manager.py](../config_manager.py) docstring). `--override` is the upstream override-import mechanism (swap a `Configurable`), not a dotted-field override ([../../../config/OVERRIDE.md](../../../config/OVERRIDE.md), [../config_manager.py](../config_manager.py) `--override.imports`).
- `--job.config-file` is no longer supported (error message points to `--module/--config` + CLI overrides) ([../train.py](../train.py)).
- `*_from_json` configs read a JSON of overrides from the env var named by `TT_CONFIG_JSON_ENV` ([../agpt/config_registry.py](../agpt/config_registry.py) `_load_json_overrides`).

Production config names (verified in registries):

| Model | Config | Registry |
|---|---|---|
| debug | `agpt_debugmodel`, `moe_debugmodel`, `moe_debugmodel_ep` | [../agpt/config_registry.py](../agpt/config_registry.py), [../moe/config_registry.py](../moe/config_registry.py) |
| 2B | `agpt_2b_real` (cos_sin RoPE), `agpt_2b` (complex) | agpt |
| 20B | `agpt_20b_real`, `agpt_20b` | agpt |
| 4B / 10B v2 | `agpt_v2_4b_4k_olmo_mix`, `agpt_v2_10b_4k_olmo_mix` | agpt |
| 80B | `agpt_80b` | agpt |

RoPE flavor is a property of the checkpoint, not the script: a single global `CONFIG_SUFFIX=_real` mis-flavored two 2B seats whose chains predated the cos_sin switch ([guides/known-bugs/rope-flavor-mismatch.md](./guides/known-bugs/rope-flavor-mismatch.md), [production/dispatch-log.md](./production/dispatch-log.md) `8769730` row).

Common overrides (syntax verified in [../config_manager.py](../config_manager.py) translation and the production scripts):

| Purpose | Flag |
|---|---|
| steps | `--training.steps=N` |
| batch / context (HEAD) | `--training.num-tokens-per-microbatch-per-dp-rank=T --training.num-tokens-per-train-step=G --training.max-context-length=L` |
| constraint | `num-tokens-per-microbatch-per-dp-rank` must equal `max-context-length` post-fold ([journal.md](./journal.md) ~line 2993; [../scripts/sync_smoke_alcf.sh](../scripts/sync_smoke_alcf.sh) comment) |
| optimizer / LR | `--optimizer sophiag --optimizer.lr=2.28e-5` ([../train.py](../train.py) parses `--optimizer` + `--optimizer.*`) |
| LR schedule | `--lr-scheduler.warmup-steps=20 --lr-scheduler.decay-ratio=0.0 --lr-scheduler.min-lr-factor=1.0` (pinned 20B/2B worktrees); v2 seats use `--optim.lr-scheduler.*` ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)) -- the prefix differs by checkout |
| checkpoint | `--checkpoint.enable` / `--checkpoint.no-enable`, `--checkpoint.folder=`, `--checkpoint.interval=100`, `--checkpoint.keep-latest-k=0`, `--checkpoint.async-mode=disabled`, `--checkpoint.no-last-save-model-only`, `--checkpoint.initial-load-path=<abs step dir>`, `--checkpoint.no-initial-load-model-only` (`--checkpoint.*` is rewritten to `--checkpointer.*`) |
| skip dataloader state on DP change | `--checkpoint.exclude-from-loading dataloader` ([journal.md](./journal.md) 2026-11-20) |
| compile | `--compile.enable` / `--compile.no-enable` |
| activation checkpointing | `activation-checkpoint:none` / `:full` / `:selective` (positional subcommand token; `--activation-checkpoint.*` raises) |
| parallelism | `--parallelism.data-parallel-shard-degree=12 --parallelism.data-parallel-replicate-degree=$NNODES` (HSDP), `--parallelism.tensor-parallel-degree=2`, `--parallelism.context-parallel-degree=2` (field `parallelism.context_parallel_degree`, read in [../agpt/model.py](../agpt/model.py)) |
| dataset | `--dataloader.dataset=blendcorpus --dataloader.dataset-path=<list.txt> --dataloader.data-cache-path=<dir>`; HF: `--dataloader.dataset user/repo` (silently overrides `--dataloader.dataset-path`) ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) pitfalls) |
| tokenizer | `--hf-assets-path=<dir>` (gemma-7b for 2B/20B, OLMo-2-1124-7B for v2) ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)) |
| validator | `--validator.enable --validator.freq=100 --validator.steps=10` / `--validator.no-enable` |
| W&B | legacy `--metrics.[no-]enable-wandb` / `--metrics.[no-]enable-tensorboard` rewritten to `metrics.loggers` aliases ([../config_manager.py](../config_manager.py)) |
| determinism | `--debug.seed=42 --debug.deterministic` ([guides/aurora-quickstart-frameworks-rc.md](./guides/aurora-quickstart-frameworks-rc.md)) |
| comm timeouts | `--comm.train-timeout-seconds=600 --comm.init-timeout-seconds=1800` ([journal.md](./journal.md) 2026-11-20/30) |

HSDP (`dp_shard=12`, `dp_replicate=NHOSTS`) is fastest: +2.7% MFU over pure FSDP at 2N on torch `2.13.0.dev20260519+xpu` ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) "Hardware & Platform"); v2 seats use it ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)).

#### Smoke-before-prod

The harness: [../scripts/sync_smoke_alcf.sh](../scripts/sync_smoke_alcf.sh) with per-machine `#PBS` wrappers (`sync_smoke_{aurora,sunspot,polaris,sirius}.sh`). Phases: one-rank import probe under the launcher, seeded deterministic steps per config, exact checkpoint-resume comparison, one `VERDICT:` line (`ok`, `ok_with_known_failures`, `failed (label=rc ...)`, `import_failed`, `dirty_source`, `setup_failed`).

```bash
qsub torchtitan/experiments/ezpz/scripts/sync_smoke_aurora.sh      # debug-scaling, 2N, 45 min
qsub -v SMOKE_VENV=/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16,SMOKE_STEPS=10 \
torchtitan/experiments/ezpz/scripts/sync_smoke_sunspot.sh
grep VERDICT logs/ezpz-sync-smoke-*/run.log
```

Env knobs: `SMOKE_VENV` (default `<checkout>/.venv`), `SMOKE_CONFIGS` (newline-separated `module:config[:extra cli]`), `SMOKE_STEPS` (6), `SMOKE_CONFIG_TIMEOUT` (900), `SMOKE_RESUME`/`SMOKE_RESUME_AT`/`SMOKE_RESUME_TOL`, `SMOKE_WANDB`, `SEED`, `SMOKE_LOG_TAG` ([../scripts/sync_smoke_alcf.sh](../scripts/sync_smoke_alcf.sh)). Default configs: `agpt_debugmodel`, `agpt_debugmodel` TP=2, `moe_debugmodel`, all at context 512. **Contradiction:** [upstream-sync.md](./upstream-sync.md) says the harness "picks the venv per machine"; the script defaults to the checkout's `.venv` -- pass `SMOKE_VENV` explicitly.

The full production matrix (rows `2b`, `tp2`, `cp2`, `moeep`, `4b`, `10b`, plus 20B at 8N) is what each sync is gated on ([journal.md](./journal.md) 2026-12-03, [upstream-sync.md](./upstream-sync.md) 2026-11-19 table). It was run with `prod_smoke.sh` ([journal.md](./journal.md) 2026-11-20), which is **not tracked in this repo**. To approximate it with the tracked harness (inference; config names from the [upstream-sync.md](./upstream-sync.md) table):

```bash
qsub -v SMOKE_CONFIGS="$(printf '%s\n' \
'ezpz.agpt:agpt_debugmodel:--training.max-context-length=512 --training.num-tokens-per-microbatch-per-dp-rank=512 --parallelism.tensor-parallel-degree=2' \
'ezpz.moe:moe_debugmodel_ep:--training.max-context-length=512 --training.num-tokens-per-microbatch-per-dp-rank=512')" \
torchtitan/experiments/ezpz/scripts/sync_smoke_sunspot.sh
```

Smoke rules with pointers:

- Size the smoke to the model's memory floor: 20B OOMs at 2N on Polaris, smoke at >=10N ([production/polaris/README.md](./production/polaris/README.md)); 80B at >=4N ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) "v2 -- 80B"); the 20B matrix row runs at 8N ([journal.md](./journal.md) 2026-12-03).
- A 10-minute `debug`-queue env-only smoke before a real allocation ([../.claude/CLAUDE.md](../.claude/CLAUDE.md)).
- Umbrella functional smoke: `SMOKE=1` with ckpt dirs outside `outputs/checkpoints/` ([`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36)).
- Current state (2026-12-05): the Aurora 4B `Errno 9` and the 10B resume mismatch from `9155226` are fixed ([`b31863343`](https://github.com/saforem2/torchtitan/commit/b31863343); [`269f12d37`](https://github.com/saforem2/torchtitan/commit/269f12d37) + [`29fadfb0f`](https://github.com/saforem2/torchtitan/commit/29fadfb0f), see 2.6). Sunspot and Polaris rows pass bit-exact ([production/README.md](./production/README.md), [journal.md](./journal.md) 2026-12-03).
- Numerics validation for non-computation changes: identical loss with `config.debug.seed = 42` and `config.debug.deterministic = True`; compare via [`scripts/loss_compare.py`](../../../../scripts/loss_compare.py) ([../../../../.claude/CLAUDE.md](../../../../.claude/CLAUDE.md) "Validating Numerics").

---

### 4.6 Gotchas

| Gotcha | What to do | Pointer |
|---|---|---|
| Async checkpointing on XPU cascades to cluster failure at 20B 512N+ (gloo subgroup binds `bound_device_id=xpu`) | `--checkpoint.async-mode=disabled` / `CHECKPOINT_ASYNC_MODE=disabled` on Aurora/Sunspot; Polaris 20B needs `async` (sync save deadlocks) -- do not change the script default | [guides/known-issues.md](./guides/known-issues.md), [production/polaris/README.md](./production/polaris/README.md), [production/cpt/README.md](./production/cpt/README.md) |
| `keep-latest-k > 0` purges every older `step-*` on each save | keep `--checkpoint.keep-latest-k=0`; the autoretry scripts hard-error on non-zero `CKPT_KEEP_LATEST_K`. Free disk with a larger interval instead | [../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh), [journal.md](./journal.md) ~line 3294, [guides/known-bugs/concurrent-job-ckpt-collision.md](./guides/known-bugs/concurrent-job-ckpt-collision.md) |
| PBS snapshots the script at `qsub`; a fix landed later does not reach a queued job (20B const-LR fix missed `8764675`) | after a script fix, compare queued jobs' `ctime` to the fix; qdel + resubmit (keep a successor queued first) | [journal.md](./journal.md) ~line 3338, [production/dispatch-log.md](./production/dispatch-log.md) `8769730` |
| ...but the worktree is read at runtime | updating a checkout can rescue a queued job; equally, pulling can break a queued job | [../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md) |
| `qalter -v` on a queued job can change env knobs (e.g. `MULTI_NNODES_OVERRIDE`) without resubmitting | only knobs the script reads from env are reachable | [summaries/2026-08-29.md](./summaries/2026-08-29.md) |
| `initial-load-path` ignored once `checkpoint.folder` exists -> silent random-init start | seed fork dirs with a symlink, or start from an empty dir; check step-1 loss (~2.2 resumed vs ~12.9 fresh) | [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) seed-loop comment; [HANDOFF-20b-polaris-2026-08-26.md](./HANDOFF-20b-polaris-2026-08-26.md) |
| Idle watchdog (`--timeout`, 1800 s default) kills healthy silent DCP loads/saves (20B-512 at 6144 shards; 4B/10B 6144-rank loads at 3600) | raise `IDLE_TIMEOUT` for big loads; use the replica-aware load backport [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) | [guides/known-bugs/dcp-load-stall-6144-ranks.md](./guides/known-bugs/dcp-load-stall-6144-ranks.md), [journal.md](./journal.md) ~line 402 |
| 20B save segfaults at 6144 ranks ([#115](https://github.com/saforem2/torchtitan/issues/115)) | run the 20B-512 chain at 256N/GAS 2 | [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) header, [journal.md](./journal.md) 2026-11-20 |
| NaN loss keeps saving NaN checkpoints | `NAN_STOP_STEPS`; quarantine the NaN `step-*` and resume from the last clean one | [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36), [journal.md](./journal.md) 2026-11-30 |
| Walltime/kill leaves an empty or partial `step-*` | completeness = `.metadata`; move empties to a quarantine dir before resubmit | [production/polaris/README.md](./production/polaris/README.md), [journal.md](./journal.md) 2026-12-03 |
| Copied venv keeps the old console-script shebang (`bin/ezpz` runs the base python) | check `head -1 $VENV/bin/ezpz`; invoke `ezpz.cli:main` through the verified interpreter | [journal.md](./journal.md) ~line 1613 |
| `--login` missing / `-- /bin/bash wrapper.sh` | no `module`, no proxy; always `#!/bin/bash --login`, never wrap with `/bin/bash` | [journal.md](./journal.md) 2026-11-20, [../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md) |
| `set -u` in PBS scripts breaks venv activate and lmod | `set -o pipefail` only | [../.claude/CLAUDE.md](../.claude/CLAUDE.md) |
| `PBS_O_WORKDIR` = wherever you ran `qsub`; relative paths resolve under `$HOME`, job exits 0 having done nothing | `cd` into the repo before `qsub`; check `qstat -xf <job> \| grep Output_Path` | [../.agents/skills/alcf-job-preflight/SKILL.md](../.agents/skills/alcf-job-preflight/SKILL.md) |
| PBS copies the script to the mom spool; `dirname $0` is not the scripts dir | find siblings via `$PBS_O_WORKDIR` | [../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh) |
| `ezpz tar-env` skips an existing tarball, exits 0 | move it aside; verify contents | [production/polaris/README.md](./production/polaris/README.md) |
| Dead batch flags (`--training.seq-len`, `--training.local-batch-size`) on HEAD | use token-count flags; `CLI_DIALECT=legacy` only for pinned worktrees | [journal.md](./journal.md) ~line 2985, [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) |
| Blendcorpus index cache race on a new (seq, GBS, dataset) combo | prewarm ([`scripts/prewarm_blendcorpus_cache.sh`](../scripts/prewarm_blendcorpus_cache.sh)) or retry once | [guides/known-issues.md](./guides/known-issues.md), [../scripts/prewarm_blendcorpus_cache.sh](../scripts/prewarm_blendcorpus_cache.sh) |
| Data position lost on resume (old clones wrote `consumed_samples=0`; 20B-512 replayed ~89% of tokens) | use `-fixedpos` worktrees; verify `consumed_samples` in the checkpoint | [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md), [journal.md](./journal.md) 2026-11-20 |
| Dataloader state does not restore when DP degree changes | `--checkpoint.exclude-from-loading dataloader` | [journal.md](./journal.md) 2026-11-20 |
| Two concurrent jobs, same `checkpoint.folder` | distinct folders; separate worktrees per seat (auto-retry state is per workdir) | [guides/known-bugs/concurrent-job-ckpt-collision.md](./guides/known-bugs/concurrent-job-ckpt-collision.md), [`422adebb36`](https://github.com/saforem2/torchtitan/commit/422adebb36) (`SEEN_WORKDIR`) |
| HF streaming 429 at 8N+; many jobs at once | local snapshot; stagger submits (~5 min) | [guides/hf-dataset-offline-cache.md](./guides/hf-dataset-offline-cache.md), [../submit/aurora/submit-seats-20261111.sh](../submit/aurora/submit-seats-20261111.sh) |
| Signal handling: SIGTERM at walltime now checkpoints (`save_on_signal=True`) | do not wrap launches in a `timeout` that sends SIGKILL first | [guides/checkpoint-on-signal.md](./guides/checkpoint-on-signal.md) |
| Core dumps fill `$HOME` (~45 GB per rank) | `ulimit -c 0` | [../scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh) |
| `torch.compile` at 512N: 2B OOMs on GPU, 80B on CPU; compile ~7-15 min at 256N | `--compile.no-enable` when it OOMs; budget compile time | [../.claude/CLAUDE.md](../.claude/CLAUDE.md) "Optimizer Constraints at Scale" |
| 4B seat repeatedly died on CXI `cxi0` / `OFI poll failed` (node/interconnect, not numerics) | treat as node failure; resume from last `.metadata` step | [production/README.md](./production/README.md) 2026-12-03 |
| Sunspot `ur_die` at step 1 | `SYCL_UR_USE_LEVEL_ZERO_V2=1` (throughput unmeasured) | [journal.md](./journal.md) 2026-11-20 |
| Polaris failover blind (patterns missing / FQDN machine detect) | [`install_polaris_failover_patterns.sh`](../scripts/install_polaris_failover_patterns.sh) before `tar-env`; `EZPZ_MPI_LABEL=1` | [production/polaris/README.md](./production/polaris/README.md), [guides/known-bugs/polaris-failover-detect-machine-fqdn.md](./guides/known-bugs/polaris-failover-detect-machine-fqdn.md) |
| `FAILOVER STOP: walltime` label is misleading on zero-step legs | read the actual error in the console log | [production/polaris/README.md](./production/polaris/README.md) |
| Chain runs dry at walltime | keep a `+1` continuation: `qsub -W depend=afterany:<jobid> ...` | [production/polaris/README.md](./production/polaris/README.md) |


---

## 5. Running post-training: CPT, SFT, RL, and checkpoint conversion

Post-training lineage for AuroraGPT-2B, read left to right:

```
MDS 2B global_step138650 (HF) --convert_from_hf--> DCP step-0
   |                                                   |
   |                                                   +--> CPT (Grain, FaultTolerantTrainer)  -> DCP step-N --convert_to_hf--> HF
   |
   +--> SFT stage 1 (TRL SFTTrainer, tulu_math_uc_mix_full) -> checkpoint-900  (general instruct)
            +--> SFT stage 2 (gsm8k-r1cot, 3 ep)             -> checkpoint-93 = "B2" (CoT)
                     +--> GRPO+LoRA (Monarch + TorchStore + vLLM)  -> DCP step-N --merge_lora_dcp_to_hf--> HF
```

Sources: base and deliverables [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) ("Deliverables" table, "2026-07 -- B2"); CPT fork mechanism [agpt/config_registry.py](../agpt/config_registry.py) (`_agpt_2b_mds_anneal_base`); RL engine [rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py).

Three stacks, three venvs. Do not mix them (table from [run-ledger/05-infra-rl-storage.md](./run-ledger/05-infra-rl-storage.md) and [run-ledger/10-infra-readiness.md](./run-ledger/10-infra-readiness.md)):

| Stage | Trainer | Venv (Sunspot default in scripts) | Fails if swapped |
|---|---|---|---|
| CPT, Grain SFT | `torchtitan.experiments.ezpz.train` (FaultTolerantTrainer) | `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16` ([scripts/cpt_fineweb_edu_4n.sh](../scripts/cpt_fineweb_edu_4n.sh)) | `frameworks/2026.1` lacks `torch_remat` (script header) |
| TRL SFT, pretokenize | [`rl/train_sft.py`](../rl/train_sft.py) (TRL `SFTTrainer`) | `.../venvs/rl-monarch-torch214-locality-20261001` ([scripts/sft_distill_cot_4n.sh](../scripts/sft_distill_cot_4n.sh)) | CPT venv: `No module named 'trl'`; non-`locality` `rl-monarch-torch214`: UR loader mismatch ([run-ledger/10-infra-readiness.md](./run-ledger/10-infra-readiness.md)) |
| RL (GRPO) | upstream `torchtitan.rl` via [`rl/train_upstream.py`](../rl/train_upstream.py) / [`multihost_train_upstream.py`](../rl/scripts/grpo/multihost_train_upstream.py) | same `locality` venv in [scripts/rl_grpo_b2_2n.sh](../scripts/rl_grpo_b2_2n.sh); post-sync venv is `rl-monarch-torch216-sync-20261112` ([upstream-sync.md](./upstream-sync.md)) | see 5.3.1 |

Every launcher in this section prepends the venv's `libur_*`/`libsycl*`/`libumf*`/`libtcm*` to `LD_LIBRARY_PATH` via a `.cache/xpu-ld-first/<venv>` symlink farm. Keep it: a stale system oneAPI on some nodes wins otherwise ([run-ledger/10-infra-readiness.md](./run-ledger/10-infra-readiness.md); block in [scripts/cpt_fineweb_edu_4n.sh](../scripts/cpt_fineweb_edu_4n.sh)).

---

### 5.1 CPT (continued pre-training)

#### 5.1.1 Mechanism: fork a DCP, model weights only

All CPT configs fork a converted base with `initial_load_path` + `initial_load_model_only=True`: weights load, optimizer and step counter start fresh at step 0 ([agpt/config_registry.py](../agpt/config_registry.py), `_agpt_2b_mds_anneal_base`). The base is `agpt-2b-mds-gs138650/step-0`, the MDS `global_step138650` HF checkpoint converted to DCP and saved as "step-0" (inference: the `step-0` name reflects the HF->DCP conversion, not a training step; see `_MDS_ANNEAL_BASE` comment "Fork target produced by the sibling DCP-conversion job").

- Path from `$MDS_ANNEAL_BASE`, else `<repo>/outputs/checkpoints/agpt-2b-mds-gs138650/step-0` ([agpt/config_registry.py](../agpt/config_registry.py), `_MDS_ANNEAL_BASE`).
- The config raises `ValueError` at build time if `<base>/.metadata` is missing. A bad relative path otherwise becomes a silent "fresh start" from random init (loss ~12 instead of ~2) (same file, comment above `_MDS_ANNEAL_BASE`).
- olmo-mix base: `$OLMO_ANNEAL_BASE`, default `.../agpt-2b-sophiag-olmo-mix-1124-n256-gbs6144/step-92859`, COMPLEX RoPE flavor; never fork it with the `_real` (cos_sin) flavor ([agpt/config_registry.py](../agpt/config_registry.py), `_OLMO_ANNEAL_BASE`).
- Schedule shared by all MDS forks: AdamW `lr=2e-6`, `warmup_steps=20`, `decay_ratio=0.0`, `min_lr_factor=1.0` (constant LR) ([agpt/config_registry.py](../agpt/config_registry.py), `_agpt_2b_mds_mix_base`). Rationale: avoids the dolmino LR re-warm shock at 2.28e-5 ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md) Sec 1.1).

Resume vs fork: once the run folder has `step-*` dirs, the trainer resumes from the latest one (fault-tolerance restart) and ignores `initial_load_path` (inference from the "fault-tolerance restart" resume log quoted in [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-15 entry). Data position: Grain CPT checkpoints go through `GrainStreamingCheckpointManager` ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md) Sec 1.1). The `consumed_samples` / `--dataloader.resume-consumed-samples` / `BLENDCORPUS_RESUME_CONSUMED_SAMPLES` mechanism applies to BlendCorpus pretraining chains, not Grain ([journal.md](./journal.md) top entry and 2026-10-19 entry; [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md)).

#### 5.1.2 Production lane: 60/40 FineWeb-Edu / open-web-math (Sunspot 4N)

Script [scripts/cpt_fineweb_edu_4n.sh](../scripts/cpt_fineweb_edu_4n.sh), config `agpt_2b_mds_mix_owm_edu_6040`:

```bash
qsub -l select=4 -l walltime=12:00:00 -v NHOSTS_TRAIN=4,NGPU_PER_HOST=8 \
  torchtitan/experiments/ezpz/scripts/cpt_fineweb_edu_4n.sh
# overrides
qsub -l select=4 -v NHOSTS_TRAIN=4,EXTRA_ARGS="--training.steps=400 --checkpoint.interval=100" \
  torchtitan/experiments/ezpz/scripts/cpt_fineweb_edu_4n.sh
```

Facts from the script body:

- `NHOSTS_TRAIN` is required; `PPN=8` hard-coded (not 12): 2b-mds `hidden_dim=11008` must divide the sharding degree (header; also `_cot_sft_config` docstring in [agpt/config_registry.py](../agpt/config_registry.py)).
- `LBS=2 GAS=1 SEQ_LEN=8192 TP=PP=CP=1` -> GBS 64, 524,288 tok/step; `TRAIN_TOKENS=1e11` -> 190,734 steps.
- `CKPT_INTERVAL=200`, `--checkpoint.keep-latest-k=0`; validator every 100 steps, 10 steps.
- `CKPT_DIR`: local `outputs/checkpoints/agpt-2b-cpt-fineweb-edu-n4-gbs64` if it already has `step-*`, else the Tegu path. Before [`afafc7e93`](https://github.com/saforem2/torchtitan/commit/afafc7e93) it picked Tegu whenever Tegu existed, and job `12484882` resumed a stale `step-71800` instead of the `/home` chain at `step-143400` ([journal.md](./journal.md) "Sunspot CPT resumed the wrong chain"; [`afafc7e934`](https://github.com/saforem2/torchtitan/commit/afafc7e934)).
- Symlinks `outputs/checkpoints -> outputs/outputs/checkpoints` (the trainer double-nests under `outputs/`).
- Launch is `python -c 'from ezpz.cli import main; main()' launch --nproc N --nproc_per_node 8 -- python -m torchtitan.experiments.ezpz.train --module=ezpz.agpt --config=agpt_2b_mds_mix_owm_edu_6040 ...`.

Mix: `_agpt_2b_mds_mix_blend(owm_weight=0.40, edu_weight=0.60, ...)`, so **60% FineWeb-Edu / 40% open-web-math**. open-web-math streams from HF (`HuggingFaceStreamingSource`); FineWeb-Edu reads 16 local parquet shards of `/lus/tegu/projects/datasets/datasets/fineweb-edu-100BT/sample/100BT` (`HuggingFaceRandomAccessSource`); each source is `ConcatThenSplitPackingConfig` and mixed after packing so weights count tokens ([agpt/config_registry.py](../agpt/config_registry.py), `_agpt_2b_mds_mix_blend`, `agpt_2b_mds_mix_owm_edu_6040`). **Contradiction:** the script header says "60/40 owm/FineWeb-Edu" and the checkpoint folder in the config is named `agpt-2b-mds-mix-owm60-edu40`; the code and [run-ledger/01-cpt-frontier.md](./run-ledger/01-cpt-frontier.md) say 60% FWE. Trust the code.

Status: frontier `step-143200` (75.1%) on 2026-11-17, continuation `12484193` ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) top note). No later frontier is recorded in the docs I checked. Result so far: MMLU 0.302 -> 0.317 over 135k steps, inside the chance band ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md) header; band defined in [evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md)). Raw CPT checkpoints score 0/200 on GSM8K-CoT by design; CPT never trains the `\boxed{}` envelope ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-14).

#### 5.1.3 Grain 3-way anneal (olmo / FineWeb-Edu / cosmopedia)

Configs `agpt_2b_grain_cpt_anneal` (p=0) and `agpt_2b_grain_cpt_anneal_at` (p from `$GRAIN_CPT_ANNEAL_PROGRESS`, default 0.5, must be in [0,1]) ([agpt/config_registry.py](../agpt/config_registry.py)). Weights, linear in `p = step / 190734`:

```
w_olmo  = 0.70 - 0.50*p     # 0.70 -> 0.20
w_fwe   = 0.20 + 0.30*p     # 0.20 -> 0.50
w_cosmo = 0.10 + 0.20*p     # 0.10 -> 0.30
```

(`_grain_anneal_weights`, same file). Folder encodes p: `checkpoints/agpt-2b-grain-cpt-anneal-p050`. The weights are fixed per launch; advancing p means relaunching `_at` with a new env value ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md) Sec 1.2).

olmo and cosmopedia stream from frozen manifests (`hf_manifest.py`, `scripts/freeze_hf_manifest.py`): one pinned commit + file list, each rank streams `files[dp_rank::dp_world_size]`, no Hub API calls. Plain `load_dataset(streaming=True)` from 24 ranks hit the Hub 429 limit (job `12484918`) ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md) "Data sources"; [journal.md](./journal.md) 2026-11-19; [../hf_manifest.py](../hf_manifest.py), [../scripts/freeze_hf_manifest.py](../scripts/freeze_hf_manifest.py)).

Smokes (200 steps, `--checkpoint.no-enable --compile.no-enable --validator.no-enable`, `--training.num-tokens-per-train-step=196608`):

```bash
# Sunspot 2N
qsub torchtitan/experiments/ezpz/scripts/grain_cpt_anneal_smoke_2n.sh
# Aurora 2N, debug-scaling
qsub torchtitan/experiments/ezpz/scripts/grain_cpt_anneal_smoke_aurora.sh
```

([scripts/grain_cpt_anneal_smoke_2n.sh](../scripts/grain_cpt_anneal_smoke_2n.sh), [scripts/grain_cpt_anneal_smoke_aurora.sh](../scripts/grain_cpt_anneal_smoke_aurora.sh)). Both import-probe the config with `mpiexec -n 1` before launching and print `VERDICT: ok|failed`. Sunspot `12484922` / `12484924` passed (loss 12.93 -> 10.19 from random init, 13.1% MFU) ([journal.md](./journal.md) 2026-11-19). Aurora `9101512` raised the config-time `ValueError` because the configs read the base DCP and `_FINEWEB_EDU_DIR` from `/lus/tegu` ([journal.md](./journal.md) "Open: [#104](https://github.com/saforem2/torchtitan/pull/104)"). The Aurora smoke does not override `MDS_ANNEAL_BASE`; set it to a flare path before relying on it (inference from the script contents).

Full 100B anneal: not launched in the docs checked (inference: [run-ledger/13-grain-cpt-smoke.md](./run-ledger/13-grain-cpt-smoke.md) "Next steps" is still "launch full 4N 100B anneal").

#### 5.1.4 Stage-2 dolmino lane (`cpt_olmo25_dolmino75_4n.sh`)

```bash
qsub -l select=5 -v NHOSTS_TRAIN=4 torchtitan/experiments/ezpz/scripts/cpt_olmo25_dolmino75_4n.sh
# true blend needs /flare (Aurora):
qsub -A AuroraGPT -q prod -l filesystems=flare:home -l select=5 -v NHOSTS_TRAIN=4 \
  torchtitan/experiments/ezpz/scripts/cpt_olmo25_dolmino75_4n.sh
```

([scripts/cpt_olmo25_dolmino75_4n.sh](../scripts/cpt_olmo25_dolmino75_4n.sh) header). Data list [`data-lists/aurora/olmo25-dolmino75.txt`](../data-lists/aurora/olmo25-dolmino75.txt) (blendcorpus `.bin/.idx` on `/flare`), built by [utils/build_cpt_mixes.py](../utils/build_cpt_mixes.py). If the first `.bin` is missing (always on Sunspot), it falls back to `--dataloader.dataset=fineweb_edu_local`. Uses `ezpz launch --auto-retry --spare-nodes auto --timeout 1800`.

Fixed 2026-12-04 ([`25c0b8c126`](https://github.com/saforem2/torchtitan/commit/25c0b8c126)): the script header now describes what the script does.

- It runs `--config=agpt_2b_mds_mix_edu`, which forks the **MDS** gs138650 step-0 base, not step-92859. It uses AdamW at a constant 2e-6 with 20 warmup steps ([scripts/cpt_olmo25_dolmino75_4n.sh](../scripts/cpt_olmo25_dolmino75_4n.sh) header).
- The unused `BASE_CKPT` is gone. The script now exports `MDS_ANNEAL_BASE`, which the config needs at build time. `PPN` defaults to 8 (`CPT_PPN`), because 11008 % 48 != 0 for the 2b-mds flavor. GBS is 64, and checkpoints go to `checkpoints/` (the old `outputs/checkpoints/` value nested as `outputs/outputs/`).
- Do **not** fork step-92859 through `EXTRA_ARGS`. Its vocab is 256128; the 2b-mds flavor's is 256000.
- Prior dolmino CPT (re-warm LR 2.28e-5) cost HellaSwag -7.4pp and ARC-E -10.4pp at step 5960 ([run-ledger/12-cpt-grain-curriculum.md](./run-ledger/12-cpt-grain-curriculum.md) dolmino row). The Grain curriculum explicitly does not use dolmino (same section).

---

### 5.2 SFT

#### 5.2.1 What worked: two-stage B2

From [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) ("2026-07 -- B2", "Findings worth carrying"):

| Stage | Input | Data | Recipe | Output |
|---|---|---|---|---|
| 1 | `global_step138650` HF | `tulu_math_uc_mix_full` (full OpenMathInstruct-2, 53.3M packed seqs) | 1 epoch, seq 1024, 8N, GBS 6144, LR 2e-5 | `checkpoint-900` (IFEval prompt-strict 0.253) |
| 2 | `checkpoint-900-hf` | `gsm8k-r1cot` (7.4k ex) | 3 epochs, 93 steps, LR 2e-5 cosine | `checkpoint-93` = **B2**: GSM8K-CoT 0.205, format 0.985, gen_len 282 |

Rules backed by results:

- **Do not use `checkpoint-8672`** (final step of stage 1): HellaSwag 0.593 -> 0.273, ARC-E 0.694 -> 0.298. LR stayed >1e-5 for ~4000 steps. Cap full-mix SFT at O(1000) steps or lower the LR (same doc).
- Single-stage rebuilds (B3 0.05, B4a 0.02, B4b 0.065) and more stage-2 epochs (B2v2 ep3 0.09, ep6 0.105) all lost to B2 (same doc, "2026-08" and "2026-11-04").
- Stage-2 SFT on a CPT checkpoint (CPT-17000) scored 0.015: format collapse (journal 2026-11-12 in [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)).
- B2v2 exact knobs (the closest runnable stage-2 template): TRL `SFTTrainer`, FSDP `full_shard`, LR 2e-5 cosine, per-device batch 2, GAS 8, seq 2048 (GBS 384 at 2N), bf16, `dataset_num_proc=8`, `save_strategy=epoch`; script [rl/scripts/sft/agpt2b_b2v2_distill_cot_2n.sh](../rl/scripts/sft/agpt2b_b2v2_distill_cot_2n.sh) (same doc, B2v2 "Run").
- Eval gate for every CoT SFT: 4-tuple `cot_accuracy / format_hit_rate / mean_gen_len / n_unclosed` vs B2 `0.205 / 0.985 / 282 / ~0` ([run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md) header).

```bash
qsub -v CKPT=<hf-dir>,LIMIT=200 torchtitan/experiments/ezpz/scripts/eval/submit_cot_eval.sh
```

([scripts/eval/submit_cot_eval.sh](../scripts/eval/submit_cot_eval.sh): 1 tile, vLLM fp32, `frameworks/2026.1.0` + vLLM 0.26 per [run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md)).

#### 5.2.2 Path A: TRL `SFTTrainer` (`rl/train_sft.py`), what produced B2

Entry: `python -m torchtitan.experiments.ezpz.rl.train_sft` ([rl/train_sft.py](../rl/train_sft.py)). It shares bootstrap code with [`train_grpo.py`](../rl/train_grpo.py) (`_bootstrap_fsdp_env`, `_pick_chat_template`, rank-0 model prefetch + broadcast).

- `--sft_dataset`: a registered name or a mix spec `name:w,name:w` (auto-renormalized). Registered in [rl/datasets_sft.py](../rl/datasets_sft.py): `alpaca`, `b3_instruct_cot_mix`, `b4_reweight_mix`, `distill_cot_mix`, `gsm8k`, `gsm8k-r1cot`, `math_alpaca_mix`, `metamath-gsm-distill`, `metamathqa`, `OpenMathInstruct-2`, `OpenR1-Math-220k[-decontam]`, `OpenThoughts-114k[-decontam]`, `stage3-star`, `tulu_math_uc_mix`, `tulu-3-sft-mixture`, `ultrachat-200k`.
- Defaults in `train_sft.py`: `assistant_only_loss=True`, `packing=True`, `max_length=1024`, `bf16=True`, `gradient_checkpointing=True`.
- ezpz-only args: `--pretokenize_to <dir>`, `--pretokenized_dataset <dir>`, `--no_save`, `--fsdp_transformer_layer_cls_to_wrap` (default `LlamaDecoderLayer`), `--fsdp_cpu_ram_efficient_loading`, `--max_train_samples`.
- Chat template: if the tokenizer has none, `_pick_chat_template` probes for single-token `<start_of_turn>`/`<end_of_turn>` (Gemma), then `<|im_start|>` (ChatML), else plain text ([rl/train_grpo.py](../rl/train_grpo.py)). AGPT's gemma tokenizer gets the Gemma template. That template is installed at runtime, so FSDP consolidation drops it; [rl/scripts/repair_agpt_hf_artifact.py](../rl/scripts/repair_agpt_hf_artifact.py) writes it back.
- Pretokenized path: masks come from the baked-in `assistant_masks` column (flag turned off to skip TRL's "not conversational" guard), and `packing` is forced off when `seq_lengths` exists. A second TRL re-pack of 33.5M rows SIGBUS'd job `12470325` ([rl/train_sft.py](../rl/train_sft.py), comments in the pretokenized branch).

Why pretokenize: TRL re-tokenizes the whole mix at job start (93M rows took ~8.5h, killed `12470281`), and multi-rank HF arrow caches race at 2N ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-05; [scripts/sft_distill_cot_4n.sh](../scripts/sft_distill_cot_4n.sh) header).

Two-job recipe for the broad distill mix (`distill_cot_mix` = 50% OpenThoughts-114k-decontam + 50% gsm8k-r1cot, GSM8K-test decontam baked into the cached mix's recipe hash):

```bash
# Stage 1: pretokenize, 1 node, single rank
qsub torchtitan/experiments/ezpz/rl/scripts/sft/_pretokenize_distill_cot_mix_1n.sh
# gate before stage 2
ls /tegu/datasets/datasets/agpt2b-distill-cot-mix-len8192/dataset_info.json
grep -F "[decontam]" logs/pretokenize-distill-cot-mix-*/run.log

# Stage 2: train, 4N (+1 spare) default; 8N: select=9, NHOSTS_TRAIN=8
qsub torchtitan/experiments/ezpz/scripts/sft_distill_cot_4n.sh
qsub -l select=9 -v NHOSTS_TRAIN=8 torchtitan/experiments/ezpz/scripts/sft_distill_cot_4n.sh
```

([rl/scripts/sft/_pretokenize_distill_cot_mix_1n.sh](../rl/scripts/sft/_pretokenize_distill_cot_mix_1n.sh), [scripts/sft_distill_cot_4n.sh](../scripts/sft_distill_cot_4n.sh) header and body.) Details:

- Pretokenize: `train_sft --sft_dataset distill_cot_mix --pretokenize_to $OUT_DIR --max_length 8192 --dataset_num_proc $NPROC`. `NPROC` defaults to 1; larger values SIGBUS/SIGSEGV'd in the pack/decontam map. It skips `ezpz_setup_job` and calls `$VENV/bin/python` directly: MPI-wrapped `python3` segfaulted (`12483367/393/403`). `BASE_MODEL="${HOME}/global_step138650"` is hard-coded (tokenizer source) (same script).
- Result: job `12483443`, 91,481 rows -> 36,934 packed seqs at 8192, 3.4G ([journal.md](./journal.md) 2026-11-12).
- Train: base `checkpoint-900-hf` (falls back to `checkpoint-900/` sharded); `--learning_rate 2e-5 --per_device_train_batch_size 2 --gradient_accumulation_steps 8 --max_length 8192 --bf16 --fsdp full_shard --save_strategy epoch`, `NUM_EPOCHS` default 3, `HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1`, `ezpz launch --auto-retry --spare-nodes auto --timeout 1800`. GBS = NGPU x 2 x 8 (768 at 4N). Waits for `dataset_info.json` instead of rebuilding; `PRETOK_AUTO_BUILD=1` builds inline. `EXPECTED_COMMIT=<sha>` asserts HEAD and a clean tree.
- Status: wired but parked behind CPT (no exit-verified training run found) ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) "Next steps" 1).
- **Path mismatch:** scripts use `/tegu/datasets/datasets/agpt2b-distill-cot-mix-len8192`; [journal.md](./journal.md) 2026-11-12 and POST-TRAINING-2B "Next steps" write `/tegu/datasets/agpt2b-distill-cot-mix-len8192`. The script path is authoritative.

Aurora TRL SFT (older launcher, `prod`, `.venv`, model `/flare/AuroraGPT/AuroraGPT-v1/Experiments/AuroraGPT-2B/public/sophiag/hf/global_step138650`):

```bash
qsub -l select=8 -l walltime=06:00:00 -v SFT_DATASET=gsm8k,NUM_EPOCHS=3 \
  torchtitan/experiments/ezpz/scripts/submit_sft_aurora.sh
```

Knobs `SFT_DATASET MODEL_PATH NUM_EPOCHS LR PER_DEV_BSZ GAS MAX_LENGTH CKPT_DIR FAILOVER_MAX_RETRIES`; `--save_strategy=no` is hard-coded, so nothing is saved unless you edit it ([scripts/submit_sft_aurora.sh](../scripts/submit_sft_aurora.sh)).

#### 5.2.3 Path B: Grain-native SFT on the CPT trainer (`agpt/sft_data.py`)

[agpt/sft_data.py](../agpt/sft_data.py) builds Gemma-turn SFT samples (`<start_of_turn>`/`<end_of_turn>`, CoT envelope byte-identical to [`rl/datasets_sft.py`](../rl/datasets_sft.py) and the eval) as Grain streaming datasets. No TRL, no pretokenize step. Configs via `_cot_sft_config` in [agpt/config_registry.py](../agpt/config_registry.py):

| Config | Data |
|---|---|
| `agpt_2b_mds_gsm8k_r1cot_streaming` | gsm8k-r1cot |
| `agpt_2b_mds_distill_cot_streaming` | OpenThoughts + OpenR1 50/50 |
| `agpt_2b_mds_gsm8k_plus_distill_streaming` | all 3 CoT sources |
| `agpt_2b_mds_sft_mcq_template_probe_streaming` | 40% CoT / 30% tulu / 20% MCQ / 10% math |
| `agpt_debugmodel_*_streaming` | debugmodel smokes (hd=768, Sunspot-divisible) |

Defaults: LR 2e-5 constant (warmup 0), 900 steps, seq 1024, fp32 master, compile on, `num_tokens_per_train_step = 6144 * seq_len`, ckpt every 300, `keep_latest_k=0`, base = MDS154391 DCP (`initial_load_model_only`). 2b-mds needs `11008 % world_size == 0`: holds on Polaris 64/128 GPUs, never on Sunspot PPN=12 (`_cot_sft_config` docstring).

```bash
qsub torchtitan/experiments/ezpz/scripts/sft_mcq_probe_smoke_2n.sh       # Sunspot
qsub torchtitan/experiments/ezpz/scripts/sft_mcq_probe_smoke_aurora.sh   # Aurora
```

Sunspot `12484923`: 20 steps, loss 12.95 -> 8.42; row-group sharding ([#109](https://github.com/saforem2/torchtitan/pull/109), [`85de4fba0`](https://github.com/saforem2/torchtitan/commit/85de4fba0)) cut start-to-step-1 from 958 s to 66 s ([journal.md](./journal.md) 2026-11-19). The SFT config rejects `--validator.no-enable` (`12484917`, same entry). No Grain SFT run has an eval result yet (inference: none found in [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)).

#### 5.2.4 LoRA SFT

**There is no LoRA SFT path in this repo.** [`rl/train_sft.py`](../rl/train_sft.py) has no LoRA/PEFT code, and no `.py`/`.sh`/`.pbs` file under `experiments/ezpz/` matches `lora.*sft|sft.*lora` (grep, 2026-12-04). LoRA exists only for GRPO (5.3.5). If you need it, the minimal route is PEFT on the TRL path (inference; untested).

---

### 5.3 RL (GRPO) with Monarch + TorchStore + vLLM

Canonical runbook: [production/rl/monarch.md](./production/rl/monarch.md). Hub: [production/rl/README.md](./production/rl/README.md). The `rl/README.md` stub just points to the hub ([../rl/README.md](../rl/README.md)).

"torch-rl" here = upstream TitanRL at `torchtitan/rl/` (controller, trainer, generator, transport) ([../../../rl/README.md](../../../rl/README.md)). ezpz never edits it; overlays live in `experiments/ezpz/rl/`:

| File | Role |
|---|---|
| [rl/train_upstream.py](../rl/train_upstream.py) | mirror of `torchtitan.rl.train`; applies `xpu_overrides` before any rl import; swaps `MonarchActorSystem` for `EzpzMonarchActorSystem` (per-host `ZE_AFFINITY_MASK`, `PALS_*`) |
| [rl/xpu_overrides.py](../rl/xpu_overrides.py) | XPU patches: hybrid `xpu:xccl,cpu:gloo` init, Gloo group for generator DCP load, FSDP2 AVG->SUM, vLLM `PassConfig` field drop ([upstream-sync.md](./upstream-sync.md); [production/rl/trl.md](./production/rl/trl.md)) |
| [rl/monarch_compat.py](../rl/monarch_compat.py) | store-backed host-mesh rendezvous across torchmonarch 0.6 (`host_mesh_from_store`) and 0.7 (`StoreJob`) |
| [rl/renderer.py](../rl/renderer.py) | `HFTemplateTokenizerWrapper` (HF chat template under TitanRL), `ExtraStopTokensRendererConfig` |
| [rl/scripts/grpo/multihost_train_upstream.py](../rl/scripts/grpo/multihost_train_upstream.py) | multi-host entry: FileStore rendezvous -> `EzpzHostMeshController`; exactly one generator ([upstream-sync.md](./upstream-sync.md)) |
| [rl/reason_agpt/](../rl/reason_agpt/config_registry.py) | AGPT-2B GSM8K CoT GRPO+LoRA configs |
| [rl/alphabet_sort_agpt/](../rl/alphabet_sort_agpt/config_registry.py) | alphabet_sort GRPO+LoRA configs |
| [rl/xpu_trial/](../rl/xpu_trial/README.md) | Guoqiong's Aurora Qwen3-0.6B launcher port ([`run_grpo.sh`](../rl/xpu_trial/run_grpo.sh)) |

#### 5.3.1 Environment

No single blessed RL venv exists today. Use one that a recent gate passed on:

| Venv | Where | Evidence | Note |
|---|---|---|---|
| `rl-monarch-torch216-sync-20261112` (torch `2.16.0.dev20261015+xpu`, torchmonarch 0.7.0, TorchStore `xpu-all@3edc47f`, vLLM `b46907cce`, `vllm-xpu-kernels` PVC-only rebuild) | Sunspot + Aurora | [`multihost_grpo_e2e.pbs`](../rl/scripts/grpo/multihost_grpo_e2e.pbs): Sunspot `12483743`, Aurora `9089138`/`9092336`, 3 steps exit 0 ([journal.md](./journal.md) 2026-11-14; [upstream-sync.md](./upstream-sync.md)) | post-upstream-sync API |
| `rl-monarch-torch214-locality-20261001` | Sunspot | `12479177` 40/40 rollouts, exit 0 (2026-09-30) ([production/rl/monarch.md](./production/rl/monarch.md)) | repaired clone; default in [`rl_grpo_b2_2n.sh`](../scripts/rl_grpo_b2_2n.sh) |
| `rl-monarch-torch214` (no suffix) | Sunspot | -- | **broken**: 41 missing RECORD files, UR loader mismatch ([production/rl/monarch.md](./production/rl/monarch.md); [scripts/rl_grpo_b2_2n.sh](../scripts/rl_grpo_b2_2n.sh) comment). [production/rl/monarch.md](./production/rl/monarch.md) "Sunspot: validated two-host reference" still shows `V=.../rl-monarch-torch214` and forced Gloo; that snippet is stale. |
| `venvs/rl-vllm` (torch 2.12, vLLM 0.22.1, TRL 1.6.0, py3.12) | Sunspot | TRL path only, July 2026 ([production/rl/trl.md](./production/rl/trl.md)) | build: [rl/scripts/build_rl_vllm_venv.sh](../rl/scripts/build_rl_vllm_venv.sh) |
| `venvs/rl-grpo-lora` | Sunspot | July single-host Monarch | build: [rl/scripts/build_rl_grpo_lora_venv.sh](../rl/scripts/build_rl_grpo_lora_venv.sh) ([production/rl/README.md](./production/rl/README.md)) |

**Uncertain:** [`rl_grpo_b2_2n.sh`](../scripts/rl_grpo_b2_2n.sh) was ported to the post-sync RL API in [`8cad714e99`](https://github.com/saforem2/torchtitan/commit/8cad714e99) (2026-11-12) but still defaults to the torch214 venv. Upstream-sync notes the RL path broke at [`959b851a`](https://github.com/saforem2/torchtitan/commit/959b851a) and the post-sync gates ran on the torch216 venv ([upstream-sync.md](./upstream-sync.md) "Not checked"). Whether torch214 + current HEAD runs is unverified; prefer `V=<rl-monarch-torch216-sync-20261112>` (inference).

Building an XPU vLLM for PVC (needed for the torch216 stack): `vllm-xpu-kernels` 4e38707 binds Xe2-only kernels, so `_xpu_C` fails to import and vLLM reports `Device string must not be empty`. Rebuild PVC-only:

```bash
MHC_KERNELS_ENABLED=0 MQA_LOGITS_KERNELS_ENABLED=0 GDN_KERNELS_ENABLED=0 \
VLLM_XPU_ENABLE_XE2=0 VLLM_XPU_ENABLE_XE3P=0 VLLM_XPU_ENABLE_XE_DEFAULT=1 \
VLLM_XPU_AOT_DEVICES=pvc VLLM_XPU_XE2_AOT_DEVICES=pvc MAX_JOBS=96 \
python setup.py bdist_wheel
```

As a job: [rl/scripts/build_vllm_xpu_kernels_pvc.pbs](../rl/scripts/build_vllm_xpu_kernels_pvc.pbs). vLLM's warmup also needs `torchvision` (`0.30.0.dev20261007+xpu`, `--no-deps`) ([upstream-sync.md](./upstream-sync.md); [journal.md](./journal.md) 2026-11-14).

Install rules (all paths):

- Never `pip install` torch deps without `--no-deps`; it can swap in a CUDA torch ([production/rl/README.md](./production/rl/README.md) "Historical dependency snapshots").
- Remove `impi-rt`, `oneccl`, `oneccl-devel` from the venv: in-venv `libccl.so` shadows the system oneCCL ("invalid usm pointer"). Check with `ldd .../torch/lib/libtorch_xpu.so | grep ccl` ([production/rl/trl.md](./production/rl/trl.md) "Stack"; [rl/scripts/build_rl_vllm_venv.sh](../rl/scripts/build_rl_vllm_venv.sh)).
- Aurora (`prod`, formerly `next-eval`): oneAPI 2026.1.0, versioned node-local `.venv.*.tar.gz` via `ezpz yeet --src`, no base frameworks conda; run the fail-closed import preflight in [production/rl/monarch.md](./production/rl/monarch.md) ("Aurora fail-closed preflight") on every host. That preflight asserts torch `2.15.*`, which does not match the torch216 venv above; update the assert to the venv you use (inference).

Note: "frameworks/2026.1.0 + vLLM 0.26 XPU" is the **CoT eval** environment ([`submit_cot_eval.sh`](../scripts/eval/submit_cot_eval.sh)), not the RL training stack ([run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md); [production/sft/README.md](./production/sft/README.md)).

#### 5.3.2 Launch

Multi-host smoke (2 nodes, trainer host 0, vLLM generator host 1, TorchStore sync each step, AGPT-2B LoRA GSM8K, 3 steps); runs on Aurora/Sunspot (XPU) and Sirius/Polaris (CUDA):

```bash
qsub -A AuroraGPT -q debug-scaling -l filesystems=flare:home \
  -v V=/path/to/rl-venv,CKPT=/path/to/agpt2b-hf-checkpoint \
  torchtitan/experiments/ezpz/rl/scripts/grpo/multihost_grpo_e2e.pbs
```

Required `V`, `CKPT`; optional `OUT`, `STEPS` (3), `EXPECTED_COMMIT`, `RUN_UNIT_TESTS=1`, `TORCHTITAN_TORCHSTORE_TRANSPORT` (default auto on XPU, gloo on CUDA), `LAUNCH_TIMEOUT` (2400 s). After an actor dies the controller can hang until timeout; read the first traceback, not the exit code ([rl/scripts/grpo/multihost_grpo_e2e.pbs](../rl/scripts/grpo/multihost_grpo_e2e.pbs) header).

Production-shaped 2N lane on B2 (Sunspot, `select=3` = 2 + 1 spare, 6h):

```bash
qsub -v EXPECTED_COMMIT=$(git rev-parse HEAD) torchtitan/experiments/ezpz/scripts/rl_grpo_b2_2n.sh
qsub -v EXPECTED_COMMIT=<sha>,V=<venv>,GROUP_SIZE=8,LR=5e-6,NUM_STEPS=100 \
  torchtitan/experiments/ezpz/scripts/rl_grpo_b2_2n.sh
```

From [scripts/rl_grpo_b2_2n.sh](../scripts/rl_grpo_b2_2n.sh):

- Env knobs: `V`, `CKPT`, `OUT`, `GROUP_SIZE` (8, preflight asserts 8-16), `LR` (5e-6, asserts 5e-6..1e-5), `NUM_STEPS` (100), `NUM_PROMPTS_PER_STEP` (8), `CKPT_INTERVAL` (25), `TORCHSTORE_TRANSPORT` (`auto|auto_no_shm|gloo|xccl|monarch_rdma`).
- Base: `outputs/sft/agpt2b-gsm8k-r1cot-2n/checkpoint-93-hf`. If only the FSDP shards exist, it runs `accelerate merge-weights`, copies config/tokenizer from `checkpoint-900-hf`, and runs [`repair_agpt_hf_artifact.py`](../rl/scripts/repair_agpt_hf_artifact.py).
- Env: `CCL_PROCESS_LAUNCHER=none CCL_ATL_TRANSPORT=ofi FI_PROVIDER=tcp`, `CCL_KVS_IP_PORT=<head>_<29500+jobid%1000>`, offline HF, `WANDB_MODE=disabled`, FileStore at `$WT/.multihost-rl-<jobid>.store`.
- Launch: `ezpz launch -n 2 -ppn 1 --cpu-bind none --auto-retry --spare-nodes auto --timeout 1800 -- python -u .../multihost_train_upstream.py --multihost-store ... --multihost-world-size 2 --module torchtitan.experiments.ezpz.rl.reason_agpt --config rl_grpo_lora_agpt_2b_gsm8k_b2smoke --hf_assets_path=$CKPT ...` with `--async-loop.num-samples-per-prompt=$GROUP_SIZE`, `--async-loop.training-batch-builder.training-sample-builder.no-drop-zero-std-reward-groups`, `--generator.sampling.max-tokens=700`, `--trainer.optim.optimizer.lr=$LR`.
- Status: `12483252` staged 2026-11-11; no exit-verified result recorded ([run-ledger/05-infra-rl-storage.md](./run-ledger/05-infra-rl-storage.md)).
- The script uses `set -euo pipefail`, against the ezpz rule for PBS scripts (lmod and venv activate trip `-u`) ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) "Environment Setup"). It passed preflight before, but suspect it first if the job dies in `module load` (inference).

Two-host validation gate (the promotion reference):

```bash
qsub -v EXPECTED_COMMIT="$(git rev-parse HEAD)" \
  torchtitan/experiments/ezpz/rl/scripts/grpo/agpt2b_multihost_torchstore_validate.pbs
```

All 12 promotion checks are listed in [production/rl/monarch.md](./production/rl/monarch.md) "Required evidence before promotion": distinct hosts, pre/post generation, at least 3 finite updates, policy versions advancing, DCP shards, clean shutdown, exit 0.

Single host (one node, trainer + generator on tiles):

```bash
python -m torchtitan.experiments.ezpz.rl.train_upstream \
  --module torchtitan.experiments.ezpz.rl.reason_agpt \
  --config rl_grpo_lora_agpt_2b_gsm8k_easy \
  --hf_assets_path <stage-1 ckpt dir with gemma chat_template> \
  --async-loop.training-batch-builder.training-sample-builder.no-drop-zero-std-reward-groups
```

([rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py) docstring; July single-host result: job `12471049`, reward 0.16 -> 0.26, [production/rl/README.md](./production/rl/README.md)). Aurora Qwen3 trial: `qsub -l select=8 -v ARM=lora,PPN=4,NUM_STEPS=10 torchtitan/experiments/ezpz/rl/xpu_trial/run_grpo.sh`; `*_2n_ppn4_gtp4_*` hangs at Monarch mesh setup (`sig=11`) ([rl/xpu_trial/README.md](../rl/xpu_trial/README.md)).

#### 5.3.3 Transport: Gloo vs XCCL

- XPU auto policy after the locality fix: same host -> SharedMemory, cross host -> Gloo. MonarchRDMA (SIGSEGV, `12478722`/`12479170`) and XCCL (hang after flatten/cast, `12478537`/`12479171`/`12479174`) are excluded from auto and remain explicit experiments ([production/rl/monarch.md](./production/rl/monarch.md)).
- Root cause of the old forced-Gloo workaround: TorchStore compares `$HOSTNAME`, which launchers propagate from the submit shell, so a remote volume looked local (`Shared memory storage not found`). Fix: `repair_hostname_env()` in [../../../torchstore_compat.py](../../../torchstore_compat.py); probe [rl/scripts/grpo/torchstore_locality_probe.pbs](../rl/scripts/grpo/torchstore_locality_probe.pbs) ([production/rl/monarch.md](./production/rl/monarch.md)).
- Trainer collectives: hybrid `xpu:xccl,cpu:gloo`; the generator's initial DCP load needs a Gloo group (it segfaulted inside oneCCL on Aurora `9092177`) ([upstream-sync.md](./upstream-sync.md)).
- XPU weight fetch: ~73 s per sync vs 3.9 s on CUDA ([journal.md](./journal.md) 2026-11-14). Syncs now carry only LoRA adapters (upstream [#5844](https://github.com/pytorch/torchtitan/pull/5844)) ([rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py)).
- Keep the 120 s Monarch attach timeout and 30 min coordination-store timeout; use dimension-preserving host slices (`slice(i, i+1)`) or you get `KeyError: 'hosts'` ([production/rl/monarch.md](./production/rl/monarch.md) "Operational invariants").

#### 5.3.4 Tasks and rewards

Monarch/TitanRL path (current): GSM8K CoT in [rl/reason_agpt/](../rl/reason_agpt/reward.py). Model reasons in `<think></think>` and answers in `<answer>\boxed{}</answer>`. Absolute weights: `ThinkFormatReward 0.05`, `AnswerExtractableReward 0.05`, `AnswerCloseReward 0.20` (dense, `1 - |p-g|/max(1,|g|)`), `AnswerCorrectReward 0.70`; a correct rollout scores 0.80 ([rl/reason_agpt/reward.py](../rl/reason_agpt/reward.py)). Configs: `rl_grpo_lora_agpt_2b_gsm8k`, `_long`, `_easy`, `_b2long`, `_b2smoke` ([rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py)). alphabet_sort: [rl/alphabet_sort_agpt/](../rl/alphabet_sort_agpt/config_registry.py) (+ [`shaped_reward.py`](../rl/alphabet_sort_agpt/shaped_reward.py)).

TRL path (legacy): `--task <name>` from [rl/tasks/__init__.py](../rl/tasks/__init__.py): `arithmetic`, `countdown`, `multiply`, `sum_digits`, `word_sort`, `gsm8k_reason`. `multiply_shaped.py` registers a task but is untracked in git and not imported by `__init__.py`, so `--task multiply_shaped` will not resolve on a clean checkout (git status, 2026-12-04). Add a task: module + `register_task()` + import in `__init__.py` ([production/rl/README.md](./production/rl/README.md) "Tasks").

Reward lessons ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) RL section; [production/rl/grpo/ceiling-attack.md](./production/rl/grpo/ceiling-attack.md); [production/rl/plans/cot.md](./production/rl/plans/cot.md)):

- The alphabet_sort plateau (0.24-0.25) was the reward function; a componentized reward reached 0.667 re-scored on the original metric (+168%). Always re-score a shaped reward on the shared metric.
- Down-weighting format 0.2 -> 0.05 on a weak cold-start caused reward hacking (reward up, accuracy 0.16 -> 0.105). On B2 the same setup held format at 1.000.
- At ~20% solve rate with `group_size=4`, most groups are all-wrong and the advantage is 0. GRPO on B2: 0.205 -> 0.215 (noise). Next lever: LR 5e-6..1e-5 and `group_size` 8..16.
- Mechanically successful GRPO is not a quality result. Promote only on a paired held-out eval ([production/rl/monarch.md](./production/rl/monarch.md) "Post-training validation can still be wrong").

#### 5.3.5 LoRA GRPO

Every `reason_agpt` config is LoRA: `lora_rank=8`, `lora_alpha=2*rank`, targets `wqkv`, `wo`, plus `LMHeadCastConverter` (fp32 head for logprob/KL); flavor `2b-rl` (fused QKV, vocab 256000); trainer and generator DP=TP=1; trainer packs at `max_context_length=2048`; generator `gpu_memory_limit=0.70`, eager vLLM, `temperature=0.8` (`top_p<1` rejected upstream); `ChunkedLossWrapper(num_chunks=8, GRPOLoss(clip_eps=0.2))`; `warmup_steps=2` ([rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py), `_agpt_grpo_config`). LoRA rank 8 trains 884,736 of 1,986,938,880 params ([upstream-sync.md](./upstream-sync.md)). No LoRA adapter has been promoted ([production/rl/README.md](./production/rl/README.md)).

Merge an adapter for eval. [`convert_to_hf.py`](../eval/convert_to_hf.py) alone silently drops every `lora_*` key and gives you the untrained base:

```bash
qsub -v DCP=<run>/checkpoint/step-100,BASE=<base-hf>,OUT=<merged-hf-dir>,LIMIT=200 \
  torchtitan/experiments/ezpz/scripts/eval/merge_and_eval_cot_lora.sh
# or just the merge
python torchtitan/experiments/ezpz/scripts/eval/merge_lora_dcp_to_hf.py \
  --dcp <step-N> --base-hf <base-hf> --out <merged> --lora-rank 8 --lora-alpha 16.0
```

([scripts/eval/merge_lora_dcp_to_hf.py](../scripts/eval/merge_lora_dcp_to_hf.py) docstring and argparse; [scripts/eval/merge_and_eval_cot_lora.sh](../scripts/eval/merge_and_eval_cot_lora.sh).)

#### 5.3.6 Known crash causes and fixes

| Symptom | Cause | Fix | Source |
|---|---|---|---|
| agpt-2b emits gibberish in vLLM | bf16 in the vLLM path (vocab 256000 + ffn 11008 flip greedy argmax) | fp32 generation: `AGPT_RL_PRECISION = PrecisionConfig(dtype="float32", param_dtype="float32")` in [rl/model_configs.py](../rl/model_configs.py) (was `generator.model_dtype`); ~30% slower | [production/rl/history/grpo-lora-agpt2b-repro.md](./production/rl/history/grpo-lora-agpt2b-repro.md) "ROOT CAUSE FOUND 2026-07-19"; [rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py); [`8cad714e99`](https://github.com/saforem2/torchtitan/commit/8cad714e99) |
| Format reward reads 0 although `<think>` is present | vLLM renderer splits `<think>` into `reasoning_content`; scorer read `content` only | score `<think>{reasoning_content}</think>{content}`; re-score offline with [rl/scripts/score_rollouts.py](../rl/scripts/score_rollouts.py) | [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) appendix; [production/rl/monarch.md](./production/rl/monarch.md) "Inspectable rollout examples" |
| every rollout truncated, reward 0 | renderer does not infer `<end_of_turn>` | `ExtraStopTokensRendererConfig(extra_stop_token_ids=(1, 107))` | [rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py) docstring |
| no train step fires at cold start | all-zero-reward groups dropped | `--async-loop.training-batch-builder.training-sample-builder.no-drop-zero-std-reward-groups` | same; [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) XPU landmine note |
| XPU `OUT_OF_RESOURCES` on backward | FlexAttention `max_autotune` exceeds XPU registers | `disable_flex_max_autotune()` (in every `reason_agpt` config) | [production/rl/history/2026-07-19_monarch-single-host-grpo.md](./production/rl/history/2026-07-19_monarch-single-host-grpo.md) |
| `OUT_OF_RESOURCES` at step 13, oneCCL errors follow | trainer peak memory = num_generations x (prompt + completion), worse when the cold-start ckpt never emits EOS | num_gen 4, completion cap 512, `expandable_segments` ([`46f99a568c`](https://github.com/saforem2/torchtitan/commit/46f99a568c)) | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) (Stage 2 bullet) |
| TRL multi-node "desync hang" | not a desync: oneCCL `mpi` default transport SIGSEGV + FSDP AVG->SUM patch never engaged | keep TCP-KVS (no `--no-oneccl-tcp-kvs`); `patch_fsdp2_force_sum_reduction_for_xpu` | [production/rl/2026-07-06_multinode-grpo-root-cause.md](./production/rl/2026-07-06_multinode-grpo-root-cause.md); [production/rl/trl.md](./production/rl/trl.md) |
| TRL: world size not divisible | `trainer_world_size * per_device_bs % num_generations != 0` | 8 trainer ranks with `num_generations=4` on 1N | [production/rl/trl.md](./production/rl/trl.md) "Operational details" |
| `Device string must not be empty` | `vllm_xpu_kernels._xpu_C` import failed (Xe2-only symbols) | PVC-only kernels wheel (5.3.1) | [upstream-sync.md](./upstream-sync.md) |
| vLLM EngineCore fails after inheriting CCL/FI vars | launcher transport env leaks into vLLM subprocess | scrub in [`train_upstream.py`](../rl/train_upstream.py) head / committed launcher | [production/rl/monarch.md](./production/rl/monarch.md) "Failure signatures"; [rl/train_upstream.py](../rl/train_upstream.py) |

---

### 5.4 Checkpoint conversion between stages

| From -> To | Tool | Command |
|---|---|---|
| MDS (Megatron-DeepSpeed) `.pt` -> HF | [eval/mds_to_hf.py](../eval/mds_to_hf.py) | `python3 mds_to_hf.py --mds_checkpoint <ckpt>/global_step{N}/mp_rank_00_model_states.pt --output_dir <out>` (builds `LlamaConfig`, copies tokenizer, writes `model-00001-of-00001.safetensors`) |
| HF -> DCP (CPT/Grain-SFT base) | [../../../../scripts/checkpoint_conversion/convert_from_hf.py](../../../../scripts/checkpoint_conversion/convert_from_hf.py) | `python scripts/checkpoint_conversion/convert_from_hf.py <hf_dir> <dcp_out> --model_name torchtitan.experiments.ezpz.agpt --model_flavor 2b-mds` ([rl/scripts/sft/agpt2b_mds154391_hf_to_dcp_1n.pbs](../rl/scripts/sft/agpt2b_mds154391_hf_to_dcp_1n.pbs)) |
| torchtitan DCP -> HF (eval, SFT input) | [eval/convert_to_hf.py](../eval/convert_to_hf.py) | below |
| TRL FSDP `checkpoint-N/pytorch_model_fsdp_0` -> HF | [rl/scripts/consolidate_sft_ckpt.sh](../rl/scripts/consolidate_sft_ckpt.sh) | `bash .../consolidate_sft_ckpt.sh <checkpoint-N> <orig-hf-dir>` (`accelerate merge-weights` + [`repair_agpt_hf_artifact.py`](../rl/scripts/repair_agpt_hf_artifact.py)) |
| RL LoRA DCP -> merged HF | [scripts/eval/merge_lora_dcp_to_hf.py](../scripts/eval/merge_lora_dcp_to_hf.py) | 5.3.5 |
| MoE DCP -> HF (remote code) | [`scripts/eval/convert_and_eval.sh`](../scripts/eval/convert_and_eval.sh) | [guides/agpt-moe-hf-eval.md](./guides/agpt-moe-hf-eval.md) (needs explicit `--tokenizer-dir`) |

DCP -> HF, as the CPT batch job runs it ([scripts/eval/hf_batch_convert_cpt_fwe.sh](../scripts/eval/hf_batch_convert_cpt_fwe.sh); ledger [run-ledger/02-hf-conversion.md](./run-ledger/02-hf-conversion.md)):

```bash
python -m torchtitan.experiments.ezpz.eval.convert_to_hf "$DCP" "$HF" \
  --model_name experiments.ezpz.agpt --model_flavor 2b-mds --export_dtype bfloat16
cp torchtitan/experiments/ezpz/eval/configs/agpt_2b_mds_config.json "$HF/config.json"
cp assets/hf/gemma-7b/tokenizer.* "$HF/"
```

- `--model_flavor` is **required** with no default: it selects the RoPE convention, and a wrong value exports a checkpoint that loads cleanly and generates gibberish. For pretrain chains, resolve with [scripts/eval/rope_flavor_for_step.py](../scripts/eval/rope_flavor_for_step.py) `--chain <k> --step <N>` ([eval/convert_to_hf.py](../eval/convert_to_hf.py) argparse). The ezpz [`.claude/CLAUDE.md`](../.claude/CLAUDE.md) still says `--model_flavor 2b`; that predates the change.
- `--hf_assets_path` defaults to `./assets/hf/gemma-7b`; `--export_dtype` is `float16|bfloat16|float32` (default bf16); `--hf_config_path` is optional ([eval/convert_to_hf.py](../eval/convert_to_hf.py)).
- Writes are staged under a lock and published atomically with an `ezpz_export.json` manifest; the batch loop skips steps that have it ([eval/hf_export.py](../eval/hf_export.py); [scripts/eval/hf_batch_convert_cpt_fwe.sh](../scripts/eval/hf_batch_convert_cpt_fwe.sh)).
- `config.json` per family: [`eval/configs/agpt_2b_config.json`](../eval/configs/agpt_2b_config.json), [`agpt_2b_mds_config.json`](../eval/configs/agpt_2b_mds_config.json), [`agpt_20b_config.json`](../eval/configs/agpt_20b_config.json). Or derive one from the weights with `python eval/write_hf_config.py <hf_dir> --expect hidden_size=...,num_hidden_layers=...` (aborts on mismatch; `--head-dim 128`, `--rope-theta 500000` defaults) ([eval/write_hf_config.py](../eval/write_hf_config.py)).
- Tokenizer: an export with no `tokenizer.*` is unusable (step 72800 was "blocked (no tokenizer)"); the batch job copies from `assets/hf/gemma-7b` ([run-ledger/02-hf-conversion.md](./run-ledger/02-hf-conversion.md)). Vocab differs by lineage: MDS / `2b-mds` / `2b-rl` = 256000, olmo-mix production 2B = 256128 ([agpt/config_registry.py](../agpt/config_registry.py) `_OLMO_ANNEAL_BASE` comment; [rl/reason_agpt/config_registry.py](../rl/reason_agpt/config_registry.py)).
- `output.weight` vs `lm_head.weight`: every production 2B/20B checkpoint on disk spells the head `output.weight`; current code expects `lm_head.weight`. Resume failed on all 3,072 ranks with `Missing key in checkpoint state_dict: lm_head.weight`. Fixed in [`e1320edf9d`](https://github.com/saforem2/torchtitan/commit/e1320edf9d) via [../ckpt_key_compat.py](../ckpt_key_compat.py), composed with the earlier qkv_linear rename shim ([production/dispatch-log.md](./production/dispatch-log.md); [journal.md](./journal.md) 2026-08-17). The log labelled it `exit 127`; the real error is thousands of rank-lines deep.
- TRL SFT checkpoints are sharded; the `-hf` export of `checkpoint-900` is gone from disk (sharded `checkpoint-900/`, 96 `.distcp`, intact). Re-run [`consolidate_sft_ckpt.sh`](../rl/scripts/consolidate_sft_ckpt.sh) before pointing anything at `checkpoint-900-hf` ([production/sft/README.md](./production/sft/README.md); [production/rl/README.md](./production/rl/README.md)). Consolidation drops the runtime chat template; `repair_agpt_hf_artifact.py` restores it ([rl/scripts/repair_agpt_hf_artifact.py](../rl/scripts/repair_agpt_hf_artifact.py)).
- Eval of the HF export: `lm_eval` needs bare `frameworks/2025.3.1` (user venv transformers 5.6.2 breaks the HF backend) and `HF_HUB_ENABLE_HF_TRANSFER=0` ([../.claude/CLAUDE.md](../.claude/CLAUDE.md) "Evaluation Pipeline"). MMLU via vLLM OOMs on Sunspot (`compute_topk_scores`, 63G); run it on Aurora ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) 2026-11-14).

---

### 5.5 Post-training gotchas

1. **Silent random init.** A missing or relative `initial_load_path` loads nothing and trains from scratch. The MDS/olmo forks check `.metadata` at config time; your own configs must do the same. Check step-1 loss: ~2 means the fork loaded, ~12 means random init ([agpt/config_registry.py](../agpt/config_registry.py) `_MDS_ANNEAL_BASE` comment).
2. **Wrong chain on resume.** Two checkpoint roots (Tegu vs `/home`, `outputs/` vs `outputs/outputs/`) made a CPT job resume 70k steps back. Print `CKPT_DIR` and its latest `step-*` before training, as [`cpt_fineweb_edu_4n.sh`](../scripts/cpt_fineweb_edu_4n.sh) does ([journal.md](./journal.md) "Sunspot CPT resumed the wrong chain").
3. **RoPE flavor.** Complex-trained bases (production 2B) forked or exported with a `_real` (cos_sin) flavor are silently corrupted ([agpt/config_registry.py](../agpt/config_registry.py) `_OLMO_ANNEAL_BASE` comment; [eval/convert_to_hf.py](../eval/convert_to_hf.py)).
4. **[`#4121`](https://github.com/pytorch/torchtitan/pull/4121) token count.** Changing seq len after `agpt()` built the config does not update `num_tokens_per_microbatch_per_dp_rank`; recompute explicitly ([agpt/config_registry.py](../agpt/config_registry.py) `_agpt_2b_olmo_anneal_base`).
5. **2b-mds divisibility.** `hidden_dim=11008` with Sunspot PPN=12 never divides; use PPN=8 (CPT) or debugmodel smokes (Grain SFT) ([scripts/cpt_fineweb_edu_4n.sh](../scripts/cpt_fineweb_edu_4n.sh); [agpt/config_registry.py](../agpt/config_registry.py) `_cot_sft_config`).
6. **HF Hub 429.** 24+ ranks streaming a large repo exhaust 1000 req/5 min. Use frozen manifests (CPT/Grain SFT) or pretokenize plus `HF_DATASETS_OFFLINE=1` (TRL) ([journal.md](./journal.md) 2026-11-19). aiohttp needs `trust_env=True` behind the ALCF proxy (same entry).
7. **TRL tokenization on rank 0** can exceed the ~15 min oneCCL barrier ceiling; raise `dataset_num_proc` within memory limits (16 OOMed in `map`; 8 works for training) or pretokenize ([rl/train_sft.py](../rl/train_sft.py) `dataset_num_proc` comment; [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) B2v2 env fixes).
8. **`ezpz_get_job_env` clobbers `VIRTUAL_ENV`** to a stale venv without `trl`. Pin `VENV`, put `$VENV/bin` first, assert `command -v python`, and import-probe `trl` ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) B2v2 env fixes; [scripts/sft_distill_cot_4n.sh](../scripts/sft_distill_cot_4n.sh)).
9. **Healthy training metrics do not mean a better model.** B2v2 loss 0.8069 / acc 0.82 halved eval accuracy; GRPO reward rose while accuracy fell. Gate on the 4-tuple CoT eval and paired held-out sets ([production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md)).
10. **fp32 everywhere vLLM touches AGPT** (RL generation and CoT eval); bf16 gives gibberish ([run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md); 5.3.6).
11. **2B-256N SFT is blocked** by a deterministic 32N oneCCL GPU fault (2N fine; jobs `12470254/258/262`); stage-1 full mix ran at 8N because 32N page-faulted ([production/sft/README.md](./production/sft/README.md)).
12. **Stale doc snippets.** [production/rl/monarch.md](./production/rl/monarch.md) "Sunspot: validated two-host reference" lists the broken `rl-monarch-torch214` venv and forced Gloo; [production/rl/trl.md](./production/rl/trl.md) environment is torch 2.12 / oneAPI 2025.3. Copy env setup from the committed launchers, not from prose.


---

## 6. Evals

> Snapshot 2026-12-04. All paths are relative to `torchtitan/experiments/ezpz/docs/`.
> Code paths are `../eval/...` and `../scripts/eval/...`. The latest production
> numbers come from the journal head (commits [`b19061253a`](https://github.com/saforem2/torchtitan/commit/b19061253a), [`08579c558c`](https://github.com/saforem2/torchtitan/commit/08579c558c),
> [`77a7ead990`](https://github.com/saforem2/torchtitan/commit/77a7ead990), [`9b08e85a0a`](https://github.com/saforem2/torchtitan/commit/9b08e85a0a)); per-model eval READMEs are stale past their
> "Last updated" banners. Inferences are marked "(inference)".

### 6.0 TL;DR

- Base-model "thermometer" = 7 lm-eval loglikelihood tasks, 0-shot (HellaSwag, ARC-E, ARC-C, Winogrande, PIQA, OpenBookQA, BoolQ). "Modern block" = MMLU 5-shot, GSM8K 5-shot, ARC-C 25-shot ([evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md)).
- **MMLU is uninformative for every AuroraGPT base**: always-answering-D scores **0.2689**, and that beats all 12 measured 2B-family configs (0.2413-0.2655). Don't gate on MMLU ([evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md)).
- **20B MMLU-5 runs on Aurora at batch 1** (fixed 2026-12-05). lm-eval's first batch is the 8 longest 5-shot contexts, and at batch 8 that needs ~73 GiB on a 64 GB tile. All 20 checkpoints score 0.246-0.281, at the always-D baseline ([evals/2026-12-04-20b-mmlu-aurora-oom.md](./evals/2026-12-04-20b-mmlu-aurora-oom.md); [chart](./evals/agpt/20b/figures/mmlu5_letter.svg)).
- Best base numbers to date: 20B-256 fixedpos step 23,600 HellaSwag **0.708**, ARC-C **0.481**, ARC-E **0.722** ([journal.md](./journal.md) 2026-12-03).
- GSM8K is near the floor on every base (0.01-0.04 strict). CoT-format GSM8K only works after SFT: B2 `checkpoint-93` is **0.205**, with format rate 0.985 ([run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md)).
- Every 20B eval before the 2026-08 re-eval that falls past the RoPE switch (20B-512 >= step 4,401, 20B-256 >= step 3,101) is **corrupted low**. Always pass the correct `--model_flavor` ([guides/known-bugs/rope-flavor-mismatch.md](./guides/known-bugs/rope-flavor-mismatch.md)).

---

### 6.1 Status and results by checkpoint lineage

Metric conventions: HellaSwag/ARC-C/PIQA/OBQA use `acc_norm,none`, and ARC-E/Winogrande/BoolQ use `acc,none` ([evals/agpt/2b/README.md](./evals/agpt/2b/README.md) "canonical table"). Some newer journal and backfill entries report ARC-E as `acc_norm`. Check the column label before comparing.

#### 6.1.1 Pretraining chains (base models)

| Checkpoint lineage | Steps evaluated | Tasks run | Headline (last evaluated step) | Source |
|---|---|---|---|---|
| **2B 256N** (`n256-gbs6144`, COMPLETE step 92,859 = 4.674T) | 200-2,000; 14k-25.1k; 36k-92,859 (gaps 2.2k-13.8k, 25.2k-35.9k: DCP destroyed by `CKPT_KEEP_LATEST_K=10`) | 7-task; MMLU at ~8 steps + GSM8K (no shot metadata) | HS 0.5610, ARC-E 0.6511, ARC-C 0.3362, Wino 0.5430, PIQA 0.7329, OBQA 0.3380, BoolQ 0.5728 | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md), [`./evals/agpt/2b/figures/eval_overview.svg`](./evals/agpt/2b/figures/eval_overview.svg) |
| **2B 512N** (`n512-gbs12288`, COMPLETE step 46,429 = 4.674T) | 1k-16k, 21k-30k in the canonical 7-task table; terminus step 46,429 scored separately (ropefix) | 7-task; MMLU at ~14 steps; MMLU-5 at 46,429 | 7-task @30k: HS 0.5319, ARC-E 0.6406, ARC-C 0.2995. MMLU @46,429 = **0.2579** (group key, +/-0.0037) | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md); [evals/mmlu-letter-prior-at-chance.md](./evals/mmlu-letter-prior-at-chance.md); results path in header comment of [eval-2b-v2.sh](../scripts/eval/eval-2b-v2.sh) |
| **2B `REAL` fixedpos** (512N const-LR fork, COMPLETE step 46,429 = 4.674T, loss 2.682) | 41,000-46,429 (8 steps), jobs `9156526` (41k-45.9k) and `9176241` (46k, 46,429; 43k rerun), done 2026-12-06 | 7-task + ARC-C-25 + MMLU-5 + GSM8K-5 @45,900 and @46,429 | @46,429: HS 0.5499, ARC-C-25 0.3669, ARC-E 0.6439 (acc_norm 0.5833), Wino 0.5485, PIQA 0.7242, OBQA 0.3320, BoolQ 0.5465; MMLU-5 0.2537; GSM8K strict 0.0030 / flex 0.0121. Canonical 2B-512 @46,429, same job and harness: HS 0.5395, ARC-C-25 0.3558, ARC-E 0.6511, Wino 0.5185, MMLU-5 0.2515, GSM8K 0.0053 / 0.0114. No gap reaches 2.5 paired stderr: the constant LR ties the decayed chain. MMLU at 43,000 = 0.2424 (backfilled 2026-12-04, job unrecorded; rerun 0.2428) | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md#2b-512-constant-lr-fork-vs-canonical-chain-step-46429); [journal.md](./journal.md) 2026-12-06 |
| **2B 512N LR=3.22e-5 fork** | none | -- | Reached only step 200, 0 ckpts on disk. sqrt(2)-LR question **unanswered** | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md) "OUTCOME 2026-08-31" |
| **2B-MDS reference** (Megatron-DeepSpeed SophiaG, ~7.77T) | global_step 5k-140k (28 steps x 3 replicates) | 4-task | step 140k: HS 0.5924, ARC-E 0.6658, ARC-C 0.3712, Wino 0.5806. Peaks: ARC-E 0.6985 @120k, ARC-C 0.3914 @115k | [evals/agpt/2b-mds/README.md](./evals/agpt/2b-mds/README.md), [`./evals/agpt/2b-mds/figures/eval_2b-mds.png`](./evals/agpt/2b-mds/figures/eval_2b-mds.png) |
| MDS endpoints (eval-matrix) | dolmino 7.06T; stage3-mix 154,391; stage3 math/code 154,391 | MMLU-5 MCF, HS, ARC-E, GSM8K | MMLU 0.2413 / 0.2463 / 0.2591; HS 0.49 / 0.587 / 0.42; GSM8K -- / 0.0167 / 0.0303 | [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) section 1 |
| **4B v2 512N** (head step 43,500) | 5k-35k (7 steps), job `9156527` DONE | 7-task + MMLU-5 + GSM8K-5 @35k | @35k: HS 0.661, ARC-C 0.445, ARC-E 0.679, Wino 0.643, PIQA 0.760, OBQA 0.388. MMLU-5 0.2594/0.2484/0.2460/0.2522/0.2531/**0.2745**/0.2522. GSM8K strict 0.0258 / flex 0.0311 | [journal.md](./journal.md) 2026-12-03 (corrected in [`9b08e85a0a`](https://github.com/saforem2/torchtitan/commit/9b08e85a0a)) |
| **10B v2 512N** (head step 27,100) | 5k-25k (5 steps), job `9156528` DONE | 7-task + MMLU-5 + GSM8K-5 @25k | @25k: HS 0.686, ARC-C 0.488, ARC-E 0.724, Wino 0.653, PIQA 0.784, OBQA 0.394. MMLU-5 0.268/0.258/0.248/0.254/0.254. GSM8K strict 0.0265 / flex 0.0425 | [journal.md](./journal.md) 2026-12-03 |
| **20B 512N** sync -> const-LR (`constlr-from9000`) | 100-~11,100 (historic), re-eval sweep of post-switch steps; tail 10,900 (`8846649`), 11,100 (`8880564`) | 7-task + ARC-C-25; MMLU-5 ladder 6,550-7,600 (14 ckpts); GSM8K-5 at 2 ckpts | @11,100: HS 0.6875, ARC-E 0.7050 (acc), ARC-C-25 0.4437, Wino 0.5983, PIQA 0.7682, OBQA 0.3740, BoolQ 0.6303. MMLU-5 0.2655 (0.71T) | [evals/agpt/20b/README.md](./evals/agpt/20b/README.md) "Production-tail backfills"; [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) coverage audit; [evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md) |
| **20B-512 fixedpos** (head step 12,000) | 11,000-12,000 (6 steps), job `9156529` DONE 2026-12-04 | 7-task + GSM8K-5 @12k; MMLU-5 @11,000-12,000: 0.2785/0.2744/0.2772/0.2709/0.2745/0.2631 (batch 1, `9160804`) | @12k: HS 0.691, ARC-C 0.463, ARC-E 0.710, PIQA 0.779, OBQA 0.380, BoolQ 0.655; GSM8K strict 0.0220 / flex 0.0235 | [journal.md](./journal.md) 2026-12-03; [`9b08e85a0a`](https://github.com/saforem2/torchtitan/commit/9b08e85a0a) |
| **20B 256N** (`gbs6144`) | 100-~17,500 historic; tail 16,000 (`8846651`), 17,500 (`8880658`) | 7-task + ARC-C-25; MMLU-5 ladder 6,900-8,300 (15 ckpts); GSM8K-5 at 2 ckpts | @17,500: HS 0.6786, ARC-C-25 0.4505, Wino 0.5699, PIQA 0.7671, BoolQ 0.6199. MMLU-5 0.2599 (0.39T) | [evals/agpt/20b/README.md](./evals/agpt/20b/README.md); [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) |
| **20B-256 fixedpos** (head step 24,300) | 21,200-24,300 (7-task, `9156530`) | 7-task; GSM8K-5 only at final step; MMLU-5 @21,200-24,300: 0.2661-0.2762 (9 steps, `9160805`, `9171222`) | @23,600: HS 0.708, ARC-C 0.481, ARC-E 0.722, Wino 0.635, PIQA 0.787, OBQA 0.410, BoolQ 0.655 | [journal.md](./journal.md) 2026-12-03 |
| **20B fork from step-3000** (256N fixedpos, head step 4,000) | 3,200, 3,400 done; job `9157499` | 7-task; MMLU-5 @3,200-4,000: 0.2460/0.2727/0.2668/0.2682/0.2700 (peer job `9163158`) | @3,400: HS 0.578, ARC-C 0.373, ARC-E 0.631, Wino 0.553, PIQA 0.739, OBQA 0.338, BoolQ 0.525 | [journal.md](./journal.md) 2026-12-03 |
| **Polaris 20B** dolma (`n128-gbs1024`, Llama2-tokenized data) | 100, 500, 1k, 1.5k, 2k, 2.4k (job `7274538`); chain was at 6,800 | 7-task, vLLM TP=4, **Llama2 tokenizer** | @2,400: ARC-E 0.487, HS 0.397, PIQA 0.665, BoolQ 0.564; ARC-C/OBQA/Wino near chance | [production/polaris/README.md](./production/polaris/README.md) "Evaluation"; [`./production/polaris/figures/evals_20b_polaris_128n_llama2tok.png`](./production/polaris/figures/evals_20b_polaris_128n_llama2tok.png) |
| Polaris evals `7910536` / `7910537` | -- | -- | Still queued (preemptable) as of 2026-12-03 | [journal.md](./journal.md) 2026-12-03 |
| AGPT MoE (12B total / 2B active) | per guide | via HF backend | -- | [guides/agpt-moe-hf-eval.md](./guides/agpt-moe-hf-eval.md); `--model 12b2a` in [convert_and_eval.sh](../scripts/eval/convert_and_eval.sh) |

Cross-chain overlay (HS, ARC-E, ARC-C, Wino vs tokens; 2B-MDS, 2B-256, 2B-512, 20B-256, 20B-512): [`./evals/figures/all_production_evals.svg`](./evals/figures/all_production_evals.svg), generated by [eval/plot_evals_combined.py](../eval/plot_evals_combined.py) ([evals/README.md](./evals/README.md)). Per-model overviews are [`./evals/agpt/2b/figures/eval_overview.svg`](./evals/agpt/2b/figures/eval_overview.svg) and [`./evals/agpt/20b/figures/eval_overview.svg`](./evals/agpt/20b/figures/eval_overview.svg).

Key comparative findings (with caveats):

| Claim | Status | Source |
|---|---|---|
| 2B-256 plateaued from ~step 36k (~2T tok) to 92,859: HS 0.5595->0.5610 over the last ~635B tok | Holds | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md) "Saturation note" |
| 2B-256 beats 2B-512 by 3-8pp at matched tokens and ties it at matched steps (large-batch under-training) | Holds (early steps only) | same, "v1 256N vs v1 512N" |
| 2B-256 final vs MDS: HS -3.1pp, ARC-C -3.4pp, Wino -3.7pp | Holds | same, "v1 256N vs MDS reference ceiling" |
| 2B-256 ARC-E dip to ~0.59 at steps 74.4k-86.2k | **Harness artifact** (older batch); RESOLVED 2026-07-01 | same, "ARC-Easy caveat RESOLVED" |
| "20B-512 @ step 6,050 matches 2B at ~2T tokens" / "20B beats 2B per token" | **Confounded**: made on RoPE-corrupted exports; re-eval done (72/72) but comparison **not re-derived** | [evals/README.md](./evals/README.md) "RoPE note" |
| 20B step-4,400 beats 2B step-69,900 on every task (HS +7.8pp) | Clean (pre-switch) | [evals/agpt/20b/README.md](./evals/agpt/20b/README.md) "Headline finding" |
| Apparent 20B post-4,400 ARC-C decay | **Artifact** of the RoPE permute; corrected 20B-256 ARC-C goes 0.3635->0.3857 (4k->5.8k) | same, CAUTION block; [experiments/agpt/aurora/20260816-arc-c-decay-vs-rope-permute.md](./experiments/agpt/aurora/20260816-arc-c-decay-vs-rope-permute.md) |
| dolmino stage-2 cost: HS -7.4pp (0.560->0.486), ARC-E -10.4pp | Measured at job `8647850` | [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) section 2 |

#### 6.1.2 CPT / SFT / RL checkpoints (2B, Sunspot)

| Checkpoint | Tasks | Headline | Source |
|---|---|---|---|
| CPT-FWE 60/40 OWM/FW-Edu ladder (`agpt-2b-cpt-fineweb-edu-n4-gbs64`), steps 1k -> 136,800 | HS/ARC-E/PIQA 0-shot; MMLU-5; GSM8K-CoT | HS 0.5659->0.5808, ARC-E 0.7020->0.6982, PIQA 0.7378->0.7312 (flat, no dolmino-style bleed). MMLU 0.2532->**0.2702** (+0.017). CoT **0.0/0.0** at all 6 probes (1k-136,800), 200/200 unclosed | [run-ledger/13-eval-harness-closeout.md](./run-ledger/13-eval-harness-closeout.md) |
| SFT stage-1 `checkpoint-900-hf` (tulu-math-uc-mix on MDS gs138650) | IFEval, HS | IFEval 0.179->0.253; HS 0.592 vs base 0.593 | [run-ledger/04-sft-broad-distill.md](./run-ledger/04-sft-broad-distill.md); [run-ledger/08-sft-broad-distill-unpark.md](./run-ledger/08-sft-broad-distill-unpark.md) |
| **B2 = `checkpoint-93`** (stage-2 gsm8k-r1cot on ckpt-900) | GSM8K-CoT N=200 | **acc 0.205, format 0.985, gen_len 282, ~0 unclosed**. Only SFT recipe that worked | [run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md); [production/POST-TRAINING-2B.md](./production/POST-TRAINING-2B.md) |
| B2v2 ep3 / ep6 | GSM8K-CoT | 0.09 / 0.105 (format 0.86 / 0.91): more epochs hurt | [run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md) |
| B3 / B4a / B4b | GSM8K-CoT | 0.05 / 0.02 (format 0.26, 133 unclosed) / 0.065 | same |
| cpt34k-gsm8k-3ep / cpt34k-distill-broad-4N | GSM8K-CoT | 0.025 (fmt 0.505) / 0.000 | same |
| RL GRPO on B2 (`12479177`, 40/40 Exit 0) | GSM8K-CoT | 0.205 -> 0.215 (flat; gs=4 gives ~41% dead groups) | [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) section 2 |

#### 6.1.3 Midtrain pilot (2026-12): does 2% reasoning data help at 4B?

Not a production lineage; a matched controlled fork of the 4B v2 step-56100 checkpoint. Two arms from one seed, 40 matched updates each, 1.007B tokens, control = 0% reasoning / treatment = 2% reasoning. Three pairs run to completion: pilot, replication (permuted packed-corpus order `olmo-mix-dp6144-shuf0.txt`, same seed), and seedrun (second permutation `olmo-mix-dp6144-shuf1.txt`). Full evidence, validator and contract: [midtrain-pilot/](./midtrain-pilot/) (PR [#136](https://github.com/saforem2/torchtitan/pull/136), merged); journal entries 2026-12-12, 2026-12-16. Evals: pilot (pilot eval 2026-12-09/10), replication (`9187349` train → `9194136` eval, 2026-12-12), seedrun (`9202857` train → `9204189` eval, finished 2026-12-16, exit 0, wall 10:55).

| metric | pilot T-C | replication T-C | seedrun T-C | Bonferroni |
|---|---|---|---|---|
| gsm8k strict EM | +0.0159 [+0.006, +0.026] | +0.0235 [+0.010, +0.037] | +0.0129 [+0.000, +0.026] (p=0.046) | pilot (borderline) + replication (3/3 sign-consistent) |
| MMLU | +0.0155 [+0.008, +0.023] | +0.0074 [-0.001, +0.016] | -0.0024 [-0.011, +0.006] | pilot only |
| ARC-Easy acc / acc_norm | -0.098 / -0.155 | -0.078 / -0.144 | -0.064 / -0.085 | **all three** (regression, not capability loss) |
| PIQA acc / acc_norm | -0.011 / -0.016 | -0.029 / -0.033 | -0.027 / -0.028 | replication + seedrun |
| BoolQ | -0.0324 | -0.0260 | +0.0067 (n.s.) | pilot + replication only (does NOT replicate) |
| HellaSwag | +0.001 | +0.001 | -0.000 | neither |

Holdout NLL gap (treatment - control): -0.410 / -0.467 / -0.478 (in-domain for the folded holdout panel). Base-panel NLL moved -0.014 / -0.005 / +0.003 -- treat absolute anchors cautiously. n=1 seed per arm, paired-normal CIs, no multiplicity correction in the headline. **Do not read as "reasoning data helps generally":** the only effect that survives Bonferroni in all three runs is the ARC-Easy regression (miscalibration, not lost capability). gsm8k strict is positive three times out of three and clears correction twice (pilot borderline); BoolQ, which survived the first two runs, flipped in the third; MMLU never survived. Nothing here is a production gate.

#### 6.1.4 Eval matrix and checkpoint inventory (2026-11-16)

- Plan + measured baseline: [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md). Target: one table of `{MDS stages | TT-256N | TT-512N | CPT-FWE ladder}` x `{MMLU MCF/CF/max | HS/ARC-E/PIQA/ARC-C | GSM8K-CoT pre/post-SFT}` plus per-experiment deltas.
- Inventory: [evals/eval-matrix/checkpoints-inventory-2026-11-16.csv](./evals/eval-matrix/checkpoints-inventory-2026-11-16.csv) has 27 rows covering the CPT-FWE P0-P3 ladder (1k..190,734), dense HF sets (HOME 9, Tegu 70 at 74.4k-88k), MDS stages (gs137650, gs138650, stage3-mix 154,391), TT-256N 92,859, TT-512N 46,429 (path "UNKNOWN pending Aurora verify"), SFT dirs, and the RL run.
- Results schema: [evals/eval-matrix/eval-matrix-schema-2026-11-16.csv](./evals/eval-matrix/eval-matrix-schema-2026-11-16.csv) (columns `MMLU_MCF, MMLU_CF, MMLU_max, HS_acc_norm, ARC_E_acc, PIQA_acc_norm, ARC_C_acc_norm, GSM8K_pre, GSM8K_post, format_hit_rate, mean_gen_len, n_unclosed, delta_*`, `source_job`, `verified`).
- Filler: [scripts/eval/aggregate_eval_matrix.py](../scripts/eval/aggregate_eval_matrix.py) writes `eval-matrix-results-2026-11-16.csv`. It had a bug that read `acc` instead of `acc,none` and copied one checkpoint's scores into every row, fixed in [`373b092b13`](https://github.com/saforem2/torchtitan/commit/373b092b13) ([journal.md](./journal.md), [#99](https://github.com/saforem2/torchtitan/pull/99) review notes).
- **No `eval-matrix-results-*.csv` is committed**. The populated matrix doesn't exist in-repo yet (inference, from `ls evals/eval-matrix/`).

---

### 6.2 Which evals exist, and where they've been run

#### 6.2.1 Eval catalogue

| Eval | lm-eval task / tool | Shots | Metric | Driver | Notes |
|---|---|---|---|---|---|
| HellaSwag | `hellaswag` | 0 | `acc_norm` | all drivers | Thermometer |
| ARC-Easy | `arc_easy` | 0 | `acc` (some docs `acc_norm`) | all | |
| ARC-Challenge | `arc_challenge` | 0 (legacy dashboard) and **25** (modern) | `acc_norm` | `SHOTS_SPEC` | Stored as `arc_challenge@25shot` vs `@0shot` |
| Winogrande | `winogrande` | 0 | `acc` | | random = 0.50 |
| PIQA / OBQA / BoolQ | `piqa`, `openbookqa`, `boolq` | 0 | `acc_norm` / `acc_norm` / `acc` | | Added 2026-06-09 |
| MMLU | `mmlu` (+ `mmlu_continuation` for CF) | **5** | `acc,none` group key | `SHOTS_SPEC`, [eval_cpt_fwe_mmlu_aurora.sh](../scripts/eval/eval_cpt_fwe_mmlu_aurora.sh) | ~56k requests/step; needs a 48h walltime on Aurora |
| GSM8K | `gsm8k` | 5 (pinned by the task YAML) | `exact_match,strict-match` / `flexible-extract` | | Endpoint-only |
| GSM8K-CoT (post-SFT) | [eval_cot_gsm8k.py](../scripts/eval/eval_cot_gsm8k.py) (vLLM, not lm-eval) | Gemma chat envelope | `cot_accuracy`, `format_hit_rate`, `mean_gen_len`, `n_unclosed` | [submit_cot_eval.sh](../scripts/eval/submit_cot_eval.sh) | N=200, SE ~0.028 |
| IFEval | `ifeval` | -- | -- | ad hoc | **Don't run on base** (~0) ([evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) Tier C) |
| Held-out math val loss | [held_out_math_valloss.py](../scripts/eval/held_out_math_valloss.py) + [build_math_holdout.py](../scripts/eval/build_math_holdout.py) | -- | token NLL | anneal A/B | Holdout jsonl is gitignored; only [`../eval/holdouts/MANIFEST.sha256`](../eval/holdouts/MANIFEST.sha256) is committed |
| Loss-trajectory baseline (smoke regressions) | [eval/loss_baseline.py](../eval/loss_baseline.py) `save` / `check` | -- | final + last-10 mean loss, `--tol 0.10` | after upstream syncs | Not a quality eval |
| MMLU letter baseline / prior fit | [mmlu_letter_baseline.py](../scripts/eval/mmlu_letter_baseline.py) | -- | constant-letter scores; prior fit | | Run on every MMLU results.json |
| Deferred | `mmlu_pro`, `triviaqa`, `drop`, `agieval_en`, `bbh`, `gpqa`, `math`, `humaneval` | | | | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) Tiers B/C |

#### 6.2.2 Coverage matrix (Y = run, P = partial, X = attempted and failed, - = not run)

| Lineage | 7-task 0-shot | ARC-C 25 | MMLU-5 | GSM8K-5 | GSM8K-CoT | IFEval | Source |
|---|---|---|---|---|---|---|---|
| 2B-256 | Y (2 gaps) | P | P (no shot metadata) | P | - | - | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) |
| 2B-512 | P (to 30k + terminus) | P | P (14 ckpts no metadata; 46,429 = 5-shot) | P | - | - | same; [evals/mmlu-letter-prior-at-chance.md](./evals/mmlu-letter-prior-at-chance.md) |
| 2B REAL fixedpos | Y (41k-45.9k) | Y | Y except 43k | @45.9k | - | - | [journal.md](./journal.md) |
| 2B-MDS | 4-task only | - | endpoints (5) | endpoints (11) | - | - | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) |
| 4B | Y (5k-35k) | Y | Y | @35k | - | - | [journal.md](./journal.md) |
| 10B | Y (5k-25k) | Y | Y | @25k | - | - | [journal.md](./journal.md) |
| 20B-512 / const-LR / fixedpos | Y | P | P (6,550-7,600); **X** at 11k-12k | 2 ckpts + @12k | - | - | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md); [journal.md](./journal.md) |
| 20B-256 / fixedpos | Y | P | P (6,900-8,300); **X** at 21.2k+ | 2 ckpts; final pending | - | - | same |
| 20B fork-3000 | running | ? | **X** | final pending | - | - | [journal.md](./journal.md) |
| Polaris 20B | P (to 2.4k of 6.8k) | - | - | - | - | - | [production/polaris/README.md](./production/polaris/README.md) |
| CPT-FWE | Y (HS/ARC-E/PIQA, 79-step ladder) | P | Y (Sunspot `results_mmlu_*`) | - | Y (0.0) | - | [run-ledger/13-eval-harness-closeout.md](./run-ledger/13-eval-harness-closeout.md) |
| SFT B-series | partial HS | - | - | - | Y | ckpt-900 only | [run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md) |
| RL GRPO | - | - | - | - | Y | - | [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) |

---

### 6.3 Interpretation caveats (read before quoting any number)

1. **MMLU letter prior and the chance band.** The `cais/mmlu` answer key is skewed. Constant-letter scores are A 0.2295, B 0.2465, C 0.2551, **D 0.2689**, so chance is a **band 0.2295-0.2689**, not 0.25 (SE ~0.0036 at N=14,042). The fitted question-blind prior is p(A,B,C,D) ~= (0.37, 0.32, 0.20, 0.11), and per-subject acc correlates +0.64 to +0.76 with key-A frequency. The harness itself is fine: Llama-3.2-1B scores 0.3121 and 8B scores 0.6530 through the same path ([evals/mmlu-letter-prior-at-chance.md](./evals/mmlu-letter-prior-at-chance.md), [evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md), [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md)). Policy: report `max(CF, MCF)` alongside the band; gate on ARC-E / HellaSwag / GSM8K-CoT post-SFT.
   - New data points above the band: 4B step 30,000 MMLU-5 = **0.2745**, CPT-FWE 136,800 = **0.2702**. The 4B value is ~1.5 SE above 0.2689 and isolated (neighbours 0.2531, 0.2522). Treat it as noise until a letter-prior fit says otherwise (inference).
2. **MMLU OOM.** (a) On Aurora (Dec 2026), every 20B MMLU-5 stage (512-fixedpos, 256-fixedpos, 3000-fork) dies with `UR_RESULT_ERROR_OUT_OF_RESOURCES` in lm-eval's loglikelihood pass. 2B/4B/10B MMLU completed on the same campaign ([`9b08e85a0a`](https://github.com/saforem2/torchtitan/commit/9b08e85a0a), [journal.md](./journal.md)). (b) On Sunspot, `compute_topk_scores` hits a 63G OOM, so MMLU was declared "Aurora-only" ([evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) section 3, [run-ledger/03-eval-harness.md](./run-ledger/03-eval-harness.md)). That claim is **contradicted** by CPT-FWE MMLU results produced on Sunspot ([run-ledger/13-eval-harness-closeout.md](./run-ledger/13-eval-harness-closeout.md) "MMLU trend ... Sunspot"). Likely the OOM is model-size or batch dependent (inference). `--batch_size auto` is known to OOM on XPU with the same UR error; the Sunspot commonsense sweep pins batch 8 ([eval_cpt_fwe_commonsense_sweep.sh](../scripts/eval/eval_cpt_fwe_commonsense_sweep.sh) L105-107). Pinning a small batch for 20B MMLU is the first thing to try (inference, untested).
3. **RoPE flavor at conversion.** Checkpoints don't record their RoPE convention. Commit [`5ffb850a1e`](https://github.com/saforem2/torchtitan/commit/5ffb850a1e) flipped the default to `_real`, and the chains switched mid-flight: 20b_v2_512 on 2026-07-05, 20b_v2_256 on 2026-07-10, 2b_v2_512 on 2026-08-05; 2b_v2_256 never switched. A wrong flavor gives an export that loads cleanly and scores low, with an **inverted trend**. Resolve per step with [rope_flavor_for_step.py](../scripts/eval/rope_flavor_for_step.py) ([eval-2b-v2.sh](../scripts/eval/eval-2b-v2.sh) header, [guides/known-bugs/rope-flavor-mismatch.md](./guides/known-bugs/rope-flavor-mismatch.md)). The measured penalty is up to -0.095 on ARC-C ([evals/agpt/20b/README.md](./evals/agpt/20b/README.md) CAUTION).
4. **Tokenizer and vocab mismatches.**
   - Polaris 20B trained on Llama2-tokenized dolma but was exported and evaluated with gemma. That produced chance scores and "fluent-subword salad". Evaluate with the Llama2 tokenizer (`bos=1`, `eos=2`). Ignore `results/`; use `results-llama2tok/` ([guides/known-bugs/polaris-20b-tokenizer-mismatch.md](./guides/known-bugs/polaris-20b-tokenizer-mismatch.md)).
   - MDS bases use vocab 256000 and olmo-mix bases use 256128. MDS must use `MODEL_FLAVOR=2b-mds EVAL_CONFIG_JSON=agpt_2b_mds_config.json`, or the output is gibberish ([eval-2b-v2.sh](../scripts/eval/eval-2b-v2.sh) comments, [eval/configs/](../eval/configs/)).
5. **Shot-count silence.** lm-eval defaults `mmlu`, `arc_challenge` and `hellaswag` to 0-shot and exits 0 anyway. Older 2B MMLU artifacts lack `n-shot` metadata. `agpt-30b-olmo2tok` MMLU ran at 0-shot. The 2B/20B drivers now abort unless `SHOTS_SPEC` matches convention, and they namespace keys `task@Nshot` ([eval-2b-v2.sh](../scripts/eval/eval-2b-v2.sh) `_FEWSHOT_CONVENTION`; [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) coverage audit).
6. **Empty or stale charts.** `outputs/evals` is gitignored and lives on the cluster. [refresh_all.sh](../scripts/refresh_all.sh) / [update_all_charts.sh](../scripts/update_all_charts.sh) once auto-committed eval SVGs rendered from **0 loaded steps** (2B went from 5 series to 2, 20B from 6 to 3; commit [`e8dc11890b`](https://github.com/saforem2/torchtitan/commit/e8dc11890b)). The plotters now refuse only when *every* series is empty, so partial data still writes a degraded figure with exit 0 ([summaries/2026-08-29.md](./summaries/2026-08-29.md) section 10). Detect it by distinct-colour count (`grep -oE '#[0-9a-fA-F]{6}' fig.svg | sort -u | wc -l`), not by exit code. The 2026-12-03 refresh left the **20B eval overview** at its committed figure because it had no local source ([production/README.md](./production/README.md) banner). The prod-dash eval scores resolved to `{}` until [`c102006c45`](https://github.com/saforem2/torchtitan/commit/c102006c45).
7. **Polaris plotter hardcodes steps.** `plot_polaris_20b_evals.py:174` defaults `--steps` to a literal list, so new steps won't plot without an edit ([production/polaris/README.md](./production/polaris/README.md)).
8. **Silent-success converters.** 20B tail job `8878144` recorded `Exit_status=0` with no result because `spmd_types` was missing in bare `frameworks/2025.3.1`. Historical checkpoints also lack `qkv_linear.wqkv` (fused-QKV) keys, which needs [convert_to_hf_legacy.py](../eval/convert_to_hf_legacy.py) / `USE_LEGACY_CONVERTER=1`. Don't accept an eval without a fresh non-empty `results.json` ([evals/agpt/20b/README.md](./evals/agpt/20b/README.md) WARNING block).
9. **Replicate noise.** XPU lm-eval isn't bitwise deterministic (MDS replicates differ by <=0.005; per-task stderr ~0.014) ([evals/agpt/2b-mds/README.md](./evals/agpt/2b-mds/README.md)). Steps within ~1.4pp are indistinguishable.
10. **Commonsense suite is saturated as a peer scorecard.** OLL-v1 tasks were retired. Compare against OLMo-2 (same data family) with token-count caveats ([evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) sections 1, 4).
11. **CoT pre-SFT = 0 is expected.** Base and CPT models have no `<think>/<answer>` envelope. Gate CoT only after SFT ([run-ledger/13-eval-harness-closeout.md](./run-ledger/13-eval-harness-closeout.md)).

---

### 6.4 How to run evals

#### 6.4.1 Pipeline

```
torchtitan DCP  -> eval/convert_to_hf.py (or convert_to_hf_legacy.py) -> HF safetensors + config.json + gemma tokenizer -> lm-eval (HF backend, XPU) -> results.json
MDS .pt         -> eval/mds_to_hf.py                                  -> HF safetensors                                  -> lm-eval
HF (SFT/RL)     -> scripts/eval/eval_cot_gsm8k.py (vLLM fp32)          -> per-example jsonl + summary JSON
```

Source: [evals/README.md](./evals/README.md) "Pipelines".

#### 6.4.2 Step 0: resolve the RoPE flavor (DCP from any 2B/20B chain)

```bash
python3 torchtitan/experiments/ezpz/scripts/eval/rope_flavor_for_step.py --chain 20b_v2_512 --step 11100
python3 torchtitan/experiments/ezpz/scripts/eval/rope_flavor_for_step.py --all
```

Flags `--chain`, `--step`, `--all` come from [rope_flavor_for_step.py](../scripts/eval/rope_flavor_for_step.py) L105-107.

#### 6.4.3 Step 1: DCP -> HF

`convert_to_hf.py` positional args are `input_dir output_dir`. Flags: `--model_flavor` (**required**), `--model_name` (default `experiments.ezpz.agpt`), `--hf_assets_path` (default `./assets/hf/gemma-7b`), `--export_dtype {float16,bfloat16,float32}` (default bf16), `--hf_config_path` ([eval/convert_to_hf.py](../eval/convert_to_hf.py) L262-300).

```bash
PYTHONPATH=. python3 -m torchtitan.experiments.ezpz.eval.convert_to_hf \
/flare/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/outputs/checkpoints/agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288/step-46429 \
outputs/evals/agpt-2b-v2-512n/step-46429/hf \
--model_name experiments.ezpz.agpt \
--model_flavor 2b_real \
--export_dtype bfloat16 \
--hf_config_path torchtitan/experiments/ezpz/eval/configs/agpt_2b_config.json
```

- HF configs: [agpt_2b_config.json](../eval/configs/agpt_2b_config.json), [agpt_20b_config.json](../eval/configs/agpt_20b_config.json), [agpt_2b_mds_config.json](../eval/configs/agpt_2b_mds_config.json).
- The `2b_real` flavor for 2B-512 step 46,429 follows the switch date in item 3 of 6.3 (inference; verify with [`rope_flavor_for_step.py`](../scripts/eval/rope_flavor_for_step.py)).
- Validate the export with `validate_export` in [eval/hf_export.py](../eval/hf_export.py), the same check [convert_and_eval.sh](../scripts/eval/convert_and_eval.sh) runs.
- MDS checkpoints use [eval/mds_to_hf.py](../eval/mds_to_hf.py) `--mds_checkpoint .../mp_rank_00_model_states.pt --output_dir ...` ([evals/agpt/2b-mds/README.md](./evals/agpt/2b-mds/README.md) "Reproducing").
- CPT-FWE (MDS-vocab) uses `--model_flavor 2b-mds --export_dtype bfloat16` via [hf_batch_convert_cpt_fwe.sh](../scripts/eval/hf_batch_convert_cpt_fwe.sh) (idempotent, `ezpz_export.json` sentinel) ([evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) section 3).

#### 6.4.4 Step 2a: Aurora production drivers (recommended for 2B/20B base checkpoints)

[eval-2b-v2.sh](../scripts/eval/eval-2b-v2.sh) and [eval-20b-v2.sh](../scripts/eval/eval-20b-v2.sh) are PBS scripts: `-A AuroraGPT -q capacity select=1 walltime=08:00:00 filesystems=home:flare`, `module load oneapi/release/2025.3.1 hdf5 pti-gpu frameworks/2025.3.1`, `HF_HUB_ENABLE_HF_TRANSFER=0`. Each one does convert (from `CONVERT_REPO/.venv`) -> copies config + gemma tokenizer -> lm-eval via `venvs/aurora/tt-lm-eval` using `evaluator.simple_evaluate(model="hf", device="xpu:0", batch_size=8)` (2B) or `batch_size=2` (20B). Results merge into `outputs/evals/agpt-{2b,20b}-v2-<LABEL>/step-N/results/results.json`, and a content-aware skip guard re-runs only missing tasks.

Env knobs: `MODEL_FLAVOR` (required), `STEPS`, `CKPT_NAME`, `LABEL` (default `512n`), `V2_REPO`, `CONVERT_REPO`, `TASKS`, `SHOTS_SPEC`, `LIMIT`, `EVAL_CONFIG_JSON`, `USE_LEGACY_CONVERTER`, `ALLOW_OFF_CONVENTION_SHOTS`.

```bash
# 7-task commonsense (0-shot), 2B-512
qsub -v MODEL_FLAVOR=2b_real,STEPS="45000 46429",LABEL=512n,CKPT_NAME=agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288 \
torchtitan/experiments/ezpz/scripts/eval/eval-2b-v2.sh

# Modern block + commonsense in one pass (one lm-eval call per shot group)
qsub -v MODEL_FLAVOR=20b_real,STEPS="11100",SHOTS_SPEC="0:hellaswag,arc_easy,winogrande,piqa,openbookqa,boolq;5:mmlu,gsm8k;25:arc_challenge" \
torchtitan/experiments/ezpz/scripts/eval/eval-20b-v2.sh
```

- For MMLU, use a 48h walltime (`qsub -l walltime=48:00:00 ...`). The 12h runs were walltime-killed mid-MMLU ([evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) "Backfill runs"; [`daeb510b7e`](https://github.com/saforem2/torchtitan/commit/daeb510b7e)).
- One-off backfill wrappers live in `../scripts/eval/oneoff/` (e.g. [eval-backfill-2b-256n-tail-86500-92859.sh](../scripts/eval/oneoff/eval-backfill-2b-256n-tail-86500-92859.sh)).
- Don't use `ezpz_setup_env` for lm-eval. The user venv's transformers 5.6.2 breaks the HF backend; use bare `frameworks/2025.3.1` plus the `tt-lm-eval` overlay ([evals/README.md](./evals/README.md) "Environment"; [eval-setup-venv.sh](../scripts/eval/eval-setup-venv.sh)).
- The Dec-2026 prod-chain jobs (`9156526`-`9156530`, `9157499`) ran from `~/eval-prod-chain-jobs` on Aurora, with `meta-pytorch/remat@6c05e8d` pinned in `pylibs` because the eval venv lacked `torch_remat`. **These job scripts aren't in the repo** ([journal.md](./journal.md) 2026-12-03). Their exact task/shot config is unverified. Their outputs are at `outputs/evals/{2b-real,4b-v2}/step-*/results/results.json` on Aurora.

#### 6.4.5 Step 2b: generic single-checkpoint wrapper

[convert_and_eval.sh](../scripts/eval/convert_and_eval.sh) takes `--model {2b|20b|2b_50k|12b2a} --step N`, plus `--tasks`, `--convert-only`, `--eval-only`, `--export-dtype`, `--batch-size` (default `auto`), `--num-fewshot` (default 0), `--device`, `--max-length`, `--limit`, `--ckpt-name`, `--repo-root`, `--label`, `--dcp-dir`, `--tokenizer-dir`, `--output-root`. [submit_eval.sh](../scripts/eval/submit_eval.sh) is the PBS wrapper (`qsub -v MODEL=2b,STEP=5000,TASKS=...`).

Caveats verified in source:
- For `2b`/`20b`, the backend is **vLLM** (`tensor_parallel_size` 1/12, `gpu_memory_utilization=0.8`). Only `2b_50k`/`12b2a` use HF. This **contradicts** the README's "HF backend" pipeline.
- `--model_flavor` is set to `${MODEL}` (i.e. `2b`/`20b`, the complex RoPE), which is **wrong for post-switch steps**. Prefer [`eval-2b-v2.sh`](../scripts/eval/eval-2b-v2.sh) / [`eval-20b-v2.sh`](../scripts/eval/eval-20b-v2.sh).
- The default ckpt name is the old layout `n256-gbs3072`, so callers must pass `--ckpt-name`.

```bash
bash torchtitan/experiments/ezpz/scripts/eval/convert_and_eval.sh \
--model 12b2a --step 27000 --dcp-dir /path/to/step-27000 --tokenizer-dir /path/to/tokenizer
```

#### 6.4.6 Sunspot recipes (CPT/SFT, `-A datascience -q workq filesystems=tegu:home`)

```bash
# Commonsense: HS/ARC-E/PIQA 0-shot + ARC-C 25-shot, HF backend, batch 8 (EVAL_BATCH_SIZE)
CKPT=/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan/outputs/evals/cpt-fwe/step-74400/hf \
qsub torchtitan/experiments/ezpz/scripts/eval/eval_cpt_fwe_commonsense_sweep.sh

# GSM8K-CoT (post-SFT only): vLLM fp32, 1 tile, greedy, max_tokens 768, LIMIT 200, walltime 00:40
qsub -v CKPT=<hf-dir>,LIMIT=200,OUT=<path>.jsonl torchtitan/experiments/ezpz/scripts/eval/submit_cot_eval.sh
```

- Sources: [eval_cpt_fwe_commonsense_sweep.sh](../scripts/eval/eval_cpt_fwe_commonsense_sweep.sh) header and L80-115; [submit_cot_eval.sh](../scripts/eval/submit_cot_eval.sh).
- `eval_cot_gsm8k.py` flags: `--model`, `--limit` (200), `--dtype` (float32), `--max-tokens` (768), `--gpu-mem` (0.70), `--out` ([eval_cot_gsm8k.py](../scripts/eval/eval_cot_gsm8k.py) L135-145).
- The CoT stack is `frameworks/2026.1.0` + `pti-gpu`, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, `ZE_AFFINITY_MASK=0`, offline HF. The XPU-visibility fix is [`ca3e3d1bb5`](https://github.com/saforem2/torchtitan/commit/ca3e3d1bb5).
- MMLU for CPT-FWE: [eval_cpt_fwe_mmlu_aurora.sh](../scripts/eval/eval_cpt_fwe_mmlu_aurora.sh) (Aurora `capacity`, 48h, `--num_fewshot 5 --batch_size auto`) or [eval_cpt_fwe_mmlu_sunspot.sh](../scripts/eval/eval_cpt_fwe_mmlu_sunspot.sh).
- SFT/LoRA helpers: [merge_and_eval_cot_lora.sh](../scripts/eval/merge_and_eval_cot_lora.sh), [consolidate_and_eval_cot.sh](../scripts/eval/consolidate_and_eval_cot.sh), [eval_cot_sft_probe.sh](../scripts/eval/eval_cot_sft_probe.sh).

#### 6.4.7 Polaris

```bash
# Re-eval existing HF exports with the Llama2 tokenizer; vLLM TP=4, gmu 0.80; preemptable, 6h
qsub -v STEPS="100 500 1000 1500 2000 2400" torchtitan/experiments/ezpz/scripts/eval/polaris_20b_eval_llama2tok_sweep.sh
python3 torchtitan/experiments/ezpz/utils/plot_polaris_20b_evals.py
```

- The script runs from `REPO=/eagle/AuroraGPT/foremans/projects/saforem2/torchtitan` with venv `venvs/lm-eval`, tokenizer `assets/hf/llama2-dolma-tokenizer`, and output `results-llama2tok/` ([polaris_20b_eval_llama2tok_sweep.sh](../scripts/eval/polaris_20b_eval_llama2tok_sweep.sh)).
- `gmu 0.90` OOMs on the 256128-vocab logits.
- Single step from DCP: [polaris_20b_eval_step.sh](../scripts/eval/polaris_20b_eval_step.sh).

#### 6.4.8 Aggregate and plot

```bash
# Manual fallback aggregator: plots + optional CSV
python3 torchtitan/experiments/ezpz/eval/aggregate_evals.py --model {2b,20b,2b-mds,both} [--evals-dir outputs/evals] [--docs-dir ...] [--csv out.csv]
# Canonical per-model charts + tables (run ON THE CLUSTER, where outputs/evals exists)
python3 torchtitan/experiments/ezpz/docs/evals/agpt/2b/plot_eval_overview.py
python3 torchtitan/experiments/ezpz/docs/evals/agpt/20b/plot_eval_overview.py
.venv/bin/python -m torchtitan.experiments.ezpz.eval.plot_evals_combined
# Eval matrix row fill
python3 torchtitan/experiments/ezpz/scripts/eval/aggregate_eval_matrix.py --checkpoint step-136800 --mmlu-json <results_mmlu.json> --commonsense-json <r0.json> <r25.json> --cot-jsonl <cot.jsonl>
# MMLU sanity vs the letter band
python3 torchtitan/experiments/ezpz/scripts/eval/mmlu_letter_baseline.py path/to/results.json
```

- Flags verified: [eval/aggregate_evals.py](../eval/aggregate_evals.py) L501-525; [aggregate_eval_matrix.py](../scripts/eval/aggregate_eval_matrix.py) L205-230.
- [`scripts/refresh_all.sh`](../scripts/refresh_all.sh) -> [`update_all_charts.sh`](../scripts/update_all_charts.sh) is the canonical chart path ([evals/README.md](./evals/README.md)). After any chart regen, diff distinct colours (item 6 of 6.3).

---

### 6.5 Open eval gaps

| # | Gap | Why it matters | Pointer |
|---|---|---|---|
| 1 | **20B MMLU-5 OOM** on all Dec-2026 20B evals | No 20B MMLU past step ~8,300 | [`9b08e85a0a`](https://github.com/saforem2/torchtitan/commit/9b08e85a0a); item 2 of 6.3 |
| 2 | 20B-256 fixedpos final-step GSM8K + step 24,000; 20B-3000-fork remainder | Jobs `9156530` / `9157499` still running at doc time | [journal.md](./journal.md) 2026-12-03 |
| 3 | ~~2B REAL fixedpos MMLU at step 43,000~~ | Closed 2026-12-06: 0.2424 in `results.json` (2026-12-04), rerun `9176241` 0.2428 | [journal.md](./journal.md) 2026-12-06 |
| 4 | "20B beats 2B per token" not re-derived on corrected exports | Headline still cites corrupted data | [evals/README.md](./evals/README.md) RoPE note |
| 5 | 2B-512 canonical 7-task table stops at step 30,000 (chain ended at 46,429); 2B-256 gaps 2.2k-13.8k and 25.2k-35.9k are unrecoverable | Incomplete trajectory | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md) |
| 6 | 2B MMLU artifacts lack shot metadata | Can't merge into 5-shot curves; needs re-eval | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) |
| 7 | GSM8K endpoint-sparse everywhere; no dense curve | Math signal underpowered at 2B (use held-out math val loss) | same; [held_out_math_valloss.py](../scripts/eval/held_out_math_valloss.py) |
| 8 | Eval matrix never populated: MDS stage-wise, TT-256/512 stage-wise, post-SFT on TT bases, CPT-FWE P3 (150k-190,734) | Answers the CPT/SFT/RL delta questions | [evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) section 2 |
| 9 | TT-512N step-46,429 DCP path "UNKNOWN pending Aurora verify" in inventory | Blocks matrix row | [evals/eval-matrix/checkpoints-inventory-2026-11-16.csv](./evals/eval-matrix/checkpoints-inventory-2026-11-16.csv) |
| 10 | Polaris 20B evals stop at step 2,400 (chain 6,800+); `7910536`/`7910537` queued | Stale page | [production/polaris/README.md](./production/polaris/README.md); [journal.md](./journal.md) |
| 11 | 4B (43,500 head) and 10B (27,100 head) evaluated only to 35k / 25k; no per-model eval README or chart for 4B/10B | Results live only in the journal | [journal.md](./journal.md) 2026-12-03 (inference: no `evals/agpt/4b` or `10b` dir exists) |
| 12 | 20B eval overview chart not regenerated in the 2026-12-03 refresh | Committed figure lags tail data | [production/README.md](./production/README.md) banner |
| 13 | sqrt(2)-LR 2B-512 question untested (fork reached step 200) | Open science question | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md) |
| 14 | Tier-B modern tasks (`mmlu_pro`, `agieval_en`, `triviaqa`, `drop`) never run; IFEval only on SFT ckpt-900 | Peer comparability (OLMo-2) | [evals/eval-landscape-2026-07.md](./evals/eval-landscape-2026-07.md) |
| 15 | Dec-2026 prod-chain eval scripts (`~/eval-prod-chain-jobs`) not committed | Reproducibility | [journal.md](./journal.md) 2026-12-03 |

---

### 6.6 Contradictions found while drafting

- **4B MMLU step 35,000**: an earlier journal bullet says the `mmlu` key is empty and GSM8K is empty at 35k. The corrected entry ([`9b08e85a0a`](https://github.com/saforem2/torchtitan/commit/9b08e85a0a)) gives MMLU 0.2522 and GSM8K strict 0.0258. Trust the correction.
- **2B GBS**: the [evals/agpt/2b/README.md](./evals/agpt/2b/README.md) "Setup" table says 256N GBS=3,072 with tokens = N x 3,072 x 8,192. The canonical table and step-92,859 = 4.674T both imply **GBS 6,144**. Setup is stale.
- **Eval-matrix 2B row**: it labels "2B-256 COMPLETE TT step-46429 4.67T, MMLU 0.2437". 46,429 is the **512N** terminus (256N ends at 92,859), and the letter-prior docs give 512N step-46,429 MMLU **0.2579**. The inventory also lists TT-512N 46,429 as "~2.43T", but 46,429 x 12,288 x 8,192 = 4.67T ([evals/eval-matrix/eval-matrix-2026-11-16.md](./evals/eval-matrix/eval-matrix-2026-11-16.md) vs [evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md)).
- **MMLU "Aurora-only (Sunspot OOM)"** vs CPT-FWE MMLU run on Sunspot (item 2 of 6.3).
- **Backend**: [evals/README.md](./evals/README.md) says the HF backend, but [convert_and_eval.sh](../scripts/eval/convert_and_eval.sh) uses vLLM for 2b/20b. [`eval-2b-v2.sh`](../scripts/eval/eval-2b-v2.sh) / [`eval-20b-v2.sh`](../scripts/eval/eval-20b-v2.sh) use HF.
- **CF vs MCF naming**: [eval_cpt_fwe_mmlu_aurora.sh](../scripts/eval/eval_cpt_fwe_mmlu_aurora.sh) header comment says `mmlu = CF`. Its own later comment, and the letter-prior docs, say `mmlu` scores letters (MCF) and `mmlu_continuation` is CF.
- **CPT-FWE MMLU trend**: earlier ledgers reported 0.302->0.317. That is retracted; 0.2532->0.2702 is verified from `results_mmlu_*.json` ([run-ledger/13-eval-harness-closeout.md](./run-ledger/13-eval-harness-closeout.md)).
- **20B-256 step 17,500 ARC-E**: the README banner gives `acc_norm=0.6646`, and the table (labelled `acc`) gives 0.6814. 0.6814 is the 512N step-11,100 banner `acc_norm`, so a copy error is possible ([evals/agpt/20b/README.md](./evals/agpt/20b/README.md) L60-75 vs L292/L311).


---

## 7. Performance

Scope: throughput, MFU, scaling, MoE, attention kernels, communication, compile, and
the upstream-issue ledger. Paths are relative to `torchtitan/experiments/ezpz/docs/`.
"(inference)" marks a conclusion drawn here and not stated in a source doc.
"(computed)" marks a number computed for this draft from the committed metric CSVs
in [production/metrics/](./production/metrics/README.md), the 2026-12-03 export.
Those numbers are medians over all sampled rows. They include warmup, reload and
contention steps, so read them as typical, not peak.

### 7.0 Read this first: how the numbers are defined

| Fact | Detail | Source |
|---|---|---|
| `tps` is per GPU (per tile) | `tokens / (elapsed * non_data_parallel_size)`, so TP ranks are divided out | [observability/metrics.py:182](../../../observability/metrics.py) |
| Global tok/s | `tps * world_size` (12 tiles/node on Aurora/Sunspot, 4 GPUs/node on Polaris) | same; (inference) for the multiply |
| `ezpz.examples.fsdp_tp` reports ~4x higher | Its `tps_per_gpu` divides by DP replicas only. At TP=4 it reads ~76% MFU where torchtitan reads ~20% for the same step time. **The torchtitan number is the honest one.** | No doc in `docs/`. Evidence is the formula above; this row is (inference) until written up |
| MoE MFU is understated | The MFU divisor uses the dense FLOP estimate, but only top-k experts fire per token, so MoE MFU is a reporting artifact | [journal.md](./journal.md) (2026-04-28 replay smoke, `12465502`) |
| XPU peak | MFU uses the Max 1550 bf16 peak (~298 TFLOP/s per tile). Polaris MFU uses the A100 peak | (inference) from the code path; not stated in a doc |
| Bench vs production | `scaling/*.md` rows are 10-20 step bench runs. Production chains run 2-3x lower per GPU (see 7.1) | [scaling/agpt-2b.md](./scaling/agpt-2b.md), [production/metrics/](./production/metrics/README.md) |

### 7.1 Production chains: current throughput

The Aurora chains ran last in umbrella `9146603` (2346N, 2026-12-01 to 12-03). Relaunch
`9176336` ran 2026-12-10/11 to walltime; `9176668` is queued ([production/README.md](./production/README.md)). Nothing trains
today.

| Chain | Nodes / ranks | Parallelism | Compile | TPS/GPU (median) | Global tok/s | MFU | Measured | Source |
|---|---|---|---|---:|---:|---:|---|---|
| [2B 256N (complete)](./production/agpt/2b/n256/README.md) | 256 / 3,072 | FSDP, LBS=2 | on | 2,625 | ~8.1M | 9.9% | chain, to step 92,859 | (computed) [metrics](./production/metrics/README.md) [`2b_v2_256.csv`](./production/metrics/2b_v2_256.csv) |
| [2B 512N (complete)](./production/agpt/2b/n512/README.md) | 512 / 6,144 | FSDP, LBS=2, GBS 12,288 | on | 2,459 | ~15.1M | 9.2% | chain, to step 46,429 | (computed) [`2b_v2_512.csv`](./production/metrics/2b_v2_512.csv); README says "~2,700 / ~10%" ([agpt/2b/n512](./production/agpt/2b/n512/README.md)) |
| [2B 512N `-REAL-fixedpos` fork](./production/agpt/2b/n512/README.md) | 512 / 6,144 | same | on | 2,022 | ~12.4M | 7.6% | to step 45,953 (9146603) | (computed) [`2b_v2_512_constlr_real_fixedpos.csv`](./production/metrics/2b_v2_512_constlr_real_fixedpos.csv) |
| [20B 256N](./production/agpt/20b/n256/README.md) | 256 / 3,072 | FSDP, TP=1 | on | 413 (tail 424) | ~1.27M | 20.6% | to step 24,393 | (computed) [`20b_v2_256.csv`](./production/metrics/20b_v2_256.csv) |
| [20B 512N `fixedpos`](./production/agpt/20b/n512/README.md) | 512 / 6,144 | FSDP, TP=1 | on | 350 | ~2.15M | 17.5% | to step 12,075 | (computed) [`20b_v2_512.csv`](./production/metrics/20b_v2_512.csv) |
| [4B v2 (OLMo-3, 4K seq)](./production/agpt/4b/README.md) | 512 / 6,144 | HSDP `dp_shard=12` x `dp_replicate=512` | on | 649 (781 clean window) | ~4.0M | 7.1% (8.5% clean) | to step 43,522 | (computed) [`4b_v2_512.csv`](./production/metrics/4b_v2_512.csv); clean window: [agpt/4b](./production/agpt/4b/README.md) |
| [10B v2 (OLMo-3, 4K seq)](./production/agpt/10b/README.md) | 512 / 6,144 | HSDP (same layout as 4B, per [dcp-load-stall](./guides/known-bugs/dcp-load-stall-6144-ranks.md)) | on | 432 | ~2.65M | 9.4% | to step 27,173 | (computed) [`10b_v2_512.csv`](./production/metrics/10b_v2_512.csv) |
| [2B stage-2 dolmino (512N)](./production/agpt/2b/README.md) | 512 / 6,144 | FSDP | on | 2,517 | ~15.5M | 9.4% | idle since 08-26 | (computed) [`2b_v2_512_stage2_dolmino.csv`](./production/metrics/2b_v2_512_stage2_dolmino.csv) |
| [2B stage-2 dolmino (256N)](./production/agpt/2b/README.md) | 256 / 3,072 | FSDP | on | 3,041 | ~9.3M | 11.4% | idle since 08-26 | (computed) [`2b_v2_256_stage2_dolmino.csv`](./production/metrics/2b_v2_256_stage2_dolmino.csv) |
| [80B](./production/agpt/80b/README.md) | -- | TP=4, LBS=1 is the stable corner | -- | -- | -- | 9.85% (vs 18.7% at TP=2) | blocked: high-dp NaN | [agpt/80b](./production/agpt/80b/README.md) |
| [Polaris 2B n128](./production/polaris/README.md) | 128 / 512 A100 | FSDP | on | ~1,080 | ~0.55M | ~3.9% | idle (step 5,383) | [polaris/README.md](./production/polaris/README.md) |
| [Polaris 20B n128](./production/polaris/README.md) | 128 / 512 A100 | FSDP, LBS=1 GAS=2 | on | 157 | ~80K | 7.5% | idle since 2026-10-18 (step 6,859) | (computed) [`20b_polaris_128.csv`](./production/metrics/20b_polaris_128.csv); [polaris/README.md](./production/polaris/README.md) |
| [CPT `60/40 FineWeb-Edu/OWM` (Sunspot 4N)](./production/cpt/README.md) | 4 / 48 | PPN=8, GBS 64, seq 8192 | on | 4,625 | ~0.22M | 15.8% (~18% on 11-14) | step 143,200 / 190,734 (2026-11-17) | [production/README.md](./production/README.md), [cpt/README.md](./production/cpt/README.md) |
| 10B Sirius hedge | 8N / 32 GPUs | FSDP2 | -- | 182-186 | ~5.9K | 3.8% | dies at step 200 every time | [agpt/10b](./production/agpt/10b/README.md) |
| 4B Sirius hedge | 2N / 8 GPUs | -- | -- | 409-416 | ~3.3K | 4.2% | finished at walltime | [agpt/4b](./production/agpt/4b/README.md) |

Production seats run on the node-local `frameworks/2026.1.0` image (torch `2.13.0a0`)
from pinned worktrees, with nothing yeeted
([../.claude/CLAUDE.md](../.claude/CLAUDE.md), "Production Training Status").
HSDP (`dp_shard=12`, `dp_replicate=NHOSTS`) measured +2.7% over pure FSDP at 2N
(28.06% vs 27.33% MFU, 7,478 vs 7,284 tps) and is the preferred layout (same file,
"Hardware & Platform"). The same file still says "no Triton backend" and "use
`--compile.no-enable` for 512N". Both are stale (7.4, 7.6).

Compile is on for production per the submit scripts ("compile ON (the 2B default)",
[scripts/submit_agpt_2b_autoretry.sh](../scripts/submit_agpt_2b_autoretry.sh), same note in
[submit_agpt_20b_autoretry.sh](../scripts/submit_agpt_20b_autoretry.sh)).

Seat interference inside an umbrella is large. While the 4B and 10B seats were stuck in
6144-rank checkpoint reloads, MFU fell from ~18% to 3.9% (20B-256), ~14% to 4.4%
(20B-512) and ~9% to 0.4-0.7% (2B)
([2026-11-16-umbrella-9094039.md](./production/2026-11-16-umbrella-9094039.md)).
The 20B-512 took over 8 min per step at the worst point (same source).

#### Why production is ~2x below bench

| Model | Bench TPS/GPU at production N | Production TPS/GPU | Source |
|---|---:|---:|---|
| 2B | 5,002 at 256N, LBS=2 (18.77%) | 2,459-2,625 (~9-10%) | [scaling/agpt-2b.md](./scaling/agpt-2b.md) vs (computed) |
| 20B | 480 at 128N, LBS=2 (23.96%) | 350-413 (17.5-20.6%) | [scaling/agpt-20b.md](./scaling/agpt-20b.md) vs (computed) |

Candidate causes, none measured: checkpoint saves (sync at 6144 ranks: 5-15 min per
save, "~10% MFU hit", [guides/known-issues.md](./guides/known-issues.md)), seat
contention on `flare`, the validator, and stragglers at 256N+ (2B showed 10x step-time
swings at 256N in April, [production/scaling-performance.md](./production/scaling-performance.md)).
This gap is open (see 7.7).

### 7.2 Scaling tables (bench)

#### 2B dense, Aurora, torch 2.13, yeet-env tarball

FSDP-only, compile on, AC full, seq 8192, LBS=2, 20 steps.
Source: [scaling/agpt-2b.md](./scaling/agpt-2b.md).

| N | GPUs | TPS/GPU | Global tok/s | MFU | Eff. vs 4N | Date / job |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 48 | 7,344 | 352,512 | 27.55% | 100% | 2026-05-29 sweep |
| 8 | 96 | 7,291 | 699,936 | 27.36% | 99.3% | 2026-05-29 |
| 16 | 192 | 6,803 | 1,306,176 | 25.53% | 92.6% | 2026-05-29 |
| 32 | 384 | 6,984 | 2,681,856 | 26.20% | 95.1% | 2026-05-29 |
| 64 | 768 | 6,083 (6,553) | 4,671,744 | 22.82% (24.59%) | 82.8% | `8529046` / `8528940` |
| 128 | 1,536 | 4,934 | 7,578,624 | 18.51% | 67.2% | `8529081` |
| 256 | 3,072 | 5,002 | 15,366,144 | 18.77% | 68.1% | 2026-05-29 |
| 512 (LBS=1) | 6,144 | 1,988 | 12,214,272 | 7.46% | 27.1% | `8437389`, 2026-04-16 |
| 1024-4096 | -- | -- | -- | -- | -- | blocked by the init crash (7.4.6) |

Sunspot torch 2.10 baseline (seq 4096, LBS=1): 6,457 at 1N falling to 4,783 at 64N,
24.2% to 17.9% MFU (same page). torch 2.13 vs 2.10: +23% at 2N
([scaling/agpt-20b.md](./scaling/agpt-20b.md), [journal.md](./journal.md) 2026-04-25).

#### 20B dense, Aurora, torch 2.13

Source: [scaling/agpt-20b.md](./scaling/agpt-20b.md).

| N | TPS/GPU | MFU | LBS | Job |
|---:|---:|---:|---:|---|
| 1 | 413 | 20.59% | 1 (GAS 2) | `8437369` |
| 8 | 371 / 510 | 18.50% / 25.44% | 1 / 2 | `8437411` / `8530108` |
| 64 | 453 / 511 | 22.58% / 25.48% | 1 / 2 | `8521698` / `8529046` |
| 128 | 417 / 480 | 20.83% / 23.96% | 1 / 2 | `8528834` / `8529081` |
| 256 | 304 | 15.18% | 1 | `8437387` |
| 512 | 241 | 12.00% | 1 | `8437389` |

LBS=2 is worth +13-37% per GPU at fixed N. The 32N row on that page reads
"TPS/GPU 4,500" next to 16.9% MFU, which does not fit the other rows (~340 expected);
treat it as a typo (inference).

#### 80B dense (torch 2.10-era snapshot)

| Setting | TPS/GPU | MFU | Source |
|---|---:|---:|---|
| Sunspot TP=2, 4-32N | 90-100 | 16.5-18.3% | [scaling/agpt-80b.md](./scaling/agpt-80b.md) |
| Aurora TP=2, 128N, compile | 87-90 (~138K tok/s global) | ~16.4% | [production/scaling-performance.md](./production/scaling-performance.md) `8443522` |
| Aurora TP=2, 256N, compile | 79-83 | 14.5-15.2% | same, `8443785` |
| Aurora TP=2, 512N, no compile | 66 (~405K tok/s) | 12.1% | same, `8443524`. Loss NaN from step 2 |
| `80B_wide` TP=4 compile vs eager | 68 vs 63 | -- | [80b-throughput-leaderboard.md](./experiments/agpt/aurora/80b-throughput-leaderboard.md) |
| TP=4, LBS=1, GAS=2 (the stable corner) | -- | 9.85% | [agpt/80b](./production/agpt/80b/README.md) |

The 80B page marks every row as historical speed only. Production 80B is blocked by the
high-dp NaN ([scaling/agpt-80b.md](./scaling/agpt-80b.md)).

#### 1024N+ init wall

| Attempt | Failure | Source |
|---|---|---|
| 2B 1024N `8463182` (2026-05-04) | `MemoryError: std::bad_alloc` in `broadcast` during `set_determinism`, 221 s | [production/agpt/2b/n1024](./production/agpt/2b/n1024/README.md) |
| 20B 1024N `8463183` | SIGSEGV at the same phase | [scaling/agpt-20b.md](./scaling/agpt-20b.md) |
| MoE 1024/2048/4096N | CRASH / NO_OUTPUT | [scaling/moe.md](./scaling/moe.md) |
| 10B at 768N / 9216 ranks | step-1 loss 17,788+ then oneCCL scale-out allreduce failure (`atl_comm->wait fails`); moved to 512N. Labelled unverified inference in the source | [agpt/10b](./production/agpt/10b/README.md) |
| 512N umbrella `std::bad_alloc` | intermittent, not root-caused, costs a ~522-node seat | [umbrella-bad-alloc-init.md](./guides/known-bugs/umbrella-bad-alloc-init.md) |

The 512N production path works through the failover wrapper; bare `ezpz launch` at
6144+ ranks does not ([scaling/agpt-2b.md](./scaling/agpt-2b.md)). Largest trained
shape: 512N / 6144 ranks per seat, inside 2088-2346N umbrellas
([production/README.md](./production/README.md)).

#### Single-node TT vs Megatron-DeepSpeed (MDS), Sunspot 2N, 2026-11

Source: [2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md)
(commit [`cd9646e30c`](https://github.com/saforem2/torchtitan/commit/cd9646e30c), [PR #74](https://github.com/saforem2/torchtitan/pull/74)).

| Arm | s/update | tok/s/tile | Model TFLOP/s/tile |
|---|---:|---:|---:|
| MDS AdamW ZeRO-1 (`8dscnx65` historical) | 16.335 | 8,024 | 89.76 |
| TT DDP/ZeRO-1, per-block compile | 2.285-2.308 | 7,099-7,170 | 79.4-80.2 |
| TT + block-causal attention (4 chunks) | 2.079 | -- | 88.17 |
| TT + BF16 ZeRO-1 storage + block-causal | 1.920 | -- | 95.46 (12.9% faster than MDS AdamW/ZeRO-1) |
| TT anchor [`4a72fa1bf`](https://github.com/saforem2/torchtitan/commit/4a72fa1bf), global FSDP, warm node | 1.93-1.98 | 8,278-8,501 | 92.6-95.1 |

Both block-causal and BF16 storage remain opt-in (`EZPZ_XPU_ATTN_CAUSAL_BLOCKS=4`,
`BENCH_DDP_ZERO1_PARAMS=bfloat16`). The cold first launch on a node costs 2-7%, cause
unknown (same doc). The native DDP / ZeRO-1 path is [native_ddp.py](../native_ddp.py) and
[zero1.py](../zero1.py).

### 7.3 MoE performance

#### Configs

Source: [configs/moe.md](./configs/moe.md). Gemma vocab 256,128, seq 8192.

| Config | Total | Active | Layers | Experts | Top-k |
|---|---:|---:|---:|---:|---:|
| `moe_debugmodel` | 0.05B | 0.04B | 6 | 8 | 3 |
| `moe_500m` | 0.25B | 0.14B | 12 | 16 | 3 |
| `moe_2b` | 1.61B | 0.49B | 18 | 24 | 3 |
| `moe_4b` | 2.89B | 0.81B | 22 | 24 | 3 |
| `moe_7b` | 7.54B | 1.57B | 24 | 36 | 3 |
| `moe_10b_2b` (flex) / `_sdpa` | 9.41B | 1.98B | 27 | 36 | 3 |
| `AGPT_2B_50K_MOE_sdpa_aurora_full_sonic` ("12B2A") | 12.29B | 1.91-2.02B | 24 | 36 + 2 shared | 3 |

The 12B2A row: [guides/aurora-moe-training.md](./guides/aurora-moe-training.md),
[moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md).
`_ep` variants use EP=2 by default ([configs/moe.md](./configs/moe.md)).
`configs/moe.md` still says FlexAttention crashes on XPU and that AC is incompatible
with 7B+. Both are stale. See the flex row below and
[guides/xpu-attention-issues.md](./guides/xpu-attention-issues.md).

#### Throughput vs dense

| Setting | MoE | Dense reference | Source |
|---|---|---|---|
| Sunspot 1N, torch 2.10, no compile | `moe_2b` 7,121 TPS/GPU, 11.9% MFU | `agpt_2b` 6,457, 24.2% | [scaling/moe.md](./scaling/moe.md), [scaling/agpt-2b.md](./scaling/agpt-2b.md) |
| Sunspot 64N | `moe_2b` 3,376, 5.7%, 47.4% efficiency | `agpt_2b` 4,783, 74.1% efficiency | same |
| Sunspot `moe_7b` | 1,841 at 1N to 421 at 16N; OOM at 32N+ | -- | [scaling/moe.md](./scaling/moe.md) |
| Aurora torch 2.13 `moe_2b` | 2,586 at 8N (5.53%); NO_OUTPUT at 64N; OOM at 128N and 256N | -- | same |
| Aurora `moe_10b_2b` | 844 at 1N to 484 at 8N (2.3-4.0%); OOM at 32N+ | -- | same |
| Aurora 256N, 12B2A full-Sonic, EP=12, seq 2048, GBS 3072 | ~530 tok/s/tile; checkpoints 9k/18k/27k (`8747196`, `8747197`, `8760880`) | -- | [guides/aurora-moe-training.md](./guides/aurora-moe-training.md) |
| Sunspot 8N `moe_500m`, `for_loop` backend | 8,694 TPS, ~13% MFU | -- | [experiments/moe/README.md](./experiments/moe/README.md) |

Compile: per-block compile without `fullgraph` costs MoE ~35% on the SDPA variants
because routing recompiles. Recommendation: no compile for MoE. Flex has not been
re-measured ([guides/xpu-attention-issues.md](./guides/xpu-attention-issues.md)).
MoE MFU uses the dense FLOP divisor (7.0), so MFU comparisons against dense are not
like-for-like.

#### EP / all-to-all status

| Finding | Detail | Source |
|---|---|---|
| EP sweep on RC4, `12473367` | `debugmodel_ep` 5/5; `2b_ep` 3/5 SIGABRT at 48% mem; `10b_2b_sdpa_ep` 2/5 SIGABRT; `bmm_ep` (EP=12) 1/5 `UR_RESULT_ERROR_OUT_OF_RESOURCES` at 86%; `7b_ep` 1/5 at 94%; `hybridep` 0/5 | [moe-ep-a2a-degrades-with-size.md](./guides/known-bugs/moe-ep-a2a-degrades-with-size.md) |
| a2a abort = Intel UR | `ur_die: urEventWait must not be called for an internal event`. Only in the two arms whose dumps contain the a2a frame. Same string appears in a non-MoE `fsdp_tp` context | same; [upstream-issues/intel-ur-die-urEventWait-a2a.md](./upstream-issues/intel-ur-die-urEventWait-a2a.md) |
| Two failure families | `ur_die` arms sit at 48-80% memory; non-`ur_die` arms at 86-94% look like a resource ceiling | [moe-ep-a2a-degrades-with-size.md](./guides/known-bugs/moe-ep-a2a-degrades-with-size.md) |
| EP>1 on torch 2.15 | EP=2, 24 ranks, losses match EP=1 to ~4 decimals, no `ur_die` (`8836014`) | [sonic-port-feasibility.md](./experiments/sonic-port-feasibility.md) |
| EP rank order | `rank = dp_rank * EP + ep_rank` holds at EP=2, 8 and 12 (`8836277`) | same |
| EP=12 on the production stack | Production MoE page says EP=12 "does not work on this stack" | [production/moe/10b_2b_sdpa_ep](./production/moe/10b_2b_sdpa_ep/README.md) |
| `hybridep` | WONTFIX: `deep_ep` is CUDA/NVLink72-only | [hybridep-is-nvidia-only.md](./guides/known-bugs/hybridep-is-nvidia-only.md) |
| `--debug.deterministic` | +8.19 GiB (+27%) device memory on `moe_2b`; host OOM during compile on `moe_4b` | [moe-deterministic-memory.md](./guides/known-bugs/moe-deterministic-memory.md) |
| `CCL_OP_SYNC` and EP | Unsetting it deadlocks `moe_2b_ep`, while unsetting it fixes a dense FSDP hang. Opposite directions | [xpu-fsdp-allgather-hang-after-step-7.md](./guides/known-bugs/xpu-fsdp-allgather-hang-after-step-7.md) |
| Step-41 stall (`moe_debugmodel_ep`, LBS=2) | 16 min silence at step 41 (`12467181`). Retry ran 50/50 clean in 139 s. Transient, not reproduced | [upstream-issues/moe_ep_step41_hang.md](./upstream-issues/moe_ep_step41_hang.md) |
| MoE 64N NO_OUTPUT / `edp_mesh=None` SIGABRT | Attributed to upstream [`00b7f569`](https://github.com/saforem2/torchtitan/commit/00b7f569) fully_shard refactor (likely, not proven) | [scaling/moe.md](./scaling/moe.md) |
| MoE on frameworks RC4 | `moe_10b_2b_sdpa` at default EP passes 5/5 on RC4 torch `2.13.0a0+gitcf30153`; forcing EP=12 dies at step 2 | [production/moe/10b_2b_sdpa_ep](./production/moe/10b_2b_sdpa_ep/README.md), [hybridep-is-nvidia-only.md](./guides/known-bugs/hybridep-is-nvidia-only.md) (RC4 env) |

**Contradiction, EP=12:** the production page (updated 2026-12-03) says EP=12 fails on
this stack. The Aurora 256N 12B2A run trained EP=12 to step 27,000 in Aug 2026 with
the full-Sonic backend, which owns its own all-to-all, on oneAPI 2025.3.1 and
`CCL_OP_SYNC=1` ([guides/aurora-moe-training.md](./guides/aurora-moe-training.md)).
Both can hold: the failure is in the `AllToAllTokenDispatcher` path, not Sonic's
(inference).

#### Flex MoE: BlockMask + selective AC

Three stacked bugs, all fixed 2026-08-19. `moe_small` and `moe_10b_2b` pass 5/5 with
default flags (`12473388`) ([moe-flex-attention-blockmask.md](./guides/known-bugs/moe-flex-attention-blockmask.md)):

1. blendcorpus never emitted `positions`, so no BlockMask was built. Fixed by emitting
   per-document positions, [`0a20fd03d`](https://github.com/saforem2/torchtitan/commit/0a20fd03d).
2. The EOD id was read off blendcorpus's own config object and came back `None`.
3. Full AC re-runs the router on recompute and reassigns tokens (`560 vs 559`).
   Selective AC keeps `aten.topk` as MUST_SAVE. Measured: full 0/5 and 2/5, none 2/5 and
   0/5 at 89-94% memory, selective 5/5 at 72.7% / 79.95%
   ([guides/xpu-attention-issues.md](./guides/xpu-attention-issues.md)).

`moe_16b` and `moe_671b` are flex but untested since the fix (same doc).

#### Expert compute backends

Source: [moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md).
Code: [moe/experts.py](../moe/experts.py), [moe/routed_experts.py](../moe/routed_experts.py).

| Backend | XPU (Aurora / Sunspot) | CUDA (Polaris / Perlmutter) | Max abs diff vs `for_loop` |
|---|---|---|---:|
| `for_loop` | ref | ref | 0 |
| `bmm` | OK | OK | 8.06e-03 (drops overflow tokens) |
| `bmm_nodrop` ([`831e0b24c`](https://github.com/saforem2/torchtitan/commit/831e0b24c)) | OK | OK | 0 |
| `grouped_mm` | OK | OK | 0 |
| `aurora_sycl` ([`987177d73`](https://github.com/saforem2/torchtitan/commit/987177d73)) | OK, both machines | refuses: `x must be an XPU tensor` | 6.1e-05 |
| `aurora_full_sonic` | trains, EP=2 (`8837281`) and EP=12 smoke (`12478353`) | XPU-only | ~5e-05 |

Matched perf, Sunspot 1N, EP=2, 20 steps, compile on (`12478114` vs `12478121`): Sonic
ties BMM in steps 2-6 (-0.8% mean TPS) and is 21.4% slower in wall time. Both traces
have compile/recompile cliffs, so no steady-state number exists yet (same doc).
Sonic requires AC off: SelectiveAC around its `torch.autograd.grad` aborts. It also
needs prebuilt kernels: 24 ranks JIT-compiling concurrently segfaulted the backward
(`8837164`) ([guides/aurora-moe-training.md](./guides/aurora-moe-training.md)).

**Corrections to older claims:**

| Older claim | Current state | Source |
|---|---|---|
| "Only `aurora_sycl` is portable; `scattermoe` / `aurora_full_*` need dispatcher restructuring" | `aurora_full_sonic` is ported. The routing tensors were available one layer up in `RoutedExperts.forward`; `EzpzRoutedExperts` forwards them | [sonic-port-feasibility.md](./experiments/sonic-port-feasibility.md), [moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md) |
| "`aurora_sycl` builds but fails at runtime (`UR_RESULT_ERROR_UNINITIALIZED`)" (job `8829454`, torch 2.13 dev) | Works on Aurora torch 2.15 and Sunspot torch 2.14 at 6.1e-05. The branch history flip-flopped; the 2.13 production venv failure is not re-tested | [moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md); the 2.13 failure is in [journal.md](./journal.md) |
| "Sonic deliberately not ported" | Superseded, see above | [moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md) |

### 7.4 Attention kernels on XPU

| Topic | State | Source |
|---|---|---|
| SDPA backend | `OVERRIDEABLE` (XPU fused) is ~23x faster than `MATH`. `XPUScaledDotProductAttention` puts it first. `sdpa_kernel()` is not respected inside FSDP-wrapped modules | [guides/xpu-attention-issues.md](./guides/xpu-attention-issues.md) |
| `set_priority=True` under compile | `RuntimeError('Invalid backend')`; the ezpz wrapper calls `sdpa_kernel` without it | same |
| MLA head dims | XPU `MATH` returns Q/K head dim when `E != Ev`; [`moe/model.py`](../moe/model.py) pads V | same |
| FlexAttention | Works for MoE since 2026-08-19 (7.3). The Triton/LLVM issue was fixed upstream ([#179586](https://github.com/pytorch/pytorch/pull/179586), [`878041cb`](https://github.com/saforem2/torchtitan/commit/878041cb)). Flex backward max-autotune hits `OUT_OF_RESOURCES`, so flex configs disable it | same; [models/common/attention/attention.py](../../../models/common/attention/attention.py) |
| Triton on XPU | Present and used for inductor GEMMs and flex. "No Triton backend" claims are stale | (inference) from 7.5 max-autotune evidence |
| Flash backward does not skip masked tiles | torch 2.14 sycl-tla causal bwd 24.7 ms ≈ non-causal 25.0 ms. IPEX xetla (MDS path): 10.2 vs 19.0 ms. Shape: B=1, S=8192, Hq=16, Hkv=4, D=128 | [2026-11-01-handoff-audit.md](./experiments/agpt/sunspot/2026-11-01-handoff-audit.md); bench: [scripts/bench_xpu_attention_bwd.py](../scripts/bench_xpu_attention_bwd.py) |
| Block-causal attention | [agpt/xpu_block_causal_attention.py](../agpt/xpu_block_causal_attention.py). Splits S into n chunks and runs only the lower-triangle diagonals (8 chunks: 56% of block products). 4 chunks: 7-10% faster at the MDS shape, 7.8-9.5% at AGPT-2B, loss within seed spread over 400 updates x 3 seeds and 2,000 updates on 2N. Opt-in `EZPZ_XPU_ATTN_CAUSAL_BLOCKS=4`, decided 2026-11-04. Single-batch gradients differ from default by rel-L2 0.93-2.6, within forward-noise sensitivity. Final BSHD merge [`eea894d7a`](https://github.com/saforem2/torchtitan/commit/eea894d7a) | [2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md), [journal.md](./journal.md) 2026-11-04 |
| Remaining attention gap | TT block-causal bwd still 0.54 s/update slower than xetla; TT CUTLASS fwd 0.14 s faster | [2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md) |
| Bad attention layout is a silent no-op | [`5b4a81803`](https://github.com/saforem2/torchtitan/commit/5b4a81803) unflattened as `[B, L*N, H]`. At B=1, SDPA sees a length-1 sequence, so output == `v` exactly and the model becomes an MLP that still trains. The correct fix is the dataloader fold, [`42f4edfaa`](https://github.com/saforem2/torchtitan/commit/42f4edfaa). A GQA-ratio check passes on the wrong layout; the test that catches it is `max\|out - v\| == 0`. No production steps trained under it | [blendcorpus-fold-batch-dim.md](./guides/known-bugs/blendcorpus-fold-batch-dim.md); commits [`5b4a81803`](https://github.com/saforem2/torchtitan/commit/5b4a81803), [`42f4edfaa`](https://github.com/saforem2/torchtitan/commit/42f4edfaa) |
| fw-RC SDPA-backward compile regression | Frameworks RC (torch `2.13.0a0+gitcf30153`, oneAPI 2026.1.0) crashed compiled TP=4 in `_scaled_dot_product_flash_attention_backward` (`assert_size_stride`). **Fixed in RC4** (`pytorch_2.13.0_patched_08_02_2026`, same git hash). Identify the build by patch date, not hash | [fw-rc-compile-sdpa-backward-tp4.md](./guides/known-bugs/fw-rc-compile-sdpa-backward-tp4.md) |

### 7.5 Communication

| Issue | Symptom | Workaround / state | Source |
|---|---|---|---|
| xccl `supportsSplitting()` missing | `No backend for the parent process group or its backend does not support splitting` on nested `DeviceMesh` (EP, multi-dim) | [xccl_split_group_workaround.py](../xccl_split_group_workaround.py) ([`8031d1d3a`](https://github.com/saforem2/torchtitan/commit/8031d1d3a)). Filed [pytorch/pytorch#186548](https://github.com/pytorch/pytorch/issues/186548) | [upstream-issues/xccl_split_group_unsupported.md](./upstream-issues/xccl_split_group_unsupported.md) |
| gloo `new_group` on xccl-only PG | Async checkpoint: `RuntimeError: No backend type associated with device type xpu`. The gloo subgroup inherits `bound_device_id=xpu` | [gloo_new_group_workaround.py](../gloo_new_group_workaround.py) clears `bound_device_id` for gloo groups; or `--checkpoint.async-mode=disabled` | [upstream-issues/checkpoint_async_gloo_on_xpu.md](./upstream-issues/checkpoint_async_gloo_on_xpu.md) |
| `train_timeout_seconds` silent no-op | `_set_pg_timeout` has no xpu branch, and xccl stores but never enforces timeouts. A hung collective burns the full walltime | Local `_set_pg_timeouts_xpu_aware` ([`22847fcb3`](https://github.com/saforem2/torchtitan/commit/22847fcb3)) fixes dispatch only. Our [PR #184767](https://github.com/pytorch/pytorch/pull/184767) was closed for Intel's draft [#183625](https://github.com/pytorch/pytorch/pull/183625). Enforcement (C++ watchdog) is not started | [train_timeout_xpu_silent_noop.md](./upstream-issues/train_timeout_xpu_silent_noop.md), [PLAN_xccl_timeout_upstream_pr.md](./upstream-issues/PLAN_xccl_timeout_upstream_pr.md), [VERIFY_pr1_dispatch_results.md](./upstream-issues/VERIFY_pr1_dispatch_results.md), [journal.md](./journal.md) 2026-05-22/23 |
| XPU graphs vs oneCCL | Collective inside capture: `wait method cannot be used for an event associated with a command graph` | **Corrected 2026-08-26 (`8785582`): the cause is `CCL_OP_SYNC=1`**, which `ezpz_setup_env` exports. Unset or `0` captures fine. [xpu_graph.py](../xpu_graph.py) is opt-in | [xpu-graphs-block-oneccl-collectives.md](./guides/known-bugs/xpu-graphs-block-oneccl-collectives.md) |
| CCL KVS timeout at init | `kvs_get_value: KVS get error: timeout` then segfault in `libccl.so` at 6144 ranks. System-wide, so failover node swaps don't help; resubmit. `LAUNCH_STAGGER` defends umbrellas | [20260626-512n-sneak-umbrella-walltime.md](./experiments/agpt/aurora/20260626-512n-sneak-umbrella-walltime.md), [umbrella-bad-alloc-init.md](./guides/known-bugs/umbrella-bad-alloc-init.md) |
| CXI / OFI | 4B seat died repeatedly on `cxi0` I/O errors (`OFI poll failed`, rank 6132 abort), 2026-12-01..03 | Node/interconnect, not numerics | [production/README.md](./production/README.md) |
| `CCL_ATL_TRANSPORT=ofi` | 4/4 hangs in a dense FSDP A/B (two before step 1) | Keep MPI transport | [xpu-fsdp-allgather-hang-after-step-7.md](./guides/known-bugs/xpu-fsdp-allgather-hang-after-step-7.md) |
| FSDP all-gather hang after step 7 | torch 2.16 dev, 2N: 5/10 default runs hung inside oneCCL all-gather | Open; unsetting `CCL_OP_SYNC` cleared it (0/4) but breaks MoE EP | same |
| Sunspot oneCCL reducing collectives | reduce_scatter / all_reduce segfaults (2026-08-10/14). RC fixed the reducing-collective SIGSEGV | Use RC4 | [sunspot-reduce-scatter-segv-20260814.md](./guides/known-bugs/sunspot-reduce-scatter-segv-20260814.md), [agpt/80b](./production/agpt/80b/README.md) |
| xccl compute/comm overlap | Original TT traces show exposed collectives with no visible overlap. A copy-engine microbenchmark gives 164.9 ms timing-derived overlap, but the all-gather is absent from the trace; reduce-scatter overlap is 0.003 ms. Copy-engine training arms timed out (`allgatherv using copy engines not supported with tmp buffer`, `12481904`) | Not a usable optimization | [2026-11-01-handoff-audit.md](./experiments/agpt/sunspot/2026-11-01-handoff-audit.md); bench: [scripts/bench_xccl_overlap.py](../scripts/bench_xccl_overlap.py) |
| yeet-env broadcast | 70 s at 8N, 91 s at 64N, 133 s at 256N, 175 s at 512N, 255 s at 1024N, 751 s at 4096N. Extract-bound to 64N, broadcast-bound above | Old per-file rsync hours-estimates are obsolete | [scaling/yeet_env/README.md](./scaling/yeet_env/README.md) |
| Async checkpoint kills the cluster | 20B 512N: async save streams the 244 GB checkpoint while gloo heartbeats; a peer times out and gloo `Connection closed by peer` cascades. No `.metadata` | Sync (`CHECKPOINT_ASYNC_MODE=disabled`) is the production default; 5-15 min per save | [guides/known-issues.md](./guides/known-issues.md), [journal.md](./journal.md) 2026-05-23 |
| `async_with_pinned_mem` | `StateDictStager` `KeyError: <class 'type'>` on the second `stage()` | Use plain `async` or sync. Issue draft only | [upstream-issues/STATE_DICT_STAGER_ISSUE.md](./upstream-issues/STATE_DICT_STAGER_ISSUE.md) |
| DCP **load** stall at 6144 ranks | 4B/10B reloads print nothing for 4,600-9,300 s; the 3600 s idle watchdog kills them. Root cause (2026-11-19): HSDP read amplification. Each of 512 replicas reads its own copy, ~29 TB per 4B load. Per-rank read 1.4-2.4 MB/s | Fix "in testing" ([#114](https://github.com/saforem2/torchtitan/issues/114)). The chains did resume in 9146603 (4B to 43,522, 10B to 27,173) | [dcp-load-stall-6144-ranks.md](./guides/known-bugs/dcp-load-stall-6144-ranks.md), [production/README.md](./production/README.md) |
| oneCCL unaligned allgather ([AuroraBugTracking#203](https://github.com/argonne-lcf/AuroraBugTracking/issues/203)) | Allgather silently corrupts when the per-rank chunk is >= 32 MiB, not a multiple of 4 bytes, and the job spans > 2 nodes. Same system `libccl.so.1.0` on Aurora and Sunspot. `all_gather_object` pads to the max pickle length, so it hits this path | On `frameworks/2026.1.0` (torch 2.13) `CCL_ALLGATHER=ring` fixes the repro (28/28, Sunspot `12486702`); `CCL_ALLGATHERV=ring` does **not** (23/28). `CCL_ALLGATHERV` fixed it only in the torch 2.16 venv with its own pip oneCCL. Every `CCL_ALLGATHER` value (`ring`/`direct`/`naive`/`multi_bcast`) fixes the repro but runs 346-1,283 ms vs 27.5 ms at 32 MiB/rank and aborts in MPICH at 128 MiB/rank. In training it costs ~2x: 2B 8N 7,683 -> 3,289 tps, 20B 512 -> 259 (Sunspot `12486704`). Aurora 16N 20B: 512/516 -> 261/262 tps (-49%), with losses within D-vs-D noise (`9174309`). `CCL_OP_SYCL_SERIALIZE=1` was read by oneCCL on Aurora and left the same 5 of 28 cases failing (`9171553`). `CCL_OP_SYCL_SERIALIZE=1`, `CCL_ALLGATHER_SCALEOUT` and the `CCL_SYCL_ALLGATHERV_*_THRESHOLD` knobs don't fix it (`12486715`, `12486718`). **No env workaround is used in production**; the code fix is the gloo DCP group ([production/2026-12-04-umbrella-on-merged-tree.md](./production/2026-12-04-umbrella-on-merged-tree.md) "Sunspot A/B"). Not the cause of the merged-tree 20B load failures (2.6) | [../scripts/oneoff/XCCL_UNALIGNED_ALLGATHER_REPRO.md](../scripts/oneoff/XCCL_UNALIGNED_ALLGATHER_REPRO.md) |
| 20B ~1000x one-step loss spike after an allocation-wide oneCCL stall | Twice in `9155162` (2026-12-06 02:09, 07:46 UTC) every 20B seat stalled 22-27 min in `PMPI_Wait`. One seat lost its launcher (rc 127), and each other 20B seat logged one step at loss ~2400 / grad_norm ~200-300 with normal `global_max_loss`, then recovered in ~5 steps. Suspect (unverified): the `global_valid_tokens` all-reduce returned ~1000x too small. Seat 1 spiked in **both** windows (steps 24,935 and 25,091). Not seen in earlier umbrellas. No checkpoint affected | Token-count metric in flight as [PR #130](https://github.com/saforem2/torchtitan/pull/130) (open, not merged); backported to the pinned seats as `8a0369541` (20B-512, `from3000` fork) and `a930ae5b2` (20B-256), run by `9176668` after `9176336`. Backport smokes passed (`9176480`, `9176483`, `9176647`; all `rc=0`, token count logged). ALCF fabric logs still to request | [production/2026-12-06-20b-loss-spikes.md](./production/2026-12-06-20b-loss-spikes.md) |
| DCP **save** segfault at 6144 ranks | 20B-512: `scatter_object_list` in the save-plan exchange segfaults ~40 min in; `.metadata` is ~1.25 GB. gloo plan exchange at 3072 ranks: 71.5 s for 256 KB/rank | Open ([#115](https://github.com/saforem2/torchtitan/issues/115)). The `fixedpos` fork from `step-10800` reached `step-12000` | [dcp-save-scatter-segfault-6144-ranks.md](./guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md), [production/README.md](./production/README.md) |
| Checkpoint load timings | 20B-512 `step-10800` reload: 682-735 s; 4B: 1,677 s load, 297 s saves | -- | [2026-11-11-umbrella-2088n.md](./production/2026-11-11-umbrella-2088n.md), [agpt/4b](./production/agpt/4b/README.md) |

**Contradiction, async checkpoint scope:** [`known-issues.md`](./guides/known-issues.md) says async "does not affect
2B at any scale". The 2B 512N log records job `8505176` failing all three attempts in
an "async-save cluster cascade @ step 13400"
([agpt/2b/n512](./production/agpt/2b/n512/README.md)). Treat async as unsafe at 512N for
every model.

### 7.6 Compile

| Topic | State | Source |
|---|---|---|
| ezpz compile surface | `--compile.enable` maps onto upstream's `local_compile.regions` (upstream deleted `CompileConfig`, [#5026](https://github.com/pytorch/torchtitan/pull/5026)). Default compiles nothing | [compile.py](../compile.py) |
| Dense speedup | +8-31% for agpt; 80B +6-15% depending on TP | [guides/xpu-attention-issues.md](./guides/xpu-attention-issues.md), [80b-throughput-leaderboard.md](./experiments/agpt/aurora/80b-throughput-leaderboard.md) |
| Per-block compile vs loss-only | +5.7% TFLOP/s on the DDP/ZeRO-1 arm | [2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md) |
| Compile time vs N (April 2026) | 2B: 3 min (2N), 3.5 min (128N), 4.5 min (256N), 12+ h (512N, never finished). 80B: 5 min (128N), ~7 min (256N), CPU OOM `std::bad_alloc` within 2 min (512N) | [guides/known-issues.md](./guides/known-issues.md), [production/scaling-performance.md](./production/scaling-performance.md) |
| 80B TP=4 compile | `80B_alt` TP=4 "compile hung 4+ hours" | [80b-throughput-leaderboard.md](./experiments/agpt/aurora/80b-throughput-leaderboard.md) |
| max-autotune | Inductor GEMM max-autotune **works** on XPU; only flex *backward* autotune hits `OUT_OF_RESOURCES`. Env `AGPT_COMPILE_MODE` ([`4e95aac30`](https://github.com/saforem2/torchtitan/commit/4e95aac30)); `EZPZ_AGPT_COMPILE_BLOCKS=max-autotune` is wired but its throughput is not measured | commit [`4e95aac30`](https://github.com/saforem2/torchtitan/commit/4e95aac30); [agpt/parallelize.py](../agpt/parallelize.py); [2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md) |
| RC4 fixes TP=4 compile | 2N agpt-2b MFU: eager 19.36%, compile TP=1 21.31%, TP=2 13.31%, TP=4 7.83%. `.venv` control within 1.5%, so ~7% at TP=4 is the cost of TP=4 for a 2B, not a regression | [fw-rc-compile-sdpa-backward-tp4.md](./guides/known-bugs/fw-rc-compile-sdpa-backward-tp4.md) |
| compile + AC + TP>1 (torch 2.12/2.13 dev) | `DeviceMesh` leaks into `tensors_saved_with_vc_check` | [guides/known-issues.md](./guides/known-issues.md), [agpt-full-dtensor-vc-check.md](./guides/known-bugs/agpt-full-dtensor-vc-check.md) |
| MoE compile | -35% (SDPA variants); `fullgraph=True` hits `FailOnRecompileLimitHit` | [guides/xpu-attention-issues.md](./guides/xpu-attention-issues.md) |
| SPMD backend | Pin **`partial_dtensor`** ([`b2ff09632`](https://github.com/saforem2/torchtitan/commit/b2ff09632)). `full_dtensor` is being removed upstream ([#4217](https://github.com/pytorch/torchtitan/pull/4217)). `spmd_types` (upstream default since [#4085](https://github.com/pytorch/torchtitan/pull/4085)) needs pytorch `da19cbd78` / [#181519](https://github.com/pytorch/pytorch/pull/181519), absent from shipped `2.13.0a0+gitcf30153`. On the 2.14 nightly it is throughput-neutral (-0.10% tps); its memory cost depends on config | [guides/spmd-backend-status.md](./guides/spmd-backend-status.md) |
| CUDA graphs on Polaris | Default capture broke ezpz MoE and native DDP; the trainer drops to eager ([`bae44ff5`](https://github.com/saforem2/torchtitan/commit/bae44ff5)) | [cuda-graphs-moe-native-ddp.md](./guides/known-bugs/cuda-graphs-moe-native-ddp.md) |

**Contradiction, compile at 512N:** [`known-issues.md`](./guides/known-issues.md) (April) says to run
`--compile.no-enable` at 512N+. The production submit scripts keep compile on, and the
512N chains trained with it (7.1). The 4B seat's retries in 9146603 "crashed in
`torch.compile`/DCP load" ([production/README.md](./production/README.md)). No doc
records what removed the 12-hour 512N compile wall (open, 7.7).

### 7.7 Upstream issue ledger

| Issue doc | Target | State | Link |
|---|---|---|---|
| [xccl_split_group_unsupported.md](./upstream-issues/xccl_split_group_unsupported.md) / [ISSUE_xccl_supports_splitting.md](./upstream-issues/ISSUE_xccl_supports_splitting.md) | pytorch | **filed** 2026-06-07; workaround in tree | [pytorch/pytorch#186548](https://github.com/pytorch/pytorch/issues/186548) |
| [train_timeout_xpu_silent_noop.md](./upstream-issues/train_timeout_xpu_silent_noop.md), [PLAN_xccl_timeout_upstream_pr.md](./upstream-issues/PLAN_xccl_timeout_upstream_pr.md) | pytorch | PR 1 (dispatch) filed as [#184767](https://github.com/pytorch/pytorch/pull/184767), **closed** in favour of Intel draft [#183625](https://github.com/pytorch/pytorch/pull/183625) (not landed per docs). PR 2 (enforcement) **blocked** on RFC + Intel reviewer | [pytorch/pytorch#183625](https://github.com/pytorch/pytorch/pull/183625) |
| [intel-ur-die-urEventWait-a2a.md](./upstream-issues/intel-ur-die-urEventWait-a2a.md) | Intel UR / oneCCL | **ready to file**, needs an ALCF/Intel account | -- |
| [intel-xpu-graphs-cannot-capture-oneccl.md](./upstream-issues/intel-xpu-graphs-cannot-capture-oneccl.md) | Intel | Marked "ready to file", but **do not file as written**: cause is `CCL_OP_SYNC=1` ([correction](./guides/known-bugs/xpu-graphs-block-oneccl-collectives.md)) | -- |
| [checkpoint_async_gloo_on_xpu.md](./upstream-issues/checkpoint_async_gloo_on_xpu.md) | torchtitan / pytorch | **drafted** (listed 2026-12-03 in [README.md](./README.md)); local workaround | -- |
| [STATE_DICT_STAGER_ISSUE.md](./upstream-issues/STATE_DICT_STAGER_ISSUE.md) | pytorch DCP | **drafted**. The journal heading says "filed" but gives no issue number | [journal.md](./journal.md) 2026-05-01 |
| [sharded_tensor_device_cuda_hardcode.md](./upstream-issues/sharded_tensor_device_cuda_hardcode.md) | pytorch | **filed** 2026-06-10 + fix PR | [pytorch/pytorch#186938](https://github.com/pytorch/pytorch/issues/186938), [#186940](https://github.com/pytorch/pytorch/pull/186940) |
| [dist_reduce_dtensor_skip.md](./upstream-issues/dist_reduce_dtensor_skip.md) | torchtitan | **landed** via [#3159](https://github.com/pytorch/torchtitan/pull/3159) ([`d64eabcce`](https://github.com/saforem2/torchtitan/commit/d64eabcce)); our [#3204](https://github.com/pytorch/torchtitan/pull/3204) closed | [pytorch/torchtitan#3159](https://github.com/pytorch/torchtitan/pull/3159) |
| [spmd-types-plain-tensor-issue.md](./upstream-issues/spmd-types-plain-tensor-issue.md) | -- | **do not file**: needs newer torch ([#181519](https://github.com/pytorch/pytorch/pull/181519)) | -- |
| [moe_ep_step41_hang.md](./upstream-issues/moe_ep_step41_hang.md) | -- | closed as transient | -- |
| [blendcorpus-atomic-rename-index-fix.md](./upstream-issues/blendcorpus-atomic-rename-index-fix.md) | `saforem2/blendcorpus` | **landed** `041d015f` + `1f7e9c0` | -- |
| `hybridep` | -- | WONTFIX (NVIDIA-only) | [hybridep-is-nvidia-only.md](./guides/known-bugs/hybridep-is-nvidia-only.md) |
| DCP load stall / save segfault | internal [#114](https://github.com/saforem2/torchtitan/issues/114) / [#115](https://github.com/saforem2/torchtitan/issues/115) | open | [dcp-load-stall](./guides/known-bugs/dcp-load-stall-6144-ranks.md), [dcp-save-segfault](./guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md) |

### 7.8 Open performance questions

1. **Production vs bench gap.** 2B runs at ~9% MFU in production against 18.8% in bench at
   256N; 20B at 17-21% against 24-25%. How much is sync checkpointing, seat contention,
   validator or stragglers? No profile of a production step exists (7.1).
2. **What fixed the 512N compile wall?** April: 12+ h (2B) and CPU OOM (80B). Production
   512N now compiles. Undocumented (7.6).
3. **1024N+.** `set_determinism` `std::bad_alloc` / SIGSEGV at 12,288 ranks, and the 10B
   9,216-rank allreduce failure, were never bracketed at 768-896N
   ([production/agpt/2b/n1024](./production/agpt/2b/n1024/README.md)).
4. **DCP at 6144 ranks.** Is the HSDP read-amplification fix ([#114](https://github.com/saforem2/torchtitan/issues/114)) merged and validated?
   What fixes the save-plan scatter ([#115](https://github.com/saforem2/torchtitan/issues/115)) beyond forking around it?
5. **xccl timeout enforcement.** Without a watchdog, any hang costs the full walltime and
   relies on the ezpz idle watchdog
   ([train_timeout_xpu_silent_noop.md](./upstream-issues/train_timeout_xpu_silent_noop.md)).
6. **Attention backward.** Make block-causal + BF16 ZeRO-1 storage the default? It needs a
   multi-node, past-400-update run on the FSDP production path, not only DDP/ZeRO-1
   ([2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md)).
   Upstream sycl-tla tile skipping would remove the need.
7. **Overlap.** Collectives look fully exposed on XPU traces. No working overlap knob found
   ([2026-11-01-handoff-audit.md](./experiments/agpt/sunspot/2026-11-01-handoff-audit.md)).
8. **`CCL_OP_SYNC`.** Needed for MoE EP and determinism, but it blocks XPU graph capture and
   correlates with dense FSDP hangs on torch 2.16. One setting cannot serve all paths
   ([xpu-fsdp-allgather-hang-after-step-7.md](./guides/known-bugs/xpu-fsdp-allgather-hang-after-step-7.md)).
9. **MoE at scale on the dispatcher path.** EP>1 on torch 2.13 aborts (`ur_die`); torch
   2.15 is clean at 2N. Needs a torch >= 2.14 production venv and a 64N+ EP run. MoE
   steady-state throughput (Sonic vs BMM) is not established
   ([moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md)).
10. **4B vs 10B MFU.** The 4B runs at a lower MFU (7.1%) than the 10B (9.4%) on the same HSDP
   layout (computed). Per-tile work at 4K sequence may be too small (inference). Not
   investigated.
11. **Polaris.** 20B at 7.5% MFU and 2B at 3.9% on A100 are low. No Polaris profile exists
   ([polaris/README.md](./production/polaris/README.md)).
12. **Cold-node first launch** costs 2-7% on TT, cause unknown
   ([2026-11-02-throughput-recovery.md](./experiments/agpt/sunspot/2026-11-02-throughput-recovery.md)).


---

## 8. TODOs, open questions, loose ends, side experiments, pain points

> Snapshot: 2026-12-04. `ezpz` HEAD [`0548cdd830`](https://github.com/saforem2/torchtitan/commit/0548cdd830). Every row carries a pointer
> (doc path relative to `docs/`, code path relative to `docs/`, or a verified
> SHA). "(inference)" marks a conclusion the author drew, not one a doc states.
> Items a later doc closed are listed as closed, not open. When two docs
> disagree, the newer one wins and the conflict is noted in 8.7.

Where to look first when you want "what is open right now":

| Source | Freshness | What it holds |
|---|---|---|
| [journal.md](./journal.md) `## 2026-12-03` (L3-40) | 2026-12-04 | Latest umbrella, smoke matrix, eval results, unresolved resume mismatch |
| [journal.md](./journal.md) `### Open` lists (L106-114, L174-181, L245-249) | 2026-11-19 .. 11-30 | Short explicit open lists per session |
| [production/README.md](./production/README.md) | 2026-12-03 | Chain heads, stage table, blocked rows |
| `HANDOFF-2026-12-02-omp.md` (untracked handoff note in the working tree, not committed) | 2026-12-02 | [PR #118](https://github.com/saforem2/torchtitan/pull/118)/#124 state, blocked deletions, Polaris/Sirius smoke gaps |
| [TODO.md](./TODO.md) | 2026-12-03 audit | Six items, most DONE/SUPERSEDED; 3 (MoE perf) and 6 (blendcorpus aliasing) still open |
| [handoff-2026-11-19.md](./handoff-2026-11-19.md) | 2026-11-19 | Small leftovers checklist |
| [summaries/2026-Q3-incite.md](./summaries/2026-Q3-incite.md) §6-7 | 2026-09-30 | Program-level risks and Q4 priorities |
| [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) | last entry 2026-08-31 | Discussion topics / unresolved team decisions |

The run-ledgers ([run-ledger/00-index.md](./run-ledger/00-index.md)) and
[exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) are dated 2026-11-16 on
branch `ezpz-cpt111k-eval-sft`; their "live" numbers (CPT at 143.4k) are stale.
Read them for the gate logic, not for current state.

---

### 8.1 Open or under-investigated technical questions

#### 8.1.1 Model / numerics

| # | Question | Current state | Pointer |
|---|---|---|---|
| Q1 | **Why does the 80B NaN at high dp?** | **Root cause unknown.** Reproducible, dp-sensitive, optimizer-independent (SophiaG, mano, AdamW). Not an overflow: bf16 and fp32 share the 8-bit exponent; activations sit ~36 orders below the ceiling. fp32 activations prevent it (`12473149`, 120/120 steps) at 3.4x cost. The failure site has never been captured. The old "bf16 residual overflow" diagnosis is refuted. | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) "Answer in one paragraph", "What is open"; [production/agpt/80b/README.md](./production/agpt/80b/README.md) 2026-10-01 note |
| Q2 | **Why is `lm_head.weight` dp-invariant?** | Every other tensor's gradient shrinks ~22% per dp doubling; `lm_head`'s shrinks 2%. `layer_gradnorm_skew` 93.96 (dp=12) -> 273.04 (dp=192), ~35 sigma. The "near-uniform early softmax" explanation was tested and refuted (`12474810`: skew rose 12.5% as loss fell past `ln(V)`). Mechanism still open; whether concentration *causes* the NaN is conjecture. | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) "Gradient concentration scales with dp"; [experiments/80b-skew-vs-dp-prediction.md](./experiments/80b-skew-vs-dp-prediction.md); [experiments/80b-gbs-vs-dp-separation.md](./experiments/80b-gbs-vs-dp-separation.md); [journal.md](./journal.md) `## 2026-09-08` (L2318) |
| Q3 | Does depth matter for the 80B failure? | Untested; the attempt failed for harness reasons. | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) "Whether depth matters" |
| Q4 | Does output-logit z-loss bound the 80B? | Implemented ([`zloss.py`](../zloss.py), `z_loss_coef=0.0` bit-identical to CE; 2N smoke 0 NaN, ~2.8% cost) and ported to the current `Loss` API in [`73aa6d2690`](https://github.com/saforem2/torchtitan/commit/73aa6d2690). `agpt_80b_zloss` was unlaunchable until the LR-guard fix ([`e29bcbcb0`](https://github.com/saforem2/torchtitan/commit/e29bcbcb0)). No 80B z-loss run at production dp found in docs (inference). | [summaries/2026-08-31.md](./summaries/2026-08-31.md) §9; [../zloss.py](../zloss.py); [journal.md](./journal.md) L2186-2189 |
| Q5 | **SophiaG divergence: why, and why metastable?** | 30B SophiaG diverged 4/4 at random steps (1048, 1176, 1071, ~1550), one with RNG pinned and zero precursor excursions. The bad regime is "metastable, not absorbing": one diverged arm recovered fully. Meeting notes propose closing SophiaG at 30B unless someone wants Hessian instrumentation. Never root-caused. | [guides/known-bugs/sophiag-stochastic-divergence-30b.md](./guides/known-bugs/sophiag-stochastic-divergence-30b.md) L76, L239; [experiments/optimizer-comparison/README.md](./experiments/optimizer-comparison/README.md) L789; [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `## 2026-08-31` topic 4 |
| Q6 | Why did SophiaG `8574385` NaN at 1e-6 (below its finder optimum)? | Open. Effective LR at death was 3.87e-9. Replaying its exact LR trajectory at dp=96 was clean (`12474765`), so at least one more variable (dp, seed) matters. | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) "Why SophiaG failed at a safe LR" |
| Q7 | **10B resume is not bit-exact on Aurora** | Smoke `9155226` (tree [`b830fc453`](https://github.com/saforem2/torchtitan/commit/b830fc453)): 10B resumed but `max_abs_diff=0.21546`, `RESUME_MISMATCH` (cont `10.54936` vs r2 `10.33390`). Logged as unresolved. Sunspot `12486089` saw the 10B "ok but not bit-comparable run to run" on [`6314d451f`](https://github.com/saforem2/torchtitan/commit/6314d451f). Both point at nondeterminism in the 10B path specifically (inference). | [journal.md](./journal.md) L24; `HANDOFF-2026-12-02-omp.md` (untracked) §3 |
| Q8 | 4B smoke resume never checked on Aurora (cause fixed 2026-12-05, [`b31863343`](https://github.com/saforem2/torchtitan/commit/b31863343); rerun pending) | `9155226` 4B resume leg died in `torch.compile` (`OSError: [Errno 9] Bad file descriptor`, rank 9 SIGKILL). Aurora TP2/MoE-EP exited `rc=137` after training completed (`9155212`). | [journal.md](./journal.md) L23-24 |
| Q9 | 20B `step-3000` fork started at loss `6.03` | Seat 5 of `9107532`: step 3001 loss `6.02834`, grad norm `19.5` -> `60.5` at 3003; recovered to `2.65` by 3447. "Not explained yet." | [journal.md](./journal.md) L67-70, L109 |
| Q10 | 2B poisoned trajectory: first non-finite tensor at step 39,943 | Q4 priority #1 in the INCITE report. Production sidestepped it via the `-REAL-fixedpos` fork, which saved `step-40000` past 39,943. No doc found that names the first non-finite tensor (inference: not done). | [summaries/2026-Q3-incite.md](./summaries/2026-Q3-incite.md) §6.2, §7.1; [journal.md](./journal.md) L383 |
| Q11 | **Large-batch under-training (2B 256N vs 512N)** | At matched tokens 256N beats 512N by 3-8pp HellaSwag; at matched steps they are indistinguishable. Both used SophiaG LR 2.28e-5 tuned for GBS 6144. Explanation is "classic large-batch under-training"; LR was never re-tuned for GBS 12288. | [evals/agpt/2b/README.md](./evals/agpt/2b/README.md) `## v2 256N vs v2 512N` (L56-80); [production/agpt/2b/n256/README.md](./production/agpt/2b/n256/README.md) L75-78 |
| Q12 | Does Mano's lead survive a decay phase? | The 30B comparison was constant-LR by design (Mano -0.143 nats at 10B tokens). The prior is "Mano/Muon win short runs, AdamW wins in decay". Named the single highest-value open optimizer question; never run. | [experiments/optimizer-comparison/2026-09-18-olmo2tok-ladder-plan.md](./experiments/optimizer-comparison/2026-09-18-olmo2tok-ladder-plan.md) "open questions" 1; [summaries/2026-Q3-incite.md](./summaries/2026-Q3-incite.md) §7.3 |
| Q13 | Muon as a real training arm at scale | Won the 2B speedrun; 30B LR measured; 30B "Muon" was a 21.5%-of-params hybrid and the full version does not run. `muon_ffn` (95.3%) wired but no training result recorded. | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `### 9. Muon at 30B is a 21.5% hybrid`; [journal.md](./journal.md) L2558-2562 |
| Q14 | `_EMBEDDING_INIT` at `std=1.0` | Flagged as an open follow-up independent of dtype in the 30B-exp work. | [production/agpt/30b-exp/EXPERIMENTS.md](./production/agpt/30b-exp/EXPERIMENTS.md) L185 |
| Q15 | 80B compile + AC `DeviceMesh` assertion at 80B corner | Not blocking (configs pinned `partial_dtensor`, [`b2ff09632`](https://github.com/saforem2/torchtitan/commit/b2ff09632)). Compiled `agpt` TP=2 ran green on frameworks RC at 2N (`8789506`), but the 80B corner was never re-run, so `--compile.no-enable` should not be retired for 80B on that evidence. | [TODO.md](./TODO.md) §2; [guides/known-bugs/agpt-full-dtensor-vc-check.md](./guides/known-bugs/agpt-full-dtensor-vc-check.md) |

#### 8.1.2 Evaluation

| # | Question | Current state | Pointer |
|---|---|---|---|
| E1 | **MMLU sits inside a letter-prior band** | p(A,B,C,D) ~ (0.37, 0.32, 0.20, 0.11). Always-D = 0.2689 beats all 12 agpt-2B configs (0.2413-0.2655). "Do not gate 2B promotion on MMLU." Letters-vs-text scoring was the untested second explanation (`12474379`); a follow-up doc [`mmlu-letter-vs-answer-2026-12-01.md`](./evals/mmlu-letter-vs-answer-2026-12-01.md) lives on unmerged [PR #124](https://github.com/saforem2/torchtitan/pull/124). | [evals/mmlu-letter-prior-gating.md](./evals/mmlu-letter-prior-gating.md); [evals/mmlu-letter-prior-at-chance.md](./evals/mmlu-letter-prior-at-chance.md); `HANDOFF-2026-12-02-omp.md` (untracked) §2 ([#124](https://github.com/saforem2/torchtitan/pull/124)) |
| E2 | 4B/10B MMLU flat while commonsense climbs | 4B MMLU-5 0.2594 -> 0.2522 over steps 5k-35k while HellaSwag 0.465 -> 0.661; 10B 0.268 -> 0.254 while HellaSwag 0.489 -> 0.686. Same pattern as the 2B. Consistent with E1 (inference). | [journal.md](./journal.md) L34-35 |
| E3 | **20B MMLU-5 crashes every step** with XPU `UR_RESULT_ERROR_OUT_OF_RESOURCES` in lm-eval's loglikelihood pass | 20B-512, 20B-256 and the step-3000 fork: no MMLU values at all. lm-eval continues, so jobs "succeed". No fix recorded. | [journal.md](./journal.md) L36-38 |
| E4 | ~~2B MMLU missing at step 43000~~ | Closed 2026-12-06: backfilled 2026-12-04 17:14 UTC (0.2424, job unrecorded); `9176241` rerun 0.2428. | [journal.md](./journal.md) 2026-12-06 |
| E5 | **CPT 60/40 FWE "kind-shift"**: did it help? | CPT-FWE chain finished 190,734 steps (`12485861`). MMLU answer-text +0.0016 over the MDS parent; behavior panel slightly worse on 3/5 tasks. "Do not claim gains from CPT." CoT at 136,800 = 0.0 (6/6 probes). The 150k G1-G4 gate in the ledgers was never formally closed in a doc (inference). | `HANDOFF-2026-12-02-omp.md` (untracked) §5; [run-ledger/13-eval-harness-closeout.md](./run-ledger/13-eval-harness-closeout.md); [run-ledger/01-cpt-frontier.md](./run-ledger/01-cpt-frontier.md) §2.1; [production/sft/fineweb-edu-60-40-kind-shift.md](./production/sft/fineweb-edu-60-40-kind-shift.md) |
| E6 | Can the current corpus produce MMLU at any token count? | The 30B-exp proposal argues no and wants a 1B proxy gate per mix. The central data hypothesis is "Untested -- needs a real run (exp03)"; exp03 is design-only. | [production/agpt/30b-exp/EXPERIMENTS.md](./production/agpt/30b-exp/EXPERIMENTS.md) L22-35; [production/agpt/30b-exp/exp03-1b-proxy-design.md](./production/agpt/30b-exp/exp03-1b-proxy-design.md) |

#### 8.1.3 Data / infrastructure correctness

| # | Question | Current state | Pointer |
|---|---|---|---|
| D1 | **BlendCorpus <-> Megatron parallelism aliasing** | Latent. PP (sampler underfeeds by 1/N), CP->SP aliasing (global batch divided by `cp`), `dp_world_size` double source, two parallel-state systems. Only safe because production is pure FSDP/HSDP. agpt CP landed ([`c269b6423`](https://github.com/saforem2/torchtitan/commit/c269b6423)) and CP2 smokes pass, but those smokes may not use the BlendCorpus path; no doc says the aliasing was re-audited for CP (inference). | [TODO.md](./TODO.md) §6 (second "6"); [guides/known-bugs/blendcorpus-megatron-aliasing.md](./guides/known-bugs/blendcorpus-megatron-aliasing.md) |
| D2 | Grain/v2 dataloader state does not restore across a DP-degree change | Workaround `--checkpoint.exclude-from-loading dataloader` (breaks data position). | [journal.md](./journal.md) L129, L362 |
| D3 | Data-mix flavors are broken | 7 `agpt_2b_mds_mix_*` arms raise `NotImplementedError` (`blendcorpus_builder.py:242`; `config_registry.py:463,1375`). Upstream `DatasetMixConfig` mixes by element, not token, so a naive port would change what the experiment measures. `HFDataSource` gone from core. `c4_test` debug config also raises. | [upstream-sync-80th-status.md](./upstream-sync-80th-status.md); [guides/known-bugs/datamix-hfdatasource-gone.md](./guides/known-bugs/datamix-hfdatasource-gone.md); [../blendcorpus/blendcorpus_builder.py](../blendcorpus/blendcorpus_builder.py) |
| D4 | 20B-512 data replay | The chain resumed 73 times, each restarting the data stream at sample 0, so ~89% of its tokens are replays. Fixed going forward by `-fixedpos` forks ([PR #66](https://github.com/saforem2/torchtitan/pull/66)), but the pre-fix 20B-512 trajectory is compromised. | [journal.md](./journal.md) L143; [guides/blendcorpus-resume-position.md](./guides/blendcorpus-resume-position.md) |
| D5 | MLA MoE not ported to the [#4121](https://github.com/pytorch/torchtitan/pull/4121) fold | Open known bug. | [guides/known-bugs/moe-mla-not-ported-to-4121-fold.md](./guides/known-bugs/moe-mla-not-ported-to-4121-fold.md) |
| D6 | XPU determinism depends on rank count x seq len | Known bug; relevant to every "bit-exact" claim. | [guides/known-bugs/xpu-determinism-rank-seqlen-interaction.md](./guides/known-bugs/xpu-determinism-rank-seqlen-interaction.md) |

---

### 8.2 Planned but not done

#### 8.2.1 Production / infra

| Item | Status 2026-12-04 | Pointer |
|---|---|---|
| **Replica-aware DCP load ([#114](https://github.com/saforem2/torchtitan/issues/114) fix)** | Root cause found (HSDP read amplification: 512 replicas each read 12-chunk tensors, ~29 TB per 4B load). Fix [`replica_aware_load.py`](../replica_aware_load.py) merged via [PR #118](https://github.com/saforem2/torchtitan/pull/118) ([`924b3b80f7`](https://github.com/saforem2/torchtitan/commit/924b3b80f7), 2026-12-04); the production pin runs the [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac) backport. **Done** (pending a merged-tree smoke on Aurora). Load ladder 147 s (64N) -> 614 s (512N). Doc status line still says "fix in testing". | [guides/known-bugs/dcp-load-stall-6144-ranks.md](./guides/known-bugs/dcp-load-stall-6144-ranks.md); [journal.md](./journal.md) L212-227, L83-87; `HANDOFF-2026-12-02-omp.md` (untracked) §2 |
| **20B-512 `dcp_save` segfault ([#115](https://github.com/saforem2/torchtitan/issues/115))** | Open. Plan-exchange benchmarks: size alone does not explain it (Sept stack saved ~2.6 GB plans at 6144 ranks). "No fix designed yet." Worked around by moving the seat to 256N and the `-fixedpos` fork. | [guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md](./guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md); [journal.md](./journal.md) L131-133, L110 |
| Move production off pinned clones onto `origin/ezpz` | Blocked on: torch 2.13 venv cannot import post-sync `ezpz` (`torch.distributed.set_timeout`); 2B/20B padded `Shard(0)` OOM on fused `w13` (needs `dp_replicate=3` or a non-padding fallback); `ur-shim`; node-local torch 2.16 runtime. Pins: `151f305` (20B), [`dc6c150`](https://github.com/saforem2/torchtitan/commit/dc6c150) (4B/10B), [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac). Tree renamed `--lr-scheduler.*` -> `--optim.lr-scheduler.*`; umbrella script still uses the old name. | [journal.md](./journal.md) L331-373, L414; `HANDOFF-2026-12-02-omp.md` (untracked) §1, §4 |
| Umbrella relaunch chain | `9155162` ran 2026-12-05/06; `9176336` ran 2026-12-10/11 to walltime; `9176668` still `Q` as of 2026-12-12. | [journal.md](./journal.md) 2026-12-12; [production/README.md](./production/README.md) |
| `CKPT_INTERVAL` 100 -> 500 for 4B | Would cut 4B save overhead ~45% -> ~13% of wall time. "Not applied." | [journal.md](./journal.md) L414 |
| `SYCL_UR_USE_LEVEL_ZERO_V2=1` in production | Fixes Sunspot `ur_die` at step 1 (0/13 vs 8/11 crashes). Throughput under v2 never measured; production does not set it. | [journal.md](./journal.md) L151, L112, L179 |
| Smoke harness: per-trial log dir | Repeated trials in one job share checkpoints. Open. | [journal.md](./journal.md) L180 |
| Aurora 20B 8N smoke at 4h walltime | `9149468` timed out `rc=124` at 0 steps on [`6314d451f`](https://github.com/saforem2/torchtitan/commit/6314d451f); "not yet rerun". Superseded for [`b830fc453`](https://github.com/saforem2/torchtitan/commit/b830fc453) by Sunspot 8N `12486357` (ok), but Aurora 20B at the merged tree still not shown in docs (inference). | `HANDOFF-2026-12-02-omp.md` (untracked) §3, §8 |
| Polaris venv with pinned `attn-gym@755691f` | Sam chose "copy venv, pin in the copy". The 2026-12-03/04 Polaris 2B/TP2/CP2/MoE-EP smokes passed, so some env now works; 4B `7911951` and evals `7910536`/`7910537` still queued; 10B row "blocked outright". | `HANDOFF-2026-12-02-omp.md` (untracked) §3; [journal.md](./journal.md) L25 |
| RL venv rebuild for torchmonarch `>=0.8` | Upstream [#6199](https://github.com/pytorch/torchtitan/pull/6199) needs it; RL venvs on `0.6`/`0.7`. Sunspot `rl-vllm` venv also broken (missing `core.py` files). | [journal.md](./journal.md) L97-98, L113; `HANDOFF-2026-12-02-omp.md` (untracked) §5 |
| Upstream sync | Two syncs merged 2026-12-03 ([#125](https://github.com/saforem2/torchtitan/pull/125) [`71be5f9f4`](https://github.com/saforem2/torchtitan/commit/71be5f9f4), [#126](https://github.com/saforem2/torchtitan/pull/126) [`39474cff7`](https://github.com/saforem2/torchtitan/commit/39474cff7)). Upstream keeps moving; each sync needs a 4-machine smoke. | [upstream-sync.md](./upstream-sync.md); [journal.md](./journal.md) L5-7 |
| [PR #124](https://github.com/saforem2/torchtitan/pull/124) (production/eval docs, MMLU letter-vs-answer, eval charts) | Open; needs Sam. | `HANDOFF-2026-12-02-omp.md` (untracked) §2 |
| `ezpz-cpt111k-eval-sft` commits need a PR | 20+ commits not on `ezpz`; Sirius `~/torchtitan` runs from it. | [journal.md](./journal.md) L111, L172, L178 |
| Aurora scaling rows 1024N/2048N/4096N | Blocked on `set_determinism` init crash on the bare-launch path; MoE arms on Aurora never swept. | [TODO.md](./TODO.md) §4 |
| ALCF tickets drafted, not sent | `8784460` not scheduling (written, not sent per 08-31 notes); `8756070` `Exit_status=-14` ("Draft ticket below, NOT yet sent"). | [ops/alcf-ticket-8784460-not-scheduling-20260830.md](./ops/alcf-ticket-8784460-not-scheduling-20260830.md); [guides/known-bugs/aurora-job-8756070-exit-14.md](./guides/known-bugs/aurora-job-8756070-exit-14.md) L3 |
| 2B autoretry async-checkpoint default | Flagged TODO 2026-07-06 (XPU-broken `new_group(gloo)`); workaround `CHECKPOINT_ASYNC_MODE=disabled`. No doc closes it (inference). | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `## 2026-07-06` §2 |

#### 8.2.2 MoE (TODO.md §3)

| Item | Status | Pointer |
|---|---|---|
| CP for MoE | Not done | [TODO.md](./TODO.md) §3 "Still open" |
| Per-block vs loss-only compile | Not done | same |
| Float8 (`Float8GroupedExpertsConverter`) | Not done | same |
| LBS / batch-size sweep | Not done; the listed commands use dead flags (`--training.local_batch_size`) | same; [guides/known-bugs/dead-cli-flags-in-repo-root-pbs.md](./guides/known-bugs/dead-cli-flags-in-repo-root-pbs.md) |
| Compiled, production-shape 10B EP=12 throughput result | Q4 priority #4. EP=12 dies on this stack (`12473367`); Sonic vs BMM compiled comparison is "directional, not a production-shape EP=12 result". | [summaries/2026-Q3-incite.md](./summaries/2026-Q3-incite.md) §7.4; [production/moe/10b_2b_sdpa_ep/README.md](./production/moe/10b_2b_sdpa_ep/README.md); [experiments/moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md) |
| `sycl_sonic` expert-backend port | "A day of glue": `EzpzRoutedExperts` forwarding scores/indices/mesh, build aurora_moe `ParallelMesh`, prebuild 4 SYCL kernels. Both gating questions answered yes (`8836014`, `8836277`). | [experiments/sonic-port-feasibility.md](./experiments/sonic-port-feasibility.md) |

#### 8.2.3 Post-training (2B)

| Item | Status | Pointer |
|---|---|---|
| Unified instruct model (IFEval + MMLU + GSM8K) | Plan only. Phase 1 audit/re-score, Phase 2 broad CoT distill, Phase 3 RL gated on CoT > 0.15. Deliverables today: `checkpoint-900` (IFEval 0.253) and B2 `checkpoint-93` (0.205 GSM8K-CoT). | [production/POST-TRAINING-PLAN.md](./production/POST-TRAINING-PLAN.md) |
| Broad-distill SFT (`distill_cot_mix`, 36.9k seqs @8192) | Pretokenized (`12483443`); training "waits for the CPT 50k checkpoint". No training result found. | [production/README.md](./production/README.md) post-training table; [run-ledger/08-sft-broad-distill-unpark.md](./run-ledger/08-sft-broad-distill-unpark.md) |
| SFT A/B (MDS parent vs CPT `step-190734`) | **Invalid as run**: TRL + FSDP2 full-shard fp32 corrupted embeddings/lm_head in training (drift 0.44/1.5). 4N-vs-2N drift job `12486082` "result not observed yet". | `HANDOFF-2026-12-02-omp.md` (untracked) §5 |
| SFT above 8N | 2B-256N-base SFT blocked by deterministic 384-rank oneCCL / GPU page fault at 32N. Team decision ("file ticket or accept 8N") never recorded. | [production/README.md](./production/README.md) post-training table; [experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md](./experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md); [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) decision 3 |
| GRPO on B2 at Aurora `prod` | Sunspot 2-host gate passed (`12479177`, Gloo); "Aurora `prod` gate still required". | [production/README.md](./production/README.md) RL rows; [production/rl/README.md](./production/rl/README.md) |

#### 8.2.4 Meeting-note action items still unchecked

The last `### Action items` block (L2508-2520, early-May era) has five `- [ ]`
items. Their current status:

| Item | Status | Pointer |
|---|---|---|
| Smoke-test `EzpzValidator` on `agpt_2b` | Validator exists and runs in smokes ([`09c1caea0`](https://github.com/saforem2/torchtitan/commit/09c1caea0) touches its test stub); but production 2B runs with `--validator.no-enable` after the validator-seat collective hang. Effectively unresolved for production. | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) L2510; [journal.md](./journal.md) L267-269 |
| Push [pytorch/torchtitan#3204](https://github.com/pytorch/torchtitan/pull/3204) (TP loss reporting) | No doc records it merged (inference: still carried locally via [`a24ed2e1`](https://github.com/saforem2/torchtitan/commit/a24ed2e1)/[`a0b9b13d`](https://github.com/saforem2/torchtitan/commit/a0b9b13d)). | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) L2512; [guides/loss-reporting-tp-dist-reduce.md](./guides/loss-reporting-tp-dist-reduce.md) |
| LocalMapConfig repro for 80B compile+AC+TP=2 | Not done; superseded in priority (see Q15). | same, L2514 |
| Held-out validation-loss cadence on production | Never decided. | same, L2516 |
| ALCF ticket for `shepherd died from signal 9` NODE_FAIL | No record of a ticket. | same, L2517 |

Unresolved team decisions from the 2026-07 and 2026-08 entries: 80B interim
fp32 path vs wait; who owns 80B Wall 2 (256N/dp=768 `NotPresent` init
segfault); stage-2 upsample-weight owner; peer scorecard; RL milestone
([meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) L2170-2207;
`## 2026-08-31` discussion topics 1-4).

---

### 8.3 Loose ends: started, then dropped or parked

| Item | Dropped at | Last state | Pointer |
|---|---|---|---|
| **80B production** | No production run since 2026-07; not in any umbrella seat. | Blocked by Q1. No 80B checkpoint restored on current software (not in the [`e3520c057`](https://github.com/saforem2/torchtitan/commit/e3520c057) ConfigLoader validation matrix). | [production/agpt/80b/README.md](./production/agpt/80b/README.md) 2026-10-01 note |
| 2B stage-2 dolmino chains (512N and 256N) | Idle since 2026-08-26 | 512N at 22,384 (94.3% of 2.39T stage-2); 256N at 28,032. Never resumed. | [production/README.md](./production/README.md) glance table; [production/cpt/README.md](./production/cpt/README.md) |
| 2B 512N `from9200` constant-LR fork | Idle | 38,363 steps. No stated plan. | [production/README.md](./production/README.md) glance table |
| **Polaris 20B chain** | 2026-10-18 (last progress), re-arm failed 11-01/11-02 | Step 6800. `7803246` died `No module named 'torch_remat'`; `7803247` unknown Lmod module, exit 2. "Nothing 20B is queued on Polaris." | [production/polaris/README.md](./production/polaris/README.md) header |
| Sirius 5B/10B hedge | Last entry 2026-11-14 | 5B at 7454 (`33487` lineage), 10B fresh-restarted after a Gloo crash at step 200. 2026-12-03: "Sirius unreachable from mbph / Aurora / Sunspot / Polaris." Chains `4b_sirius_2`/`10b_sirius_8` unchanged in the metrics store. | [journal.md](./journal.md) L430-468, L25, L28 |
| Sirius integration smokes | Never ran for [`fb1d2ba4`](https://github.com/saforem2/torchtitan/commit/fb1d2ba4) / [#97](https://github.com/saforem2/torchtitan/pull/97)-[#112](https://github.com/saforem2/torchtitan/pull/112); no final report for [`6314d451f`](https://github.com/saforem2/torchtitan/commit/6314d451f). | Needs interactive SSH auth + `--comm.train-timeout-seconds=1800`. | [handoff-2026-11-19.md](./handoff-2026-11-19.md); `HANDOFF-2026-12-02-omp.md` (untracked) §3 |
| GRPO on B2 ckpt-93 ([`rl_grpo_b2_2n.sh`](../scripts/rl_grpo_b2_2n.sh)) | Launched 2026-11-11 (`12483252`) | "no result recorded". | [production/README.md](./production/README.md) post-training table |
| OLMo-3 tokenizer optimizer ladder (5B/10B/30B, adamw/mano/muon) | 2026-09-18 | "first 12 LR-finder jobs crashed in runtime preflight; training arms NOT submitted." Q4 priority #3. Sirius LR-finder CSVs (`muon-10b-33543.csv`, `sophiag-5b-33542.csv`) are untracked in `sirius-lrf-20251115/`. | [experiments/optimizer-comparison/2026-09-18-olmo2tok-ladder-plan.md](./experiments/optimizer-comparison/2026-09-18-olmo2tok-ladder-plan.md) header; [summaries/2026-Q3-incite.md](./summaries/2026-Q3-incite.md) §7.3 |
| Data-mix Wave-1 (owm/edu diversity) | Deferred at the 80th sync (2026-08) | 7 arms raise by design (D3). | [upstream-sync-80th-status.md](./upstream-sync-80th-status.md) |
| Synthetic-summary data generation | POC (2026-07-11) | detok + retok round-trip confirmed lossless on a 1787-doc slice; no large generation run, no training on synthetic data found. | [experiments/synthetic/aurora/2026-07-11-summarize-olmo-mix-poc.md](./experiments/synthetic/aurora/2026-07-11-summarize-olmo-mix-poc.md); [../synthetic/README.md](../synthetic/README.md) |
| 30B flagship proposal | 2026-08 .. 09 | exp01/02/04-08 DONE; exp03 (1B proxy) design-only; "HSDP fails at this size" open. Not adopted as production. | [production/agpt/30b-exp/README.md](./production/agpt/30b-exp/README.md); [production/agpt/30b-exp/EXPERIMENTS.md](./production/agpt/30b-exp/EXPERIMENTS.md) |
| Umbrella init `std::bad_alloc` | Last falsifiable test proposed 2026-08 (`LAUNCH_STAGGER=180`) | Doc status **OPEN**; no record the stagger test ran. | [guides/known-bugs/umbrella-bad-alloc-init.md](./guides/known-bugs/umbrella-bad-alloc-init.md) L43; [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `### 9. Standing items` |
| Speedrun crashes (Muon short-decay/fast-warmup, QK-Norm variants, exit 143 at startup) | 2026-04-26 | "Need to investigate" -- never revisited. Softcap results invalid (local loader memorized under FlexAttention). | [journal.md](./journal.md) `## 2026-04-26` "Failed Experiments"; `## 2026-04-27` Round 4 |
| W&B gap backfill (one synthetic run per gap) | Plan only | Superseded in practice by the on-disk metrics store with `olog_fallbacks` (inference). | [notes/wandb-gap-backfill-plan.md](./notes/wandb-gap-backfill-plan.md); [production/metrics/README.md](./production/metrics/README.md) |
| Sunspot smoke-log deletions (~5.4 TB) | 2026-12-01, blocked by local permission checker | Approved by Sam but not executed; needs re-authorization and a shown file list. | `HANDOFF-2026-12-02-omp.md` (untracked) §7 |
| CPT-FWE gate (G1-G4 at 150k) | Ledgers 2026-11-16 | Chain ran to completion instead; gate outcome not written up as such (inference). | [run-ledger/09-gate-rl-probe.md](./run-ledger/09-gate-rl-probe.md); `HANDOFF-2026-12-02-omp.md` (untracked) §5 |
| 80B fp32 interim production path | Raised 2026-07 as a team decision | No decision recorded; fp32 is "the only 80B config with confirmed clean training". | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) decision 1 (L2170); [production/agpt/80b/README.md](./production/agpt/80b/README.md) |

Closed since first raised (do not re-open without new evidence):

| Item | Closed by | Pointer |
|---|---|---|
| 20B-256 NaN at 22740 / 2B NaN at 43071 recurring | 9146603 heads are 24,393 and 45,953, past both steps (inference from heads) | [journal.md](./journal.md) L12-14, L108 |
| MoE EP=2 FSDP `default_pg` failure | [#110](https://github.com/saforem2/torchtitan/pull/110) [`b46660d65`](https://github.com/saforem2/torchtitan/commit/b46660d65) | [journal.md](./journal.md) L208, L301 |
| MoE TP>1 | [`6e4e1996f`](https://github.com/saforem2/torchtitan/commit/6e4e1996f), job `8792615` | [TODO.md](./TODO.md) §3 |
| HybridEP | WONTFIX, NVIDIA-only | [guides/known-bugs/hybridep-is-nvidia-only.md](./guides/known-bugs/hybridep-is-nvidia-only.md) |
| 30B compiled-resume `vc_check` | `full_dtensor` failure; pinned `partial_dtensor` | [production/agpt/30b-exp/README.md](./production/agpt/30b-exp/README.md) header |
| Sunspot CPT resuming the wrong chain | [`afafc7e93`](https://github.com/saforem2/torchtitan/commit/afafc7e93) | [journal.md](./journal.md) L271-273 |
| bf16-master RMSNorm freeze | `training.dtype=float32` default | [guides/training-dtype-bf16-norm-freeze.md](./guides/training-dtype-bf16-norm-freeze.md) |

---

### 8.4 Side experiments and sandboxes

| Experiment | What | Status | Result | Pointer |
|---|---|---|---|---|
| **Optimizer comparison, 30B** | AdamW vs Mano vs SophiaG, GBS 960, constant LR, 26.2B params, OLMo-2 tokenizer | COMPLETE 2026-08-29 | Mano -0.143 nats at 10B tokens, -0.075 at 23.59B; implied AdamW crossover ~35-40B. SophiaG disqualified (4/4 divergence). Single seed, no decay phase. | [experiments/optimizer-comparison/README.md](./experiments/optimizer-comparison/README.md) |
| OLMo-3 tokenizer ladder | 5B/10B/30B x adamw/mano/muon at GBS 6144 | Stalled at LR-finder preflight | none | [experiments/optimizer-comparison/2026-09-18-olmo2tok-ladder-plan.md](./experiments/optimizer-comparison/2026-09-18-olmo2tok-ladder-plan.md) |
| **muP** | Width-transfer parametrization for agpt | Coordinate check passed; LR transfers within one grid step 1536 -> 6144; 30B stage 5 ran 1,081 steps, 0 NaN | Not adopted in production. muP does not address SophiaG instability. README header still says "DESIGN. Nothing implemented." (stale, see 8.7). | [experiments/mup/README.md](./experiments/mup/README.md) §5.7; [journal.md](./journal.md) L2595-2605, `## 2026-08-30` (L2677) |
| LR finder | Smith/Gugger sweep ported from Megatron-DeepSpeed | Tool works; several pitfalls | Bypasses the LR scheduler. Window must reach the blow-up cliff (Muon cliff ~5.68e-3 at 2B; a 1e-3 top finds nothing and exits 0). `find_optimal_lr` returns many candidates; `cands[0]` is often noise. 80B: SophiaG optimum ~2.5e-6, onset ~4.6e-6. | [experiments/lr-finder/README.md](./experiments/lr-finder/README.md) L112; [experiments/lr-finder/agpt/80b/README.md](./experiments/lr-finder/agpt/80b/README.md); [../lr_finder.py](../lr_finder.py) |
| **Competitions / speedruns** | agpt_2b, 2N/8N, 1000 steps and 10B tokens | 4 rounds done (2026-04) | 2N 1000 steps: Muon 3.557 / AdamW+QK-Norm 3.569. 8N 10B: AdamW 2.711. r5: Mano 6e-4 2.776. Muon 35% slower/step. QK-Norm gain washes out at 10B (0.009). ReLU^2 and SPAM lose. | [competitions/README.md](./competitions/README.md); [journal.md](./journal.md) `## 2026-04-26`, `## 2026-04-27` |
| **Anneal schedule A/B** | 2B MDS fork, flat vs WSD-to-0, 10B tok/arm, Sunspot 32N | DONE 2026-07-29 | Flat beats WSD on both bases (+0.014 / +0.020 FineMath NLL). Overturns the data-strategy memo's "anneal is the lever". | [experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md](./experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md); [notes/data-strategy-after-olmo-mix-2026-07.md](./notes/data-strategy-after-olmo-mix-2026-07.md) |
| **Data-mix experiment** | Same base, math/edu blends | DONE 2026-07-29 (wave 0); wave 1 deferred (D3) | 75% open-web-math / 25% fineweb-edu keeps ~all math and ~all edu gain; pure edu forgets math. | same doc; [upstream-sync-80th-status.md](./upstream-sync-80th-status.md) |
| Dolmino CPT sweep (2B-256 base) | dolmino-100 / olmo50-dolmino50 / olmo25-dolmino75 | Pilot complete; stage-2 chains idle since 08-26 | Loss 2.49 vs olmo plateau 2.80, but HellaSwag -7.4pp, ARC-E -10.4pp at step 5960 (`8647850`); MMLU did not move at gentle LR. | [production/cpt/README.md](./production/cpt/README.md); [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `### 8. Dolmino stage 2 DID run` |
| CPT-FWE 60/40 on 2B MDS (Sunspot 4N) | FineWeb-Edu/open-web-math, 100B tok | COMPLETE 190,734 (`12485861`) | No claimable gain (E5). | [run-ledger/01-cpt-frontier.md](./run-ledger/01-cpt-frontier.md); `HANDOFF-2026-12-02-omp.md` (untracked) §5 |
| Synthetic data | Summarize olmo-mix with Llama-3.1-8B, retok | POC only | Round-trip lossless; quality read only | [experiments/synthetic/aurora/2026-07-11-summarize-olmo-mix-poc.md](./experiments/synthetic/aurora/2026-07-11-summarize-olmo-mix-poc.md) |
| **MoE 10B / 12B-2A** | `moe_10b_2b_sdpa` family, 36 experts top-3 | Correctness settled on 4 machines; EP=12 fails on XPU; HF export done | 12B-2A step-27000 exported (`8900883`), paired HF eval MoE +2.73pp equal-task over dense 2B/50K. Production EP=12 plan withdrawn. | [experiments/moe/README.md](./experiments/moe/README.md); [experiments/moe-expert-backends-4machine.md](./experiments/moe-expert-backends-4machine.md); [production/moe/10b_2b_sdpa_ep/README.md](./production/moe/10b_2b_sdpa_ep/README.md); [guides/known-bugs/moe-ep-a2a-degrades-with-size.md](./guides/known-bugs/moe-ep-a2a-degrades-with-size.md) |
| Sonic port | `aurora_full_sonic` expert backend | Feasibility settled, port not done | EP>1 OK on torch 2.15; rank orderings agree at EP 2/8/12 | [experiments/sonic-port-feasibility.md](./experiments/sonic-port-feasibility.md) |
| **30B experiments (30b-exp)** | Proposed next flagship, Sunspot | exp01/02/04-08 DONE, exp03 design | 2000/2000 steps, loss 12.03 -> 2.115, ~28% MFU; 1.42% MFU lost per doubling (2B: 13.96%); OLMo-2 tokenizer beats custom 64k; HSDP fails. +4.81 sigma combined over random at step 2000. | [production/agpt/30b-exp/README.md](./production/agpt/30b-exp/README.md); [production/agpt/30b-exp/EXPERIMENTS.md](./production/agpt/30b-exp/EXPERIMENTS.md) |
| 30B Sunspot backend reconstruction / AdamW canary | 26.2B fresh-start FSDP OOM diagnosis | 2026-09-25/30 | Transient memory pressure in first all-gather / backward reduce-scatter, not DCP corruption. | [journal.md](./journal.md) `## 2026-09-25`, `## 2026-09-30` (L1150, L1197) |
| Block-causal attention, BF16 ZeRO-1 storage, TT vs MDS (Sunspot) | Loss A/Bs at AGPT-2B | 2026-11-03..05 | Block-causal stays opt-in. | [journal.md](./journal.md) L546-664 |
| Multi-host RL (Monarch + TorchStore + vLLM) | GRPO, trainer and generator on separate hosts | Validated on Sunspot | Gloo is the only validated cross-host transport; MonarchRDMA SIGSEGV (`12478722`). STaR stage 3 failed promotion (37/200 vs 43/200). | [experiments/2026-09-25-sunspot-multihost-rl-validation.md](./experiments/2026-09-25-sunspot-multihost-rl-validation.md); [experiments/2026-09-25-mds154391-stage3-star.md](./experiments/2026-09-25-mds154391-stage3-star.md) |
| Architecture tweaks (softcap, ReLU^2, QK-Norm, WSM merge) | 2B, 2026-04 | Shelved | Softcap: FlexAttention falls back to eager on XPU (4x slower). ReLU^2 worse. QK-Norm marginal at 10B. | [journal.md](./journal.md) `## 2026-04-27` "Architecture Tweaks" |

---

### 8.5 Pain points and functionality oddities

#### 8.5.1 Scheduler / machine

| Oddity | What actually happens | Pointer |
|---|---|---|
| PBS `free` != usable | Sunspot nodes report healthy with no comment; jobs silently requeued for hours. | [journal.md](./journal.md) `## 2026-09-06` (L2440) |
| `Exit_status = -3` = bad rack | `tegu:home` mount check offlines rack `x1921` nodes; not your script. | [guides/known-bugs/sunspot-home-mount-check-offlines-nodes.md](./guides/known-bugs/sunspot-home-mount-check-offlines-nodes.md) |
| `Exit_status = -14` = sister fail | 2098N job killed at 9h13m by one node; non-rerunable jobs are deleted. Use `qsub -r y` and `tolerate_node_failures=all` (current umbrellas do). | [guides/known-bugs/aurora-job-8756070-exit-14.md](./guides/known-bugs/aurora-job-8756070-exit-14.md); [production/README.md](./production/README.md) umbrella 9146603 |
| Big asks do not seat | `8784460` (2098N) queued ~120 h at `score_boost=0` while a larger job started ahead. 12 h umbrellas used ~all their allocation; 24 h ones died young. Monday large-run boost needs >2048N. | [ops/alcf-ticket-8784460-not-scheduling-20260830.md](./ops/alcf-ticket-8784460-not-scheduling-20260830.md); [production/queue-wait-analysis.md](./production/queue-wait-analysis.md); [journal.md](./journal.md) L137 |
| `Not Running: Job would conflict with reservation or top job` | Polaris preemptable 4B `7911951` sits on this. | [journal.md](./journal.md) L25 |
| CXI `cxi0` I/O errors | Killed 4B seat 4 times in `9146603` (`OFI poll failed`). | [journal.md](./journal.md) L15 |
| Per-user eval cap | 5 running eval jobs on `capacity`; a watcher had to poll for a slot. | [journal.md](./journal.md) L32 |
| Quota | Sunspot `/lus/tegu` hit 0 bytes free after one smoke matrix (~2.6 TB of logs). Aurora `/lus/flare` AuroraGPT at 2,119,403,388,101 / 2,147,483,648,000 bytes (~1.93P of 2.00P soft, ~98.7% full, free ~32.7T), measured 2026-12-06 (earlier reading 2026-12-06 17:27 UTC was 1.961P; 2026-11-30 was 1.927P of 1.953P). | `HANDOFF-2026-12-02-omp.md` (untracked) §5; [journal.md](./journal.md) L241, L48 |

#### 8.5.2 Training runtime

| Oddity | What actually happens | Pointer |
|---|---|---|
| Idle watchdog vs slow I/O | `IDLE_TIMEOUT` (1800 s default) kills saves/loads that run longer: 20B `step-10900` saves (x4), 4B/10B 6144-rank loads. Conversely, oneCCL `pending requests` warnings keep the console fresh so a real collective hang never trips it. | [journal.md](./journal.md) L402, L269; [guides/bad-node-failover.md](./guides/bad-node-failover.md) |
| Empty checkpoint dirs | Killed saves leave `step-N/` with no `.metadata`; loaders skip them, but they must be quarantined so nothing else trusts them. | [journal.md](./journal.md) L19, L404 |
| Poisoned checkpoints | `step-22800` was saved after a NaN at 22741 with loss still finite; resume must pick `step-22700`. A NaN grad can precede a NaN loss by one step. | [journal.md](./journal.md) L57-62 |
| One `inf` zeroes every gradient | `clip_grad_norm_(error_if_nonfinite=False)` scales by `max_norm/inf = 0`. | [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) |
| Clipping fires every step on 80B | Every reported 80B `grad_norm` is pre-clip. | same |
| Warmup clamp voids short reproductions | torchtitan clamps `warmup_steps`; short repros silently run a different LR schedule. | [guides/known-bugs/warmup-clamp-silently-voids-short-reproductions.md](./guides/known-bugs/warmup-clamp-silently-voids-short-reproductions.md) |
| Padded `Shard(0)` OOM | 2B/20B fused `w13` rows (11008, 14336) not divisible by 12N; fallback stores the full row per rank (17.5 GiB/rank). | [journal.md](./journal.md) L333-348 |
| Validator seats hang | Only validator-enabled seats hung in FSDP prefetch all-gather; 2B runs `--validator.no-enable`. | [journal.md](./journal.md) L267-269 |
| Large-allocation init failures | `std::bad_alloc`, oneCCL KVS timeout, PALS RPC-forward failures at umbrella start. | [guides/known-bugs/umbrella-bad-alloc-init.md](./guides/known-bugs/umbrella-bad-alloc-init.md); [summaries/2026-Q3-incite.md](./summaries/2026-Q3-incite.md) §6.5 |
| Load contention | While 4B/10B 6144-rank loads run, co-scheduled training seats drop to ~4% MFU. | [journal.md](./journal.md) L387 |

#### 8.5.3 Silent failures (the recurring shape)

A check that returns the same answer whether or not the thing works. Six
instances in two days on 2026-09-16 alone.

| Instance | Pointer |
|---|---|
| `import` of 14 MoE flavors passed, 0/14 built | [journal.md](./journal.md) `## 2026-09-16` (L2125) |
| Grepping for a PyTorch patch marker matched text inside the `raise` the patch removes | same |
| Chain-depth monitor read `2` for 79 h with zero checkpoint progress | same |
| `[ -x .venv/bin/python ]` from a login node; base interpreter unmounted on compute | same |
| [`refresh_all.sh`](../scripts/refresh_all.sh) committed two empty charts (plotters loaded 0 steps) | [journal.md](./journal.md) L2954 |
| `config/manager.py` swallowed an `ImportError`; real cause was a class rename | [journal.md](./journal.md) `## 2026-04-28` "Why moe failed once first" |
| lm-eval keeps going after MMLU OOM; job reports success | [journal.md](./journal.md) L36 |
| MoE flex attention without `emit_positions` ran unmasked across documents | [summaries/2026-09-06.md](./summaries/2026-09-06.md) §3 |
| [`eval_mds_sweep.sh`](../scripts/eval/eval_mds_sweep.sh) never ran MMLU on the MDS chain | [journal.md](./journal.md) L3949 |
| Three code paths evaluated MMLU 0-shot | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `## 2026-08-31` header |

#### 8.5.4 Metrics, W&B, charts

| Oddity | Pointer |
|---|---|
| W&B gaps: crashed runs lose rows; the metrics store unions `.o`-log fallbacks (`olog_fallbacks`) that exist **only on Aurora**. Regenerate with [`utils/export_ground_truth.py`](../utils/export_ground_truth.py) there. | [production/metrics/README.md](./production/metrics/README.md); [../utils/export_ground_truth.py](../utils/export_ground_truth.py) |
| Run-id order is semantic: the last-listed run wins a contested step. | [journal.md](./journal.md) L3600; [production/polaris/README.md](./production/polaris/README.md) |
| New umbrella run ids must be registered by hand in [`trajectories.py`](../utils/trajectories.py) or charts go stale. | [journal.md](./journal.md) L30; [../utils/trajectories.py](../utils/trajectories.py) |
| Unregistered W&B runs: detector exists. | [guides/known-bugs/unregistered-wandb-runs.md](./guides/known-bugs/unregistered-wandb-runs.md); [../utils/find_missing_runs.py](../utils/find_missing_runs.py) |
| 4B logged loss `0.000276` at 43522 is a resume-leg artifact. | [production/README.md](./production/README.md) glance-table preamble |
| `export_ground_truth.py --verify` failed on NaN rows until NaN==NaN fix. | [journal.md](./journal.md) L29 |
| Four plotters have no local source; some charts cannot be regenerated off Aurora. | [production/README.md](./production/README.md) 2026-12-03 status |

#### 8.5.5 Checkouts, venvs, sync cost

| Oddity | Pointer |
|---|---|
| Production runs from pinned clones (`151f305`, [`dc6c150`](https://github.com/saforem2/torchtitan/commit/dc6c150), [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac)); never pull them. `ezpz` HEAD is not what production runs. | `HANDOFF-2026-12-02-omp.md` (untracked) §1 |
| Several checkouts drift: mbph main, Sirius `~/torchtitan` (`ezpz-cpt111k-eval-sft`), Sunspot `~/torchtitan`. | [journal.md](./journal.md) L100-104, L172 |
| One venv per workload class (CPT / SFT-RL / eval); using the wrong one is a deterministic failure. Eval venv needed `torch_remat` pinned from git (`6c05e8d`). | [run-ledger/10-infra-readiness.md](./run-ledger/10-infra-readiness.md) §1; [journal.md](./journal.md) L32 |
| Hand-built job wrappers repeatedly drop `--login`, manifests and replicate degree; reuse `prod_smoke.sh`. | [journal.md](./journal.md) L155 |
| Each upstream sync costs a 4-machine smoke and often a replay (e.g. [#5721](https://github.com/pytorch/torchtitan/pull/5721) typed RoPE broke all 12 configs; [`fb1d2ba4`](https://github.com/saforem2/torchtitan/commit/fb1d2ba4) moved mesh validation into `__post_init__`). | [upstream-sync.md](./upstream-sync.md); [journal.md](./journal.md) L239, L286 |
| SSH: laptop -> Sunspot fails at `bastion`; hop via Aurora. Sirius wants interactive auth. | [journal.md](./journal.md) L185 |
| Main Aurora clone HEAD imports `grain`, absent from the shipped venv. | [meeting-notes/agpt-sync.md](./meeting-notes/agpt-sync.md) `### 9. Standing items` |
| DCP checkpoints are world-size-incompatible on Sirius-scale jobs; `CKPT_DIR` must encode `n${NNODES}-gbs${GBS}`. | [journal.md](./journal.md) L468 |

---

### 8.6 Suggested directions (Suggestion = author's proposal, not a doc's plan)

| # | Suggestion | Grounded in |
|---|---|---|
| S1 | **Run z-loss at the 80B failing corner** (dp >= 192, bf16, seed-matched) as a single A/B against the `12473142` config. It is the only implemented score-bounding route that touches the output head, where gradient mass concentrates. Cheap and falsifiable. | Q1, Q2, Q4 |
| S2 | Instrument `lm_head` per-shard gradient *and* logit statistics vs dp in one job, to test "failure threshold tracks skew, not dp". The doc names this prediction but nothing tests it. | Q2; [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) "Whether concentration causes the failure" |
| S3 | Merge the replica-aware load ([#118](https://github.com/saforem2/torchtitan/pull/118)) onto `ezpz` before the next production move. The production pin already depends on it; leaving it on a side branch guarantees the stall returns on the first unpinned run. | 8.2.1 row 1 |
| S4 | Run a deterministic 10B resume bisect (2N, `--debug.deterministic`, vary only the 10B-specific pieces) to explain `max_abs_diff=0.21546`. Resume exactness is the gate for every sync; one model failing it erodes the gate. | Q7, D6 |
| S5 | Re-tune LR for GBS 12288 (or apply sqrt scaling) before more 512N tokens, and re-check the 20B-512 vs 20B-256 eval gap the same way the 2B pair was checked. | Q11; 20B evals [journal.md](./journal.md) L36-37 |
| S6 | Fix 20B MMLU OOM by lowering lm-eval batch size or max length for the 20B path. Today every 20B eval silently lacks MMLU. | E3 |
| S7 | Run the Mano-with-decay arm at 5B before reviving the full ladder: one size, two arms (AdamW cosine vs Mano cosine), constant everything else. Answers Q12 at ~1/6 the cost. | Q12; ladder plan |
| S8 | Execute exp03 (1B proxy on a candidate mix) before any new flagship; it is the stated gate and the cheapest test of "the corpus cannot produce MMLU". | E6 |
| S9 | Make the empty-ckpt quarantine and poisoned-ckpt detection automatic in the umbrella (check `.metadata` and finite loss/grad at the saved step before accepting a resume target). Done by hand twice in two weeks. | 8.5.2 rows 2-3 |
| S10 | Port the data-mix arms to a token-weighted Grain mixer rather than leaving them raising; the 75/25 math/edu result is the one data lever the project has measured. | D3; anneal/data-mix row in 8.4 |
| S11 | Decide and write down the SFT-above-8N question (ticket vs accept 8N), and close the GRPO-on-B2 `12483252` result. Both have sat as table rows with no outcome. | 8.2.3 |
| S12 | Add a "check that would fail when broken" requirement to every new monitor/verdict (e.g. build, not import; step advance, not depth). The silent-failure list in 8.5.3 is the most repeated failure mode in the docs. | 8.5.3 |

---

### 8.7 Contradictions and stale pointers found while drafting

| Conflict | Newer source wins | Pointers |
|---|---|---|
| [`production/README.md`](./production/README.md) CPT row says "running, step 143,200 (75.1%)"; handoff says CPT completed 190,734 (`12485861`). | Handoff (2026-12-02) | [production/README.md](./production/README.md) post-training table; `HANDOFF-2026-12-02-omp.md` (untracked) §5 |
| [`experiments/mup/README.md`](./experiments/mup/README.md) header "DESIGN. Nothing implemented. No GPU time committed." vs its own §5.7 transfer results and the 30B stage-5 run. | Body / journal | [experiments/mup/README.md](./experiments/mup/README.md) L3 vs §5.7 |
| [`dcp-load-stall-6144-ranks.md`](./guides/known-bugs/dcp-load-stall-6144-ranks.md) "fix in testing" vs the 512N load pass and production use of [`e106d3aac`](https://github.com/saforem2/torchtitan/commit/e106d3aac). Fix still absent from `ezpz`. | Journal 2026-11-30 | [guides/known-bugs/dcp-load-stall-6144-ranks.md](./guides/known-bugs/dcp-load-stall-6144-ranks.md) L3; [journal.md](./journal.md) L83-87 |
| [`production/README.md`](./production/README.md) 80B row says "grad-path overflow"; the 80B README and NaN doc say it is **not** an overflow. | NaN doc | [production/README.md](./production/README.md) glance table; [guides/known-bugs/80b-nan-what-we-know.md](./guides/known-bugs/80b-nan-what-we-know.md) |
| TODO.md has two sections numbered "6". | n/a | [TODO.md](./TODO.md) |
| 2026-12-03 glance table: 20B-256 row says "Queued-not-running since 12-03" while the umbrella relaunch `9155162` covers it. | Same-day journal | [production/README.md](./production/README.md); [journal.md](./journal.md) L19 |
| [`upstream-sync-80th-status.md`](./upstream-sync-80th-status.md) cites `blendcorpus_builder.py:201`; the raise is now at L242. | Code | [../blendcorpus/blendcorpus_builder.py](../blendcorpus/blendcorpus_builder.py) |
| Run-ledgers and SYNTHESIS (2026-11-16, branch `ezpz-cpt111k-eval-sft`) describe a live CPT chain and a 150k gate that the chain ran past. | Handoff | [run-ledger/00-index.md](./run-ledger/00-index.md); [exploration/SYNTHESIS.md](./exploration/SYNTHESIS.md) |


---
