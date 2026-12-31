# AuroraGPT Sync — Meeting Notes

> Sam Foreman. Most recent first.

---


## 2026-12-31

> [!IMPORTANT]
> **Headline:** the v2 fresh-init umbrella `9238740` ran 2026-12-22 -> 2026-12-23 and was cut off by the 24 h walltime. The 4B seat NaN'd at step 6802 (same `tok_embeddings`/`layers.0` signature as the 12-10 and 12-13 10B NaNs) and was stopped by the watchdog at 02:09 UTC on 12-23; both 20B seats made only 280 / 507 steps at ~27-29 s/step, then hung in a oneCCL collective (logs full of `PMPI_Wait` dumps) with no further steps until the walltime kill. The 2B and 10B seats trained normally. Resubmit `9295826` is queued with `RUN_TAG=20261231`, fresh init, 4B LR lowered to `2e-5` (unvalidated). AuroraGPT `/lus/flare` is over its soft quota (2.019 PiB used vs 1.953 PiB soft, 67 TiB over, grace expired 2026-12-31).

### 1. `9238740` postmortem

Details: [experiments/agpt/aurora/2026-12-31-umbrella-9238740-and-resubmit-9295826.md](../experiments/agpt/aurora/2026-12-31-umbrella-9238740-and-resubmit-9295826.md). Numbers below are from `trainer-*.console.log` and `qstat` on 2026-12-31.

| Seat | LR | Last step | Loss | Notes |
|---|---|---|---|---|
| 0 2B@256 | 1e-4 | 15,899 | 2.932 | recurring oneCCL allreduce `RuntimeError`; not fatal |
| 1 2B@512 | 1e-4 | 15,411 (attempt 2) | 2.933 | attempt 1 exited `rc=137` at 70,797 s |
| 2 4B@256 | 1e-4 | 6,870 | NaN | watchdog stopped the seat at 02:09 UTC 12-23 (20:09:57 local) after 20 consecutive NaN steps; `step-6841` was saved after NaN steps; contents not verified, treat as not a resume point |
| 3 10B-a | 7e-5 | 5,693 | 2.783 | clean |
| 4 10B-b | 7e-5 | 5,804 | 2.796 | clean |
| 5 20B-a | 5e-5 | 280 | 6.446 | hung after step 280 (02:03 local = 08:03 UTC); oneCCL `PMPI_Wait` dumps; ~0.0032 steps/s over the allocation |
| 6 20B-b | 5e-5 | 507 | 5.676 | hung after step 507 (04:17 local = 10:17 UTC); oneCCL `PMPI_Wait` dumps; ~0.0059 steps/s over the allocation |

PBS output: `=>> PBS: job killed: walltime 86409 exceeded limit 86400`. Boost supervisor log shows seat 2's `last 20 steps all loss=nan` at 20:09:57 local (02:09 UTC) before the walltime kill.

`9203243` (script `umbrella-20261214-continuation.pbs`, job name `umbrella-20261214c`, `-W depend=afterany:9176668`, 2346N, `large`) is no longer in `qstat`; no exit status was recorded at the time. Treat it as lost; its checkpoint dirs are the 20261109/20261111/20261219 trees referenced in the 2026-12-14 entry.

### 2. Resubmit `9295826`

Submitted 2026-12-31 16:53 UTC (`select=2062`, 24h, `-r y`; PBS `queue = large` though the script asks for `-q prod`). Wrapper: `/lus/flare/projects/AuroraGPT/foremans/scratch/umbrella-v2succ-submit-20261231.B9VM3O/umbrella-v2succ-20261231.pbs`. Differences from `9238740`: `RUN_TAG=20261231`, `LR_V2_4B=2e-5`, `EXPECTED_HEAD=fea313fd8` (a commit on `ezpz`, not the #158 merge; `#158` merged as `988be650a`), `V2_PIN=bfc26c82f` unchanged, everything else unchanged (`SMOKE=0`, `MULTI_ONLY=0:1:2:3:4:5:6`). Dry-run on the login node passed (all seats report HEAD, manifest 24576 files, `dp`/`gbs` match). No checkpoint dirs were pre-created; the run starts from step 0.

Open before this is trustworthy:

- 4B at 2e-5 is a guess. If it NaNs again, drop the seat.
- 20B seats did not advance. Resubmitting does not address this.
- Quota: soft limit exceeded with expired grace. Nothing was deleted to make room.
- Four incomplete `step-*` dirs were quarantined to `.../torchtitan-ezpz/outputs/checkpoints-quarantine-20261231/` on 2026-12-31 (`2b-256/step-15900`, `2b-512/step-15413`, `10b-a/step-5695`, `10b-b/step-5806`; all missing `.metadata`; the 2B-256 one held 3072 `.distcp` shards, the other three were empty). Remaining `step-*` dirs all have `.metadata`. Resumable heads: 2B-256 `step-15800`, 2B-512 `step-15400`, 10B-a `step-5600`, 10B-b `step-5800`, 20B-a `step-200`, 20B-b `step-500`. `step-6841` (4B) is excluded — written after NaN steps, not verified. Starting fresh at `20261231` does not read any of these.

### 3. Standing items carried forward

- 12-14/12-19 seat checkpoints are not in a merged/resumable state for the 10B rollback (`step-32500` / `step-32534` renamed to `*.pre-rollback-20261214`); still unresolved.
- 10B NaN root cause (step 32533, 12-13) and the 4B NaN (step 6802, 12-22) now share a signature; treat them as one bug.
- `ezpz-followups-20261204` still unmerged; the umbrella scripts in it are what production runs.
- PR #130 (token-count metric) still unmerged.

---

## 2026-12-14

> [!IMPORTANT]
> **Headline:** Aurora is not down anymore — `9176668` (2346N, resume of `9176336`) started 2026-12-13 21:20 UTC and was at 21h of its 24h at 17:35 UTC on 2026-12-14. It is **not** healthy. Seat 4 (10B v2) NaN'd at step 32533 on 12-13 16:36 and was stopped by the NaN watchdog; seat 5 (20B fork) went `rc=143` at 02:18 on 12-14 and relaunched. A fresh-init seven-seat v2 umbrella went in behind it as `9203245` (`Q`, 2062N) with a smoke (`9203465`) and a held continuation (`9203243`).
>
> The 4B midtrain **seedrun finished both arms and the export gate is open**: `9202857` exited 0 on 12-14, `pilot-validation.json` is `status: passed` (`selected_interval [56101, 56140]`), and the export job `9203064` is still `Q` behind an exclusive-node wait. The eval job has not been submitted.
>
> Everything below was read off Aurora (`qstat`, per-seat console logs, checkpoint dirs) and GitHub on 2026-12-14 ~17:35 UTC. Numbers from the 2026-12-07 entry that this one supersedes are called out.

### 1. `9176668` is running; two of six seats are not

`9176336` never started; it was replaced by `9176668` (`afterany:9176336`, submitted 2026-12-06, started 2026-12-13 21:20 UTC). 21:08 of 24:00 walltime used at 12:40 CDT; exit not yet written.

| Seat | Chain | State at check | Head |
|---|---|---|---|
| 0 | 20B-512 `constlr-from9000-fixedpos` (tokmetric backport `8a0369541`) | running | `step-13300` (12:32:43, loss 2.389, grad_norm 0.29, 13.9-14.2% MFU) |
| 1 | 20B-256 `gbs6144-fixedpos` (`a930ae5b2`) | running | `step-26759` (12:33:58, loss 2.367) |
| 2 | 4B v2 cooldown fork (from `step-56100`, AdamW 1e-4 -> 0) | **done, rc=0** | `step-66100` saved 2026-12-10 14:02; the seat reloaded it 2026-12-13, logged `Training starts at step 66101`, then `Training completed` after 3858 s with no further steps — the cooldown had already reached its terminus, so the seat exited immediately |
| 3 | 4B v2 (`e106d3aac`) | running | `step-81900` (12:30:56, loss 2.428, grad_norm 0.14, 7.2% MFU); loaded from `step-70000` on 12-13 15:50 |
| 4 | 10B v2 (`e106d3aac`) | **stopped on NaN** | NaN at steps 32531-32533 on 2026-12-13 16:36 (`n_layers_nonfinite=291`; `tok_embeddings.weight` + `layers.0.*` grads NaN; `weight_absmax_local=4.45`). Watchdog stopped the seat; not relaunched. `step-32500` and `step-32534` were renamed to `*.pre-rollback-20261214` (mtime 12-14 16:18 for the parent dir; `step-32534` renamed 12-13 22:43); the live dir now holds `step-32400` plus the two renamed dirs. Who performed the rollback and under which job is not recorded anywhere I can read |
| 5 | 20B `from3000` fork (`8a0369541`) | relaunched, running | attempt 2 from 02:19 on 12-14; `step-5106` at 12:34 (loss 2.510, grad_norm 0.19). Attempt 1 ran 39126 s and was SIGTERMed at 02:18; attempt 3 hit the launcher's `stuck_pre_training` verdict (rc=143, no progress lines) and the seat was relaunched with 2 spares left |

20B seats 0/1/5 run the token-count backport, and the metric is live: every logged `step:` line is paired with `global_valid_tokens: 100663296  dp min/max: 100663296/100663296  min/expected: 1.000000`. That is the diagnostic PR #130 was built for, working in production on three seats. It confirms the token count was normal on these seats at these steps; it does not retroactively explain the `9155162` spikes.

### 2. A fresh-init v2 umbrella is queued behind it

Three jobs were submitted 2026-12-14 16:31-17:51 UTC (scripts in `/lus/flare/projects/AuroraGPT/foremans/scratch/`, not in the repo):

- `9203243` (`umbrella-20261214c`, `-W depend=afterany:9176668`, hold `d`, 2346N) — continuation, held.
- `9203245` (`umbrella-20261214-v2`, `prod`, 2062N requested, `Q`, `Not enough free nodes available`) — **seven fresh-init v2 seats**: 2B@256N (`1e-4`), 2B@512N (`1e-4`), 4B@256N (`1e-4`), 10B@256N x2 (`7e-5`, replica pair), 20B@256N x2 (`5e-5`, replica pair); 4K seq, GBS 6144, OLMo-2 tokenizer, `olmo-mix-dp6144.txt`, constant LR, warmup 2000, 2048 active nodes + 14 spares. Per-seat clones under `projects/saforem2/torchtitan-v2-*` on `ezpz-v2-20b` (`c0f9267` for the 20B seats; `44f5383` / `aa3cb56` / `234a9e0` / `b9bd33b` for the 2B/4B/10B seats). The script itself flags every LR as **uncalibrated**; the 2B smoke (`12487815`) only proved the config runs.
- `9203465` (`umbrella-20261214-smoke`, debug-scaling, 8N) — smoke for the above; `R` as of 18:35 UTC.

This is a from-scratch v2 run, not a continuation, and it does not address the 10B NaN. Note it launches the 20B seats from `c0f9267`, which is also PR #140's head — #140 is now load-bearing for a production run, not just an experiment.

### 3. 4B midtrain seedrun (shuf1 replication) — training done, export stuck behind a node

`9202857` (`midtrain-seedrun`, capacity, 8 nodes, 12h) ran control 2026-12-14 14:19-15:42 (exit 0) and treatment to step 56140 by ~17:23 (exit 0). `pilot-validation.json` is **passed**: `selected_interval [56101, 56140]`, `base_manifest_match=permuted-lines`, contract `21369d98...`, `cpu_only: true` (the validator does not execute training). `corpus-validation.json` passed 2026-12-14T15:25; the stale `corpus-validation.failed.json` (15:12) is still in `artifacts/`.

`9203064` (`midtrain-seedrun-export`, 1 node, 2h, `depend=afterok:9202857`) is **still `Q`** with `Not Running: Job is requesting an exclusive node...`; eligible time was 00:16 as of 17:49. No ETA from the scheduler. The eval job (`midtrain-seedrun-eval`) has **not** been submitted and `eval/` does not exist yet. Do not report the midtrain result as replicated until the paired report lands.

Context: the first replication landed 2026-12-12 (journal 2026-12-12; PR #136 merged 2026-12-12T21:44). It passed with 13/15 sign agreement; the intersection with the pilot is {gsm8k strict, ARC-E acc/acc_norm, BoolQ}; MMLU did not survive (p=0.077); the ARC-Easy regression replicated (-0.078 / -0.144). The seedrun is the second replication on a different data order (`olmo-mix-dp6144-shuf1.txt`, sha `9c3c04db...`).

### 4. PRs

| PR | State | Note |
|---|---|---|
| [#136](https://github.com/saforem2/torchtitan/pull/136) | merged 12-12 | midtrain pilot archive + validator; codex findings addressed in `8a97f2940` |
| [#134](https://github.com/saforem2/torchtitan/pull/134) | merged 12-09 | drops `patch_vllm_pass_config_without_sp`; RL launcher gets past `PassConfig` |
| [#137](https://github.com/saforem2/torchtitan/pull/137) | merged 12-10 | `eval_subdir` wired for 4b/10b/20b-fork/2b-real chains |
| [#138](https://github.com/saforem2/torchtitan/pull/138) | merged 12-10 | `prod_dash` backbone writes hardened (NaN, gutted-refresh promotion) |
| [#139](https://github.com/saforem2/torchtitan/pull/139) | merged 12-10 | W&B-verified run ids backfilled into trajectories |
| [#130](https://github.com/saforem2/torchtitan/pull/130) | open draft | token-count metric; still no human review; `global_valid_tokens` now visible in production via the backports |
| [#140](https://github.com/saforem2/torchtitan/pull/140) | open draft, `ezpz-v2-20b` | v2 20B/2B config; smoke `12487691` passed but loss rose 12.01 -> 16.78; the "TP in {2,4,5,8}" claim in the body is wrong (7168 % 5 != 0); LR uncalibrated. Now depended on by `9203245` |
| [#141](https://github.com/saforem2/torchtitan/pull/141) | open draft | 2026-12-12 upstream sync; Polaris smoke failed (`raw.githubusercontent.com` unreachable); Sunspot/Aurora/Sirius passed; attn-gym 0.0.17 -> 0.0.21 venv bump on Polaris is outside the branch |
| [#142](https://github.com/saforem2/torchtitan/pull/142) | open draft | docs refresh; two review notes from 12-12 (9176668 now `R` and heads have moved; the `-W depend=afterany:9176336` self-dependency in the quoted `qsub`); this file lives on that branch |
| [#143](https://github.com/saforem2/torchtitan/pull/143) | open | trajectories backfill for resumed 20B/4B runs (opened 12-14) |

Standing process note (unchanged): no merge without an independent review posted as a comment, all review comments resolved, and docs updated. #130 and #140 both still need a human reviewer.

### 5. Still open / for the meeting

- **10B seat is dead and its checkpoints were renamed on 12-14.** `step-32500` and `step-32534` are now `*.pre-rollback-20261214`; the live dir holds `step-32400` plus those two. Who rolled it back, and under which job, is not recorded anywhere I can read. If the 10B is to continue it needs an owner and a resume decision.
- **`9203245` is queued behind an allocation that does not exist yet** (`Not enough free nodes available`); `9203243` is held on `afterany:9176668`. Decide whether the fresh-init run is wanted before it starts: 2048 nodes, every LR uncalibrated.
- **The 4B/10B NaN is not root-caused.** Same signature as 12-10 (`n_layers_nonfinite=291`, `tok_embeddings` + `layers.0.*`), same 10B seat, one replication. The 20B seats in the same job are clean and the token-count metric is nominal, so this is not the `9155162` signature. The skip-on-non-finite guard fired and the seat was stopped rather than saved.
- **Midtrain eval chain.** After `9203064` runs: verify `eval/*/export.complete.json`, submit the eval job, then `midtrain_report.py`. Do not overwrite any archived `paired-report.json`.
- **`*.pre-rollback-20261214` dirs** are the only copies of `step-32534` (NaN weights, useless for training) and `step-32500`; confirm before deleting anything.
- **20B MMLU-5 is still at chance** (0.246-0.281; always-D = 0.269). Answer-text MMLU (0.372-0.379) remains the only 20B knowledge signal. Not revisited this week.
- **`stage-2 256N` chain:** `step-47492` still has no doc lineage.
- **`ezpz-followups-20261204`** is still unmerged and still reverts #131; do not merge it. Its umbrella scripts are the ones production uses; they need their own small PR.
- **Quota.** `/lus/flare` AuroraGPT was ~98.7% full on 12-06 (~32.7T free). A fresh seven-seat umbrella writing 4K-seq checkpoints at `CKPT_INTERVAL=100` will consume real budget; worth re-measuring before `9203245` starts.
- **Sirius GRPO validation** (from the 12-12 session, for completeness): job `34562` (1x4 A100) ran 10/10 steps clean. Aurora/Sunspot XPU GRPO hits the same NaN-at-step-3 wall as the original `rl_xpu` env, with `bit_wise/logprob_diff/max` ~40-45 against a guide range of 0.3-8.5; batch-invariant ops cannot run on XPU (`assert input.is_cuda`). Not on the production critical path, but the XPU RL stack is not validated.

### 6. What changed since 2026-12-07

- Aurora maintenance cleared; `9176336` never started and was replaced by `9176668` (started 12-13 21:20).
- Midtrain pilot: replication merged (#136); seedrun trained and validated; export pending an exclusive node.
- RL launcher: the `PassConfig` patch was dropped (#134); GRPO-on-XPU still does not get past step 2.
- Token-count metric is live in production on seats 0/1/5 via the backports; PR #130 still unmerged.
- Docs refresh #142 and upstream sync #141 are still open; `origin/ezpz` HEAD is `f7fa3c669` (#136).

---

## 2026-12-07

> [!IMPORTANT]
> **Headline:** nothing trained this week that wasn't already told, and the one run that still matters has been held hostage by a queue reservation for two days.
> Umbrella `9155162` finished at walltime on 2026-12-06 with the 2B fork done and three seats dead. Its relaunch `9176336` has been `Q` on `large` since 18:23 UTC on 12-06 and is now also blocked by Aurora maintenance. Everything else this week was landing the code that unblocks it.
>
> **What changed:** 2B fork finished and evaluated, seat 2 replaced, the 20B loss-spike root-cause diagnostic got built, validated on Sunspot, and queued behind `9176336`. `ezpz` took the upstream sync. Nothing trained on Aurora since 12-06 12:13 UTC.

### 1. Production: what `9155162` left behind

Ran 2026-12-05 12:10 -> 2026-12-06 12:13 UTC, `2346N`, `large`, exited `-29` (walltime).
[Write-up](../production/2026-12-06-umbrella-9155162.md) · [journal 2026-12-06](../journal.md)

| Seat | Chain | Head | Loss | Outcome |
|---|---|---|---|---|
| 0 | 20B-512 `constlr-from9000-fixedpos` | `step-12300` | 2.411 | XPU OOM on restart; seat died |
| 1 | 20B-256 `gbs6144-fixedpos` | `step-25200` | 2.373 | walltime |
| 2 | 2B `REAL-fixedpos` | `step-46429` | 2.682 | **COMPLETE**, exited 0 at 16:38 |
| 3 | 4B v2 512N | `step-56100` | 2.468 | walltime; empty `step-56152` quarantined |
| 4 | 10B v2 512N | `step-32500` | 2.422 | mass segfault ~03:30 UTC; seat died |
| 5 | 20B `from3000` fork | `step-4300` | 2.573 | launcher lost; an untracked process still saved `step-4300` |

Seats 0, 4, 5 died mid-run; the supervisor gave up after two quick deaths each. All three 20B seats logged one step at ~1000x loss and ~1000x grad_norm with a **normal** `global_max_loss`, then recovered within ~5 steps. That is the shape you get if the per-step token-count all-reduce (`global_valid_tokens`) came back ~1000x too small, not from bad data or a bad restart. Full analysis: [20b-loss-spikes](../production/2026-12-06-20b-loss-spikes.md), [known-bug guide](../guides/known-bugs/20b-loss-spike-after-ccl-stall.md). Two allocation-wide stalls (02:10 and 07:46 UTC) line up with all three spikes; both started within 16 s across seats.

![All production chains, token-scaled](../production/figures/all_production_training.svg)

### 2. Seat 2: 2B fork done, replaced by a 4B cooldown

The 2B seat finished, so it would have idled 522 nodes for the rest of the relaunch. Seat 2 is now a 4B v2 WSD cooldown: seed `step-56100`, AdamW 1e-4 -> 0 linear over 56,101-66,100 (`decay_ratio=0.15128593`), 512N, GBS 6144, into `agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100`. Seat 3 keeps constant LR from the same step, so the two are a matched pair on the same data. [Seat 2 replacement](../production/2026-12-06-seat2-replacement-options.md)

### 3. The 2B fork, evaluated against the canonical chain

`9176241` (capacity, 1h02m, exit 0) scored fork `step-46429` and canonical `step-46429` in the same job. ARC-C 25-shot 0.3669 vs 0.3558, Winogrande 0.5485 vs 0.5185, HellaSwag 0.5499 vs 0.5395, MMLU 0.2537 vs 0.2515, train loss 2.682 vs 2.687. ARC-Easy acc_norm is the only notable loss (-0.029). Every delta is inside ~2 paired-stderr. The fork is not better than the canonical chain; it is the same model with a flat LR tail.

[2B eval page](../evals/agpt/2b/README.md) · [analysis](../journal.md) — the fork curve is now on the eval overview.

![2B eval overview](../evals/agpt/2b/figures/eval_overview.svg)

20B MMLU-5 is still at chance (0.246-0.281, always-D = 0.2689) — lm-eval's batch-1 5-shot MMLU on this stack does not read teacher-forced letter accuracy. Treat it as broken, not as signal. Answer-text MMLU (0.372-0.379) remains the only knowledge signal for 20B.

### 4. The token-count metric, and why it is not in production yet

[PR #130](https://github.com/saforem2/torchtitan/pull/130) (`43ca3282e`) logs `global_valid_tokens` (DP min/max and a `min/expected` ratio) next to the loss, on the existing `global_max_loss` all-reduce. No new collective, no behavior change.

Sunspot `12486882` ran the full six-row matrix against the exact PR head: 6/6 `VERDICT: ok`, `max_abs_diff=0`, resume bit-exact, ratio `1.000000` in every W&B run.

Production picks it up only through the backport clones (`8a0369541` for seats 0/5, `a930ae5b2` for seat 1), wired into `9176668`. `9176336` still runs the uninstrumented tree, so the first 24 h after it starts will not log the metric. The 20B spikes happened in the *uninstrumented* configuration; the diagnostic exists precisely so the next stall is answered with data.

![20B fork chains vs parents](../production/figures/20b-forks-20261206.png)

### 5. Code merged this week

- **#128** (`2e5f5edeb`, 2026-12-06): upstream sync `a6a82b012` + follow-ups; #127 fixes.
- **#131** (`059f029cc`, 2026-12-07): upstream `6706960065`, 21 commits, 56 files, +1,438/-445. No ezpz code changes. Sunspot 6/6 and Polaris 4/4 bit-exact; Aurora unit tests 87 passed / 2 skipped. Sourcery flagged two upstream bugs (`mtp.py` drops `loss_inputs`; `routed_experts.py` re-runs the postprocess module on backward replay) — both are upstream's to fix, not this sync's.
- **#132** (`b14619184`, 2026-12-07): docs-only. Carries the 2026-12-06/07 docs state. **Lint failed on it** — lychee links to the two umbrella scripts, which exist only on the unmerged `ezpz-followups-20261204` branch. Fix is up on `docs/agpt-sync-standup`, not yet open as a PR. Lesson: never merge with a red check because "it's just docs".
- **#130** still draft. Summary section is the template.
- **RL path is broken on `ezpz`.** `rl/train_upstream.py` -> `apply_all_xpu_patches()` -> `patch_vllm_pass_config_without_sp()` read `PassConfig` off a module that no longer exports it (#5498 removed it). I removed the patch (`f2b34c7a5`). Sunspot then gets past that and dies on `monarch.actor.InvalidReferenceReason`, which means the RL venv has torchmonarch 0.7.0 while ezpz requires >= 0.8.0. Not run, not fixed — [issue-shaped, unfiled].

### 6. Aurora is down

Login nodes refuse TCP since 2026-12-07. `9176336` (`Q`, `large`) was already blocked on the `large` reservation (`Job would conflict with reservation or top job`); maintenance is a second blocker. `9176668` is held behind it. Nothing will run until it clears. Quota is at ~1.93P / 2.00P soft (98.7%, ~32.7T free) on `/lus/flare` — a relaunch that re-creates the 20B checkpoints would blow the budget; the quarantine from 12-06 (`step-25300`, `step-56152`) is the only headroom we have deliberately made.

### 7. Still open

- `stage-2 256N` chain: `step-47492` on disk (2026-10-10, complete shards), no doc lineage; the 12-06 refresh rejected the chart script's `92,859` write.
- `ezpz-followups-20261204` is 18 commits ahead of `ezpz` and its merge would revert #131. Do not merge it. The umbrella scripts it carries (`umbrella-20261206/07.pbs`, `eval-2b-constlr-final.pbs`, `tokmetric_smoke.pbs`, `analyze_20b_spikes.py`) are the ones production and the docs point at — they need their own small PR.
- 20B MMLU-5 is at chance; the only knowledge signal is answer-text MMLU 0.372-0.379.
- `stage-2` seed for the const-LR fork evals: `wtp546ga`/`w1snwha2`/`cn4ucp4c` were missing from `trajectories.py`; 46,429 could not be placed until they were added.
- PR #130 needs a human reviewer; the summary is still the template.

---


## 2026-11-30

> [!IMPORTANT]
> **Headline:** umbrella `9143762` (2346N, 24h, six chains) died after 2h42m
> when one node, `x4405c7s1b0n0`, went down. PBS ended the whole job
> (`Exit_status=-14`, not rerunnable). Every seat's newest checkpoint has
> `.metadata` and a full shard count. The resubmit, `9144388`, started at
> 19:51 UTC.
>
> Both NaNs from the last two umbrellas did **not** come back on resume, on the
> same checkpoint and data. That argues against the data alone; both point
> at hardware, and that is not confirmed.
>
> **Every production 2B matmul goes through oneDNN `jit:gemm:any`** -- 765 of
> 765 on rank 0 over 3 steps. Nathan found non-determinism on that path for
> some shapes, so we are likely affected. His workaround is the next test.
>
> **2B post-training:** the CPT-FineWeb-Edu chain sat at `step-166400` (87.2% of
> 100B) from 11-20 until `12485852` resumed it today; at 21:28 UTC it was at `step-171000`, with
> one more leg queued. On multiple choice, consistency SFT got all four answer
> orders right on 70/160 held-out CODAH questions (base: 0). On MMLU it raised
> letter accuracy from 25.12% to 32.35% (section 7).

This entry covers today. September through November are in the
[production journals](../journal.md) and the umbrella pages linked below.

### 1. Production: chain heads after `9143762`

| Seat | Chain | Nodes | Resume from | Last logged | Tokens |
|---|---|---:|---|---|---:|
| 0 | [20B-512](../production/agpt/20b/n512/README.md) (`-fixedpos`, on 256N) | 256 | `step-11400` | 11465, 2.43534 | 1,147.6B (24.6%) |
| 1 | [20B-256](../production/agpt/20b/n256/README.md) | 256 | `step-22800` | 22807, 2.40598 | 1,147.6B (24.6%) |
| 2 | [2B const-LR fork](../production/agpt/2b/n512/README.md#constant-lr-fork--real-fixedpos-from-step-39900-umbrella-9094039) | 512 | `step-43300` | 43353, 2.69010 | -- |
| 3 | [4B v2](../production/agpt/4b/README.md) (OLMo-3 tok, 4K) | 512 | `step-35600` | 35631, 2.50647 | 895.9B (19.2%) |
| 4 | [10B v2](../production/agpt/10b/README.md) (OLMo-3 tok, 4K) | 512 | `step-14800` | 14815, 2.55061 | 372.5B (8.0%) |
| 5 | [20B fork from `step-3000`](../production/agpt/20b/README.md) | 256 | `step-3400` | 3451, 2.64563 | -- |

v2 tokens are `steps x 6144 x 4096`, against the same 4.67T target as the
20B chains (the umbrella script marks that budget unverified). Pages: [`9107532`](../production/2026-11-22-umbrella-9107532.md)
(11-22/23), [`9143762`](../production/2026-11-30-umbrella-9143762.md) (today).

**What killed it.** Seat 2 hung at step 43353 (16:11 UTC). The ezpz watchdog
killed it after 1800 s with no output and restarted it on the same nodes. The
restarts died in startup: 575 `MemoryError: std::bad_alloc`, raised inside
the first `torch.distributed.barrier()`, then a oneCCL KVS
`Connection reset by peer`. The umbrella relaunched the seat at 16:50. At
16:58:33 one of its nodes went `down` with no admin comment, and PBS ended all
2346 nodes in the same second. Whether the restarts took the node down or it
died on its own, I can't tell. The other five seats were training normally.

### 2. The NaNs did not come back on resume

Write-up: [known-bugs/nan-not-reproduced-on-resume.md](../guides/known-bugs/nan-not-reproduced-on-resume.md).

- **20B-256 at 22740 (`9092662`, 11-19):** loss finite (`2.41462`), grad norm
  NaN. Clipping scaled every gradient by NaN, the optimizer made every weight
  NaN, and the job saved `step-22800` from them; `9107532` seat 1 then loaded
  it. Today's seat 1 resumed from `step-22700` and logged `2.41444` / grad norm
  `0.1919` at 22740. Every resume logs exactly `2.40919` / `0.1824` at 22701
  and diverges from 22702 -- `deterministic=false`, oneCCL reduction order.
- **2B fork at 43071 (`9107532`, 11-23):** impossible values on otherwise
  normal steps -- loss `1.66e25` at 43040, `7.48e15`, `1.24e16`; grad norm
  `10580` and `5774` -- then NaN. Today's seat 2 resumed from the `step-43000`
  that run saved: 43001 matches exactly, and it ran clean through 43353.

| | NaN run's hosts vs today's | Hosts offline now (from the NaN run) |
|---|---|---|
| 20B-256 | 0 shared of 256 | 5: HBM errors, PVC page fault, GuC comms (x2), zepeak |
| 2B fork | 0 shared of 512 | 9, incl. `CPU_IERR` and a DIMM CE threshold |

All of those nodes were marked bad 5-10 days **after** the NaNs, so they are
a lead, not proof. A replay can't settle it while they are offline, and a
flaky fault may not recur anyway. What would stop a repeat: seats 0, 1, 2
and 5 still run October/mid-November pins without the skip-on-non-finite
guard (`trainer.py:458-536`). `NAN_STOP_STEPS=20` stops a NaN seat, but at
`CKPT_INTERVAL=100` a NaN checkpoint can still be written.

### 3. oneCCL KVS bootstrap fails often at 6144 ranks

Counted over every umbrella console log on disk:

| Launch | Launches | KVS bootstrap failure |
|---|---:|---:|
| fresh | 215 | 25 (12%) |
| relaunch after watchdog kill (rc 124) | 47 | 13 (28%) |
| relaunch after SIGTERM teardown (rc 143) | 31 | 6 (19%) |
| relaunch after launch failure (rc 127) | 21 | 2 (10%) |

Every seat runs with `CCL_KVS_MODE` unset, so oneCCL uses its internal KVS
server. ALCF support (09-16) recommended `CCL_KVS_MODE=pmi` and no other
`CCL_*`. `9144468` tests exactly that one change at 512N / 6144 ranks in seat
2's runtime: 8 cycles per arm, each a launch killed the way the watchdog does
plus an immediate relaunch. The 2N smoke of the harness (`9144447`) passed.

I first suspected leftover processes from killed attempts. The logs don't
support it: `bad_alloc` is in 8% of fresh launches (17/215) and 9% of
relaunches (7/78 relaunches that logged an outcome).

### 4. oneDNN `jit:gemm` (for Nathan)

`9144466`: production runtime (frameworks/2026.1.0, 20B venv, oneDNN `v3.12.0`
`80afa710`), pinned 2B checkout `151f305`, LBS 2, seq 8192, 2N, 3 steps,
`ONEDNN_VERBOSE=1` on rank 0. **765/765 matmul execs are `jit:gemm:any`**,
all bf16, 12 shapes:

| shape | count |
|---|---:|
| `16384x2048:2048x2048` | 144 |
| `16384x2048:2048x11008`, `16384x11008:11008x2048` | 108 each |
| `16384x2048:2048x512`, `16384x512:512x2048`, `512x16384:16384x2048` | 72 each |
| `2048x16384:16384x2048`, `11008x16384:16384x2048` | 72 each |
| `2048x16384:16384x11008` | 36 |
| vocab (`256128`), three orientations | 3 each |

Sunspot on the torch 2.16 sync stack (`12485845`) also takes `jit:gemm:any`.
The 10B run-to-run drift on XPU and the 22702 divergence above are both
candidates for his workaround. Not tested yet.

### 5. Upstream sync `076f2e88` ([#125](https://github.com/saforem2/torchtitan/pull/125))

Smokes pass on Sunspot, Aurora and Sirius except Aurora 2B, whose losses moved
(`12.88247 -> 12.45318` became `12.88253 -> 12.46375`) after the `attn_gym`
upgrade.

**Correction (twice today):** I first called `attn_gym` cleared after a 1N A/B
(`9144396`) that ran `max-context-length=512`, not the production sequence
length -- step 1 was `12.89272`, not `12.88247`. I then blamed `attn_gym` for
the drift. The full logs don't support that either.

Each smoke row runs a first launch (10 steps), then `resume-cont` (10 steps,
checkpoint at 3), then `resume-r2` (resumes from 3). Step 1 / step 10 loss:

| job / row | `attn_gym` | first launch | `resume-cont` |
|---|---|---|---|
| `9144483` `2bhid1` | hidden | 12.88247 / 12.45318 | 12.88244 / 12.47656 |
| `9144483` `2bhid2` | hidden | `ur_die` | 12.88264 / 12.36627 |
| `9144483` `2bvis1` | visible | 12.88217 / 12.47196 | 12.88247 / 12.47169 |
| `9144483` `2bvis2` | visible | 12.88233 / 12.19935 | 12.88255 / 12.32779 |
| `9144623` `2bnoag1` | uninstalled | 12.88247 / 12.45318 | 12.88254 / 12.42348 |
| `9144623` `2bnoag2` | uninstalled | `ur_die` | 12.88228 / 12.50660 |

- **2B is not run-to-run deterministic, with or without `attn_gym`.**
  `resume-cont` differs in all 6 rows. Production runs `deterministic=false`,
  so this is expected; the `jit:gemm` path (section 4) is one candidate.
- **The `attn_gym` signal is 2 vs 2.** Completed first launches without it
  match (`12.45318`, 2/2); with it visible they don't (2/2). Too small to call,
  and the drift exists without it.
- **The crash is not `attn_gym`.** `ur_die: urEventWait must not be called for
  an internal event` hit the first launch of `2bhid2` (hidden) and `2bnoag2`
  (uninstalled). The old control ran the visible arm first, which made the
  crash look like the import's.
- **Resume is exact everywhere.** `resume-r2` matches `resume-cont` for steps
  4-10 (`max_abs_diff=0`) in every row.

**Done 19:00 UTC:** removed from the Aurora sync venv (`xpu-torch216-sync-5a7a622f16`),
backed up as `attn_gym-0.0.21.dev83-backup-20261130.tgz`; `find_spec` now
returns `None`. Sirius done too (`/home/foremans/torchtitan/.venv`, backup
`~/attn_gym-0.0.21.dev83-backup-20261130.tgz`). The production venvs
(`torchtitan-20b-frameworks-2026.1.0`, `torchtitan-v2-frameworks-2026.1.0-zstd`)
carry the old `0.0.17`, which loads none of the new native libraries; I left
them alone.

### 6. Docs ([#124](https://github.com/saforem2/torchtitan/pull/124))

Umbrella pages for `9107532` and `9143762`, the 20B-256 head corrected to
`step-22700` (the 11-19 entries called the NaN `step-22800` the head), Active
Runs tables from disk, and regenerated charts for the six live chains,
including the new 20B fork. Compute nodes can't reach W&B through any proxy
setting, so the charts plot from a login-node snapshot (183 runs). The
combined chart is still the old one; it needs the 2B-MDS `train_metrics.csv`.

### 7. 2B post-training (Sunspot)

Tracker: [production/POST-TRAINING-2B.md](../production/POST-TRAINING-2B.md),
which now carries an 11-30 CPT note. The state below is read from Sunspot today.

**CPT-FineWeb-Edu 4N sat idle at `step-166400` of 190,734 (87.2%) until today.**
(`agpt_2b_mds_mix_owm_edu_6040`, 60/40 FineWeb-Edu, PPN 8, GBS 64, seq 8192,
base MDS `global_step138650`.) The last leg, `12484947`, ran 11-19 22:16 to
11-20 10:17 and ended at its 12h walltime (`Exit_status=-29`); `step-166400`
has `.metadata`. Nothing resubmitted it for 10 days. `12485852` started 18:55
UTC, resumed from `step-166400` and saved `step-171000` (89.7%) by 21:28. About
19.7k steps are left: this leg and one more (`12485861`, queued) at ~2k steps/h.

| Purpose | Checkpoint | Result |
|---|---|---|
| CoT / math | B2 = `checkpoint-93` | GSM8K-CoT 0.205, format 0.985; drift-proof under GRPO |
| General instruct | `checkpoint-900-hf` | IFEval prompt-strict 0.253, base LM intact |
| Arithmetic (RL) | `sft_arithmetic` 8N final | `accuracy_reward` ~0.4 -> ~0.9 over 1000 GRPO steps |

`checkpoint-8672` (end of the full-mix SFT) forgot catastrophically --
hellaswag 0.593 -> 0.273, arc_easy 0.694 -> 0.298 -- and is not a deliverable.

Merged since the last tracker update: the eval matrix and aggregator fixes
([#99](https://github.com/saforem2/torchtitan/pull/99)), the Grain-native CPT
anneal curriculum (olmo / fineweb-edu / cosmopedia, 70/20/10 -> 20/50/30) and
the CoT/SFT run ledger ([#104](https://github.com/saforem2/torchtitan/pull/104)),
and SFT sources streamed from frozen manifests with row-group counts
([#109](https://github.com/saforem2/torchtitan/pull/109)). Seven 2N SFT-MCQ
probe and Grain-anneal smokes ran on 11-19/20 (`12484920`-`12484932`).

**AGPT-2B multiple choice.** The [investigation report](../experiments/agpt/sunspot/2026-11-30-agpt-2b-mcq-sft.md) records the checkpoint IDs, scoring protocol, weight audit, data manifest, and Sunspot jobs.

- Base MDS and TorchTitan 256N scored `26.01% / 25.10%` on five-shot MMLU letters with an FP32 output projection and `36.20% / 35.29%` on per-token answer text across `14,042` items. The three tested base checkpoints picked the same letter in all four answer orders on `87–100/127` items.
- CPT job `12485823` compared the exact MDS `global_step138650` parent with FineWeb-Edu `step-136800`. The child gained `255/14,042` correct letters and `62/14,042` raw answer-text answers.
- Broad SFT job `12485848` finished both `1,024`-step arms on TorchTitan `step-92859`. On `160` source-held-out CODAH questions, the base got all four answer orders right on `0`, ordinary SFT on `61`, and consistency SFT on `70`. Raw answer-text correct rose from `65` to `68` for both arms.
- The held-out result selected the consistency adapter. Locked MMLU jobs `12485850` and `12485851` exited 0. Letters rose from `25.12%` to `32.35%` and all-four correct from `0/127` to `21/127`. Raw answer text fell from `33.20%` to `30.35%`. SmolLM3 reference job `12485849` exited 0 at `61.69%` letters and `48.31%` per-token answer text under the same prompts and questions.

- Follow-up retention SFT (`12485863`, locked eval `12485887`) reached `34.57%` MMLU letters and `34.50%` per-token answer text. It recovered `1.47` points of the previous adapter’s text loss. CPT `166400` (`12485862`) gained `0.23` points on per-token text relative to the parent and fell `0.14` relative to `136800`. The five-task panel also exited 0 on all three models. ARC-Easy normalized correct was `39/64` (base), `25/64` (consistency), and `37/64` (retention). See the investigation for the remaining tasks and paired estimates.
- Answer ablation `12485940` exited 0. Retention start, answer-only SFT, and answer-plus-solution SFT each got `5/256` GSM8K answers correct. SVAMP was `6/300`, `6/300`, and `4/300`. Both SFT arms scored `37/63` on ARC-Easy versus `41/63` at the start.

**Open questions for the meeting:**

- **2B CPT chain:** `12485852` (4N, 12h) resumed from `step-166400`; at `step-171000` (21:28 UTC), next leg `12485861` queued.
- **One node kills six chains.** Split the umbrella into per-chain jobs, or
  keep the scheduling advantage of one big ask?
- **`CCL_KVS_MODE=pmi` in the next umbrella** if `9144468` comes back clean.
  16 bootstraps per arm is suggestive, not proof.
- **`9144468` is on hold** until `9144388` starts, so the 512N test cannot
  take nodes ahead of the umbrella.
- **Repin seats 0/1/2/5 onto code with the non-finite guard?** It needs a
  resume test first; changing pins under a live chain has broken resume before.
- **Merge #125?** The 2B drift is not `attn_gym`; it is present without it.
- **`ur_die` to ALCF/Intel** alongside Nathan's `jit:gemm` report?

---

## 2026-08-31

> [!IMPORTANT]
> **Headline:** muP passes its coordinate check and transfers at production
> width -- tune at dim 3072, deploy at 6144, same optimum. Max `|slope|` 0.020
> against a 0.05 tolerance. The 30B muP arm is submitted.
>
> **Aurora production has not trained in five days and the blocker is the
> scheduler.** `8784460` (2,098 nodes) has been `Q` since Wed Aug 26 13:22 UTC
> with `score_boost = 0`. On 08-29 a *larger* job -- `8791192`, 2,304 nodes,
> 22 minutes eligible, same zero boost -- started ahead of it. On 08-30 there
> were 2,206 free nodes against our 2,098 ask and it still did not place. The
> [ALCF ticket](../ops/alcf-ticket-8784460-not-scheduling-20260830.md) is written and **has not been sent**. That is the decision this
> meeting should make.
>
> Full-machine maintenance `M8787441` took all 10,624 nodes at 14:00 UTC today,
> so nothing places before it clears.
>
> **80B (item 6): the diagnosis is NOT closed, and this entry originally said
> it was.** Re-examined 2026-08-31: the stated mechanism (bf16 residual
> accumulation) is refuted by its own follow-up experiment, "overflow" is the
> wrong word (bf16 and fp32 have the SAME exponent range -- measured), the
> "stable corner" NaN'd 3/3 at production batch, and NOT ONE activation
> magnitude has ever been measured in the failing regime. What IS solid:
> optimizer-independence, and fp32 activations holding 120/120 steps at the dp
> where bf16 dies. Still no production run since July. One new item:
> **z-loss is a third score-bounding route and has never been tried.**
> The two routes in the standing list (softcap, QK-Norm) both bound ATTENTION
> scores and are both blocked on this stack; nothing here bounds the OUTPUT
> logits, and a repo-wide search finds zero implementations -- every hit is
> vendored HuggingFace MoE *router* z-loss, a different mechanism. It needs no
> flex_attention, no compile and no new backward kernel.
>
> **MMLU (item 7): the 08-10 "settled" conclusion needs one correction.** Its
> table stands, but the models are answering with a measured fixed LETTER
> PRIOR -- p(A,B,C,D) ~ (0.37, 0.32, 0.20, 0.11), which collapses the
> per-subject variance to the binomial floor. Computed from the real answer
> keys, **always-D scores 0.2689** and always-A scores 0.2295, so "chance" is
> a BAND and every number we have sits inside it. The 08-10 implication (buy
> academic MC data) may hold, but a second explanation was never tested: we
> score LETTERS while ARC/HellaSwag score TEXT, and both SmolLM2 and OLMES
> report that distinction dominating below our scale. Job `12474379` tests it
> directly. Three code paths were also silently evaluating MMLU at 0-shot;
> fixed and guarded.

### 1. Aurora production: still nothing

Five days, zero steps. The last umbrella to seat, `8773440` on 08-26, used
5h13m of a 12h slot (`Exit_status=-14`):

| seat | chain | steps | loss |
|---|---|---|---|
| `t0` | 2B 512N | 0 | never started |
| `t1` | 20B 512N | 0 | never started |
| `t2` | 20B 256N | +201 | 2.31488 -> 2.24577 |
| `t3` | 2B 512N | +504 | 2.74535 -> 2.73836 |
| `t4` | 2B 256N | +782 | 2.56449 -> 2.54807 |

`8775285` (30B LR-finder umbrella) ran 1h32m and exited 0 with all four seats
at `rc=143` and no suggested LR in any log -- a clean exit that produced
nothing.

**Why the queue explanation does not hold.** No job of 2,000+ nodes is running
at all; the largest is 516, then 512/512/260/256. Around 20:22 UTC on 08-29
roughly 3,600 nodes were released at once (free 1,704 -> 5,292) and `8784460`
did not start in the following 30 minutes.

Ruled out before drafting, so ALCF does not repeat it: reservations
(`R8782410` 128 nodes, `M8789605` 6), allocation (`AuroraGPT` holds
+1,269,842.6 node-hours; the negative balance is `datascience`, a different
project), queue limits (`max_queued = 10` against our 2; 2,098 inside the
2000-10624 range; 12h inside the 24h max), holds (`Hold_Types = n`; the
`beforeany` is our own chain successor), and node pinning.

**Open questions for the meeting:**

- **Send [the ticket](../ops/alcf-ticket-8784460-not-scheduling-20260830.md)?** It has sat unsent a day while production has been idle
  five. The [Polaris zombie-GPU drain ticket](../ops/alcf-ticket-zombie-gpu-nodes-20260827.md) *was* filed 08-30 (three nodes),
  so there is a working precedent.
- **Chase the boost separately?** The previous incarnation of this chain pair
  carried ~10M and started within a day; this pair reads 0 after resubmit. If
  the boost is the whole fix, that is a conversation, not a ticket.
- **Is the 2,098-node umbrella shape itself the problem?** Nothing that size
  is scheduling for anyone. Splitting into 512N asks that actually place would
  trade the umbrella pattern for throughput.
- **After Tue 04:00, sit or resubmit?** The June lesson says re-qsub resets
  priority and is what cost this pair its boost. But if the boost is already
  0, the accrued eligible time may be buying nothing.

Chain heads were **audited on disk**, not read off a doc: 20B-256 `step-12000`
(137 ckpt dirs), 20B-512 `step-10600` (126). Two corrections fall out of that.
I had called `docs/production/metrics/*.csv` authoritative and was wrong --
its `manifest.json` reads `exported_at 2026-08-17`, so it predates the 08-20
and 08-26 legs and stops at 10,380 / 9,694. And `production/README.md`'s
glance table still carried the 08-26 census figures while the leaf pages
carried the audited ones; the rollup is reconciled as of this entry.

The production tree was reconciled against the cluster more broadly -- 33
files. Three claims would have misled anyone checking what is running:
`agpt/20b/n256` marked job `8681340` (2026-07-23) **RUNNING** when it has aged
out of PBS entirely; `agpt/2b` marked the v2 512N chain **LIVE** when it
completed 2026-08-13 at step 46,429 / 2.68687 / 4.674T; and `20b/n512`
contradicted itself, headed "step 6,100" while its own Latest-checkpoint line
said 8,700.

### 2. The 30B optimizer comparison is finished (Sunspot)

![30B optimizer comparison, GBS 960](../experiments/optimizer-comparison/figures/optcmp_30b_gbs960.svg)

Full write-up: [experiments/optimizer-comparison/README.md](../experiments/optimizer-comparison/README.md). SophiaG divergence: [known-bugs/sophiag-stochastic-divergence-30b.md](../guides/known-bugs/sophiag-stochastic-divergence-30b.md).

Both healthy arms ran to the `training.steps=6000` ceiling at 23.59B tokens
each, `rc=0`, zero NaN/inf, zero skipped gradients.

| arm | final loss | at 10B (step 2,543) |
|---|---|---|
| Mano | **2.43889** | 2.7701 |
| AdamW | 2.51357 | 2.9134 |

Mano led from ~1.0B onward and never gave the lead back. **One seed per arm
and no decay phase** -- the documented prior is that Muon-family wins short
runs and AdamW takes it back in cosine decay, so this is consistent with the
prior rather than a refutation of it.

**SophiaG is disqualified at 4/4.** Onsets 1048, 1176, 1071, ~1550. The fourth
was an independent from-scratch arm with the seed pinned, which is what killed
the "it is the checkpoint" theory. Escalation over four steps: 0.20 -> 4.95 ->
36.14 -> 98.98 -> 731.80, under a nearly flat loss (2.952 -> 3.641). Read
`grad_norm`, never loss -- the loss dips look like recovery.

The awkward part: **the fresh SophiaG replicate leads on loss.** 5,080 steps
from random init ending at 2.43156, about 0.08 nats ahead of Mano and 0.17
ahead of AdamW at every matched step from 3000 on -- after diverging twice and
peaking at `grad_norm` 16,532.

The grad-norm guard made its first live catch: replicate 3 stopped at
`grad_norm` 53.49, 133x the trailing median, `rc=0` after 55 minutes instead
of ~8h.

**Open questions:**

- Does Mano's lead survive a decay phase? This argues for testing Mano *with*
  decay, not for switching production.
- Should `--grad-norm-abort=20.0` be on by default for 30B+ runs? It is
  currently 0.0 (off).
- Is SophiaG closed? The mechanism is unresolved. The discriminating test is
  instrumenting the Hessian-estimate norm, which nobody has run.

### 3. muP passes, and transfers (Sunspot)

![muP coordinate check: SP vs muP slopes](../experiments/mup/figures/mup_coord_check_slopes.svg)

Full write-up: [experiments/mup/README.md](../experiments/mup/README.md).

muP for AdamW went from an audit to a passing coordinate check in one day, on
a login node, with no allocation. Slope is `d log2(l1) / d log2(width)`, so 0
is what muP promises:

| module | SP | muP |
|---|---|---|
| `layers.5.attention` | 1.42 | -0.010 |
| `layers.4.attention` | 1.32 | 0.020 |
| `tok_embeddings` (control) | 0.001 | 0.001 |

**The readout was the whole fight, and the first fix made it worse.** Tensor
Programs V Table 3 prescribes `d^-1` init for `lm_head`; that left it at
-0.130 while every hidden module sat near zero. Scaling the readout LR to
`eta/m` to "complete" Table 3 drove it to **-0.483**. That was the informative
result -- a negative slope means over-scaled *down*, so scaling harder was the
wrong direction. Keeping agpt's existing `fan_in^-1/2` with an O(1) readout LR
gives 0.001.

Two bugs had made the muP flavors unreachable: no `--config` entry point, so
nothing could run them, and the sweep moved only one param group until
`MUP_ETA` was threaded through.

> [!CAUTION]
> **The Muon LR numbers below are not trustworthy and should not be acted on
> at the meeting.** A review on 08-31 found that `lr_finder.py` writes
> `param_group["lr"]` directly while `train_step` then calls
> `lr_schedulers.step()` unconditionally, which overwrites it with
> `base_lr * lambda(...)`. The finder never disables the scheduler -- there is
> no reference to it in the file. So the LR recorded against each swept point
> is **not** the LR that ran, and the first swept point went at ~16.5x its
> recorded value. This affects the sweep mechanism, so **every LR-finder
> number in this repo is suspect, not just Muon's.** Re-run before using any
> of them. Verified independently, not taken from the review.

**Muon at 30B reportedly wants 5.68e-04** (job `12474326`, `rc=0`, 90 rows) --
first time Muon has run at this scale. Reported blow-up at 5.68e-03. That is 18.6x AdamW's
3.05e-05 and 10.1x Mano's 5.61e-05, so the usable bands barely overlap.

That number is really two numbers. The finder sweeps the BASE; Muon rescales
by `0.2*sqrt(max(A,B))`, a uniform 15.677x on the 21.5% of params it owns. So
the Muon path runs at 8.90e-03 while the AdamW-path 78.5% runs at 5.68e-04. A
no-rescale arm (`adjuster_lr_ref=False`, job `12474327`) was launched to
separate them, with the prediction written into the config docstring before
the result.

### 4. MoE trains at TP>1, and the frameworks RC is validated (Aurora)

**`moe` at TP>1 was two lines.** The SDPA wrapper unflattened
`[T,N,H] -> [B,L,N,H]` going in and never re-flattened coming out, so MLA
reshaped against a batch leading dim instead of a token one and `wo` got
`Shard(dim=0)` where row-parallel wants `Partial(sum)`. `agpt` had the
re-flatten all along, with a comment warning about exactly this; the port
copied the input half and dropped the output half.

A wrong fix shipped first and only the TP=1 regression arm caught it. Copying
`agpt`'s `view(out.shape[0], -1)` verbatim reads moe's *batch* axis and broke
TP=1, which had always worked. Twelve hypotheses died before that, every one
about configuration -- both models' SDPA wrap on the same mesh declaring
identical axes. The difference was arithmetic, not config.

Coverage is now closed (job `8792615`, 1N x 4 ranks, 5 steps):

| arm | step 1 -> 5 | vs eager |
|---|---|---|
| TP=1 control | 12.93609 -> 11.32376 | -- |
| TP=2 eager | 12.94930 -> 11.49335 | -- |
| TP=2 compiled | 12.94907 -> 11.49342 | 0.00033 |
| TP=4 eager | 12.86241 -> 11.75634 | -- |
| TP=4 compiled | 12.86258 -> 11.75609 | 0.00041 |

Memory per rank falls 2.80 / 1.94 / 1.38 GiB at TP=1/2/4.

**`frameworks/2026.1.0`**: first AuroraGPT training of any kind on the RC (job
`8784615`, 2N x 12, 10/10 steps, 10.86492 -> 9.05897), then all five corners
green (job `8789506`) -- including **compiled `agpt` at TP=2**, which the
production `.venv` cannot do (it dies in `tensors_saved_with_vc_check` with a
`DeviceMesh` in saved-for-backward). Compiled and eager agree to 3.6e-4.
Confirm at 80B before retiring `compile=OFF` generally; that is where the
assertion was characterised, and this is `agpt_debugmodel` at 5 steps.

One trap worth knowing before anyone else hits it: every `import torch` on the
RC dies with `OSError: libglog.so.0`. The library ships in the module's own
`$FW/lib` and the modulefile does not export it. One line fixes it. Verified
on hardware (job `8792135`), and both the soname and version went *backwards*
between releases (`libglog.so.2`/0.7.1 -> `.so.0`/0.4.0).

### 5. Tooling: refresh_all went 6 failures -> 0

Worth reporting because five of those failures were **lying**.

- **Four were guards firing correctly** on gitignored, cluster-only data. The
  plotters printed `skip:` and exited 0; the runner collapsed that into `OK`,
  indistinguishable from real work. Five figures sat two weeks stale while
  every run said OK. The runner now reports `SKIPPED` with the reason, and the
  summary reads `N plotted, M skipped, F failed`.
- **The two W&B failures were the ALCF proxy**, exported unconditionally.
  Unroutable off-cluster, so every W&B call hung until wandb's service gave up
  and reported it as `AuthenticationError` -- which is not what it is. Now
  probed before export.
- **The Polaris 20B charts were never registered** in `update_all_charts.sh`
  at all, so `refresh_all` exited 0 for weeks while both figures sat at
  2026-07-22, 40 days stale.
- **The MDS `train_metrics.csv` was rebuilt** from `aurora_gpt/AuroraGPT`:
  356 runs, 154,391 rows, 12.65 -> 0.88, all three stage boundaries present.
  Two things had hidden it -- it is a *chain*, not one long run, and the
  metric keys are namespaced (`loss/lm loss`, not `lm_loss`). There is a
  `fetch_mds_metrics.py` now so nobody repeats that search.

Two upstream `ambivalent` PRs merged: matplotlib 3.11 compatibility (3.11
removed `style.core` from the `style` namespace, and the failure is silent --
the plotter falls back to defaults and exits 0), and nine stylefiles that ship
on PyPI but were missing from git entirely.

**A chart did get committed with a series silently dropped**, caught by
distinct-colour count against the previous commit rather than by anything
reporting an error. Reverted. The lesson is narrow and worth keeping:
"do not fail on expected-absent data" was right for the four eval scripts,
which write nothing, and wrong for the combined plotter, which writes a
*degraded* artifact. Same symptom, opposite correct response.


### 6. 80B: the diagnosis is not closed

I first wrote this section restating the 2026-08-03 write-up as settled --
"root-caused, with a confirmed-stable corner". Re-examining the evidence the
same day, **neither half holds.** The failure is real, reproducible and
dp-sensitive; the mechanism is unknown, and the corner marked CONFIRMED has
since NaN'd 3/3 at production batch.

The table below separates what is measured from what was inferred, because the
inferred parts have been quoted as fact in three successive write-ups. Nothing
here says the 80B cannot train -- fp32 activations hold 120/120 steps at
production dp. It says we do not know WHY bf16 fails, and that the experiments
which would tell us have not been run.

> [!CAUTION]
> **Rewritten 2026-08-31. The earlier version of this table said the diagnosis
> was CLOSED and the stable corner CONFIRMED. Neither survives its own
> evidence.** What follows separates what is measured from what was inferred.
> The failure is real and reproducible; the MECHANISM is not known.

| claim | status |
|---|---|
| Optimizer-independent | **SUPPORTED.** Three optimizers fail in one controlled corner. (The "identical signature" argument is weaker than it reads -- several runs show a clear runup, so the support is the controlled sweep, not the signature.) |
| fp32 activations fix it at production dp | **SUPPORTED, and the strongest fact here.** 120/120 steps, zero NaN, at the same dp where bf16 dies. Flagged as LR-confounded. |
| fp32 residual stream is sufficient | **REFUTED.** Per-block NaNs at dp=192 step 19 (`8671243`); full-depth NaNs at ~step 37 (`8673658`). Full depth roughly DOUBLES survival without preventing failure. |
| Mechanism = bf16 residual accumulation | **REFUTED BY ITS OWN FOLLOW-UP.** The direct test of the stated mechanism failed twice (row above). The docs concede this in the same section that calls the diagnosis closed. |
| Mechanism = "overflow" | **WRONG WORD.** MEASURED on this stack: bf16 max 3.390e38 vs fp32 3.403e38 -- the SAME exponent range. bf16 loses mantissa, not range (fp16 is the one that dies at 6.55e4). |
| "bf16 masks true grad_norms of 21K-79K to ~5-7" | **ARITHMETICALLY IMPOSSIBLE as stated.** 7.9e4 converts to bf16 exactly (7.885e4, not inf) -- 33 orders below the ceiling. Whatever the fp32-vs-bf16 grad_norm gap is, it is not masking by overflow. |
| Site = "a bf16 sublayer GEMM" | **UNSUPPORTED.** Inferred from the delta between `8673658` (64N/**dp=192**) and `8537349` (TP=4, **node count recorded NOWHERE**). The failure is documented as dp-dependent, so those runs differ in precision AND scale. |
| Stable corner CONFIRMED 4/4 | **REFUTED.** The exact recipe (TP=4, LBS=1, bf16, GAS) NaN'd **3/3 with three different optimizers at production batch**, one at step 30 at dp=192. The 4/4 clean runs are 20-30 steps against NaN onsets of 14-37 -- the windows overlap almost entirely. |
| Trigger = large dp_degree | **NOT SUPPORTED AS STATED.** dp=192 both NaN'd and ran clean; the one LBS=1 dp-axis NaN is confounded by TP; 20B trains fine at comparable dp. |
| Trigger = LBS>1 | **WEAK.** Rests on a SINGLE run that was never repeated, contrasted against a cell with four repeats. |
| Production run | **NONE since July.** 80B at 1024N has never run (`8574386` never left the queue). |

### FIRST MEASUREMENT IN THE FAILING REGIME (job `12474403`, 2026-08-31)

> [!CAUTION]
> **RETRACTED THE SAME DAY.** Every 80B experiment below ran at `agpt_80b`'s
> config default of **lr=8e-4**. The 80B training guide documents the AdamW
> NaN onset at production batch as **1.36e-6** with a usable ceiling of
> **~7.4e-7** -- these runs were ~1000x past the last stable point, so the
> step-2 blow-ups they characterize are the expected consequence of that, not
> a finding.
>
> **Invalidated:** the depth bisect's 0/1/8 event counts, the "GBS not dp"
> conclusion, and the frozen-at-43 characterization.
>
> **Confirmed by the control (job 12474431):** at **lr=5e-7** the same 80B on
> the same 64 nodes trains clean -- 12 steps, zero non-finite gradients, loss
> 12.948 -> 12.795, grad_norm flat at 7.9. The only change is the LR.
>
> **Still standing**, because it does not depend on these runs: the three
> refutations of the documented root cause, and the magnitude measurements
> (`qk_q_absmax_local` = 61.2, 36 orders below the bf16 ceiling).
>
> Full account: [`known-bugs/80b-nan-what-we-know.md`](../guides/known-bugs/80b-nan-what-we-know.md).


The depth bisect (48L / 72L / 84L at fixed dp, identical per-layer shape) is
running with per-layer diagnostics at `--diagnostics-interval=1`. The L48 arm's
first 8 steps are the first magnitudes ever recorded at dp=192.

**Overflow is dead as a mechanism -- measured, not argued.**

| quantity | value at dp=192 | vs bf16 ceiling 3.39e38 |
|---|---:|---|
| `diag/qk_q_absmax_local` | **61** (flat across 8 steps) | 36 orders below |
| `diag/qk_k_absmax_local` | 2.9 - 3.1 | 38 orders below |
| `diag/grad_absmax_local` | 0.001 - 0.02 | 40 orders below |
| `diag/layer_gradnorm_max` | 0.03 - 0.69 | -- |

The only prior amax run (`12472477`) was at 4N/dp=12 in the CLEAN regime and
recorded a peak of 62.25. **At dp=192 the same quantity reads 61.** The
activations in the failing configuration are indistinguishable from those in
the healthy one. Nothing is within 36 orders of magnitude of a numerical
limit.

**The monitored grad_norm is the PRE-CLIP value.** `diag/clip_fired = 1` on
every step and `diag/grad_norm_postclip = 1` always, while the logged
`grad_norm` swings 6.19 / 97.18 / 11.36 / 98.77 / 14.00 / 58.63 / 65.69 /
11.32. Clipping at `max_norm=1.0` is the framework DEFAULT, not something this
config sets -- so this is not an anomaly. But it does mean the number the
whole investigation reasoned from is a quantity the optimizer never applies,
and "flat ~6.0 then a step to inf with no runup" is a statement about the
pre-clip aggregate. A runup would not necessarily be visible in it.

**Gradient mass is extremely concentrated.** `diag/layer_gradnorm_skew` runs
39-320 while `diag/layer_gradnorm_mean` sits at 0.001-0.002 and
`top1_gradnorm` at ~0.005: a few layers carry nearly everything.
**No baseline exists for this** -- no run in the project's history has
recorded `layer_gradnorm_skew` before, so whether 39-320 is pathological or
normal for this architecture is unknown. The deeper arms of this same job are
the comparison.

### DEPTH SCALES THE AGGREGATE AND NOTHING ELSE (L48 vs L72, same job)

Two arms in, at **dp_shard=192, TP=4, world_size=768** -- the exact
configuration where `8671243` NaN'd at step 19, `8673658` at ~37, and bf16
`12473142` at step 30. This bisect is in the failure regime, not beside it.

| | L48 (48L, 48.2B) | L72 (72L, 70.0B) | ratio |
|---|---:|---:|---:|
| median `grad_norm` | 10.8 | **36.0** | 3.3x |
| max `grad_norm` | 98.8 | **251.3** | 2.5x |
| median `layer_gradnorm_skew` | 424 | 525 | 1.24x |
| max `layer_gradnorm_skew` | 430 | 634 | 1.47x |
| median `qk_q_absmax_local` | **61.2** | **61.2** | **1.00x** |
| max `layer_gradnorm_max` | 0.99 | 0.99 | **1.00x** |

**The global gradient norm scales with depth. Every per-tensor magnitude does
not.** `qk_q_absmax_local` is 61.2 at both depths -- and 62.25 at dp=12 in the
clean regime (`12472477`). Three configurations spanning a 16x change in dp
and a 1.75x change in depth, and the activation peak does not move.
Per-layer max gradient is 0.99 in both arms.

So the global norm grows because MORE LAYERS SUM INTO IT, while nothing
individual grows. That is arithmetic, not instability -- and it means the
metric this investigation has watched throughout is **depth-confounded**: a
"flat ~6.0" at one depth and a spike at another can reflect nothing but layer
count.

**Correction to the first-measurement section above:** L48's skew is a median
of 424 over 60 steps, not the 39-320 I recorded from its first 8. Early steps
understate it; that was warmup transient, the same trap as reading muP's
grad_norm off three steps.

**L48 result: 60/60 steps CLEAN, zero NaN, loss 12.93 -> 6.54.** Past every
documented onset (14 / 17 / 18 / 19 / 30 / 37) at the dp where 84 layers fail.

**Caveat on the design, stated before L84 lands.** Depth is the intended
variable and per-layer shape is identical across arms, but fewer layers also
means a smaller model -- less memory pressure, different FSDP sharding. "Fewer
layers" and "smaller model" are not fully separable here. If L72 also survives
and only L84 fails, the wall is bracketed between 72 and 84 and the
confounding shrinks; if L72 fails, it is bracketed between 48 and 72.

**Still open:** L72 was at step 24 clean (past `8671243`'s step-19); L84 has
not started.

W&B: [L48 `gvkphx8l`](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/gvkphx8l),
[L72 `lwwffftb`](https://wandb.ai/aurora_gpt/torchtitan.ezpz.train/runs/lwwffftb).

**The gap this closes, and the one it does not: BEFORE THIS RUN, NOT ONE
ACTIVATION MAGNITUDE HAD EVER BEEN MEASURED IN THE FAILING REGIME.** There is no amax artifact anywhere in the repo. Every
mechanism claim on every side is inference from run outcomes. The QK probe
(`diagnostics/attention.py`) IS wired and called (`agpt/__init__.py:141`), but
`observe()` returns immediately under `torch.compiler.is_compiling()` -- it
calls `.item()`, a host sync dynamo cannot express, which killed job
`12473689` before step 1. Production runs are compiled, so it has never fired
in one.

**Also worth knowing before citing the evidence table:** every `8xxxxxx` job in
it is Aurora-side and doc-sourced. Aurora is currently unreachable, so not one
of those logs has been re-opened. The "7-job factorial" is a naming artifact --
the table has 11 rows and the run-list 13 jobs, across three revisions in
which the headline conclusion changed.

**Attempted fixes, unchanged ranking:**

1. `--training.mixed-precision-param=float32` -- 120/120 steps clean at
   production dp, ~3-5x slower. The best-supported unblock, with the caveat
   that it is LR-confounded and that it changes EVERY tensor, so it localizes
   nothing.
2. fp32 residual stream -- NOT sufficient. Per-block NaNs at dp=192 step 19
   (`8671243`), full-depth at ~step 37 (`8673658`). The docs read this as
   narrowing the site to a bf16 sublayer GEMM; that inference does not hold
   (see the table above -- the comparison run's scale is unrecorded). What it
   DOES show is that fp32 residual delays failure roughly 2x, which is the
   signature of something accumulating, not of a threshold.
3. Score-bounding -- both known routes blocked on this stack. Softcap
   hard-codes `torch.compile(flex_attention)`, which `--compile.no-enable`
   cannot switch off and which is broken/eager on XPU. QK-Norm crashes in
   BACKWARD (`tensor does not have a device`) at 4N/TP=4, on the exact config
   where plain `agpt_80b` is 10/10 clean.

**NEW (2026-08-31): there is a third score-bounding route and it was never
tried.** Items 3's two blocked routes both bound ATTENTION scores. **Nothing
in this codebase bounds the OUTPUT logits.** Cross-entropy is invariant to a
constant logit shift, so `log Z = logsumexp(logits)` is free to drift, and
z-loss (`+ coef * (log Z)^2`) is the standard remedy -- PaLM
(arXiv:2204.02311 Sec 5, coef 1e-4), Chinchilla, and OLMo-2
(arXiv:2501.00656, which cites it among its stability changes).

A repo-wide search found **zero** implementations. Every hit is vendored
HuggingFace code implementing the MoE ROUTER z-loss of the Switch Transformer
work (arXiv:2202.08906) -- a different mechanism that regularizes expert
selection and does nothing for a dense model.

This is worth trying because it is cheap and because it attacks the same
class of failure by a route neither blocker touches: it needs no
flex_attention, no compile, and no new backward kernel -- just a term in the
loss. It is NOT a claim that z-loss fixes Wall 1; the evidence points at a
sublayer GEMM, and bounding the output logits may not reach it. It is the
cheapest untried item on the list.

### 7. MMLU: the 08-10 conclusion needs one correction (Sunspot)

The 2026-08-10 entry ("MMLU: settled by controlled experiment") is right that
MMLU never leaves the chance floor and right to eliminate tokens, scale,
tokenizer and harness. Its table stands. **Its stated implication is
incomplete, and one number in the surrounding discussion was wrong.**

**What is new: the models are answering with a fixed LETTER PRIOR, measured.**
Fitting the question-blind model `acc(subject) = sum_L p_L * keyfreq_L(subject)`
recovers `p(A,B,C,D) ~ (0.37, 0.32, 0.20, 0.11)` and collapses the per-subject
residual variance to the binomial floor (1.97 -> 0.88 on owm75). Per-subject
accuracy correlates **+0.64 to +0.76** with how often that subject's answer key
is "A".

**Constant-letter baselines, computed from the 14,042 `cais/mmlu` answer keys:**

| strategy | score |
|---|---:|
| always A | 0.2295 |
| always B | 0.2465 |
| always C | 0.2551 |
| **always D** | **0.2689** |

The key is not uniform, so "chance" for a letter-guesser is the **band
0.2295-0.2689**, not 0.25 -- a 0.0395 spread against a 0.0036 standard error.
**Every AuroraGPT MMLU number sits inside that band, and most lose to
always-D.** No ordering among them is interpretable.

**Why this changes the implication.** The 08-10 entry concluded that MMLU needs
academic multiple-choice content deliberately added to pretraining -- a
data-acquisition decision. That may still be true, but it is not established,
because a second explanation was never tested: our `mmlu` task scores LETTERS
(`doc_to_choice: ["A","B","C","D"]`) while ARC and HellaSwag score answer
TEXT. Two primary sources say that distinction dominates at our scale:

* **SmolLM2** (arXiv:2502.02737 Sec 4.3, Fig 6) saw above-chance MMLU in the
  cloze formulation while the multiple-choice formulation **only cleared
  chance after 6T tokens**.
* **OLMES** (arXiv:2406.08446) on OLMo-7B: *"Around 400B tokens, the model
  starts gaining the ability on the MCF format... Before that point, there is
  good signal from CF while MCF is random."* It recommends reporting
  **max(CF, MCF)**.

That also bears on the OLMo-2 comparison: **OLMo-2 evaluates with OLMES.** If
its 1B's +17.4 MMLU from Dolmino is a cloze or max number and every number of
ours is letters-only, the two were never the same measurement.

Job `12474379` runs both formats on 30B step-2000, 5-shot, same checkpoint and
tokenizer, `--limit 40` per subject -- the only variable is `doc_to_choice`.

**And a correction to the dolmino discussion.** Dolmino was treated as the
higher-quality mid-training mix. Measured over the data-lists directly:

| corpus | olmo-mix-1124 | dolmino-mix-1124 |
|---|---:|---:|
| dclm | 94.80% | **89.18%** |
| pes2o | 1.47% | 6.88% |
| flan | -- | 1.97% |
| math | 0.32% | 1.36% |

Dolmino is **still 89% DCLM** -- the same web distribution with ~5.6 points
moved into peS2o plus 2% FLAN. Compare SmolLM2 stage 1 at **60% FineWeb-Edu /
40% DCLM**, where FineWeb-Edu's own ablation reaches 33.6% MMLU at 38B tokens.
That is a change of KIND; dolmino is a change of DEGREE. It is consistent with
the MDS dolmino arm scoring 0.2413 in the 08-10 table -- the lowest row.

**Eval bugs found and fixed while establishing the above** (commits
`60fe6bb24`, `5ab9e50f6`):

* **Three code paths evaluated MMLU at 0-shot** while reporting normally.
  `eval30b.pbs:191` passes `--num_fewshot 0` explicitly;
  `oneoff/reeval-ropefix-sweep.sh` put mmlu in `TASKS` with no `SHOTS_SPEC` and
  carried its own inline driver that never passed `num_fewshot` at all. Every
  30B MMLU number on disk is 0-shot (`n-shot=[0]` in the result files). The ten
  backfill scripts DID set 5-shot, so the 2B/20B ladder numbers are unaffected.
* The drivers now **abort** when a task is requested at a shot count other than
  its published convention, with `ALLOW_OFF_CONVENTION_SHOTS=1` as an explicit
  escape hatch. 9 test cases including the four that must still pass.
* `n-shot` is now **persisted** to `results.json`; previously it was discarded,
  which is why the 0-shot diagnosis had to be recovered from job stdout.
* Aggregating all 61 `mmlu_*` keys **double-counts** the four category rollups
  and reads ~0.005 high. Publish lm-eval's own sample-weighted `mmlu` group
  key: 0.2476 / 0.2482 / 0.2393 for edu100 / owm100 / owm75.

Tool: `scripts/eval/mmlu_letter_baseline.py` prints the constant-letter
baselines and fits the letter prior to any results.json. Write-up:
[`evals/mmlu-letter-prior-at-chance.md`](../evals/mmlu-letter-prior-at-chance.md).

### 8. Dolmino stage 2 DID run, at a gentle LR, and MMLU did not move (Sunspot)

[The CPT page](../production/cpt/README.md) calls the LR-shock hypothesis
open: its dolmino pilot re-warmed a
converged base to peak 2.28e-5 and lost 7.4pp HellaSwag / 10.4pp ARC-Easy, and
the gentle-LR retry stopped at step-1200 without an eval. **That question is
already answered by the MDS 2B, at 8x the pilot's budget.**

MDS stage 2 is dolmino:
`DATA_FILE_LIST=ALCF/data-lists/aurora/dolmino-mix-1124-fused-file-list.txt`,
`LR=2.17e-5`, `LR_DECAY_STYLE=constant`, no re-warm
([train_aGPT_2B_sophiag_stage2.sh](https://github.com/argonne-lcf/Megatron-DeepSpeed/blob/main/train_aGPT_2B_sophiag_stage2.sh)).

**The 0.2413 checkpoint is the stage-2 TERMINUS**, established by arithmetic
rather than by a label: `global_step140352` x (GBS 6144 x seq 8192) =
7,064,147,460,096 tokens, matching W&B `consumed_train_tokens` exactly, and
140,353 would overshoot the stage-2 `TRAIN_TOKENS` budget. Stage boundaries
recover to the exact iteration -- 92,859 (stage 1 -> 2) and 140,352 (stage 2 ->
3) -- which `utils/plot_production_combined.py:69` independently hardcodes.

| stage | iters | tokens | mix | MMLU |
|---|---|---|---|---:|
| 1 | 0 - 92,859 | 4.674T | olmo-mix-1124 | 0.2579 (flagship) |
| **2** | **92,860 - 140,352** | **2.390T** | **dolmino-mix-1124-fused** | **0.2413** |
| 3 (mix) | 140,353 - 154,391 | 0.707T | stage3-mix | 0.2463 |
| 3 (math/code) | 140,353 - 154,391 | 0.707T | nvidia-math1-code2 | 0.2591 |

**So the hypothesis splits, and both halves matter:**

* **For MMLU it is answered, negatively.** 2.390T dolmino tokens at a constant,
  never-re-warmed LR left MMLU at 0.2413 -- below always-D (0.2689) and below
  the stage-1 flagship. Not an LR artifact.
* **For the commonsense benchmarks the pilot damaged, the LR-shock explanation
  SURVIVES.** Across the stage-1 -> 2 boundary MDS *improved* every one:
  HellaSwag +1.17pp, ARC-Easy +4.16pp (climbing to a 0.6985 peak mid-stage-2),
  ARC-C +2.61pp, Winogrande -0.10pp. Same mix family, opposite sign from the
  re-warmed pilot's -7.4 / -10.4. The CPT doc's own diagnosis holds for those
  tasks.

**Why dolmino was never the MMLU lever anyway.** Measured over the data-lists
(1,438 and 324 files, both normalized):

| corpus | olmo-mix-1124 | dolmino-mix-1124 |
|---|---:|---:|
| dclm | 94.80% | **89.18%** |
| pes2o | 1.47% | 6.88% |
| flan | -- | 1.97% |
| math | 0.32% | 1.36% |

Dolmino is still **89% DCLM** -- the same web distribution with ~5.6 points
moved into peS2o plus 2% FLAN. SmolLM2 stage 1 is 60% FineWeb-Edu / 40% DCLM,
and FineWeb-Edu's ablation reaches 33.6% MMLU at 38B tokens. Change of KIND vs
change of DEGREE.

**Two data cautions found on the way, both worth knowing before anyone plots
MDS again:**

1. The cluster-local `2b-mds/loss_data/train_metrics.csv` (gitignored, not in
   the repo) is **contaminated with a foreign run family** -- 20 of 78 run
   segments carry median grad_norm 3.1-36.1 against the production SophiaG
   signature of ~0.48, interleaved throughout rather than confined to a stage.
   The apparent loss "cliffs" at both stage boundaries are the CSV switching
   run families, NOT data-mix transitions; filtered to production segments the
   stage-1 -> 2 transition is a smooth 2.635 -> 2.487. `pull_wandb_loss.py`
   filters on optimizer/hidden_size/num_layers/seq_length/global_batch_size,
   which does not exclude them. (Reported by the analysis agent; I could not
   re-verify it from this checkout because the CSV is gitignored.)
2. The 28-checkpoint MDS eval sweep **never ran MMLU** -- `eval_mds_sweep.sh`
   hardcodes hellaswag/arc_easy/arc_challenge/winogrande at `num_fewshot=0`.
   That is why the MMLU numbers came separately from job `8736655`.

Also: `eval-mmlu-harness-check.sh:19` and the 2b-mds READMEs still label this
checkpoint "stage-3 / 7.77T". It is stage-2 / 7.064T. The correction exists in
`journal.md:1345` (the `ntok7770B` directory name is a naming-convention
TARGET, not consumed tokens) but was never applied in place.

### 9. Muon at 30B is a 21.5% hybrid, and the real thing does not run

`agpt_30b_olmo2tok_muon` is **not a Muon run.** Muon partitions by tensor
shape (`p.ndim == 2 and max(p.shape) <= muon_max_dim`), and at dim 6144 /
ffn 16384 that leaves only the attention projections on the Muon path.
Measured on a meta-device build: **21.5% of parameters (5.64B of 26.20B).**
The other 78.5% run an internal AdamW branch.

The LR follows the majority, which was measured rather than assumed: the
no-rescale arm ([`12474327`](../experiments/lr-finder/agpt/2026-08-30-30b-gbs960-muon.md), `adjuster_lr_ref=False`) suggested 5.09e-04
against the rescaled arm's 5.68e-04 -- **a factor of 1.12 for a 15.677x change
in how the Muon minority is stepped.** So 5.68e-04 is close to what the
AdamW-path parameters want, not what Muon wants.

**The hybrid is stable where it has been run.** At agpt_2b/2N/1000 steps
`speedrun_2b_muon` won its competition outright at loss **3.557** (vs
AdamW+QK-Norm 3.569), six Muon variants all completed, and 2x the winning LR
(4.8e-3) degraded gracefully to 4.391 rather than NaN. `torch.optim.Muon`
matches our custom implementation on XPU. Caveat: agpt_2b is dim 2048, so
everything is under the cutoff -- that run was far MORE than 21.5% Muon. The
30B hybrid has only ever been swept, never trained to convergence.

**Attempting the real thing failed, and the reason was already documented.**
Raising the cutoff to 20000 (`agpt_30b_olmo2tok_muon_ffn`, 95.3% of params on
Muon) went **NaN on the second optimizer step at lr=1e-6** -- job `12474361`,
loss 11.9940 -> nan, all 90 sweep points NaN. Newton-Schulz casts to bf16 and
`A @ A` overflows at large dimensions; `zeropower_via_newtonschulz5`'s own
docstring says so and adds *"Muon is not currently viable for 80B dense
models."* **The 10000 cutoff was doing two jobs, not one:** excluding the
embedding/head AND keeping the FFN under the bf16 overflow threshold.

Fixed (`37c6b90c8`): a `_NS_BF16_SAFE_DIM` ceiling that refuses such a config
at construction, naming the offending tensor. `muon_ffn` is kept marked
BLOCKED with the unblock recipe (fp32 NS accumulation -> 2N smoke -> raise the
ceiling -> only then measure an LR).

**A separate silent-failure fix (`c9655aa56`).** That job exited **rc=0** having
written 90 rows of NaN to CSV, an NPZ and a PNG, warning only *"could not
detect blow-up point. Try increasing max_lr or fraction"* -- advice pointing
away from the cause, since the model was NaN at the smallest swept LR. The LR
finder now reports an ERROR distinguishing "every loss is NaN, this is a broken
model not an LR range" from "the sweep never blew up".


## 2026-08-26

> [!IMPORTANT]
> **Headline:** the 30B optimizer comparison has an answer. At a fixed
> GBS=960 and constant LR, **Mano beats AdamW by 0.142 nats at 8.9B tokens
> and the gap has stopped closing** -- refit on the last billion tokens the
> crossover moves from ~10B to ~35B, so Mano wins the 10B budget outright.
> SophiaG is disqualified: it blew up in **3 of 3** replicates from the same
> checkpoint, at three different steps.
>
> Aurora production is **idle and has been since the last sync**. Nothing
> ran. Five chain jobs are held behind checkpoint conflicts, two umbrellas
> terminated in queue without seating, and `8784460` (2,098 nodes) has been
> Q since 13:22 today on "Not enough free nodes available". The last umbrella
> to seat, `8773440`, used 5h13 of its 12h -- and the fix for exactly that
> waste landed after it.
>
> Why it stopped: `ezpz`'s auto-retry matched progress on `step=` and
> `torchtitan` prints `step: `. Three seats were training (201, 504, 782
> steps), all three scored zero progress, and the failover called it
> `stuck_pre_training`. `ezpz` 0.27.3 fixes it; both tarballs are rebuilt.

Two days since 2026-08-24. Almost everything below is Sunspot; the Aurora
production section is short because there is nothing to report, which is
itself the report.

### 1. Aurora production: nothing moved

| chain | 08-24 | now | delta |
|---|---|---|---|
| 2B 512N stage-2 dolmino | 7,728 | 7,728 | -- |
| 20B 256N | 10,369 | 10,369 | -- |
| 20B 512N | 9,690 | 9,690 | -- |
| 2B 512N constlr | 21,307 | 21,307 | -- |

Queue state as of this writing: `8687863`, `8752939`, `8752824`, `8756071`,
`8756072` all **H** (the checkpoint-conflict holds from 08-16, still not
released), `8784460` **Q** at 2,098 nodes, `8784462` **H** behind it. Per-slot detail in
the [dispatch log](../production/dispatch-log.md).

Two umbrellas submitted today, `8784447` and `8784449`, are already **F** with
no elapsed time. `8784447`'s comment reads *"Not Running: Not enough free nodes
available and terminated"* -- queued 13:00, gone by 13:22. That is a 2,098-node
ask being killed in queue rather than waiting, and it is worth understanding
before resubmitting a third: if the scheduler is terminating large asks under
current occupancy, resubmitting the same shape just burns queue position.

### 2. Why `8773440` stopped: `ezpz` looked for `step=`, `torchtitan` prints `step: `

The 5h13m was two separate failures, and this is the one that threw away the
training. `ezpz` 0.21.x classified progress with:

```python
_PROGRESS_MARKER_RX = re.compile(r"\bstep=\d+")
```

Measured on `8773440`'s own logs:

| seat | steps | 0.21.x | 0.27.3 |
|---|---|---|---|
| t0 | 0 | False | False |
| t1 | 0 | False | False |
| t2 | 201 | **False** | True |
| t3 | 504 | **False** | True |
| t4 | 782 | **False** | True |

Every `torchtitan` seat scores zero progress regardless of how much it trains,
so a seat whose attempt exits non-zero twice is filed `stuck_pre_training` and
abandoned with spares still free. t3 was killed immediately after checkpointing
step 21,800.

Upstream `ezpz` had already widened it to
`(iter|step|epoch|batch|idx)\s*[=:]\s*\d+`; the comment there notes that
`torchtitan`-style `step: 1` is deliberately accepted and that this "has
already bitten."

Both venv tarballs rebuilt on 0.27.3, regex verified **inside** each archive.
There are only two real ones -- `agpt-20b-n256` and
`agpt-2b-constlr-from9200` symlink to `agpt-20b-v2` and `agpt-2b-v2` -- so a
clone's `.venv` version is irrelevant at runtime. The tarball is what ships.

Regression test at
[`tests/failover/test_progress_marker_contract.py`](../../tests/failover/test_progress_marker_contract.py):
the detector lives in `ezpz`, the log format is `torchtitan`'s, and nothing
tested the pair together.

**Two corrections to the 08-24 entry** while on this run:

- **`std::bad_alloc` is not the last open seat failure.** t0 and t1 died on
  `signal 11` at 150s and 700s, and the failover logged
  `FAILOVER STOP: walltime (rc=143, attempt 1)`. Neither was near walltime; a
  recoverable bad-node SIGSEGV was filed as terminal, so no rotation was
  attempted with 10 spares free.
- **The umbrella `.o` is not a record of what happened.** `8773440` banners
  01:03 -> 01:15 against 5h13m of PBS walltime; `8764675` banners 1h47m against
  12h00m31s. Both stop narrating while seats keep training. Read
  `logs/multi-autoretry-<jobid>/trainer-N-*.console.log`.

### 3. Seats that exit early no longer idle their slice

`8773440` used **5h13 of 12h**. Every seat had exited by 04:27 -- three after
real training, two on bad-node SIGSEGV -- and PBS did not tear the shell down
until 09:29. Roughly 5 hours x 2,098 nodes of allocation held and doing
nothing.

Each seat was launched exactly once, so a seat that exited left its slice dark
for the remainder. `supervise_trainer()` now wraps each seat in a relaunch
loop with four guards (`0304881bf`):

- **deadline** -- no new attempt with under 45 min of walltime left, since a
  fresh attempt cannot yeet, init and checkpoint in less
- **quick-death** -- 2 consecutive attempts under 10 min means the *seat* is
  broken, not the nodes; the counter resets after any healthy attempt
- plus the existing bad-node scrape and spare pool

This is the largest single source of wasted allocation we have measured, and
it was invisible in the per-chain step counts -- the chains looked like they
simply got less done.

### 4. 30B optimizer comparison: Mano wins at the 10B budget

Sunspot, 16N per arm, GBS=960 fixed, constant LR after a 20-step warmup, LRs
from a per-optimizer
[finder](../experiments/lr-finder/agpt/2026-08-23-30b-gbs960-three-optimizers.md) at
that exact batch (AdamW 3.05e-5, Mano 5.61e-5, SophiaG 3.55e-5 -- all measured
blow-ups, not defaults).

| | AdamW | Mano | gap |
|---|---:|---:|---:|
| 5.89B | 3.2141 | **3.0028** | -0.211 |
| 7.86B | 3.0627 | **2.9141** | -0.149 |
| 8.94B | 2.9490 | **2.8073** | -0.142 |

The interesting part is the second derivative. Fit on 5.9-7.5B the gap closes
at +0.0252 nats/B and crosses at ~14B; fit on **7.9-8.9B** it closes at
+0.0056 and crosses at **~35B**. The closing rate fell 4.5x, so Mano finishes
the 10B budget ~0.14 nats ahead rather than being caught at the line.

Scope, because it matters for what this does and does not say: constant LR by
design, **one seed per arm**, no decay phase. The documented prior from our
earlier competitions is "Mano/Muon win short runs, AdamW wins in the cosine
decay phase" -- this experiment deliberately has no decay phase, so it is not
a claim about a production recipe.

I revised this conclusion **four times** and every wrong version failed the
same way: fitting a trend across a window that contained a regime change. That
table is now in the
[writeup](../experiments/optimizer-comparison/README.md) rather than just the
corrected number, because the number will move again and the failure mode will
not.

### 5. SophiaG: 3 of 3, and the regime is metastable

Three replicates forked from the same clean step-1000 checkpoint carrying full
optimizer state. All three blew up, at **steps 1048, 1176 and 1071**. Same
weights, same LR, same data; only RNG and data order differ. Timing is random,
the event is not.

The loss gives no warning -- 3.915 -> 3.954 across the whole onset while
grad_norm goes 0.39 -> 2.41 -> 89.9 -> 437 -> 1702. Only grad_norm sees it.

Two claims I published during this and then had to retract, both from the same
root cause -- computing a per-arm statistic from **one chain link's log** when
each arm is six chained jobs:

- *"healthy arms never exceed grad_norm 0.8"* -- actually AdamW 54/1984 steps
  above 2.0 (max 14.6) and Mano 128/1983 (max **30.0**)
- *"SophiaG is indistinguishable from the healthy arms pre-onset (0/147)"* --
  actually **184/1027 (17.9%), max 75.2**, i.e. already the noisiest arm a
  thousand steps *before* its first blow-up

The corrected version is better news than the one it replaces. "Bimodal flip"
offered no warning; an elevated baseline is watchable, and it was visible the
whole time.

Then, given another 200 steps, one arm **left** the regime:

| window | sophiag | sophiag re-run |
|---|---:|---:|
| 1200-1299 | 92% (max 9,613) | 68% (max 63,685) |
| 1500-1599 | 11% (max 89.7) | 98% (max 1,120) |
| 1600-1699 | **0% (max 0.7)** | 97% (max 1,023) |

`sophiag` recovered completely -- zero excursions, peak 0.7, below Mano's
lifetime average, ~600 steps after a 100,611 spike. Its twin never did. So the
regime is **metastable, not absorbing**, and escape looks as stochastic as
onset. The earlier "does not leave that regime" came from ~400 post-onset
steps that all happened to sit inside the bad window.

Still disqualifying: a failure that burns ~600 steps of a 2,500-step budget is
not usable, even when it recovers. Full evidence:
[`sophiag-stochastic-divergence-30b.md`](../guides/known-bugs/sophiag-stochastic-divergence-30b.md).

The grad-norm runaway guard (20x trailing median) caught replicate 3 at 53.49
and stopped it cleanly at rc=0 in 55 minutes, against the ~8h each that
replicates 1 and 2 burned. That is its first live catch. It also shipped with a
scope bug that killed its first run at step 1 -- `NameError` on a name local to
`train_step` -- which PBS reported as `Exit_status=0`. A guard validated only
by replaying finished logs proves the policy, never the binding.

### 6. MoE TP>1: measured, not guessed

Four theories about the `wo` placement error were wrong. The fifth attempt
instrumented it instead (`bae99a84c`, job 8784667):

```
q into sdpa      (512, 16, 192)     Shard(dim=1)
sdpa out         (1, 1024, 8, 192)  Shard(dim=1)
after view -> wo (512, 2048)        Shard(dim=0)   <- what wo rejects
```

`Shard(dim=1)` on the inputs is **correct** -- axis 1 is the head axis and
heads are TP-sharded. The `view` is where it goes wrong, so `wo` is the
symptom, not the bug.

Worth noting the control failed too: unforked `deepseek_v3` at TP=2 dies
*earlier* on this stack, in `split_group` (XCCL does not support process-group
splitting, and EP=1 so this is not expert parallelism). Our fork gets further,
which means **there is no working upstream comparison on XPU** for this path.

Related: `maybe_install_xccl_split_group_workaround()` lived only in
`FaultTolerantTrainer.__init__`, but `ezpz/train.py` builds whatever trainer
the config names -- so launching any upstream config through our entrypoint
built the upstream `Trainer` and never installed it. Hoisted to before
`config.build()` (`66a8b6f1f`).

### 7. Aurora frameworks RC trains

Job 8784615, 2 nodes x 12 ranks: 10/10 steps, loss 10.865 -> 9.059, finite grad
norms, rc=0. Also rc=0 on `ezpz.examples.test` at 24 ranks -- the first
completed collective on Aurora RC, which the validation guide had listed as
never established. First training of any kind on that stack.

### 8. Upstream sync 81

Six commits, merged and smoked (2N, 3 arms, 3 steps each, PASS 3/3). Now 0
behind `upstream/main`. Only two could plausibly touch our path and both are
inert: `tools/utils.py` changed a URL in a comment, and `overrides/fused_swiglu.py`
is an override ezpz does not reference. The rest are qwen3.5 vision, RL rollout
and the transformers backend.

### Discussion topics

1. **The 2,098-node umbrella is not seating.** Two terminated in queue today.
   Is the right move a smaller ask, a reservation, or waiting? The seat-relaunch
   fix only helps once a job actually seats.
2. **Five held chain jobs from 08-16 are still held.** They were `qhold`'d
   rather than `qdel`'d to preserve queue position, but those positions are now
   ten days old and the umbrella that displaced them has not run since.
   Release them?
3. **Does the 30B optimizer result change anything for production?** It is
   constant-LR and single-seed, and our own prior says AdamW recovers during
   decay. The honest read is that it argues for testing Mano *with* a decay
   phase, not for switching.
4. **SophiaG at 30B should be considered closed** unless someone wants the
   Hessian instrumentation. 3/3 divergence with random timing is not a tuning
   problem, and the LR sweep is smooth through the whole low band.

---

## 2026-08-24

> [!IMPORTANT]
> **Headline:** the 2B-512 chain hit its 4.674T target and finished, at
> 46,429 steps and loss 2.687. Stage 2 (dolmino) started from that checkpoint
> and is already at 7,728 steps, about a third of its 2.39T budget. Both 20B
> chains moved (256N 8,300 -> 10,369, 512N 8,300 -> 9,690) and the constant-LR
> fork went 16,984 -> 21,307. That's ~1.66T tokens across five chains in two
> weeks.
>
> The reason is the umbrella. Last sync it was converting 1-3 of 5 seats and
> wasting most of a 2,098-node allocation. Three umbrellas since have used
> 97%, 100% and 100% of their walltime, and `8764675` had four chains training
> at once. Every named seat failure is fixed; `std::bad_alloc` at init is the
> one that's left.
>
> Everything is idle right now, but that's the last few days, not the window:
> a bad prologue on someone else's job offlined ~1,025 nodes, and reservation
> `M8769283` is holding both queued jobs until Tue 00:30 UTC.

Covers two weeks since 2026-08-10. Production leads. Then the hardening that
came out of those same runs -- a NaN-gradient hole, Polaris failover that was
blind the whole time, two seats on the wrong RoPE flavor -- and the 30B
convergence experiment.

### 1. Production pre-training

| chain | 08-10 | now | delta | loss | tokens |
|---|---|---|---|---|---|
| **2B 512N** | 43,800 | **46,429 DONE** | +2,629 | **2.687** | **4.674T (100%)** |
| **2B 512N stage-2 dolmino** | -- | **7,728** | new | 2.518 | 0.778T (32.5%) |
| **20B 256N** | 8,300 | **10,369** | +2,069 | 2.365 | 0.261T |
| **20B 512N** | 8,300 | **9,690** | +1,390 | 2.407 | 0.975T |
| **2B 512N constlr-from9200** | 16,984 | **21,307** | +4,323 | 2.745 | 2.145T |

The flagship is done. 2B-512 reached 46,429/46,429 on 08-13 under umbrella
`8744247`, which ran 23h18m of its 24h. That chain has been the pacing item
since May.

Stage 2 seeded from step-46429 and reached 7,728 steps across two umbrellas.
It didn't exist at the last sync and it's already further along its own target
than either 20B chain is on theirs.

The constant-LR fork was the quiet mover at +4,323 steps -- more than either
20B chain -- and sits at 45.9%.

### 2. The umbrella actually works now

At 08-10 this section said the umbrella was wasting most of its allocation:
3/5, 3/5, 1/5 productive slots. Since then:

- `8744247` (08-13) -- 23h18m / 24h. Carried 2B-512 to target, 20B-256 to
  9,850, the constlr fork to 16,984.
- `8756957` (08-16) -- 12h00m / 12h, the first to use all of it.
- `8764675` (08-20) -- clean 12h finish, `Exit_status=-29`. 20B-512 to 10,699,
  20B-256 to 11,800. Four chains training at once, which is also how I found
  that `prod_dash` had been reporting exactly one live seat: `CKPT_RE.search()`
  takes the first of the five ckpt dirs the shared `.o` names.

12h asks survive better than 24h ones. Both umbrellas that used ~all their
allocation asked for 12h; the 24h dispatches kept dying young. Worth making the
default.

Seat failures, current status:

| cause | status |
|---|---|
| `output.weight` -> `lm_head.weight` (t4, 3rd time) | fixed, `e1320edf9` -- the shims compose, step-9500 predates both renames |
| pre-#3623 nested->flat optimizer state | converted; step-9500 round-trips, 1110 subkeys / 111 params |
| idle watchdog killing a healthy 20B-512 mid-load | fixed, `IDLE_TIMEOUT=5400`. 6,144 shards load silently for >30 min |
| `Config.job` AttributeError in the constlr clone | fixed in the clone 08-16 |
| `std::bad_alloc` at init | **open.** Fresh 512N repro. t1 ran fine at the same 522 nodes in the same job, so it isn't just rank count |

What's left is per-seat, not per-job: seats that die at init never hold a slot,
while the ones that survive now run the whole window. Per-slot detail in the
[dispatch log](../production/dispatch-log.md).

One thing worth repeating: PBS snapshots the submit script at `qsub`. The 20B
constant-LR fix (`b08fccfd1`, Aug 19 12:23) never reached `8764675` (queued Aug
18 20:03), so it trained a full 12h cycle on the decaying config. Held
successors get submitted alongside their predecessor, so they're pre-fix too
and had to be replaced. Check `qstat -f <id> | grep ctime` against the fix
commit whenever a script fix lands with jobs already queued.

### 3. 30B side experiment: ran the config out, 2000/2000

A Sunspot experiment, not a production chain. The question was whether a 30B
config converges and resumes at all, before anyone proposes scheduling one.
It does. Four jobs, one trajectory, ending in a real completion rather than a
timeout (`rc=0`, 2h58 of a 6h allocation):

| job | steps | loss |
|---|---|---|
| 12473304 | 1 -> 482 | 12.028 -> 3.357 |
| 12473476 | 401 -> 871 | -> 2.617 |
| 12473515 | 801 -> 1781 | -> 2.246 |
| 12473545 | 1751 -> 2000 | -> **2.115** |

Steady to the last step: 496 tps, 28.3% MFU, memory flat at 59.84%, grad_norm
0.26 -> 0.074. Nine checkpoints, 2.6T, zero NaN/inf in any of the four jobs.
That answers all three things exp08 was opened for (loss descends, grad_norm
stays bounded, checkpoints round-trip). The last two resumes were compiled, so
the "compiled resume is broken at 30B" caveat is retired -- `full_dtensor` was
the culprit, not resume.

Details: [`exp08-convergence.md`](../production/agpt/30b-exp/exp08-convergence.md).

### 4. No defense against a NaN gradient

Found while reading the 80th upstream sync, not from a failure.

The guard ran after the optimizer step, and only looked at loss. Guard at
`trainer.py:1085`, step at `:871` -- so a NaN gradient was written into the
weights before anything noticed. Our own 80B report is the proof:
`grad_norm nan @30, loss nan @31, nan-abort @35`. grad_norm went bad a full
step **before** the loss, so the earliest available signal was one ahead of the
one we watched, and five more updates landed on top.

Worse than "off by default": production omits `--nan-abort-consecutive`
entirely, because the pinned pre-#3623 clones have no such field and passing it
crashes every rank.

**Scope, stated carefully:** no canonical chain was observed doing this. All
five seats of umbrella 8764675 log zero non-finite loss/grad_norm lines. The
two cited jobs are experiments. The defect is that nothing *would* have caught
it, not that it happened in production.

Fixed with a host-side `isfinite` check on grad_norm before the step:
non-finite -> zero_grad, log, skip the step, still advance the LR scheduler. No
new collective, since grad_norm is already rank-reduced inside
`clip_grad_norm_`, so every rank branches identically.

Deliberately **not** upstream's mechanism (#4226), which uses
`torch._assert_async`: a failed device-side assert invalidates the process, and
our failover would read that as a crash rather than a clean stop. Its XPU
behavior is also undocumented, and it lands in `Trainer.train_step`, which
`FaultTolerantTrainer` overrides wholesale -- merging it would have given us
nothing. The most valuable commit in that sync was valuable only as a
hand-port.

Honest about the smoke: 10/10 bit-identical against the parent, guard fired 0
times, tps 337-338 vs 338-340. The ~0.3% delta is **below** what a single-shot
10-step comparison resolves, so bit-identity is the real result and "costs
nothing" is not yet earned. And the smoke proves the guard is inert, not that
it fires -- that path needs a divergent config and is still owed.

### 5. Polaris failover was blind the whole time

`ezpz.failover.patterns` ships `aurora.py` and `sunspot.py`;
`get_patterns_for_machine("polaris")` returned `[]`. **An empty pattern set and
a genuinely clean log both return `[]`**, and falling back to blind rotation is
the correct response to the second -- so a whole machine having no patterns
degraded gracefully into looking like normal operation. No error to grep for.
It surfaced only by asking the scraper directly what it returns.

The cost was job 7550301: **130 nodes, ~1 hour, zero training steps.** Two
ranks raised `CUDA error: ... device(s) is/are busy or unavailable` at
`set_device()`. Blind rotation swaps `active[0]` *by design*, so it retired a
healthy node twice while the sick one stayed in, and attempt 2 failed
identically. Balance is now at **-49,134 node-hours**.

The one host-attributed line in 1,800 lines named the **wrong** node:
`x3007c0s13b1n0: rank 57 died from signal 15` is the idle watchdog's own
SIGTERM -- a victim of our teardown, not a cause. Matching it would have
swapped a third innocent node.

Fix: PALS `--label` (confirmed on real hardware rather than assumed -- the
prefix is `<fqdn> <rank>: ` applied per line) enabled **opt-in** via
`EZPZ_MPI_LABEL=1`, since Aurora and Sunspot patterns anchor on *unlabeled*
`^<host>: ` lines and turning it on globally would have silently broken both.
8/8 tests pass, including the negative one: on unlabeled input the scraper must
stay silent rather than tag the SIGTERM victim.

Writeup:
[`known-bugs/polaris-failover-blind-rotation.md`](../guides/known-bugs/polaris-failover-blind-rotation.md).

### 6. Flex-attention MoE: two stacked bugs

Every flex-attention MoE config was dying on a missing BlockMask, and it took
two fixes. Core builds the mask in `_prepare_inputs` only `if positions is not
None`, and blendcorpus never yielded that key. Fix 1 emits per-document
positions (restarting at 0 after each EOD, because blendcorpus *packs*
documents and a plain arange would let attention cross document boundaries). I
unit-tested that against HF semantics on four cases before running it anywhere;
it passed, and the real run **failed identically**. Fix 2 was the actual bug:
`_document_positions` read the EOD id off `_bc_cfg`, blendcorpus's own config
object, which does not carry the field -- so `getattr(..., None)` silently
yielded None.

The mask fix then exposed an unrelated bug underneath: **MoE routing is not
recompute-stable under FullAC** (`Recomputed values ... 560 vs 559`). Three AC
arms on both flex configs: full fails, AC-off fails at 89-94% memory,
**selective passes 5/5** -- not luck, `SelectiveAC` keeps `aten.topk.default`
as MUST_SAVE precisely to hold expert assignments stable across recompute.

Also settled: the EP all-to-all abort is
`ur_die: urEventWait must not be called for an internal event` -- Intel's
Unified Runtime, **not** a torchtitan assertion. EP is not the trigger
(`moe_debugmodel_ep` runs 5/5). And **hybridep is closed WONTFIX**: `deep_ep`
is CUDA-only ("GB200 NVLink72 Systems", TMA-optimized, calls
`cudaStreamSynchronize`), so it is not a torch version floor as previously
recorded.

### 7. Two seats were loading complex weights as cos_sin

`CONFIG_SUFFIX` was one global `_real` across all five umbrella seats, but each
chain crossed the 2026-06-25 RoPE switch at a different step and `2b_v2_256`
never crossed it at all:

| seat | parent @ step | trained | was |
|---|---|---|---|
| t0 dolmino | 2b_v2_512 @46429 | `_real` | ok |
| t1 20b-512 | 20b_v2_512 @9000 | `_real` | ok |
| t2 20b-256 | 20b_v2_256 @10369 | `_real` | ok |
| t3 2b-512 constlr | 2b_v2_512 @21307 | **complex** | WRONG |
| t4 2b-256 constlr | 2b_v2_256 @9500 | **complex** | WRONG |

t3 is a 512N production seat resuming **in place** -- it only avoided
corrupting a live chain because it dies on `std::bad_alloc` first. Now a
per-seat field, guarded on UNSET rather than empty, because empty is a
meaningful value here (complex). A mis-flavored load succeeds; the only
symptom is high loss.

Consequence for the matched-pair eval at step 21,000: mean delta -0.0033 across
7 tasks, no meaningful separation -- but **boolq is confounded**, because the
fork trained under cos_sin from complex-derived weights and boolq is
calibration-sensitive. The clean version of that experiment needs a
correctly-flavored fork.

### 8. Tooling

- **MDS and `lr` are in the production dashboard.** MDS reads the committed CSV
  (154,391 rows, zero W&B calls); its tokens/step is confirmed bit-exact
  against W&B's own `consumed_train_tokens` (`154391*6144*8192 ==
  7,770,753,466,368`). `lr` rides in a separate `scan_history` pass -- folding
  it into `OLOG_KEYS` returns 0 rows for all 6 backfill runs and would have
  deleted 3,408 points from every other metric.
- **The combined eval chart was truncating the MDS flagship at 7.06T of its
  7.77T tokens.** The last 14k steps live in a sibling results dir
  (`agpt-2b-mds-7771T`) that no trajectory referenced. 28 points -> 36.
- **A whole class of path bug closed.** Plot scripts that computed the repo
  root by counting `parents[N]` render an *empty* figure when moved, which
  `refresh_all.sh` then auto-commits at exit 0; two charts had already lost
  data this way. Anchored to a marker-based walk-up, and the link checker now
  flags both depth-counted paths and pathlib chains built a segment at a time
  (`DOCS_BASE / "production" / ...`), which no string scan can see. The docs
  tree is reorganized by lifecycle (`live/` `reference/` `records/`
  `outbound/`) with the link check now **fatal** in `refresh_all.sh` and the
  dangling-reference backlog cleared 31 -> 0.

### 9. Standing items

- **The main Aurora clone is currently un-runnable for training.** Its HEAD
  imports `grain`, which is deliberately absent from the shipped venv (a stray
  install there vendors a `torch/` that shadows the conda one). Docs and charts
  are fine. The queued umbrella is unaffected -- it runs from pinned production
  clones, none of which has that import -- but pulling a production clone to
  HEAD would break it.
- **The 80th upstream sync: defer.** Grain is the *oldest* of the 35 commits,
  so every other one descends from it; no merge can take the mechanical import
  fixes without also taking Grain and fold-batch-dim. Splitting requires
  cherry-pick, i.e. carrying divergence. Trigger for revisiting: upstream
  deprecating `partial_dtensor`, or adopting the 2.14 nightly -- both in one
  revalidation window, not two.
- **Umbrella slot conversion is largely answered** (section 2): the named
  seat failures are fixed and three umbrellas in a row ran 97%, 100% and 100%
  of their allocation. What remains is the init `std::bad_alloc`, now the only
  unexplained seat killer -- a fresh 512N reproduction exists, and the fact
  that t1 ran fine at the same 522 nodes in the same job argues against pure
  rank count. Falsifiable next test: `qsub -v LAUNCH_STAGGER=180`.
- **Prefer 12 h umbrella asks over 24 h.** Both umbrellas that used ~all of
  their allocation asked for 12 h; the 24 h dispatches kept dying young. Worth
  making the default rather than a per-submission choice.

---

## 2026-08-10

> [!IMPORTANT]
> **Headline:** **MMLU is settled, and it is a data problem, not a training
> problem.** Two 7.771T-token MDS checkpoints that had never been evaluated
> (they sat in directories no sweep had searched) give a controlled test --
> identical architecture, optimizer, LR and token count, differing only in the
> final ~0.6T of data -- and **both score at chance on MMLU (0.2463, 0.2591)
> while one of them posts our best-ever ARC-Easy (0.7138) and ARC-C@25
> (0.4164)**. With the harness independently validated (it reproduces
> Llama-3.2-1B 0.3121 and Llama-3.1-8B 0.6530 on our exact path), a 1B public
> model clears chance where our most capable 2B does not: **the pretraining
> corpus does not contain what MMLU tests, and neither more tokens nor a
> different finishing mix fixes that.** The same comparison shows a narrow
> math/code finisher causes **catastrophic forgetting** (HellaSwag 0.587 ->
> 0.422) to buy gsm8k that is still ~0 -- independently reproducing the
> 07-28 anneal finding at 7.771T instead of 10B. On production: **2B-512 is at
> 94.3% of target** and both 20B chains are at step-8,300, carried by two full
> umbrella runs; but the umbrella is only converting **1-3 of 5 slots** into
> work, and an unresolved init `std::bad_alloc` is the main cause.

Covers the week since 2026-08-03. The headline is an **eval/data** result
rather than a training one. Production ran entirely on the ~2,098N umbrella
(two completed runs plus one in flight), which exposed how much of that
allocation is being wasted; a new [dispatch
log](../production/dispatch-log.md) now tracks every job against a production
chain, including per-slot umbrella outcomes that were previously invisible.

### 1. MMLU: settled by controlled experiment

Chased to a conclusion this window. MMLU never leaves the 4-way chance floor on
any AuroraGPT checkpoint:

| model | tokens | best commonsense | mmlu |
|---|---|---|---|
| 20B-256 | 0.42T | -- | 0.2599 |
| 2B-256 **COMPLETE** | 4.674T | hellaswag 0.561 | 0.2437 |
| MDS dolmino | 7.06T | arc_c@25 0.3968 | 0.2413 |
| **MDS stage3-mix** | **7.771T** | **arc_e 0.7138** | **0.2463** |
| **MDS math/code** | **7.771T** | -- | **0.2591** |

Eliminated in order: **tokens** (a completed 4.674T run finished at chance),
**scale** (7.771T with our best commonsense is still 0.2463), **tokenizer**
(gemma assets against gemma-tokenized data; the 256128-vs-256000 vocab gap is
alignment padding), and **the harness** -- job 8736838 ran three cached public
models through the identical `simple_evaluate(num_fewshot=5, device="xpu:0")`
path and reproduced their published numbers.

**Implication for the program:** MMLU-style performance needs academic
multiple-choice content *deliberately added* to pretraining. This is a
data-acquisition decision and belongs in the data-strategy discussion, not the
training-config one.

### 2. The finishing mix: a controlled forgetting result

The two 7.771T arms differ only in their last ~0.6T of data:

| metric | stage3-mix | stage3 (nvidia-math1-code2) |
|---|---|---|
| arc_challenge@25 | **0.4164** | 0.3703 |
| hellaswag | **0.5874** | 0.4215 |
| arc_easy | **0.7138** | 0.6216 |
| gsm8k | 0.0167 | **0.0303** |
| mmlu | 0.2463 | 0.2591 |

The narrow math/code finisher trades ~16 points of HellaSwag for a gsm8k gain
that is still effectively zero. This is the **same effect the 07-28 anneal A/B
found** when pure edu-web forgot math -- now reproduced at 7.771T on a
different corpus, which makes "keep the finishing mix broad" a much more solid
recommendation than it was a week ago. A step ladder across both arms
(8747310) is running to establish *when* the forgetting happens.

### 3. Production -- 2B-512 at 94.3%, both 20B chains at 8,300

| chain | 08-03 | now | delta | loss | tokens |
|---|---|---|---|---|---|
| **2B 512N** | 41,300 | **43,800** | +2,500 | 2.69 | **4.41T (94.3%)** |
| **20B 256N** | 7,600 | **8,300** | +700 | 2.386 | 417.8B (8.9%) |
| **20B 512N** | 6,850 | **8,300** | +1,450 | 2.470 | 835.5B (17.9%) |

20B-512 was the mover (+1,450), and the two chains have converged to the same
step from opposite directions. 2B-512 is ~500 steps from its 4.674T target --
worth deciding now what happens when it lands.

### 4. The umbrella is wasting most of its allocation

Two umbrellas completed (8714502 8h01m, 8714503 a full 24h) and 8744245 is in
flight. Productive slots per run: **3/5, 3/5, 1/5**.

| cause | slots | status |
|---|---|---|
| `std::bad_alloc` at init | 6 across 3 runs | **OPEN** -- [known-bug](../guides/known-bugs/umbrella-bad-alloc-init.md) |
| ckpt "latest" resolving to a renamed partial save | 1 | fixed |
| pre-refactor flat attention keys | 1 | shim written + tested; clone delivery unsolved |
| ImportError | 2 | self-inflicted, reverted |

The `bad_alloc` lands in `set_determinism`-broadcast and CCL KVS bootstrap --
both known single-job crash sites at 12,288 and 6,144 ranks. The umbrella puts
**24,576 ranks** into bootstrap inside 80 seconds. That is a plausible cause but
**not proven**: the same config gave three different outcomes. A falsifiable
test (`LAUNCH_STAGGER=180`, ~1% of a 24h job) is the next step.

Two reporting problems worth fixing regardless: the umbrella banner reports
`failed: N/5` on **exit code**, so a trainer that ran productively for hours and
was then SIGTERM'd is indistinguishable from one that never started; and
**three different failure modes all print `FAILOVER STOP: walltime`**, including
one that died 29 minutes into a 24-hour job.

### 5. Smaller items

- **Eval integrity:** `arc_challenge` was being scored at both 0-shot and
  25-shot into one JSON key, the later phase silently overwriting the earlier.
  A reported ARC-C "decline" was retracted as an artifact of this. Results are
  now shot-namespaced (`<task>@<N>shot`); the fix immediately exposed a
  consistent ~7-9pp gap between the two on both 20B chains.
- **Doc-refresh integrity:** four separate silent failures in `refresh_all.sh`,
  each reporting success while skipping work -- stale W&B run-ids (loss frozen
  at a July value), a missing field anchor, five plotters hardcoding a Sunspot
  path (three of which exited 0 having plotted nothing), and unfixable date
  markers.
- **frameworks RC4 fixes the TP=4 SDPA-backward compile assert** -- the
  ".venv for compiled TP=4" workaround is obsolete, and a control run shows RC4
  is performance-neutral.
- **DAOS:** first contact submitted (8747000). The client, module, ALCF helper
  scripts and example jobs are all already installed; the blocker is that
  `daos pool list` cannot run on a login node, so **whether an AuroraGPT pool
  exists is itself an open question** pending that job. Queue access is
  group-gated -- only `alcf_daos_cn` admits us, via `aurora_daos_test`.
- Upstream synced (74th + 75th; the 75th inherits a real MoE gradient fix).

## 2026-08-03

> [!IMPORTANT]
> **Headline:** both 20B production chains advanced (256N step 6,000 -> 7,600;
> 512N 6,100 -> 6,850) and the ~2k-node 5-chain umbrella is staged to run Tue;
> SFT on the 2b-mds stage-3 base landed a clear verdict: **teaching CoT in two
> separate SFT stages (general math -> then GSM8K chain-of-thought) beats doing
> it in one combined SFT run** -- the two-stage "B2" model scores 0.205 on
> GSM8K-CoT while every single-stage rebuild lands at 0.02-0.065, so the
> *sequencing* matters more than the data mix
> ([details](../production/sft/agpt/2b-mds/b4-finish-and-reweight/README.md));
> and the 2B
> continued-pretrain data-mix experiment closed with its own (75/25 owm/edu is
> the sweet spot on val-loss, but downstream-neutral at 10B tokens);
> and on 80B, **no change to the July root-cause** -- the bf16
> activation-overflow diagnosis and the confirmed-stable TP=4/LBS=1/bf16/GAS
> corner both still stand; this window only adds a standing constraint (**run
> all 80B experiments at >=4N**; 2N is below the memory floor, so 2N failures
> are artifacts) after a self-inflicted 2N detour, and re-confirms 80B trains
> clean at 4N/TP=4 (70.25% peak memory)

Covers the ~1 week since 2026-07-27. **Production pre-training is the headline
and leads below** (both 20B chains advanced; the 2,098N 5-chain umbrella is built
and queued). Then the standing **80B** instability status, and the research
fronts: the **anneal + data-mix** experiment ran to a full verdict (an actionable
recipe for the flagship stage-2 continued-pretrain), and **SFT on the 2b-mds
stage-3 base** produced the clearest post-training result we have (two-stage
structure is the lever). Also: commonsense eval complete to tip + modern block
backfilling, upstream synced (72nd + 73rd), RC-venv `libpti` import bug fixed,
science-corpus Wave 3 built + smoke-passed.

### 1. Production pre-training -- both 20B chains advanced, ~2k-node umbrella staged

The flagship v2 chains kept moving this window despite persistent `at_queue`
starvation, and the multi-chain umbrella (one PBS job driving all live chains)
is built + smoke-passed + queued at >2k nodes.

| chain | window start (07-27) | now (08-03) | delta | loss | tokens | MFU |
|---|---|---|---|---|---|---|
| **20B 256N** | step 6,000 | **step 7,600** | +1,600 | 2.467 | ~382B (8.2%) | ~22% |
| **20B 512N** | step 6,100 | **step 6,850** | +750 | 2.248 | ~685B (14.7%) | ~19% |
| **2B 256N** | COMPLETE (4.674T) | unchanged | -- | 2.652 | 100% | -- |

- **20B 256N is the mover:** +1,600 steps (persisted head step-7,600, loss
  2.467, 22% MFU / 442 tps-per-gpu / 65.8 TFLOP/s). Kept alive across the window
  by a 260N `prod` resume (`8698754`, walltime-finished clean at step-7,600 after
  12h02m) plus a 16N capacity bridge earlier; a fresh 260N continuation
  (`8730438`) is queued to carry it to the umbrella handoff.
- **20B 512N** advanced +750 steps to step-6,850 (loss 2.248, 19% MFU); the
  current persisted head is step-6,800. Its constant-LR individual (`8687863`) is
  held for a 512N slot.
- **Umbrella job (`8714502`): 2,098 nodes, 24h walltime, 5 chains in one PBS
  allocation** via `ezpz launch --auto-retry` -- {2B-512, 20B-512, 20B-256,
  2B-512-const-LR, 2B-256-const-LR (fork @ step-9,500)}. Smoke-validated at 15N
  (`8714337`), submitted to `large`, currently Q with PBS estimated start
  **Tue Aug 4 ~15:20** (node scarcity, not a fault); `afterany` continuation
  `8714503` chained. This is the first umbrella slotted to actually run -- prior
  2,098N attempts were terminated while queued (walltime bump to 24h, ghost
  cleanup). A collision guard is armed to retire the running individual chains
  the instant the umbrella seats, since they share checkpoint dirs.
- **No corruption, no collisions** this window; the earlier bridge/umbrella
  shared-ckpt-dir hazard was cleaned up (corrupt 256 step-6,200/6,300 + poisoned
  2B-const step-9,250/9,260 quarantined via `backup`).
- **80B: still no production job** (see item 2); the at-scale corner is unsolved.

### 2. 80B: state of the long-running instability (nothing here supersedes the July root-cause)

Nothing this window changed the 80B diagnosis. Restating it so the status is not
mistaken for an open question -- **the 80B NaN is root-caused and there IS a
confirmed-stable corner**; what is missing is a fix that survives production
scale, not a diagnosis.

**Wall 1 -- bf16 forward-activation overflow (root-caused 2026-07-14).** NOT an
optimizer bug: SophiaG (512N, step-14) and **mano** (62N/dp~186, step-17) NaN
with the *identical* signature (grad_norm dead-flat ~6.0, then sudden inf/nan, no
runup), and mano has no Hessian term -> optimizer-independent. Ruled out in code:
loss softmax (CE upcasts to fp32), grad reduction (FSDP `reduce_dtype` fp32,
loss dp-invariant). Mechanism: the 84-layer pre-norm residual stream accumulates
in bf16 and, at 80B's width x depth (dim 9216 x 84L x ffn 25600), reaches the
precision regime 2B/20B never hit. **Smoking gun:** the fp32-activations run
(job `8537349`) trains clean and reveals TRUE grad_norms of **21K-79K** that bf16
masks down to ~5-7. dp-dependence is indirect: larger dp -> larger effective GBS
-> weights reach the overflow state sooner (LR / seed / master-dtype / clip all
proven non-causal in the 7-job factorial).

**The two triggers, and the corner that avoids them.** The NaN tracks **LBS>1**
and **large dp_degree** (= NGPUS/TP), not raw GBS. Keeping LBS=1 and holding
dp_degree down (TP=4 halves it: 744/4=186 vs 744/2=372) stays in the safe regime
*in pure bf16*. **CONFIRMED STABLE 4/4** (jobs `12469494`/`509`/`510`/`511`,
20-30 steps each, 0 NaN, three landing at identical loss 9.69-9.70) -->
**production recommendation: TP=4, LBS=1, bf16, batch via GAS** -- cheaper than
fp32-activations (~3-5x) and than `--debug.deterministic` (~50%, and it does NOT
scale past n=32: job `8540102` NaN'd at n=64). Validated only to ~62N, so the
open question is whether this corner holds at production scale, not whether 80B
can train.

**Attempted fixes, ranked by what the evidence supports:**
1. `--training.mixed-precision-param=float32` @ TP=4 -- the one config with
   confirmed-clean training (`8537349`), ~3-5x slower. The guaranteed unblock.
2. **fp32 residual stream** (the Llama3-405B remedy): per-block prototype trains
   clean at 4N but **still NaNs at dp=192** (job `8671243`, step 19); full-depth
   also NaNs (`8673658`, ~step 37). Necessary, not sufficient -- which narrows
   the overflow to a **bf16 sublayer GEMM** (attention QK^T scores or the FFN
   SwiGLU intermediate) rather than the residual add.
3. **Score-bounding (softcap / QK-Norm) -- BOTH now blocked on this stack.**
   Softcap hard-codes `torch.compile(flex_attention)`, which
   `--compile.no-enable` cannot switch off and which is broken/eager on XPU.
   **QK-Norm is now also blocked, and this is new (2026-08-03):** `agpt_80b_qknorm`
   crashes in BACKWARD with `RuntimeError: tensor does not have a device`, and
   that is now established on a VALID baseline -- job `12472459` at **4N/TP=4**,
   the exact config where plain `agpt_80b` trains 10/10 clean (`12472452`). So it
   is a real qk_norm TP>1 backward bug, not the 2N memory artifact I first
   mistook it for. The `LocalShardRMSNorm` fix (`77a0009f3`, local-shard norm,
   review-correct on grad placements) **does not fix it** -- that verdict was
   2N-invalid before and is now validly established at 4N. **Net: the entire
   score-bounding branch of the fix ladder is currently unavailable**, which
   leaves fp32-params (item 1) as the only working lever and promotes item 4.
4. **Targeted fp32 on the suspect sublayer (the main untried lever).** The
   fp32-residual ladder already localized the overflow to a bf16 sublayer GEMM
   -- attention QK^T scores or the FFN SwiGLU intermediate. With score-bounding
   blocked, the remaining cheap-ish option is autocasting just that one site to
   fp32 (far less costly than whole-model fp32-params). Prerequisite: decide
   WHICH of the two, which is what the per-op numerics capture at dp=192 was
   for -- it is wired but paused (DebugMode is broken on torch 2.13-dev; a
   lightweight forward-hook amax logger would substitute).
5. Operational guard in place: `--nan-abort-consecutive=5` (the 512N NaN burned
   ~6,100 node-h before this existed).

*(Retiring "Wall 2": the intermittent `set_determinism` init OOM fires
unpredictably at 512N+ but 512N production survives it routinely via resubmit
(`8466848` crashed; `8463628` before it and `8479579` right after both succeeded
at the same scale/script). It is an operational nuisance to harden with
retry-on-init-OOM, not a scaling wall, and it does not belong beside Wall 1.
Two related corrections while removing it: the 256N `NotPresent` event
(`8505222`) was a **bad-node cascade** -- every spare the failover wrapper drew
was also bad, 3 of 6 spatially clustered -- not a dp=768 limit, so 256N is not
proven broken; and **80B at 1024N has never actually run** (`8574386` never left
`Not enough free nodes available`).)*

**Practical ceiling today: ~62N, and Wall 1 is the binding constraint -- not
Wall 2.** The stable corner is confirmed 4/4 clean only to dp~186 (~62N at TP=4);
dp=372 NaNs (`12469492`). Wall 1's true boundary is somewhere in **(186, 372]**
and has never been bracketed -- that is the number that decides how far 80B can
go. Wall 2, by contrast, is an intermittent init OOM that 512N production already
survives routinely (resubmit clears it), so it is an operational nuisance at
1024N, not a gate.

For 1024N specifically the hard problem is numerics + batch geometry, not init:
at 1024N/TP=4, dp = 12,288/4 = **3,072** -- ~16x past last-known-good and ~8x
past known-NaN. And with LBS=1 that is already **GBS >= 3,072 before any GAS**,
so there is almost no headroom to tune the batch DOWN if it proves unstable
(GBS is normally held ~6144 via GAS). 512N (dp=1536) leaves real room. So the
open question for large-N 80B is "where does the stable corner actually break,
and does the fix cost throughput (fp32-params) or not (score-bounding)" -- with
1024N plausibly the wrong shape regardless.

**This window's contribution: a standing constraint, plus a self-inflicted
detour.** CONSTRAINT: **run all 80B experiments at >=4N** -- 80B peaks 88.94% at
4N/TP=2, so 2N is below the memory floor and 2N failures are uninterpretable.
I violated that this week and spent an implement->review->smoke cycle chasing a
"qk_norm TP=4 DTensor bug" that was 2N OOM: `LocalShardRMSNorm` (`77a0009f3`,
review-correct) "failed" at 2N, plain 80B "failed" at 2N differently
(`GPU NotPresent` at the step-1->2 optimizer allocation, 84% peak), and a 2N TP=2
control OOM'd outright. Re-run at 4N/TP=4 (job `12472452`): **10/10 clean, loss
12.98 -> 11.30, memory plateaus at 70.25%** -- TP=4 is the roomiest corner
(70.25% vs 88.94% at TP=2), consistent with the long-standing TP=4 recommendation
above. Net: **no new 80B bug; the 2N results were artifacts and are void**,
including the "qk_norm fix failed" verdict (retesting at 4N, job `12472459`).
- **Process lesson:** run the cheap discriminating experiment (plain-vs-feature,
  TP=2-vs-TP=4) **at a resourcing where the model fits**, and check peak memory /
  the boring OOM explanation, BEFORE building any fix. Two workflow "root causes"
  this window were plausible-but-unverified hypotheses; the code review was sound
  but aimed at a target chosen from invalid data.
- **Where 80B stands:** `LocalShardRMSNorm` is committed + review-correct but
  UNVALIDATED (parked until a memory-clean TP=4 baseline exists). The real open
  question is whether 80B trains at TP=4 with adequate nodes (4N+) at all -- and
  separately, TP=2 is memory-good but NaNs at production GBS (the original reason
  TP=4 was wanted). 80B-at-2000N (dp~6000) remains the hard, unsolved corner.

### 3. Data-mix continued-pretrain experiment -- CLOSED, 75/25 is the recipe

The stage-2 continued-pretrain data question (per the data-strategy memo) is
answered. All arms fork the MDS base at constant LR 2e-6, 10B tokens, differing
ONLY in the data mix; scored on held-out FineMath (math generalization) +
wikitext (anti-forgetting), both DISJOINT from every training arm.

| arm | FineMath (math) | wikitext (general) |
|---|---|---|
| owm-100 (control) | **1.8039** | 2.6828 |
| **owm75 / edu25 (WINNER)** | 1.8089 | 2.6597 |
| owm50 / edu50 | 1.8155 | **2.6519** |
| edu-100 | 2.1122 | 2.6585 |

- **75/25 owm/edu is the sweet spot** for a math-focused continued-pretrain: it
  holds math at owm-level (FineMath +0.005 = noise) while capturing ~all of the
  general-ability gain (wikitext 2.6597 vs edu's 2.6585). The marginal trade has
  a clean knee -- owm->75/25 is ~4.6:1 favorable, 75/25->50/50 flips to ~1:1.
  **No 90/10 Wave 3 needed** (75/25's math cost is already noise).
- edu-100 confirms the failure mode: swapping math-web for edu-web forgets math
  by +0.308 nats (~22x the anneal effect) for a tiny general gain.
- **The 50/50 confirmatory arm took four attempts to land** (`12472037` ->
  `12472139` -> `12472163` -> `12472175`, eval `12472203`), and the failures were
  all infrastructure, not science: a transient `ezpz_setup` failure that left
  torch un-importable (which surfaced as a *misleading* "data source did not
  resolve" preflight abort, since every `import datasets` check then failed
  too), then two crashes in `dcp_save` at step-100 when the tegu **project quota**
  hit its hard cap (11T used / 10T soft / 11T hard -- raw disk had 1.1P free, so
  `df` looked fine and only `lfs quota` showed it). Cleared when the quota was
  raised to 20T soft / 22T hard. Hardened `mix_ab.sh` accordingly: retry
  `ezpz_setup` once, then hard-fail loudly with the real torch traceback instead
  of cascading into the confusing data-source message.
- **Important caveat -- the val-loss verdict does NOT transfer to downstream
  accuracy at this scale.** Ran a full lm-eval sweep over all three arms
  (jobs `12472403`/`12472407`, 1N; gsm8k + mmlu 5-shot, hellaswag/arc-e/arc-c/
  winogrande/piqa/openbookqa 0-shot), scoring the pre-converted HF checkpoints:

  | task | owm-100 | owm75/edu25 | edu-100 |
  |---|---|---|---|
  | gsm8k | 0.026 | **0.033** | 0.026 |
  | mmlu | 0.248 | 0.239 | 0.248 |
  | mmlu_stem | 0.221 | 0.225 | **0.234** |
  | hellaswag | 0.569 | 0.571 | **0.574** |
  | arc_easy | 0.638 | 0.643 | **0.662** |
  | arc_challenge | **0.370** | 0.358 | 0.363 |
  | winogrande | 0.576 | **0.580** | 0.572 |
  | piqa | 0.739 | 0.740 | 0.740 |
  | openbookqa | 0.360 | 0.374 | **0.386** |

  The three arms are **downstream-indistinguishable** -- every delta is within
  noise at 2B / 10B tokens, and the faint trend actually runs *against* the
  val-loss ordering (edu-100 edges ahead on arc_easy, openbookqa, mmlu_stem,
  hellaswag; 75/25 leads only gsm8k, by 0.007 = 2-3 questions). Takeaway: at 10B
  tokens **val-loss NLL is the sensitive instrument and downstream benchmarks
  are not** -- so **75/25 is a val-loss win that is downstream-neutral**; do not
  oversell it as a downstream win. Enabling work: there was no lm_eval anywhere
  on Sunspot (the existing recipe was Aurora-only), so a `venvs/sunspot-lm-eval`
  was built on the frameworks module -- torch stayed the XPU build (verified
  `version.cuda=None`), transformers 4.50.1 (the lm-eval-compatible version).
- Also settled earlier in this window: the **anneal A/B** (WSD LR-decay vs flat
  constant-LR) showed **flat >= wsd on both MDS and olmo bases** -- i.e. the
  LR-schedule is NOT the lever, DATA is. That result is what motivated the
  data-mix experiment.
- Report: [`20260728-2b-mds-anneal-and-datamix`](../experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md).

### 4. SFT on the 2b-mds stage-3 base -- the live post-training thread

Post-training work runs on **`agpt/2b-mds` = the MDS stage-3 base
(`global_step138650`)**, and this is where the useful results are. (The earlier
CPT mixing-ratio sweep -- dolmino-100 / olmo50-dolmino50 -- is largely
superseded: it showed loss improving while downstream eval DEGRADED, and the
data-mix experiment in item 3 answers the "what data for stage 2" question more
directly. Keeping the gentle-LR arms as reference, not as an active front.)

Status of the recipes on this base:

- **The CoT ladder's verdict: HOW you sequence the SFT matters more than what
  data you put in it.** The question was how to teach the model to show its
  reasoning (emit `<think>...</think><answer>` and get the answer right). Two
  approaches were compared on a 200-problem GSM8K CoT eval (fp32 vLLM, identical
  harness):
  - **Two-stage ("B2") -- the winner, 0.205 cot_accuracy / 0.985 format.** Train
    on general math instruction data (tulu-math) FIRST, then do a *second,
    separate* SFT pass on GSM8K chain-of-thought data (gsm8k-r1cot). Each stage
    teaches one thing.
  - **Single-stage rebuilds -- all lost, badly.** Putting everything in one
    combined SFT run: B3 (broad mix @8192) **0.05**, hurt by long-CoT dilution;
    B4a (adding a short gsm8k-r1cot "finish" on top of the B3 base) **0.02**,
    i.e. *worse* -- B3's verbose bias is already baked in and a light finish
    just destabilizes the output envelope (gen_len blew up 601 -> ~1400-2000,
    format collapsed to 0.26); B4b (reweight + length-filter @4096) **0.065**,
    which fixed the run-on symptom but not the accuracy.

  So the actionable rule is **use two separate stages, and do not try to
  rehabilitate a base that was already trained verbose** -- no amount of
  reweighting or finishing recovered B2's number. Jobs B4a `12471671`, B4b
  `12471672`; full results table:
  [b4-finish-and-reweight](../production/sft/agpt/2b-mds/b4-finish-and-reweight/README.md)
  (design + plan for the earlier stages:
  [b3-instruct-cot-mix](../production/sft/agpt/2b-mds/b3-instruct-cot-mix/design.md)).
- **`tulu_math_uc_mix` (3 epochs, 32N, GBS=6144): complete**, final loss 0.77,
  4.5B tokens -> `checkpoint-729-hf`. This is the deliverable feeding GRPO.
  [trajectory](../production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md)
- **`tulu_math_uc_mix_full` (the 12x-tokens FULL mix, ~54B): complete at 8N but
  catastrophically forgot** at 1 epoch (train loss 0.357 while HellaSwag
  0.59 -> 0.27) -- **the deliverable is checkpoint-900**, and the lesson is a
  guardrail: cap full-mix SFT at O(1000) steps or drop LR. More tokens did NOT
  beat the small metamathqa SFT. It runs at 8N only because 32N hits the
  384-rank GPU page fault (bisect: 8N clean / 12N fault).
  [trajectory](../production/sft/agpt/2b-mds/tulu_math_uc_mix_full/README.md) ·
  [evals](../production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md)
- Cross-checks with item 3: the CoT verdict ("accuracy lives in cold-start SFT,
  not RL, at 2B") and the data-mix verdict ("75/25 owm/edu, but
  downstream-neutral at 10B") point the same direction -- **the lever for 2B
  quality is the base and the SFT structure, not more RL and not the LR
  schedule.**

See: [SFT index](../production/sft/README.md) ·
[B4 results](../production/sft/agpt/2b-mds/b4-finish-and-reweight/README.md) ·
[full-mix SFT evals](../production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md).

### 5. Evaluation -- commonsense complete to tip; modern block backfilling

- **Commonsense-7 ladder is complete to each chain's live tip:** 256N through
  step-6,800, 512N through step-6,500, all fresh this window. Headline
  accuracies at the tips (~610-680B tokens): 256N step-6,800 = arc_e 0.662 /
  arc_c(n) 0.348 / hellaswag(n) 0.597 / winogrande 0.574; 512N step-6,500 =
  arc_e 0.677 / arc_c(n) 0.354 / hellaswag(n) 0.609 / winogrande 0.579. Both far
  above v1's flat ~0.27 arc baseline; 512N edges 256N on shared metrics.
- **Modern block (MMLU-57 + gsm8k) is backfilling now.** The first tail pass had
  the modern half die on the old 12h walltime cap mid-MMLU; resubmitted as two
  `capacity`-queue jobs at **48h** (`8729921` 256N running, `8731413` 512N
  running) so the slow ~56k-request/step MMLU pass can't be walltime-killed. Fill
  targets: 256N modern on steps 5,900-6,800, 512N modern on 6,200-6,500 (+gsm8k
  on each tip). Content-aware skip-guard merges into existing `results.json` and
  reuses cached HF conversions.
- **HellaSwag plateau holds:** peaked ~0.63, now oscillating 0.60-0.63 -- as
  before, not yet climbing out at this token count.

### 6. Smaller items

- **Pipeline parallelism now works in the ezpz trainer (new capability).** A
  first-ever ezpz PP run died at step 0 on `assert isinstance(input_dict, list)`:
  `ezpz/trainer.py.train_step` had **no `pp_enabled` branch at all** -- it
  flat-looped microbatches for gradient accumulation and passed one dict per
  call, while upstream's contract hands the WHOLE microbatch list to
  `forward_backward_step` so the pipeline schedule can drive the stages. This
  was a **pre-existing gap, not a regression** (no `pipeline_parallel_degree>1`
  anywhere in `experiments/ezpz`, so it had never been exercised). Fixed by
  mirroring the base Trainer: set `num_pipeline_parallel_microbatches` in
  `__init__` (it is 1 when PP is off) and nest the PP-microbatch loop inside the
  existing GAS loop, passing the group as a list under PP and unwrapping to a
  single dict otherwise. **The non-PP regression arm passes 20/20 steps** (loss
  12.87 -> 6.87), confirming the change is a no-op for every production job.
  PP=2 itself now reaches torch's own pipeline schedule and fails there on a
  microbatch-count mismatch (`Expecting 2 arg_mbs but got 1`) -- one layer
  deeper, still being localized (probe job `12472464`).
- **Upstream synced twice (72nd `e5841d611`, 2 commits; 73rd `23b4000dd`, 11
  commits).** 72nd: replayed the float8 `filter_fqns` fix (#4008) onto
  `ezpz/moe` -- our 671B float8 config filtered on `output` (old head name) not
  `lm_head`, silently fp8-quantizing the LM head; now fixed (float8 MoE path
  only). #4012 (FA4 Blackwell) is CUDA-gated, XPU-inert. **73rd was NOT inert:**
  one conflict (`experiments/torchft/trainer.py`, complementary dataloader
  kwargs -- kept both sides) and one required replay -- #3856 "Always Pre-Split
  Microbatches for PP" changed the dataloader to serve microbatches under PP, so
  `ezpz/trainer.py` needed the same `pipeline_parallel_microbatch_size` logic.
  No replay needed for #3558 mxfp8 (SM100 + CUDA + compile only -> inapplicable
  on XPU; adds an opt-in config fn), kimi_k2_7, or the 8 CI-only commits.
- **RC venv (`2026.1.0-rc0`, torch 2.14) import failure fixed:** the masked
  "Cannot import config_registry" was `libpti_view.so.0` missing (needs
  `module load pti-gpu`); permanently fixed by symlinking the system-module lib
  into `torch/lib` (found via `$ORIGIN` RUNPATH on every rank, no env needed).
- **Science-corpus Wave 3 built + smoke-passed:** `owm_cosmo_7525` (75%
  open-web-math / 25% cosmopedia-science) 2N smoke trained clean (loss
  4.02->3.42); the nemotron-CC-math arm + peS2o science-judge holdout are staged.
  32N prod not yet launched. This is the science-dense variant of the 75/25
  recipe (swap generic edu for science sources).
- **Ops drags this window:** persistent Aurora/Sunspot `at_queue` starvation +
  intermittent SSH/API outages; a transient tegu **project-quota** exhaustion
  (11T/10T) crashed a blend run mid-checkpoint (since raised to 20T soft / 22T
  hard); the mix launcher hardened to retry venv setup + hard-fail loud on a
  broken env instead of a misleading "data source did not resolve".

### Top asks / open decisions

1. **80B -- scale the known-stable corner, or buy stability with throughput?**
   The corner (**TP=4 / LBS=1 / bf16 / batch via GAS**) is confirmed 4/4 clean
   but only validated to ~62N (dp~186). Two paths: (a) push that corner up the
   dp ladder and find where it breaks, or (b) start the guaranteed-clean
   fp32-mixed-precision-param TP=4 run now and accept ~3-5x slower. No 80B job
   is training today, so this is the decision that unblocks 80B.
2. **QK-Norm: keep debugging the TP>1 backward, or drop score-bounding?**
   ANSWERED at 4N and the answer is bad: `agpt_80b_qknorm` crashes in backward
   (`tensor does not have a device`) at 4N/TP=4 where plain 80B is 10/10 clean
   (`12472459` vs `12472452`), so it is a real bug and `LocalShardRMSNorm` does
   not fix it. With softcap also disqualified on XPU, **score-bounding is
   entirely blocked**. Decision needed: invest in a proper DTensor-backward
   debug of qk_norm at TP>1 (unbounded -- prior root-cause attempts were wrong
   twice), or drop that branch and pursue targeted fp32 (ask 3) / fp32-params?
3. **Localize the overflow site so a targeted fp32 fix is possible.** With
   score-bounding blocked (softcap compile-coupled on XPU; QK-Norm now
   confirmed-broken in TP>1 backward at 4N), the only lever short of
   whole-model fp32-params is autocasting the single offending sublayer.
   That needs the per-op amax capture at dp=192 revived (DebugMode is broken on
   torch 2.13-dev -> use a forward-hook amax logger) to say whether it is the
   attention scores or the FFN SwiGLU intermediate. Small, and it unblocks the
   cheapest real fix.
4. **Bracket Wall 1's real boundary before proposing any large-N 80B run.** The
   stable corner is validated to dp~186 and NaNs at dp=372; the gap has never
   been tested. Run the corner at ~64N -> 96N -> 128N to find the actual break
   point. That turns "~62N is the ceiling" into a measured number and tells us
   whether large-N 80B needs fp32-params (confirmed clean, ~3-5x slower) or a
   working score-bounding fix. Proposed sequencing: Wall 2 on 2B (cheap, hard
   gate) -> Wall 1 bracket -> only then decide 512N vs 1024N.
5. **2B stage-2 recipe:** adopt **75/25 owm/edu** as the continued-pretrain data
   mix (val-loss-validated, downstream-neutral at 10B), and decide whether to
   launch the science-dense Wave 3 (cosmopedia / nemotron-math) 32N to test
   whether science sources beat generic edu on a science judge.

---

## 2026-07-27

### Headline: 80B NaN re-root-caused (bf16, not the optimizer), the CoT-teaching front ran to a clear verdict (SFT is the accuracy lever, not RL), full-mix SFT deliverable is checkpoint-900, and Aurora queue starvation + a 2026-07-27 outage are the main drags on production throughput

Shortlist of the top items over the ~2 weeks to 2026-07-27; the detailed
write-up is the [2026-07-20 entry below](#2026-07-20). **Nothing is on fire; the
main story is queue starvation, not broken code.**

### 1. Biggest single result -- 80B NaN re-diagnosed (changes the plan)

The 80B production NaN is a **bf16 residual-stream activation overflow, NOT an
optimizer bug** (the old SophiaG-vs-mano debate is moot -- both NaN identically,
mano has no Hessian term). The fp32-activations run trains clean and exposes
true grad_norms of 21K-79K that bf16 was masking to ~5-7. **Only confirmed-clean
config is fp32 mixed-precision-param at TP=4 (~3-5x slower); no 80B job is
queued pending a direction call.** A per-block fp32-residual prototype was built
but still NaNs at dp=192 -- necessary, not sufficient. Guard added:
`--nan-abort-consecutive=5` (the last 512N NaN wasted ~6,100 node-h). This is
**Ask #1 below** and the top open decision.

### 2. CoT-teaching front -- ran end-to-end to a verdict

The chain-of-thought teaching effort (opened 07-20) is now **Stages 0-2
complete**, and it produced a clean, actionable finding:

- **Cold-start CoT-SFT is the accuracy lever; GRPO is not, at 2B.** Two-stage
  SFT (B2: tulu-math -> gsm8k-r1cot) reaches GSM8K **~0.205**, beating every
  single-stage rebuild. Gated GRPO on that base is **drift-proof** (format
  perfected 0.985 -> 1.0, no reward-hacking) but **accuracy stays flat**
  (0.205 -> 0.215 = noise) -- at ~20% GSM8K the correct-rollout density is too
  thin for RL to bite. **Takeaway: invest in the cold-start SFT / a stronger or
  math-heavier base, not more RL, to move 2B accuracy.**
- Enabling infra along the way: the reward-ceiling break (**+168%** from a
  componentized reward vs a flat ~0.25 wall) and Monarch+TorchStore+vLLM
  GRPO+LoRA vendored in-tree with **zero edits to core/experiments-rl**.

### 3. Full-mix SFT -- finished, but the deliverable is checkpoint-900

The 12x-more-tokens full-mix SFT **catastrophically forgot** at 1 epoch
(step-8672: train loss 0.357 but HellaSwag 0.59 -> 0.27). **The deliverable is
checkpoint-900** (base-LM retained, IFEval prompt-strict 0.253). Root cause: LR
2e-5 held above 1e-5 through step ~4350. **Lesson (now a guardrail ask): cap
full-mix SFT at O(1000) steps or drop LR.** More tokens did NOT beat the tiny
metamathqa-729 SFT.

### 4. Production pre-training -- steady, queue-limited

- **2B 256N: COMPLETE** (4.674T tokens, 100%, loss 2.652) -- unchanged; the base
  for CPT/SFT. Final-ckpt eval still blocked on PM.
- **20B 512N: step 6,100** (~614.0B, 13.1%, loss ~2.44); **20B 256N: step 6,000**
  (~302.0B, 6.5%). Both advancing only via **16N capacity-queue bridges** --
  the 256N/512N prod jobs have sat queue-starved for days (genuine node scarcity
  + daily reservations), so a low-contention capacity trickle is what keeps them
  moving.
- **Aurora outage 2026-07-27** killed the in-flight eval + a briefly-running
  512N prod resume (`8696040`, CCL crash) with scheduler code -29. **No
  checkpoints corrupted, no ckpt-dir collisions**; jobs resubmitted, chains
  intact.
- **80B: still blocked** (item 1); no job queued.

### 5. Evaluation -- suite modernized, peer numbers still pending

- New eval-strategy review (07-17): our 7-task commonsense suite is a training
  thermometer but "nearly useless vs modern peers" -- we had **no MMLU and no
  GSM8K**. Both (+ ARC-Challenge 25-shot) are now wired and **backfilling** the
  20B tails; **no AuroraGPT MMLU/GSM8K numbers have landed in the docs yet** (the
  07-27 outage killed the modern-pass/gsm8k half of the backfill mid-run;
  resubmitted). **OLMo-2 (7B/13B)** is the named single peer.
- 20B "no plateau" no longer holds: HellaSwag peaked **0.6339 @ step-4,400**,
  now oscillating 0.60-0.63.

### 6. Charts / docs -- current

Production dashboard, per-chain READMEs, and the all-production overlay are
refreshed to disk truth (20B-512 6,100 / 20B-256 6,000). A W&B-fetch
consolidation (shared `wandb_fetch.py`) fixed a stale-curve bug where the board
and charts had drifted. The overlay now carries the MDS reference's stage 1/2/3
boundary lines (4.674T / 7.064T / 7.771T).

### Appendix A -- 80B NaN: the explicit runs + what they narrow it to

Full write-up: [`2026-07-14-80b-fp32-residual-fix`](../experiments/agpt/aurora/2026-07-14-80b-fp32-residual-fix.md).
Arch: dim=9216, 84 layers, ffn=25600, vocab 256128. The wall is **LBS>1 AND
dp_degree (=NGPUS/TP) > ~186**; the safe corner (TP=4, LBS=1, dp<=186, batch via
GAS) trains clean but can't reach production GBS.

The run ladder (this is what makes it diagnosable):

| Run | Config | Scale | Result |
|---|---|---|---|
| `8574385` | SophiaG | 510N | flat grad_norm ~6.17, step-14 inf, **NaN step-18** |
| `8661293` | **mano** (no Hessian term) | 62N, dp~186 | flat grad_norm ~6.0, **NaN step-17** -- identical signature -> **optimizer-independent** |
| `8537349` | **fp32 mixed-precision-param** (all activations fp32) | TP=4 | **CLEAN** 20 steps; exposes true grad_norms **21K-79K** that bf16 masked to ~5-7 |
| `8671046` | `agpt_80b_fp32res` (per-block fp32 residual add, bf16 GEMMs) | 4N | CLEAN (loss 12.79->9.24) -- proves the add-masking was real |
| `8671243` | `agpt_80b_fp32res` | 64N, **dp=192** | **still NaN step-19** -- per-block fp32 add necessary but NOT sufficient |
| `8673658` | `agpt_80b_fp32res_depth` (fp32 residual across all 84 layers) | 64N, **dp=192** | **still NaN ~step-37** -- full-depth residual ALSO insufficient |

**What the ladder narrows it to (the useful new signal):** the *only* delta
between `8673658` (full-depth fp32 residual, **NaN**) and `8537349` (fp32 params,
**clean**) is the **bf16 compute inside the sublayers** (attention QK^T scores +
FFN SwiGLU intermediate). So the overflow site is **inside a sublayer's bf16
matmul, not the residual accumulation** -- which contradicts the original
"deep residual stream" framing and points at two cheap, standard fixes we have
in-tree but the 80B flavor does NOT use: **attention softcap** (`*_softcap`
flavors exist) and **QK-Norm** (`attention.py` supports `qk_norm`). Ruled out in
code: loss softmax (CE upcasts to fp32), grad reduction (FSDP reduce_dtype=fp32,
loss dp-invariant). No converged 80B checkpoint exists (`80b/README` shows
`[no ckpts]`), so we can change the architecture freely -- no DCP-resume
constraint.

Recommended cheapest-first ladder (details in the doc):
1. **Per-op numerics capture at dp=192** (task #29, wired but paused) -- logs
   per-op max-abs to name the exact op that hits ~3e38 first (attention scores
   vs FFN gate). Cheap (~32N, tens of steps); turns the next step from guess to
   targeted fix.
2. **Enable QK-Norm and/or attention softcap** (near-free, no ckpt-compat cost)
   -- 4N smoke, then the dp=192 wall test (64N) that killed the residual protos.
3. If FFN is the culprit: fp32 **just the FFN** (targeted autocast), far cheaper
   than full fp32-params.
4. Guaranteed interim: **fp32 mixed-precision-param at TP=4** (`8537349`, only
   confirmed-clean, ~3-5x slower) -- start in parallel so 80B isn't idle.

"Wall 2" (separate, scale/init): 256N/dp=768 GPU `NotPresent` init segfault;
2048N SIGSEGV in `set_determinism` at 24,864 ranks; **1024N (dp=3066, `8574386`)
is the untested bracket** that would settle the practical 80B max.

### Appendix B -- SFT above 8N: the 384-rank scale fault (verified reproducer)

Full write-up: [`2026-07-10-sft-2b-gs138650-big-mix-32n`](../experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md#blocked-384-rank-gpu-page-fault-at-step-1-2-scale-fault-unsolved).
Memory: `project_sft_v2_base_oom_badnode`.

Every 32N (= 384-rank) SFT attempt dies at **step 1-2** with a GPU page fault
during an oneCCL collective (`libccl.so` backtrace):

```
Segmentation fault from GPU ... ctx_id: 5 (CCS) type: 0 (NotPresent), access: 1 (Write) ... aborting
-> rank 221 died from signal 6 (SIGABRT)
```

Evidence (all ruled-out-in-full, not guessed):

- **Deterministic**: jobs `12470336` / `12470338` / `12470339` (+ the afterany
  chain) all die identically at step 1-2. Earlier big-mix interleave attempts
  `12468348` / `12468371` / `12468398` hit the same barrier.
- **Not a bad node**: the fault lands on **rank 221 across two different
  physical nodes** (`x1921c4s0b0n0` AND `x1922c2s3b0n0`); fresh PBS allocation
  per retry, yet it follows the rank -> scale, not hardware.
- **Not bad data / OOV**: full columnar scan of all 53,276,203 rows (2160
  shards) -> global max token id **255998 < vocab 256000**.
- **VERIFIED CLEAN REPRODUCER at 2N**: `_diag_bigmix_2n_len1024.sh`
  (job `12470343`) ran the **same** pretokenized dataset + **same** bsz2/gas8 at
  **24 ranks** for 20 steps clean (loss 1.25->1.12). Identical data+config
  trains at 24 ranks, GPU-faults at 384 -> it is purely a scale fault.
  Scale-sweep harness: `_diag_bigmix_scale_len1024.sh`
  (both under `rl/scripts/sft/`).
- **Base-independent**: moving v2-256n-base -> gs138650 did not dodge it; the
  completed metamathqa-729 SFT dodged it by luck (never hit 384 ranks).

Onset sits near the **same ~186-192 dp boundary as the 80B NaN wall** -- plausibly
the same oneCCL/Level-Zero scale class, so a facility-side fix for one may inform
the other (worth filing them as related).

**Impact**: pins SFT to <=8N (~4x slower) and blocks (a) the full-mix 32N run and
(b) the first SFT on the completed v2-256n base. It's a Level-Zero/oneCCL runtime
fault below our code -- hence the "file an ALCF ticket" ask (attach the 2N clean
repro + the three failing 32N job IDs), or accept 8N as the SFT ceiling.

### Top asks / open decisions (full list in the 2026-07-20 entry)

1. **80B (the big one):** approve starting the slow-but-stable fp32
   mixed-precision-param TP=4 run now (only confirmed-clean path, ~3-5x slower),
   or hold for a full-depth fp32-residual fix? No 80B is training until this is
   decided. (Evidence + a cheaper QK-Norm/softcap path: **Appendix A**.)
2. **2B direction:** the CoT verdict says accuracy lives in cold-start SFT, not
   RL -- do we invest in a stronger/math-heavier base + the stage-2 anneal the
   data-strategy memo recommends (50-100B tokens, LR->0, science/math upsample)?
3. **SFT above 8N:** file an ALCF ticket for the deterministic 384-rank GPU page
   fault, or accept 8N as the SFT ceiling? (Blocks full-mix 32N + v2-256n-base
   SFT. Verified 2N-clean repro + failing 32N job IDs: **Appendix B**.)
4. **Aurora queue starvation:** the prod chains only advance via capacity-queue
   bridges; is escalating the AuroraGPT allocation's queue priority worth an
   ALCF conversation, or do we accept the capacity trickle as the steady state?
5. **2B 512N (83.8%, ~25 days queue-starved):** hold for a slot, or declare the
   completed 256N chain (4.674T, 100%) the 2B deliverable and abandon 512N?

---

## 2026-07-20

### Headline: 80B NaN re-root-caused (bf16 activation overflow, not the optimizer); new clean Polaris A100 20B chain; the bulk of the effort went into RL/GRPO+Monarch on XPU, which seeded a brand-new chain-of-thought teaching front

Covers the ~2 weeks since 2026-07-06. Production held steady (2B base
COMPLETE, 20B advancing, 80B still blocked); the new work is a re-diagnosis
of the 80B wall, a from-scratch Polaris chain, and a large RL push (Monarch
GRPO+LoRA vendored in-tree, a reward-ceiling break, and the first CoT-teaching
stages).

### 1. Production pre-training

**80B -- still the top blocker, but re-diagnosed.**

- NaN re-root-caused 2026-07-14 as a **bf16 residual-stream activation
  overflow, NOT an optimizer bug**: SophiaG (512N, step-14) and mano
  (dp~186, step-17) NaN with the *identical* flat grad_norm ~6.0 signature,
  and mano has no Hessian term -> optimizer-independent (the old
  SophiaG-vs-mano decision is now moot).
- Smoking gun: the fp32-activations run (job 8537349, 20 steps) trains clean
  and exposes **true grad_norms of 21K-79K** that bf16 was silently masking
  down to ~5-7. Loss softmax and grad-reduction both ruled out in code.
- The Llama3-405B-style fix (bf16 GEMMs, fp32 only at residual + norm
  boundaries) trains clean at 4N but **still NaNs at dp=192** (job 8671243,
  step-19) -- per-block fp32 add is necessary but not sufficient.
- Only confirmed-clean config remains fp32 mixed-precision-param at TP=4
  (8537349), ~3-5x slower; no 80B job is currently queued. Operational guard
  added: 80B autoretry now sets `--nan-abort-consecutive=5` (the 512N NaN
  wasted ~6,100 node-h before this).
- Separate "Wall 2" (scale/init): 256N/dp=768 hits a GPU `NotPresent` init
  segfault; 2048N SIGSEGV'd in `set_determinism` at 24,864 ranks; **1024N
  (dp=3066, job 8574386) is the untested bracket** that decides whether 512N
  is the practical 80B max.

**Polaris (A100) -- new, and it just works.**

- New SophiaG/dolma **20B chain on leg 5** (job 7252666): persisted step
  1,300 / live ~1,400, loss **2.31** (from 12.95), ~14.7B tokens over four
  clean 12h legs -- already matching the mature 2B chain's loss (2.36) at
  ~half the tokens. Clean SophiaG convergence at 2B and 20B on A100 is a
  direct contrast to the Aurora 80B bf16 wall.
- Polaris 2B reached step 5,300 / loss 2.36 (~22.6B tokens) and is idle.
  No leg-6 or 2B continuation queued -- afterany +1 chain discipline lapsed
  on Polaris.

**Aurora 2B / 20B.**

- **2B 256N: COMPLETE** -- cont12 (8558531) finished clean at step 92,859 =
  **4.674T tokens (100%)**, loss 2.652. This is the base for CPT + SFT;
  final-ckpt eval still blocked on PM.
- **20B 512N stall broken**: frozen at step-4,400 since 2026-05-29,
  relaunched via native auto-retry (head 8638793 + cont 8638795) -> now
  persisted **step 6,000, loss 2.47, 604.0B tokens (12.9%)**. step-4500 is
  an empty/aborted save; eval re-run of the 4,400->6,000 tail is pending.
- 2B 512N sync chain queue-starved ~25 days at step 38,900 / loss 2.71 /
  83.8%; resubmitting cont10 (8521631) would reset accrued priority.

**All Aurora production chains overlaid** (loss / TPS-per-GPU / MFU vs tokens):

![All-production training overlay](../production/figures/all_production_training.svg)

**New Polaris (A100) 20B chain** (loss + diagnostics, 128N, dolma/SophiaG):

![Polaris 20B production](../production/polaris/figures/production_20b_polaris_128n.svg)

See: [production rollup](../production/README.md) ·
[2B](../production/agpt/2b/README.md) ·
[20B](../production/agpt/20b/README.md) ·
[80B](../production/agpt/80b/README.md) ·
[Polaris](../production/polaris/README.md).

### 2. Evaluation

- New **eval-strategy review** (`evals/eval-landscape-2026-07.md`,
  2026-07-17): our 7-benchmark commonsense suite is a good from-scratch
  thermometer but "nearly useless for positioning vs modern peers" -- HF
  retired all six OLL-v1 tasks in June 2024 for saturation, and we had **no
  MMLU and no GSM8K at all**.
- MMLU (5-shot), GSM8K (5-shot), ARC-Challenge (25-shot) added via a
  mixed-few-shot loop and **backfilling now** -- but no AuroraGPT
  MMLU/GSM8K/ARC-C numbers have landed in the docs yet.
- **OLMo-2 (7B/13B)** named the single correct peer (same olmo-mix family,
  OLMES suite). Today only HellaSwag overlaps cleanly: 20B ~0.61 vs OLMo-2
  0.838/0.864 -- large but expected at 604B tokens (13%) vs peers' 9-11T.
  Targets: MMLU 63.7, GSM8K 67.5.
- 20B "no plateau" headline no longer holds: HellaSwag peaked **0.6339 at
  step-4,400** then oscillates 0.60-0.63 (0.6086 at step-6,000). step-4,400
  is best-per-benchmark (ARC-Easy 0.6932, PIQA 0.7650). IFEval and
  BBH/GPQA/MATH/HumanEval deferred to instruct-tuning / more tokens.

**All-production eval overlay** (HellaSwag / ARC / Winogrande vs tokens) and
the 20B eval detail:

![All-production evals](../evals/figures/all_production_evals.svg)

![20B eval overview](../evals/agpt/20b/figures/eval_overview.svg)

See: [eval index](../evals/README.md) ·
[eval-landscape review 2026-07](../evals/eval-landscape-2026-07.md) ·
[20B evals](../evals/agpt/20b/README.md).

### 3. RL / GRPO / Monarch (Intel XPU) -- the biggest recent effort

- **Reward ceiling broken (+168%):** a componentized shaped reward (format
  0.2 + completeness 0.2 + order 0.6) hit **0.667** re-scored on the
  *identical* char-ratio metric vs the tuning cluster's flat 0.237-0.249
  (job 12471056, 100 steps), validated as not a scoring artifact. The
  beat-v5 sweep first proved **no config lever** (LR, LoRA rank, group
  count) beats the ~0.25 mean-reward ceiling -- the reward *shape* was the
  wall.
- **Monarch+TorchStore+vLLM GRPO+LoRA vendored in-tree** as a thin ezpz
  overlay with **zero edits to experiments/rl or core** (all XPU compat via
  runtime monkeypatches); job 12471049 fires train steps at ~1765 tok/s,
  reward_mean 0.1607, matching the fork-based v5 baseline.
- **agpt-2b gibberish root-caused to bf16** in the vLLM path (bare-vLLM
  bf16 = gibberish, fp32 = coherent); fix is `--generator.model-dtype=float32`
  (~30% slower but correct). Qwen3-0.6B GRPO+LoRA also reproduced on Sunspot
  XPU crossing the USM/PMIx wall (~3256-3273 tok/s).
- v5 GRPO+LoRA on agpt-2b shows a clean learning curve **0.167 -> 0.268**
  (crossing 0.25 at ~1978 rollouts); the lever that mattered was task
  difficulty, not LR.
- The 2026-07-06 multi-trainer-node "desync hang" closed as **two ordinary
  bugs** (oneCCL transport default + a mis-scoped AVG->SUM monkeypatch);
  confirmation job 12470083 (3N, 24 ranks) ran all 8 steps to
  accuracy_reward 0.375.
- **Caveat:** everything runs on **TCP fabric, not Slingshot CXI** (~176
  s/step at 3N); next lever is a per-group transport split. vLLM-XPU TP>1
  (multi-tile server) still unexercised.

**Ceiling-attack** (shaped reward breaks the ~0.25 wall, +168%) and the
**beat-v5 tuning sweep** (no config lever beats the ceiling):

![GRPO ceiling-attack](../production/rl/grpo/aurora2b/charts/ceiling-attack.svg)

![GRPO beat-v5 sweep](../production/rl/grpo/aurora2b/charts/beat-v5-sweep.svg)

**sum_digits arithmetic GRPO** (8N, accuracy 0.09 -> 0.76 over 1000 steps):

![GRPO arithmetic curves](../production/rl/grpo/aurora2b/sft_arithmetic/charts/grpo-curves.svg)

See: [RL hub](../production/rl/README.md) ·
[GRPO index](../production/rl/grpo/README.md) ·
[ceiling-attack](../production/rl/grpo/ceiling-attack.md) ·
[beat-v5 sweep](../production/rl/grpo/beat-v5-sweep.md) ·
[Monarch](../production/rl/monarch.md) ·
[TRL / cross-node vLLM](../production/rl/trl.md).

### 4. Chain-of-Thought teaching -- new front (opened 2026-07-20)

- New R1-style plan (`production/rl/plans/cot.md`): **cold-start CoT-SFT**
  (teach the `<think>...</think><answer>\boxed{}</answer>` envelope) ->
  **GRPO-RLVR** (reason well). RL-only R1-Zero explicitly rejected as
  primary (kept as a falsifiable control); no teacher model needed.
- **Stage 1 works**: envelope emission jumped **0.00 -> 0.955** with no
  accuracy regression (CoT accuracy 0.15 -> 0.16), from a tiny 16-step / 8N
  / 38s run on gsm8k's own re-wrapped rationales (base = checkpoint-900-hf).
- Stage 0 built the first generation-based chat-templated GSM8K-CoT eval
  (format hit-rate and CoT accuracy scored *separately*, answer read only
  from the `<answer>`/`\boxed{}` span, fp32 vLLM).
- Stage 2 applies the ceiling-attack lesson directly: `gsm8k_reason.py` uses
  three additive rewards (think_format 0.2 + answer_extractable 0.1 +
  answer_correct 0.7) instead of one saturating binary exact-match.
- Stage 2 launchers built and **smoke-debugged**: an earlier xnode run hit
  XPU `OUT_OF_RESOURCES` at step-13 (trainer peak mem = num_gen x
  (prompt+completion), worsened by a never-EOS cold-start ckpt);
  diagnosed-fixed at HEAD (commit 46f99a568) via num_gen 4, completion cap
  512, expandable_segments. **A clean completed Stage 2 run is not yet
  confirmed.** (No chart yet -- Stage 2 curves land once a clean run
  completes.)

See: [CoT-teaching plan](../production/rl/plans/cot.md).

### 5. CPT / SFT

- **Full-mix SFT finished but catastrophically forgot** at 1 epoch (step-8672:
  loss 0.357 / mtacc 0.902 but HellaSwag 0.59->0.27, ARC-Easy 0.69->0.30) --
  the **deliverable is checkpoint-900** (IFEval prompt-strict 0.253, base-LM
  retained, strong GRPO start). Root cause: LR 2e-5 held above 1e-5 through
  step ~4350. Lesson: cap full-mix SFT at O(1000) steps or drop LR. 12x more
  tokens did NOT beat the small metamathqa-729 SFT.
- **CPT pilot degraded benchmarks** via two modes (ratio-independent
  HellaSwag drop from LR re-warm shock; ratio-dependent ARC-Easy bleed --
  dolmino-100 0.619->0.547 but olmo50-dolmino50 held ~0.61). Relaunched as
  gentle-LR (2e-6 constant) olmo50-dolmino50 (umbrella 8663177) + a
  dolmino-100 gentle-LR arm (8662867). An 18-agent data-strategy memo
  recommends a **stage-2 anneal now** (50-100B tokens, LR->0, science/math
  upsample); the 2B is ~115x past Chinchilla-optimal.
- **SFT capped at 8N**: 32N/384-rank deterministic GPU page fault (bisect:
  2/4/8N clean, 12/16/32N crash, near the ~186-192 dp boundary) -- blocks
  both the full-mix 32N run and the first v2-256n-base SFT. A /lus/tegu
  disk-full incident (2026-07-13) cost ~1,150 steps of recompute.

**CPT pilot: loss beats the plateau but downstream eval DEGRADES** (the
loss/eval divergence is the whole story):

![CPT loss](../production/cpt/figures/cpt_loss.svg)

![CPT downstream eval](../production/cpt/figures/cpt_eval.svg)

**Full-mix SFT eval** (base-LM collapse at step-8672 -> ckpt-900 is the
deliverable):

![Full-mix SFT eval curves](../production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/charts/eval-curves.svg)

See: [CPT sweep](../production/cpt/README.md) ·
[SFT index](../production/sft/README.md) ·
[full-mix SFT evals](../production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md) ·
[data-strategy memo](../notes/data-strategy-after-olmo-mix-2026-07.md).

### 6. Development / infrastructure

- **5 upstream syncs (64th-70th)**, two breaking: 70th (MoE #3859
  sibling-experts) needed a 5-file structural replay (moe.experts ->
  moe.routed_experts.inner_experts); 69th (#3923 moved Linear to
  common/linear.py) needed import fixes. Both caught by `sync_smoke`,
  re-smoked green.
- **macOS/CPU single-device training** support landed (TORCH_DEVICE=cpu
  overlay, no-op on XPU/CUDA); the old "Cannot import config_registry" was a
  masked missing-triton import.
- **Native ezpz auto-retry umbrella** (`smoke_multi_autoretry.sh`) replaces
  legacy `failover_lib.sh`, which lost 3/4 chains to blind bad-node swaps.
- Recurring drags: the 384-rank GPU page fault (pins SFT to 8N),
  XPU-broken async-ckpt default on torch 2.13, an auto-retry classifier gap
  (bad-node SIGSEGV misread as walltime -> no spare-swap), and persistent
  **Aurora at_queue starvation** (3,487 nodes free on 07-09 yet the 1536N
  umbrella eligible 70h+ without a slot). IPC-handle cache leak fixed via
  CCL_ZE_CACHE thresholds.
- Tooling: `refresh_all.sh` coverage gap fixed (cpt/sft/grpo/2b-mds plotters
  wired in + a stale-doc coverage audit); training dashboards generalized to
  SFT + GRPO with new multi-run reward overlays.

### Decisions / asks for the team

1. **80B fix path:** commit to fp32 mixed-precision-param at TP=4 as an
   interim production path (only confirmed-clean, ~3-5x slower), or hold for
   a full-depth fp32-residual fix (per-block prototype still NaNs at dp=192)?
   Start the slow-but-stable run now, or wait?
2. **80B Wall 2:** who investigates the 256N/dp=768 init GPU `NotPresent`
   segfault, and do we run the 1024N (dp=3066, 8574386) bracket to settle
   the practical 80B max? Also fix the auto-retry classifier so a bad-node
   SIGSEGV triggers a spare-swap instead of a walltime stop.
3. **Unblock SFT above 8N:** file an ALCF ticket for the deterministic
   384-rank oneCCL/GPU page fault (onset ~96-144 ranks), or accept 8N as the
   SFT ceiling? This blocks the full-mix 32N run and the v2-256n-base SFT.
4. **CPT vs data-strategy memo:** wait for the gentle-LR dolmino retry
   (8662867) before spending the full ~2.391T olmo50-dolmino50 budget? Does
   the memo's "anneal now, LR->0, science/math upsample" supersede or fold
   in? Assign an owner for stage-2 upsample weights.
5. **SFT guardrails project-wide:** cap full-mix SFT at O(1000) steps (or
   lower LR); enforce keep-latest-N COMPLETE ckpts + project-quota
   monitoring to prevent another /lus/tegu disk-full drain.
6. **Aurora 2B 512N (83.8%):** hold cont10 (8521631) for a slot (deploy
   ezpz PR #160 first), or declare the completed 256N chain (4.674T, 100%)
   the 2B deliverable and abandon 512N? (Resubmitting resets ~25 days of
   priority.)
7. **Peer scorecard:** confirm OLMo-2 (7B/13B) as the single primary peer;
   present the commonsense suite as a training dashboard only; defer
   competitive ranking until MMLU/GSM8K/ARC-C backfill.
8. **RL next milestone + promotion:** prioritize the CoT GRPO-RLVR chain
   (confirm a clean Stage 2 run on Aurora/Sunspot); resubmit the un-converged
   10N ckpt-900 arithmetic GRPO (0.74) for convergence? Promote any
   shaped-reward/v5 LoRA adapters (none promoted yet)?
9. **Housekeeping:** queue Polaris 20B leg-6 behind 7252666; schedule the
   blocked-on-PM eval of the completed Aurora 2B 256N final ckpt
   (step-92,859); fix the 2B autoretry async-checkpoint default (XPU-broken
   on torch 2.13); bring `journal.md` current (tail is 2026-04-25, no CoT
   work recorded).

---

## 2026-07-06

### Headline: 2B base closed out (eval) and three new fronts opened -- CPT sweep, multi-node GRPO solved, first SFT on the completed v2 base

The week since 2026-06-29 resolved the entire post-PM action list and added
three new deliverables. Full detail in the
[~10-day summary](../summaries/2026-07-06.md).

### 1. 2B base eval closeout (resolves 2026-06-29 action #1)

The final 2B checkpoint (**step-92,859 = 4.674T tokens**) was converted and
evaluated. Tail backfill (job `8638581`, 14 ckpts step-86,500..92,859):
**HellaSwag_norm 0.561, ARC-Easy 0.651, PIQA 0.733** at the final step, flat
over the last ~635B tokens (also resolved the old ARC-Easy ~0.59 artifact -- a
fresh eval reads ~0.65). The **dead-flat tail is the motivation for CPT** (item
2), not more base tokens. Table:
[`evals/agpt/2b`](../evals/agpt/2b/README.md).

### 2. 2B continued-pretraining (CPT) mixing-ratio sweep launched (resolves action #2)

With the base plateaued, launched a CPT pilot that forks the completed base and
continues on new data blends.

- **Fork mechanism:** `--checkpoint.initial-load-path` (weights-only) off the
  read-only step-92,859 base in a separate clone; distinct CKPT_DIRs so the base
  is never overwritten.
- **3 renormalized mixes:** `dolmino-mix-1124` (100), `olmo50-dolmino50`,
  `olmo25-dolmino75`. **256N pilots** `8638977` (dolmino-100) + `8638978`
  (olmo50/50) + afterany conts; GBS held 6144 (LR calibrated), LR 2.28e-5
  re-warm 200 + decay 0.8, ~300B tokens.
- **Fork verified** (smoke `8638933`): loads step-92,859 clean (0 mismatch),
  loss 7.2 -> 5.9 -- dolmino is a real distribution shift, so the CPT signal is
  live. Report:
  [`20260701-2b-cpt-olmo-dolmino-sweep`](../experiments/agpt/aurora/20260701-2b-cpt-olmo-dolmino-sweep.md).
- **Bug flagged:** the 2B autoretry script defaults async checkpointing, which
  is XPU-broken on this torch (`new_group(gloo)` -> `No backend type for xpu`).
  Workaround `CHECKPOINT_ASYNC_MODE=disabled` (20B already defaults disabled); a
  2B-default fix is TODO.

### 3. 80B: convergence NaN + 2048N init crash (resolves actions #2/#4)

- **Convergence run @ GBS=6144: all 3 optimizers NaN** at finder LRs past
  warmup -- a corner instability, not a tuning problem (only 80B cliffs; 2B/20B
  never do). Report:
  [`2026-06-30-80b-convergence`](../experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md).
- **Post-PM production launch:** 512N + 1024N ran; **2048N SIGSEGVs in
  `set_determinism`** at 24,864 ranks (init-time scaling wall, same class as the
  known 1024N crash). [`80b/README`](../production/agpt/80b/README.md).
- **Still open (team decision):** 80B optimizer -- SophiaG @1e-6 (launched) vs
  **mano @3e-6** (wider stability margin for a long unattended run); and whether
  to keep pushing scale above 512N given the 2048N init crash.

### 4. Multi-trainer-node GRPO on XPU -- SOLVED (new)

Multi-*trainer*-node GRPO (FSDP across 2+ nodes) now works: job `12470083`
(3N = 1 server + 2 trainer, 24 ranks) ran **8/8 steps**, loss -0.028,
**accuracy_reward 0.375**, real cross-node FSDP grad reduce-scatter. The
2026-07-01 overnight "desync hang" was **two ordinary bugs, not a desync**:
(a) the `--no-oneccl-tcp-kvs` runs left `CCL_ATL_TRANSPORT` at oneCCL's `mpi`
default, which SIGSEGVs forming the cross-world weight-sync PG; and (b) the
AVG->SUM FSDP patch rebound the wrong `from`-import name so it never ran. Both
fixed. Root cause + all-rank stack evidence:
[`2026-07-06_multinode-grpo-root-cause`](../production/rl/2026-07-06_multinode-grpo-root-cause.md);
status flipped to works in
[`trl.md`](../production/rl/trl.md).

### 5. First SFT on the completed v2 2B base (new)

Every prior production SFT (and thus all GRPO) used the older
`AuroraGPT-2B-sophiag-gs138650` base. Launched the first SFT on the **completed
v2 256N base** (step-92,859): converted DCP->HF on Aurora, transferred to
Sunspot, ran the proven `tulu_math_uc_mix` recipe. 2N smoke green; 32N full run
`12470088` in progress (loss 1.35 -> 0.95, mean_token_accuracy 0.68 -> 0.757,
checkpoint-100 saved, fresh CKPT_DIR confirmed). Trajectory:
[`sft/agpt-2b-v2-256n`](../production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md).
**Sets up an eval question:** does SFT on the completed base beat SFT on the
older lineage? (head-to-head once it finishes.)

### 6. Upstream syncs 60th-64th absorbed

Four syncs in the summary window (60th-63rd) plus the **64th** (2026-07-06,
6 commits: graph_trainer + a triton-upgrade loss asset, no replay). The 64th's
`sync_smoke.sh` caught a **latent bug unrelated to the merge**: the NaN-abort
guard read `config.training.nan_abort_consecutive` but the field lives on the
top-level trainer `Config`, so `trainer.train()` `AttributeError`'d on EVERY
agpt/moe run (SFT/GRPO unaffected -> unnoticed). Fixed. See
[`upstream-sync`](../upstream-sync.md).

### 7. Infra

Native `ezpz launch --auto-retry` umbrella replaces the legacy `failover_lib.sh`
wrapper; 20B 512N chain recovered; blendcorpus index-race fixed at source
(atomic-rename). Detail in the summary.

### Decisions / asks for the team

1. **80B optimizer:** keep SophiaG @1e-6, or switch the base to mano @3e-6 for
   the wider margin? (Easy to switch before the brackets run.)
2. **80B scale ceiling:** 2048N crashes at init; cap production at <=1024N until
   the `set_determinism` init-scaling issue is understood?
3. **2B CPT direction:** once the dolmino/olmo mixes report, which wins ->
   promote to the CPT base?
4. **SFT base:** eval v2-base SFT (`12470088`) head-to-head vs the gs138650 SFT
   to decide the canonical instruct checkpoint.

---

## 2026-06-29

### Headline: 2B v2 256N pre-training is COMPLETE (4.674T tokens, 100% of target)

The 2B 256N v2 chain reached its full **4.67T-token budget**: final
checkpoint **step-92,859 = 4.674T tokens (100.0%)**, final loss **2.652**,
grad_norm ~0.056, ~14% MFU. Chain head `8558531` (cont12) finished a clean
exit-0 ~10.2h run on 2026-06-29 03:03 UTC. This is the first agpt model to
finish the full v2 (fp32-master) base pre-training run end to end.

**Discussion / decisions for the team:**
- **Eval the final 2B checkpoint.** Convert step-92,859 DCP -> HF and run the
  full lm-eval suite (ARC-E/C, HellaSwag, Winogrande, etc.) so we have the
  end-of-pretraining scorecard. Blocked until Aurora returns from PM (lm-eval
  needs compute). Queue it first thing.
- **What's next for 2B?** Options: (a) start CPT (continued pre-training) on
  additional tokens with the constant-LR config we just built, (b) SFT, (c)
  freeze it as the reference base. The constant-LR (decay_ratio=0) plumbing is
  ready -- see the 80B launch item below.

### 80B production launched at SophiaG / constant-LR / scale brackets

Submitted the first real 80B v2 production runs (queued, will start post-PM):
**512N + 1024N + 2048N simultaneously**, SophiaG @ LR=1e-6, **constant LR after
warmup (no decay)** for the planned CPT regime, validator ON (95/5 split).

- **Optimizer/LR is the discussion point.** Per the 2026-06-27 production-batch
  LR-finder, AdamW @ GBS~6144 is on a NaN cliff (LR=1e-6 past it); the finder's
  safest pick is **mano @ ~3e-6**, with SophiaG @ ~1e-6 as the lowest-loss but
  narrow-band alternative. We launched **SophiaG @ 1e-6**. Worth a team
  decision: stick with SophiaG, or switch the 80B base to mano for the wider
  stability margin on an unattended multi-T-token run?
- **Scale is unvalidated above ~512N.** 1024N (12,288 ranks) is documented to
  crash at init (`set_determinism`); 2048N (24,576 ranks, dp_degree~6138) is 2x
  that and untested. The 512N bracket is the safety net; submitting all three
  is itself the scaling experiment. Expect possible init crashes at 1024/2048N.
- A 4N pre-check confirmed the config wiring + clean SophiaG descent before
  committing the big allocations.

### Infra fixes this week (all landed + pushed)

- **blendcorpus cold-cache index race FIXED** (was blocking any fresh-CKPT_DIR
  80B run). Root cause: at TP>1 the non-rank-0 readers raced rank-0's index
  write. Fixed at source in `saforem2/blendcorpus` -- atomic writes + poll
  (`041d015f`) + a TOCTOU follow-up (`1f7e9c0`). Confirmed end-to-end: cold 4N
  TP=4 80B now builds the index and trains with 0 EOFError. **80B no longer
  needs a manual cache prewarm.**
- **Validator at 80B TP=4: the "CCL deadlock" was a phantom** -- 3 unrelated
  bugs (cold-cache mmap race, a training-side barrier stall, a `loss_fn`
  tuple-unpack crash), all fixed. Validation CONFIRMED working at TP=4
  (job 12469784). `VALIDATOR_ENABLE=1` is now safe; 95/5 split is the default.
- **Checkpoint-resume incident (recovered).** A clone `git pull` advanced the
  prod clones past an optimizer state-dict format migration (#3623/#3269,
  nested->flat), breaking DCP resume. Recovered by pinning clones pre-#3623;
  resume verified. The clones stay pinned -- a nested->flat migration shim is
  hard/risky and not worth it (chains resume fine pinned).
- **walltime-aware checkpointing** added to the ezpz trainer (force a final
  ckpt before walltime) + a job-absolute-deadline fix so it survives failover
  retries.

### 20B 256N status

Running through the PM boundary; finished clean at **step-2,100 = 105.7B tokens
(2.3%)**, loss **2.85**, ~21.8% MFU. Resumes post-PM via `8558549`.

### Going into the PM maintenance (2026-06-29 06:00 -> 07-01 03:30 UTC)

Both 256N chains exited with valid checkpoints (2B step-92,859, 20B step-2,100);
all continuations + the 6 80B jobs are queued to resume/start post-maintenance.
Nothing at risk.

---

## 2026-05-04

### bf16-master RMSNorm-freeze fix is producing real downstream gains

Quick recap for context. All v1 production runs (2B / 20B / 80B) had
`training.dtype = bfloat16`, which kept the master parameter copy in
bf16. RMSNorm.weight initializes to 1.0; the bf16 ULP at 1.0 is
~7.8e-3 and per-step optimizer updates for those parameters are ~1.6e-5,
so every update rounded to zero and **norm weights never moved from
1.0 for the entire run**. Other parameters (linears, embeddings)
initialize at much smaller scales and updated fine, so training loss
curves looked plausible — the bug only became visible at eval time.

Default flipped to `float32` on 2026-04-30 and **v2 production was
restarted from scratch** rather than continuing from the bf16-tainted
checkpoints. The v1-vs-v2 lm-eval comparison is the smoking gun:

- 2B ARC-Easy climbed **0.277 → 0.429** over 100B tokens on v2,
  vs v1's flat ~0.27 across **450B** tokens.
- **+19.8pp ARC-Easy / +15.4pp HellaSwag at 503B tokens** vs v1's
  flat baseline.
- v1's flat trajectory across 450B+ tokens is the qualitative
  signature of the bug — a model with frozen normalization cannot
  improve on what lm-eval measures, no matter how much data it sees.
- 2B eval comparison:
  [`docs/evals/agpt/2b/`](../evals/agpt/2b/README.md);
  20B eval comparison:
  [`docs/evals/agpt/20b/`](../evals/agpt/20b/README.md);
  full diagnosis + cross-linked evidence:
  [`docs/guides/training-dtype-bf16-norm-freeze.md`](../guides/training-dtype-bf16-norm-freeze.md).

### Production status

- **2B 512N canonical chain** (`8460301 → 8463626 → 8463627`):
  step **5,073**, loss **2.97**, **510B tokens / 10.9% of 4.67T
  target**. Continuation 8463627 queued, follow-up 8466847 held on
  `afterany:8463627`. Trajectory page:
  [`docs/production/agpt/2b/n512/`](../production/agpt/2b/n512/README.md).
- **20B 512N canonical chain** (`8460302 → 8463628`): step **~862**,
  loss **~3.47**, MFU ~17.8%. 8463628 currently running near
  walltime; 8466848 held on `afterany:8463628`. Trajectory page:
  [`docs/production/agpt/20b/n512/`](../production/agpt/20b/n512/README.md).
- **20B 256N (8463659):** ran 9h walltime then **NODE_FAIL after
  step 364** (loss 4.61, 18.3B tokens). `shepherd died from signal 9`
  on `x4406c6s7b0n0`, PBS exit -20 — same recurring Aurora bad-node
  failure mode as 8459818 / 8460301. **step-300 ckpt saved cleanly,
  resumable.** Throughput on this run was bouncing 21-410 TPS
  depending on flare contention (1-20% MFU). Trajectory page:
  [`docs/production/agpt/20b/n256/`](../production/agpt/20b/n256/README.md).
  Are these recurring `signal 9` crashes being tracked anywhere?
  They've now killed three long-walltime jobs across three different
  nodes — worth raising with ALCF support if not.

### 80B blocker

- 80B `compile + AC + TP=2` still hits the
  `tensors_saved_with_vc_check` AOT autograd assertion (`DeviceMesh`
  leaks into saved-for-backward tensors). Toy minimal repro doesn't
  fire — bug needs the real `Module.parallelize` + `LocalMapConfig`
  path that torchtitan uses.
- **2026-05-03:** added `agpt_50b_wide` (dim=9216, 48 layers, ~48B
  params,
  [`98a02d04`](https://github.com/saforem2/torchtitan/commit/98a02d04))
  as a smaller bisect target. 2N + torch 2.10 smoke ran 10/10 steps
  cleanly. Concluded "bug is depth-sensitive — does NOT reproduce at
  48 layers." That conclusion turned out to be wrong (see below).
- **2026-05-05 correction:** ran a proper three-config bisect on torch
  2.13 (job 12465952 4N + job 12465962 2N). All three configs
  (`agpt_50b_wide` 48L, `agpt_70b_wide` 72L, `agpt_80b` 84L) **crash
  identically** with the same assertion. Smallest tested:
  `agpt_50b_wide` on 2N takes ~30s to crash. **Bug is
  torch-version-sensitive, not depth-sensitive.** The May 3 result was
  a torch-2.10 artifact (the failing assertion in
  `_AutogradSavedState.save_from_forward` likely doesn't exist or
  isn't reached on the older AOT-autograd code path). Working repro
  bracket: torch 2.10 (any depth) ✓ → torch 2.13 (every depth tested) ✗.
- Workaround in the meantime: `compile=OFF` for any 80B-family config
  on torch 2.13, OR pin to torch 2.10 for those configs.
- **Working v2 80B path validated 2026-05-05** (job 12466025, 4N
  smoke): `agpt_80b @ TP=2, AC=full, compile=OFF, AdamW LR=1e-6,
  fp32-master` on torch 2.13. Loss descended **12.98 → 10.46** over
  20 steps, MFU steady at **~17.8%** (matches v1 compile-on baseline),
  memory peak **88.94%** with ~7 GiB headroom. Production setup just
  needs to add the 200-step linear warmup the 2B/20B v2 configs use,
  then it's ready to launch.
- Initial toy repro (legacy `parallelize_module` — does NOT fire,
  needs the new sharding API):
  [`docs/upstream-issues/repro_devicemesh_in_saved_tensors.py`](../upstream-issues/repro_devicemesh_in_saved_tensors.py).

### Open work I'm holding

- **Validation loss wiring:** blendcorpus's existing val split (5%
  slice) is now plumbed through `EzpzValidator` (subclass that also
  fixes the TP loss-reporting bug — see "Other notes" below). Default
  `enable=False` so production isn't disturbed. Smoke test not yet
  done. Do we want held-out NLL on production runs, or are downstream
  lm-eval scores at checkpoint cadence the right signal?
- **80B production** — still has open issues from prior sessions
  (LR=1e-6 stable but bad-node Gloo timeout crash at step 51).
  Worth flagging if 80B production is on the agenda.

### Other notes

- **TP loss-reporting bug found, fix filed upstream + locally
  workaround.** Upstream `_dist_reduce` change
  ([`pytorch/torchtitan@1786292d`](https://github.com/pytorch/torchtitan/commit/1786292d),
  2026-04-27) skips the cross-batch `all_reduce` when `loss` is a
  DTensor on a mesh orthogonal to `loss_mesh`, so reported loss on
  any TP > 1 run is `true / dp_world_size`. **No current production
  runs are TP > 1**, so no live dashboards are affected — but if/when
  we restart 80B production at TP=2, the historical 80B v1 W&B traces
  show `loss / 1536`. Gradients/optimizer steps were unaffected; only
  the printed value was wrong. Fix filed at
  [pytorch/torchtitan#3204](https://github.com/pytorch/torchtitan/pull/3204)
  (mergeable, awaiting maintainer review). Local ezpz workaround in
  [`a24ed2e1`](https://github.com/saforem2/torchtitan/commit/a24ed2e1)
  + [`a0b9b13d`](https://github.com/saforem2/torchtitan/commit/a0b9b13d).
  Full diagnosis:
  [`docs/guides/loss-reporting-tp-dist-reduce.md`](../guides/loss-reporting-tp-dist-reduce.md).

### Action items

- [ ] (Sam) Smoke-test `EzpzValidator` end-to-end on `agpt_2b` once
      consensus on whether to enable val.
- [ ] (Sam, blocked on review) Push for review on
      [pytorch/torchtitan#3204](https://github.com/pytorch/torchtitan/pull/3204).
- [ ] (?) Volunteer to build LocalMapConfig-based minimal repro for
      the 80B compile + AC + TP=2 crash.
- [ ] (?) Decide cadence for held-out validation loss on production.
- [ ] (?) Decide whether to file an ALCF support ticket for the
      recurring `shepherd died from signal 9` NODE_FAIL pattern
      (jobs 8459818, 8460301, 8463659 — three crashes, three
      different nodes). Resume 8463659 from step-300 in the meantime?
