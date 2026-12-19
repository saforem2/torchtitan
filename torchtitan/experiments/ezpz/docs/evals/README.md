# Evaluation Results

Benchmark evaluations of AuroraGPT production checkpoints using
[lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness).

> **[Eval-suite strategy review (2026-07)](eval-landscape-2026-07.md)** -- why
> the older commonsense suite is saturated, which modern benchmarks we added
> (MMLU/GSM8K/ARC-Challenge), and how we compare to SmolLM3-3B / Llama-3.2 /
> OLMo-2.

> **2026-12-01 — MMLU letter vs answer text, every production head:** letter is at chance for all 8 models (0.243-0.270); answer text ranks them 20B (0.372-0.379) > v2-4B/10B (0.361-0.363) > 2B finals (0.320-0.332). See [mmlu-letter-vs-answer-2026-12-01.md](mmlu-letter-vs-answer-2026-12-01.md).
> **2026-12-17 — v2 4B/10B sweep on Sunspot (`workq`, datascience):** 18 checkpoints, parity with Aurora within 0.01 on every metric; MMLU rises late in the 4B run (0.26→0.37). ARC-C has both 25-shot and a separate 0-shot top-up. See [v2-sunspot-sweep-2026-12-17.md](2026-12-17-v2-sunspot-sweep.md).

**AGPT model generations.** **v1** denotes the previous 2B and 20B configs.
**v2** denotes the OLMo-3 tokenizer and 4,096-token configs. The 4B and 10B
v2 chains have production results. The 2B and 20B v2 configs are pending.
Historical records and run identifiers may use the earlier naming convention.

## Aurora eval artifacts checked 2026-12-17

Highest step with a result file at the December 17 check, read from
`outputs/evals/<directory>/step-*/results/results.json` on Aurora. ARC-E
uses raw accuracy here. The December dispatch table below preserves the
metrics reported for that dispatch.

| Directory | Eval step | HellaSwag norm 0-shot | ARC-E raw 0-shot | ARC-C norm 25-shot | Winogrande raw 0-shot |
|---|---:|---:|---:|---:|---:|
| `10b-v2` | 32,400 | 0.7019 | 0.7580 | 0.4718 | 0.6622 |
| `4b-v2` | 83,400 | 0.6880 | 0.7361 | 0.4667 | 0.6361 |
| `4b-v2-cooldown` | 66,100 | 0.6910 | 0.7428 | 0.4727 | 0.6488 |
| `20b-256-fixedpos` | 24,300 | 0.7131 | 0.7508 | 0.4915 | 0.6480 |
| `20b-512-fixedpos` | 12,000 | 0.6905 | 0.7378 | 0.4625 | 0.6125 |
| `20b-3000-fork` | 4,000 | 0.6183 | 0.6768 | 0.4044 | 0.5738 |
| `2b-real` | 46,429 | 0.5499 | 0.6439 | 0.3669 | 0.5485 |
| `2b-512-prodchain` | 46,429 | 0.5395 | 0.6511 | 0.3558 | 0.5185 |

The stage-2 Dolmino artifacts use task names without shot suffixes. The
scores below retain the metric identities from the JSON. The shot counts
are unspecified in these files.

| Directory | Eval step | HellaSwag norm | ARC-E raw | ARC-C norm | Winogrande raw |
|---|---:|---:|---:|---:|---:|
| `agpt-2b-v2-256n-stage2` | 28,000 | 0.5574 | 0.6637 | 0.3524 | 0.5556 |
| `agpt-2b-v2-512n-stage2` | 22,300 | 0.5443 | 0.6730 | 0.3643 | 0.5320 |

### Recovered September endpoint results

The 2B results are under `/flare/AuroraGPT/foremans/scratch/evals/stage2-tail-current/outputs/evals`.
The 20B results are under the sibling `tail-current/outputs/evals` archive.
Each row comes from `<directory>/step-<step>/results/results.json`.

| Job | Directory | Step | HellaSwag norm 0-shot | ARC-E raw 0-shot | ARC-C norm 25-shot |
|---|---|---:|---:|---:|---:|
| `8880872` | `agpt-2b-v2-512n-stage2` | 23,746 | 0.5446 | 0.6789 | 0.4053 |
| `8880873` | `agpt-2b-v2-256n-stage2` | 41,300 | 0.5557 | 0.6717 | 0.3968 |
| `8880564` | `agpt-20b-v2-512n-constlr` | 11,100 | 0.6875 | 0.7050 | 0.4437 |
| `8880658` | `agpt-20b-v2-256n` | 17,500 | 0.6786 | 0.6814 | 0.4505 |

The 2B 256N checkpoint at `step-47492` completed evaluation on Aurora in
job `9224163` (PBS exit 0). The job recorded `STEP_VALIDATED` and
`CAMPAIGN_SHARD_VALIDATED`. Its scores come from
`/flare/AuroraGPT/foremans/scratch/evals/pr151-rope-backfill-838ddde/results/agpt-2b-v2-256n-stage2/step-47492/results/results.json`.

| Task | Shots | Metric | Score |
|---|---:|---|---:|
| `hellaswag` | 0 | `acc_norm` | 0.5595 |
| `arc_easy` | 0 | `acc` | 0.6806 |
| `arc_challenge` | 25 | `acc_norm` | 0.4096 |
| `winogrande` | 0 | `acc` | 0.5438 |
| `piqa` | 0 | `acc_norm` | 0.7165 |
| `openbookqa` | 0 | `acc_norm` | 0.3920 |
| `boolq` | 0 | `acc` | 0.5413 |

### Completed 20B RoPE backfill

Aurora completed 177 corrected `20b_real` 0-shot measurements across 70
20B checkpoints: 89 for the 256N lineage and 88 for 512N. The pilot and all
23 `next-eval` shards exited 0. The [verified score table](aurora-rope-stage2-backfill.csv)
includes these results and the seven 2B stage-2 scores above, with each
checkpoint, task, shot count, metric, model flavor, and PBS job ID.
The original result JSONs and manifests are in
`/flare/AuroraGPT/foremans/scratch/evals/pr151-rope-backfill-838ddde`.

## Historical December production eval dispatch (Aurora `capacity`)

Jobs and numbers from [journal](../journal.md) 2026-12-03 (corrected in
`9b08e85a0a`); source artifacts `outputs/evals/<chain>/step-*/results/results.json`
on Aurora. This table records the December dispatch snapshot, including queue states
observed at the time. ARC-C uses 25-shot throughout. HellaSwag, ARC-C, ARC-E, PIQA and OBQA
report normalized accuracy. Winogrande reports raw accuracy. MMLU-5 uses
letter/MCF accuracy. GSM8K-5 was recorded for final steps only. The
per-step ladders are in the journal entry.

| Chain | Job | Steps | Last step | HellaSwag | ARC-C | ARC-E | Winogrande | PIQA | OBQA | MMLU-5 | GSM8K-5 strict / flex |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2B 512N `REAL` fixedpos (const-LR fork, DONE) | `9156526`, `9176241` | 41000..46429 | 46,429 | 0.550 | 0.367 | 0.583 | 0.549 | 0.724 | 0.332 | 0.2537 | 0.0030 / 0.0121 |
| 2B 512N canonical (same harness, reference) | `9176241` | 46429 | 46,429 | 0.540 | 0.356 | 0.612 | 0.519 | 0.721 | 0.326 | 0.2515 | 0.0053 / 0.0114 |
| 4B v2 512N | `9156527` | 5000..35000 | 35,000 | 0.661 | 0.445 | 0.679 | 0.643 | 0.760 | 0.388 | 0.2522 | 0.0258 / 0.0311 |
| 10B v2 512N | `9156528` | 5000..25000 | 25,000 | 0.686 | 0.488 | 0.724 | 0.653 | 0.784 | 0.394 | 0.2536 | 0.0265 / 0.0425 |
| 20B-512 fixedpos | `9156529` | 11000..12000 | 12,000 | 0.691 | 0.463 | 0.710 | 0.613 | 0.779 | 0.380 | 0.2631 | 0.0220 / 0.0235 |
| 20B-256 fixedpos | `9156530` (running 2026-12-04) | 21200..23600 | 23,600 | 0.708 | 0.481 | 0.722 | 0.635 | 0.787 | 0.410 | 0.2658 | — |
| 20B fork from `step-3000` | `9157499` (running 2026-12-04) | 3200, 3400 | 3,400 | 0.578 | 0.373 | 0.631 | 0.553 | 0.739 | 0.338 | 0.2727 | — |

- 2B: fork vs canonical at step 46,429 is in
  [agpt/2b/README.md](agpt/2b/README.md#2b-512-constant-lr-fork-vs-canonical-chain-step-46429)
  (ARC-C here is 25-shot for both 2B rows). The 2B MMLU-5 at step 43,000 that
  `9156526` lost to an HF-hub `RemoteProtocolError` is in `results.json`
  (0.2424, written 2026-12-04 17:14 UTC by an unrecorded job); the `9176241`
  rerun gives 0.2428. 20B-512 also has BoolQ (0.655 at 12,000).
- **20B MMLU-5** crashed in these jobs (`UR_RESULT_ERROR_OUT_OF_RESOURCES`):
  batch 8 needs ~73 GiB on a 64 GB tile. Backfilled at batch 1 (43 GiB) by
  `9160804`/`9160805`/`9171222` and the peer job `9163158` (fork); all 20B
  scores are 0.246-0.281, within 0.010 of always-D. Per-step table:
  [2026-12-04-20b-mmlu-aurora-oom.md](2026-12-04-20b-mmlu-aurora-oom.md).
- MMLU letter scores sit inside the 0.2295-0.2689 chance band
  ([mmlu-letter-prior-at-chance.md](mmlu-letter-prior-at-chance.md)); read
  HellaSwag/ARC instead.
- The 4B (`step-43500`) and 10B (`step-27100`) training heads are past the
  last evaluated steps ([production/README.md](../production/README.md)).

> **2026-11-09 — MMLU gating:** constant-D 0.2689 beats every agpt-2B MMLU (0.2413-0.2655) — harness prior, not model bug. Do not gate promotion on MCF MMLU; use ARC-Easy/HellaSwag/GSM8K-CoT and report `max(CF,MCF)` — see [mmlu-letter-prior-gating.md](mmlu-letter-prior-gating.md) (companion to [mmlu-letter-prior-at-chance.md](mmlu-letter-prior-at-chance.md)).

> **Modern-task coverage (audited 2026-09-30):** MMLU and GSM8K results exist,
> but the overview charts intentionally remain the seven-task commonsense
> training thermometer. The corpus has explicit MMLU-5 ladders for both 20B
> lineages and several MDS endpoints, while older 2B-v2 MMLU artifacts omit
> shot metadata. GSM8K coverage is endpoint-sparse. See the strategy review's
> coverage audit for exact counts and the policy for separate modern-task
> reporting; these artifacts must not be merged into shared curve> by task
> name alone.

## 2026-12-12 -- 4B midtrain pilot (Aurora `capacity`, not a production head)

Matched 4B-vs-4B midtraining pilot: control (0% reasoning data) vs treatment
(2% reasoning mixture), both forked from `agpt-v2-4b-4k-olmo-mix-n512-20261109`
step-56100, 40 matched updates (~1B tokens each). A second pair trained on a
line-permuted packed corpus order replicates the pair (same seed), and a third pair
(job `9202857`, 2026-12-14; eval `9204189`, done 2026-12-16) replicates it again on a
second permutation. Full evidence,
validator, contract and caveats live in [../midtrain-pilot/](../midtrain-pilot/)
(PR [#136](https://github.com/saforem2/torchtitan/pull/136), merged); this is an isolated
experiment, not a production trajectory, and does not belong on the overlay above.

Deltas below are treatment - control, full test/validation splits, paired 95% CIs,
no multiplicity correction (Bonferroni in the pilot README):

| metric | pilot | replication | seedrun |
|---|---|---|---|
| gsm8k strict EM | +0.0159 [+0.006, +0.026] | +0.0235 [+0.010, +0.037] | +0.0129 [+0.000, +0.026] (p=0.046; not Bonferroni-significant) |
| arc_easy acc / acc_norm | -0.098 / -0.155 (CI excl. 0) | -0.078 / -0.144 (CI excl. 0) | -0.064 / -0.085 (CI excl. 0) |
| arc_challenge acc_norm | -0.0137 [-0.027, -0.0001] | -0.0102 [-0.021, +0.001] | -0.0094 [-0.021, +0.002] |
| piqa acc / acc_norm | -0.011 / -0.016 | -0.029 / -0.033 | -0.027 / -0.028 |
| hellaswag acc | +0.0014 (n.s.) | +0.0006 (n.s.) | -0.0001 (n.s.) |
| boolq | -0.0324 [-0.045, -0.020] | -0.0260 [-0.039, -0.013] | +0.0067 [-0.006, +0.019] (n.s.) |
| mmlu acc | +0.0155 [+0.008, +0.023] | +0.0074 [-0.001, +0.016] (n.s.) | -0.0024 [-0.011, +0.006] (n.s.) |

Survives Bonferroni in all three runs: **ARC-Easy (acc and acc_norm) only**. The
ARC-Easy drop is miscalibration under acc_norm, not a capability cliff (near-tie
flips, prediction shifts to later positions). gsm8k strict is positive in all
three runs and survives correction in the pilot (borderline) and the replication, not
the seedrun; PIQA survives in replication and seedrun only; BoolQ survived the
first two runs and flipped to n.s. in the seedrun; MMLU never replicated.
Holdout NLL improves (-0.41 / -0.47 / -0.48 nats) but is in-domain for
the reasoning mixture. Do not read this as a general reasoning gain; MMLU is not
robust, HellaSwag/Winogrande are flat.

![Treatment minus control accuracy. Circles mark the pilot, squares the data-order replication, and diamonds the independent-seed run. ARC-Easy declined in all three.](../midtrain-pilot/figures/treatment-vs-control-3run.svg)

## All-production overlay (vs tokens)

Rebuilt from the Aurora result archive and verified follow-up evals. It
includes the 4B v2 `step-35000` ARC-Challenge 0-shot score of **0.3959**
(`acc_norm`, Aurora job `9223268`, checked on Dec 19). The sweep-table
update is in [PR #158](https://github.com/saforem2/torchtitan/pull/158).
The chart draws 84
series across seven tasks and uses consumed tokens on the x-axis. The
ARC-Challenge panel uses 0-shot scores. For the older 20B RoPE transition,
post-switch points appear only where the corrected sweep produced that task.
Use the [artifact table above](#aurora-eval-artifacts-checked-2026-12-17) for
the separate 25-shot ARC-Challenge results.

![Seven accuracy-versus-token panels. Colors, marker shapes, and line patterns identify production chains. A dotted gray line marks chance on each task.](figures/all_production_evals.svg)

Each model view uses the same token and accuracy limits as the full overlay.

<details>
<summary>2B eval curves</summary>

![2B accuracy by consumed tokens on the full overlay axes](figures/production_evals_2b.svg)

</details>

<details>
<summary>4B eval curves</summary>

![4B accuracy by consumed tokens on the full overlay axes](figures/production_evals_4b.svg)

</details>

<details>
<summary>10B eval curves</summary>

![10B accuracy by consumed tokens on the full overlay axes](figures/production_evals_10b.svg)

</details>

<details>
<summary>20B eval curves</summary>

![20B accuracy by consumed tokens on the full overlay axes](figures/production_evals_20b.svg)

</details>


**Headline (2026-07-24):** the 20B 512N sync chain (green) at
~609B tokens (step 6,050, loss ~2.44, 13.0% of the 4.67T target) is **already at the level the 2B chains reach around
~2T tokens** on HellaSwag norm and ARC-Easy. The 2B-MDS reference
(blue, ~7.77T tokens, SophiaG continuation) sets the upper-bound
ceiling for the 2B size class — the v1 256N 2B chain (salmon-red)
has since reached its full 4.67T budget (step-92,859, loss ~2.65)
and the 512N chain (dark red) is at ~3.99T (step-39,600, 85.3%).

Regenerate with:

```bash
.venv/bin/python -m torchtitan.experiments.ezpz.eval.plot_evals_combined
```

## Per-trajectory eval pages

| Model | Source | Steps Evaluated | Status |
|-------|--------|-----------------|--------|
| [agpt 2B](agpt/2b/) | torchtitan DCP (BF16-master baseline + v1 256N async + v1 512N sync) | v1 256N through step-92,859 + v1 512N through step-39,600 | **🏁 Sync-mode workaround validated 2026-05-24** |
| [agpt 20B](agpt/20b/) | torchtitan DCP (BF16-master baseline + v1 512N sync + v1 256N) | v1 512N through step-6,050 + v1 256N through step-5,900 | **🏁 20B 512N sync beats 2B 256N async per token on every benchmark (2026-05-27)** -- see the RoPE note below |
| [agpt 2B (MDS)](agpt/2b-mds/) | Megatron-DeepSpeed SophiaG | steps 5K–140K (28 unique × 3 replicates) | Done — clean reference baseline |

> **Chain-state note (added 2026-08-31).** The "Steps Evaluated" column and the
> 2026-07-24 headline above are a July snapshot; the chains have since advanced
> and then STOPPED. Current disk-audited heads: **20B-256 step-12,000**,
> **20B-512 step-10,600**, both idle since 2026-08-26; **2B-256 COMPLETE at
> step-92,859** and **2B-512 COMPLETE at step-46,429** (2.68687, 4.674T, 100% of
> budget). Production last trained 2026-08-26. Nothing here is live -- see
> [`production/README.md`](../production/README.md) for the authoritative state.
>
> **Superseded 2026-12-04:** the "idle since 2026-08-26" heads above are
> stale. Training resumed in umbrella jobs from 2026-10; heads after
> `9146603` (journal 2026-12-03): 20B-512 fixedpos `step-12000`, 20B-256
> fixedpos `step-24300`, 2B `REAL` fixedpos `step-45900`, 4B v2 `step-43500`,
> 10B v2 `step-27100`, 20B `step-3000` fork `step-4000`. See the 2026-12
> table above for their evals.
>
> **RoPE note on the 20B row (added 2026-08-17).** Both step figures above
> (512N step-6,050, 256N step-5,900) sit past those chains' RoPE-convention
> switches (4,401 and 3,101), so the numbers behind that headline came from
> wrongly-permuted exports. The direction is favourable -- corrupted exports
> UNDERSTATE the model, measured at up to -0.089 on ARC-C and growing with
> training -- so the "20B beats 2B per token" claim is if anything
> conservative. But it was made on data now known to be unreliable, and
> `rope-flavor-mismatch.md` names this specific comparison as confounded, so
> it should be re-derived from the corrected exports rather than assumed to
> survive. The re-eval sweep is producing them now; the 2B-256 side needs no
> redo (that chain never switched).
> *(2026-08-31: the sweep completed -- 72/72 with 32 series, per the
> 2026-08-21 session record -- and the corrected data is what
> `all_production_evals.svg` now plots. The comparison itself has still not
> been re-derived from the corrected exports.)*

## Pipelines

```
# torchtitan DCP runs
DCP checkpoint → eval/convert_to_hf.py → HF safetensors → lm-eval (vLLM for 2b/20b in convert_and_eval.sh; HF backend for 2b_50k/12b2a and the v2 drivers)

# Megatron-DeepSpeed runs
mp_rank_00_model_states.pt → eval/mds_to_hf.py → HF safetensors → lm-eval (HF backend, XPU)
```

See `scripts/eval/convert_and_eval.sh` (DCP) and `scripts/eval/eval_mds_sweep.sh` (MDS)
for the end-to-end scripts.

> **RoPE flavor caveat (2026-12-04).** `convert_to_hf.py --model_flavor` is
> required and must match how the converted STEP was trained: `2b`/`20b`
> (complex) or `2b_real`/`20b_real` (cos_sin), per the registry in
> [rope-flavor-mismatch.md](../guides/known-bugs/rope-flavor-mismatch.md) or
> `scripts/eval/rope_flavor_for_step.py`. `convert_and_eval.sh` accepts only
> `--model {2b|20b|2b_50k|12b2a}` and passes `--model_flavor "${MODEL}"`
> (L94, L171), i.e. always complex. A cos_sin step (20B-512 >= 4401, 20B-256
> >= 3101, 2B-512 >= 30401, every `_real` production seat) converted through
> it is a silently corrupt export. Aggregate with
`eval/aggregate_evals.py --model {2b,20b,2b-mds}`.

The same DCP pipeline supports the custom 12B-total/2B-active AGPT MoE model;
see the [AGPT MoE HF export guide](../guides/agpt-moe-hf-eval.md).

> Note: the canonical chart/table path is now `scripts/update_all_charts.sh`
> (via the per-model `docs/evals/agpt/{2b,20b}/plot_eval_overview.py`), which
> `scripts/refresh_all.sh` runs automatically. `aggregate_evals.py` remains a
> manual fallback aggregator.

## Environment

- **Module:** `frameworks/2025.3.1` (bare, no user venv)
- **Must set:** `HF_HUB_ENABLE_HF_TRANSFER=0`
- **Device:** `--device xpu`
- **Do NOT** use `ezpz_setup_env` — the user venv has transformers 5.6.2
  which breaks lm-eval's HF backend

## Eval matrix (2026-11-16)

[`eval-matrix/eval-matrix-2026-11-16.md`](eval-matrix/eval-matrix-2026-11-16.md): checkpoint inventory, results schema, and the plan for MMLU/commonsense/CoT across the CPT and SFT ladders. `scripts/eval/aggregate_eval_matrix.py` reads and writes the CSVs in that folder.
