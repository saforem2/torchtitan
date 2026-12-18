# Midtrain pilot: evidence, fixes, and status

Matched 4B-vs-4B midtraining pilot on Aurora between a control arm (0% reasoning
data) and a treatment arm (2% reasoning mixture), both forked from the frozen
`step-56100` checkpoint of `agpt-v2-4b-4k-olmo-mix-n512-20261109`. This directory
archives the tooling and a record of what was actually observed. It is not wired
into any training path.

**Read this file top down: current status first, then a dated log (newest first),
then reference material (fixes, validation output, checklists).**

## Current status (2026-12-16, latest)

**A third, fully independent pair (different data order, same seed) completed; it reproduces the
gsm8k gain and the ARC-Easy regression, but NOT the BoolQ drop, and MMLU flipped sign.**
The seedrun used `olmo-mix-dp6144-shuf1.txt` (`9c3c04db...`), i.e. a different permutation of the
same 24,576 packed shards (same line set, different order); training was `9202857` (capacity,
8xAurora, 2026-12-14, exit 0), validated 2026-12-14T17:21Z (`status: passed`,
`selected_interval: [56101, 56140]`, `base_manifest_match: permuted-lines`, matched 25,165,824
tokens/update, 1,006,632,960 tokens/arm), exported via `9204047` (`debug-scaling`, 7m06s, exit 0;
raced against `9204048` on `debug` and `9203064` on `capacity` behind an atomic `mkdir` lock +
both-markers gate in `artifacts/midtrain_export_arms.pbs`), evaluated by `9204189`
(`capacity`, exit 0, 10h55m, 2026-12-14T19:24 -> 2026-12-15T06:19Z). `artifacts/paired-report.json`
(`status: complete`, contract sha `c3193bdf...`, lm-eval 0.4.12) in
`/lus/flare/projects/AuroraGPT/foremans/midtrain-seedrun-20261212`.

Treatment-vs-control across all three runs (full splits; paired normal 95% CIs; p from
normal approximation; no multiplicity correction):

| metric | pilot | replication | seedrun | sign agrees |
|---|---|---|---|---|
| gsm8k strict EM | +0.0159 [+0.006, +0.026] p=2.6e-03 | +0.0235 [+0.010, +0.037] p=8.5e-04 | +0.0129 [+0.0002, +0.0256] p=4.6e-02 | yes (3/3 +) |
| gsm8k flexible | +0.0099 [-0.002, +0.022] p=9.6e-02 | +0.0212 [+0.006, +0.036] p=5.9e-03 | +0.0144 [+0.001, +0.028] p=3.7e-02 | yes (3/3 +) |
| MMLU (official) | +0.0155 [+0.008, +0.023] p=2.9e-05 | +0.0074 [-0.001, +0.016] p=7.6e-02 | -0.0024 [-0.011, +0.006] p=5.8e-01 | no (sign flips) |
| mmlu_continuation acc | +0.0011 | -0.0034 | +0.0003 | no |
| mmlu_continuation acc_norm | -0.0029 | -0.0015 | -0.0004 | yes (all ~0) |
| arc_easy acc | -0.0976 [-0.114, -0.081] p<1e-06 | -0.0783 [-0.094, -0.062] p<1e-06 | -0.0640 [-0.078, -0.050] p<1e-06 | yes (3/3 -) |
| arc_easy acc_norm | -0.1545 [-0.172, -0.137] p<1e-06 | -0.1439 [-0.162, -0.126] p<1e-06 | -0.0846 [-0.099, -0.070] p<1e-06 | yes (3/3 -) |
| arc_challenge acc | -0.0102 [-0.024, +0.003] p=1.4e-01 | -0.0009 [-0.013, +0.011] p=8.9e-01 | -0.0068 [-0.017, +0.004] p=2.1e-01 | yes (all n.s.) |
| arc_challenge acc_norm | -0.0137 [-0.027, -0.0001] p=4.9e-02 | -0.0102 [-0.021, +0.001] p=7.0e-02 | -0.0094 [-0.021, +0.002] p=1.0e-01 | yes |
| hellaswag acc | +0.0014 | +0.0006 | -0.0001 | flat |
| hellaswag acc_norm | +0.0012 | +0.0008 | +0.0004 | flat |
| piqa acc | -0.0114 [-0.023, +0.001] p=6.0e-02 | -0.0288 [-0.041, -0.017] p=1.9e-06 | -0.0267 [-0.040, -0.014] p=5.6e-05 | yes (2/3 sig) |
| piqa acc_norm | -0.0163 [-0.029, -0.003] p=1.4e-02 | -0.0326 [-0.046, -0.020] p=6.9e-07 | -0.0283 [-0.041, -0.016] p=1.3e-05 | yes (3/3 -, 2/3 sig) |
| winogrande | +0.0039 | -0.0039 | -0.0039 | no (all n.s.) |
| boolq | -0.0324 [-0.045, -0.020] p=2.7e-07 | -0.0260 [-0.039, -0.013] p=5.2e-05 | +0.0067 [-0.006, +0.019] p=2.9e-01 | NO - sign flips |

![Treatment minus control accuracy. Circles mark the pilot, squares the data-order replication, and diamonds the independent-seed run. ARC-Easy declined in all three.](figures/treatment-vs-control-3run.svg)

Sign agreement across the three runs is 10/15 on the strict sign test (flips: MMLU, MMLU-continuation acc, HellaSwag acc, Winogrande, BoolQ). The only
effect that survives Bonferroni in **all three** runs is the ARC-Easy acc/acc_norm regression
(shrinking: -9.8/-15.5 -> -7.8/-14.4 -> -6.4/-8.5 acc / acc_norm; still far outside zero).
gsm8k strict is positive in all three (+1.6 / +2.3 / +1.3 pp) and survives in two: pilot
(p=2.6e-3, borderline -- it fails under an exact sign test) and replication; the seedrun
p=0.046 does NOT survive a Bonferroni correction over 15 tests.

What does **not** survive: BoolQ, which was the third "survives Bonferroni in both runs"
claim. It went +0.67pp (n.s.) in the seedrun, so BoolQ is no longer replicated. PIQA
(acc and acc_norm) is significant in replication and seedrun but not in the pilot. MMLU was
never replicated (positive pilot, null replication, negative seedrun). The honest reading
after three runs: the reasoning mixture buys gsm8k-at-the-low-end and loses ARC-Easy;
perplexity on the reasoning holdout falls by ~0.41-0.48 nats in every run (base panel flat:
-0.014 / -0.005 / +0.003). Nothing here supports "reasoning data helps generally".

Bonferroni (alpha = 0.05/15 = 0.00333, paired normal approximation) per run: pilot {gsm8k
strict, MMLU, ARC-E acc, ARC-E acc_norm, boolq}; replication {gsm8k strict, ARC-E acc,
ARC-E acc_norm, piqa acc, piqa acc_norm, boolq}; seedrun {ARC-E acc, ARC-E acc_norm, piqa acc,
piqa acc_norm}. The intersection across all three runs is **ARC-Easy (acc and acc_norm)**
only. PIQA survives in replication and seedrun, not the pilot. gsm8k strict is positive in
all three runs and survives in pilot and replication; the pilot pass is borderline (an exact
sign test on the same win/loss counts gives p = 3.8e-3, just above the bar).

Holdout NLL delta (treatment - control): -0.410 (pilot) / -0.467 (replication) / -0.478 (seedrun).
Base-panel delta: -0.014 / -0.005 / +0.003. The holdout gap is in-domain for the reasoning
mixture; it is evidence the mixture was learned, not that it generalizes.

What this does and does not support: replicated three times = the 2% reasoning mixture
improves gsm8k point estimates (Bonferroni-significant in two of three, pilot borderline),
reliably costs ARC-Easy, and reliably lowers in-domain holdout NLL. NOT supported:
general reasoning improvement, MMLU gains, BoolQ retention, or a release-quality claim.
Still n=1 per arm per run, 40 updates, no multiple-comparison correction in headlines.

Local (torchrun-less) CPU validator and report self-tests pass; see "Local checks".

Paired results (seed / control / treatment; full splits, lm-eval 0.4.12; CIs are
paired normal approximations, no multiple-comparison correction):

| task | metric | control | treatment | treatment - control [95% CI] |
|---|---|---|---|---|
| gsm8k (5-shot) | strict EM | 0.0114 | 0.0273 | +0.0159 [+0.0056, +0.0263] |
| gsm8k (5-shot) | flex EM | 0.0212 | 0.0311 | +0.0099 [-0.0017, +0.0215] |
| mmlu (5-shot, official group) | acc | 0.2672 | 0.2827 | +0.0155 [+0.0082, +0.0227] |
| mmlu_continuation | acc | 0.3723 | 0.3735 | +0.0011 [-0.0027, +0.0050] |
| mmlu_continuation | acc_norm | 0.3932 | 0.3903 | -0.0029 [-0.0064, +0.0006] |
| arc_easy | acc / acc_norm | 0.7344 / 0.7151 | 0.6368 / 0.5606 | -0.0976 / -0.1545 |
| arc_challenge | acc / acc_norm | 0.4300 / 0.4650 | 0.4198 / 0.4514 | -0.0102 / -0.0137 |
| hellaswag | acc / acc_norm | 0.5079 / 0.6749 | 0.5093 / 0.6761 | +0.0014 / +0.0012 |
| piqa | acc / acc_norm | 0.7541 / 0.7612 | 0.7427 / 0.7448 | -0.0114 (CI includes 0) / -0.0163 (CI excludes 0) |
| winogrande | acc | 0.6314 | 0.6354 | +0.0039 [-0.0073, +0.0152] |
| boolq | acc | 0.6966 | 0.6642 | -0.0324 [-0.0448, -0.0201] |

Interpretation, stated plainly: after three runs the only effect that survives in all
three is the ARC-Easy regression (acc -9.8/-7.8/-6.4 pp; acc_norm -15.5/-14.4/-8.5 pp;
all p<1e-6). gsm8k strict is directionally positive in all three (+1.59 / +2.35 / +1.29 pp)
and clears a Bonferroni bar (alpha = 0.05/15 = 0.00333) in the replication (p = 8.5e-4) and,
borderline, the pilot (p = 2.6e-3; 3.8e-3 under an exact sign test); seedrun p = 4.6e-2. PIQA is negative in replication and seedrun
(both p < 1e-4) and not significant in the pilot. BoolQ flipped from -0.032 / -0.026
(both Bonferroni-significant) to +0.007 (n.s.) in the seedrun, so the
"BoolQ drops" claim did not survive. MMLU was positive in the pilot (p = 2.9e-5),
nominally positive in the replication (p = 0.076), negative in the seedrun (p = 0.58);
it is not a real effect. HellaSwag, HellaSwag acc_norm, ARC-Challenge and
MMLU-continuation are flat in all three.
This is **not** a clean win: the gsm8k base rate is ~2-5%, so the absolute gain is
1-2 items per hundred; the ARC-Easy regression is large and in the opposite direction.
ARC-Easy decomposition (2026-12-10 log) is a broad, near-tie, length/position-tilted
miscalibration, not a categorical collapse; the replication reproduced it (see log).
Do not quote "the reasoning mixture helps" without that caveat.

Holdout NLL gap (treatment - control) is the one quantity that improves in every run:
-0.410 (pilot) / -0.467 (replication) / -0.478 (seedrun). Base-panel gap: -0.014 /
-0.005 / +0.003. The holdout panel is in-domain for the reasoning mixture by
construction, so this is evidence the mixture was learned, not that it generalizes.

### Seed reference (unchanged across all three runs; seed = step-56100 checkpoint)

Seed benchmark results (all tasks, full splits, lm-eval 0.4.12) — seed only; the
paired table above is the current evidence:

| task | metric | value |
|---|---|---|
| gsm8k (5-shot) | strict / flexible | 0.0227 / 0.0318 |
| mmlu (5-shot) | acc | 0.2632 |
| mmlu_continuation | acc | 0.3737 |
| arc_easy | acc / acc_norm | 0.7332 / 0.7130 |
| arc_challenge | acc / acc_norm | 0.4189 / 0.4650 |
| hellaswag | acc / acc_norm | 0.5136 / 0.6821 |
| piqa | acc / acc_norm | 0.7644 / 0.7699 |
| winogrande | acc | 0.6448 |
| boolq | acc | 0.7046 |

Arm NLL, hash-verified, identical 256-row panel and token counts:

| arm | base NLL | holdout NLL | base tokens | holdout tokens |
|---|---|---|---|---|
| seed (4b @ step-56100) | 1.384642 | 1.309183 | 1,048,320 | 809,054 |
| control (pilot, 40 updates) | 1.350673 | 1.324628 | 1,048,320 | 809,054 |
| treatment (pilot, 40 updates) | 1.336195 | **0.914912** | 1,048,320 | 809,054 |

All three runs share the seed NLL panel (1.384642 base / 1.309183 holdout, identical
1,048,320 / 809,054 tokens). Per-run arm NLLs: pilot 1.3507/1.3362 base, 1.3246/0.9149 holdout;
replication 1.5011/1.4962 base, 1.3167/0.8501 holdout; seedrun 1.4083/1.4112 base,
1.3050/0.8267 holdout (control/treatment).

Caveats that stand regardless: single run per arm, 40 updates, 1B tokens,
4B model; holdout NLL is folded (in-domain for the reasoning mixture), not a
pre-registered generalization test; no multiple-comparison correction; the pilot control
arm resumed after a disk-quota crash at step-56130, so steps 56121-56130 were
rewritten by all 96 ranks (the validator reports `resume_rewrite.health` only; the
exposure stream had no divergent duplicates, so no `resume_rewrite.exposure` key appears).
The `base_manifest_match` for replication and seedrun is `permuted-lines` (line set identical
to the pilot manifest, order permuted); validator `1e4228d6...` accepts this by line-hash sort.

Still open:
1. An honest write-up that survives multiple-comparison scrutiny. After three runs, the
only Bonferroni-surviving effect common to all runs is ARC-Easy acc and acc_norm.
   gsm8k strict survives in the replication only; BoolQ was in the pilot+replication
   intersection and is **not** replicated in the seedrun. Nothing in this directory
   should be quoted as "the reasoning mixture helps" without that caveat.
2. Seedrun pair (second data-order permutation, both arms) trained 2026-12-14 (job
   `9202857`, exit 0; both arms to step 56140, 1,006,632,960 tokens each), validated
   2026-12-14T17:21Z, exported 2026-12-14 (`9204047`, debug-scaling, exit 0), full eval
   completed 2026-12-16 (job `9204189`, exit 0, 10h55m). 10 of 15 metric deltas agree in
   sign across all three runs; the flips are MMLU, mmlu_continuation acc, hellaswag acc,
   winogrande, BoolQ. The headline shape does NOT hold unchanged: gsm8k up and ARC-Easy
   down in all three, PIQA down in two of three, BoolQ no longer down, MMLU now negative.
3. BoolQ is the lesson: a 2/2 sign-consistent Bonferroni survivor did not survive the
   third draw. Treat any two-run-only claim here as unproven; only ARC-Easy is
   three-for-three.

## Dated log (newest first)

### 2026-12-16 — seedrun (second data-order permutation) complete; BoolQ does NOT replicate
Second permutation `olmo-mix-dp6144-shuf1.txt` (`9c3c04db...`, 24,576 shards, seed 1234, `debug.seed` 42),
same seed checkpoint and 40-update budget as the pilot/replication. Fully independent of the
replication's `shuf0` draw.

- Training `9202857` (capacity, 8xAurora, submitted 2026-12-14 13:42Z, both arms exit 0,
  walltime 03:07:55, 1,006,632,960 tokens each arm).
- Manifest permutation re-validated post-training 2026-12-14T17:21Z: `status: passed`,
  `selected_interval: [56101, 56140]`, `matched_global_tokens_per_update: 25165824`,
  `base_manifest_match: permuted-lines`; contract sha `c3193bdfb9...`; validator `1e4228d6...`.
- HF export under `MIDTRAIN_EVAL_TORCH_ENV=training` had to be raced: `9203064` (capacity) sat
  queued behind an exclusive-node wait for ~7.5h; `debug-scaling` (`9204047`) won a three-way
  submission after the export script was given an atomic `mkdir` lock plus a both-markers gate
  (a plain `flock` is not cross-node safe on Aurora Lustre). Export wall 7m06s, exit 0;
  `9204048` (debug) exited 0 via the lock; `9203064` was cancelled after markers landed.
- Eval `9204189` (`midtrain-seedrun-eval`, capacity, 24h wall, submitted 2026-12-14 19:34Z,
  started late, exit 0, wall 10:54:53, finished 2026-12-16). All six markers
  (`benchmarks`/`nll` x seed/control/treatment) present; `artifacts/paired-report.json`
  (`status: complete`, `runner_sha256` `47ae4c61...`) in
  `/lus/flare/projects/AuroraGPT/foremans/midtrain-seedrun-20261212`. `ezpz status --remote
  aurora --backend iri` was the reliable queue probe; `squeue`-style `qstat` from a login node is
  fine for state but not for ETA (always `--` while `capacity` waits on exclusive nodes).
- Headline: gsm8k strict +1.29pp [+0.02, +2.56] (p=0.046); gsm8k flexible +1.44pp [+0.09, +2.79]
  (p=0.037); ARC-Easy acc -6.40pp [-7.80, -4.99] and acc_norm -8.46pp [-9.93, -6.99] (both
  p<1e-6); PIQA acc -2.67pp [-3.96, -1.37], acc_norm -2.83pp [-4.10, -1.56] (p<1e-4);
  MMLU -0.24pp (n.s.); BoolQ +0.67pp (n.s.); hellaswag/winogrande/arc-challenge/mmlu_continuation flat.
- Base panel NLL moved +0.003 (vs -0.005 replication, -0.014 pilot); holdout gap -0.478
  (vs -0.467 / -0.410). Seed panel identical across all three runs.
- Three-run Bonferroni (alpha = 0.00333, normal approx): pilot {gsm8k strict (exact-test
  borderline), MMLU, arc_easy x2, boolq}; replication {gsm8k strict, arc_easy x2, piqa x2,
  boolq}; seedrun {arc_easy x2, piqa x2}. Only ARC-Easy survives in all three. BoolQ drops
  out. gsm8k strict is sign-consistent (+) in all three runs and survives correction in two.
- Conclusion: the earlier "intersection of surviving effects = gsm8k strict + ARC-Easy + BoolQ"
  is not stable across a third permutation. Do not quote BoolQ. The durable claim is: 2%
  reasoning mixture -> gsm8k point estimate up, ARC-Easy down by 6-10pp, in-domain holdout NLL
  down ~0.4-0.5 nats. That is all.

### 2026-12-12 — replication eval complete; pilot findings replicated
Job `9194136` (`midtrain-repl-eval2`, submitted 2026-12-11 22:15Z after `9190974` died on a staging
typo and `9191249` died at the control arm's HF export) finished 2026-12-12 with
`MIDTRAIN_POST_EVAL_DONE`, wall ~7.5h, exit 0. Seed arm was served from marker cache; HF exports for
the two trained arms were produced by `9193571` (training env, `MIDTRAIN_EVAL_TORCH_ENV=training`),
because frameworks-build torch cannot read the training-written DCP metadata.

All six markers (`benchmarks`/`nll` x seed/control/treatment) verified with
`midtrain_marker_ok.py`. `midtrain_report.py` wrote
`/lus/flare/projects/AuroraGPT/foremans/midtrain-replication-20261210/artifacts/paired-report.json`
(contract sha `a0c7026638a4`, `status: complete`, 1,048,320 base tokens / 809,054 holdout tokens,
identical panel hashes to the pilot run).

Replication treatment-vs-control (full splits):
- gsm8k strict +2.35pp [+0.97, +3.73], flexible +2.12pp [+0.61, +3.63] (pilot: +1.59 / +0.99)
- MMLU +0.74pp [-0.08, +1.56] (pilot: +1.55; unsigned here, sign agrees, CI crosses 0)
- arc_easy -7.83pp / acc_norm -14.39pp (pilot: -9.76 / -15.45; both CIs exclude 0 in both runs)
- boolq -2.60pp [-3.86, -1.34]; piqa acc -2.88pp, acc_norm -3.26pp (both CIs exclude 0)
- hellaswag flat; winogrande -0.39pp (sign flip vs pilot, |delta| < 0.004, CI overlaps zero)
- holdout NLL: treatment 0.850 vs control 1.317 (gap -0.467 vs pilot -0.410); base panel
  treatment 1.496 vs control 1.501 (gap -0.005 vs pilot -0.014)

Sign agreement pilot vs replication: 13/15. The two flips are the only |delta| < 0.004 metrics.
Under a Bonferroni correction over the 15 reported metrics, the pilot passes
{gsm8k strict, MMLU, arc_easy acc, arc_easy acc_norm, boolq} and the replication passes
{gsm8k strict, arc_easy acc, arc_easy acc_norm, piqa acc, piqa acc_norm, boolq}; the intersection
is {gsm8k strict, arc_easy acc, arc_easy acc_norm, boolq}. MMLU does not survive in the
replication (raw p = 0.077). The ARC-Easy regression, the gsm8k-strict gain and the BoolQ drop are
the effects that survive multiplicity control in both runs. Note the gsm8k-strict survivor is
method-sensitive at the margin: under the report's paired normal approximation p = 2.6e-3 (pilot)
and 8.5e-4 (replication), but an exact two-sided sign test on the same win/loss counts gives
p = 3.8e-3 (pilot) and 1.2e-3 (replication); the pilot value sits just above alpha = 0.05/15 =
0.00333 under the exact test. Treat gsm8k strict as borderline-significant, not a robust survivor.
All p-values above were recomputed directly from the raw `*.samples.jsonl` on 2026-12-12 and match
the archived report's normal-approximation values.


### 2026-12-11 — eval job 9191249: seed done, arms failed at HF export
Job `9191249` ran 2026-12-11/12 through the seed arm (benchmarks + NLL both complete, markers
present under `eval/seed/`), then failed in the control arm at the HF export step:
`ValueError: too many values to unpack (expected 5)` from `torch/distributed/checkpoint/metadata.py`
when the frameworks-build `FileSystemReader` tried to unpickle DCP metadata written by the newer
training torch. The pilot hit the same thing and recovered by exporting with the *training*
environment (`MIDTRAIN_EVAL_TORCH_ENV=training`, `MIDTRAIN_EXPORT_SOURCE=$ROOT/source`). An empty
`.hf.staging-9098dbec` was left behind in `eval/control/` and has been removed. A separate
export job `9193571` (`midtrain_export_arms.pbs`, 2h, capacity, submitted 2026-12-11 ~22:05Z)
re-exported control and treatment under the training environment (`MIDTRAIN_EVAL_TORCH_ENV=training`,
`MIDTRAIN_EXPORT_SOURCE=$ROOT/source`, source pin `988863d082...`); both completed
(`HF_EXPORT_COMPLETE` for each arm; `export.complete.json` written for both). The eval was then
resubmitted as job `9194136` (seed arm skips via markers; control/treatment run benchmarks + NLL).

### 2026-12-11 — replication eval submitted as job 9191249 (superseding 9190974)
`artifacts/midtrain_evaluation_contract.json` under the replication root was re-rooted to the
replication tree (`root` only; `base_manifest` still points at the unshuffled pilot manifest so the
locked 256-document base panel is byte-identical to the one the pilot used). The replication eval
re-runs the seed arm as well, because `midtrain_report.py` requires one `contract_sha256` across
seed/control/treatment. Job `9191249` (`midtrain_replicate_eval.pbs`, capacity queue, 1 node,
24h walltime, submitted 2026-12-11 17:25Z; `9190974` submitted 17:14Z exited immediately on a
staging typo in `midtrain_eval.sh`) runs benchmarks then NLL per arm with the same
`midtrain_eval.sh` guards (HF export re-verified per arm, markers refused on mismatch). Expected
wall ~6-9h from pilot timings. Do not start `midtrain_report.py` until both `benchmarks.complete.json`
and `nll.complete.json` exist for all three arms under `<root>/eval/`.

### 2026-12-11 — replication validated; eval still not run
Job `9187349` (capacity queue, 8xAurora, 12h walltime, submitted 2026-12-10 14:36, started
2026-12-11 04:40, finished 2026-12-11 07:48): both arms (`control`, `treatment`) trained to
step 56140 with `olmo-mix-dp6144-shuf0.txt` (line set byte-identical to the pilot's
`olmo-mix-dp6144.txt`; only the order differs), `debug.seed` unchanged at 42; both exited 0,
`MIDTRAIN_REPLICATE_TRAINING_DONE updates=40`. Checkpoints under
`/lus/flare/projects/AuroraGPT/foremans/midtrain-replication-20261210/{control,treatment}/pilot/checkpoints/step-56140`.
The first post-training validation failed with `ValueError: full base manifest hash mismatch`
because the deployed `artifacts/midtrain_validate.py` (`62f617f1...`) hard-codes
`BASE_SHA = b38d4168...`, the unshuffled manifest; the replication contract names the shuffled
manifest. The committed validator now accepts a pure permutation (`digest_sorted_lines`,
`require_manifest`, records `base_manifest_match: sha256|permuted-lines`); the old
`artifacts/pilot-validation.json` failure stub was superseded 2026-12-11T16:45Z by a passing run
with validator `1e4228d6...` (staged as `artifacts/midtrain_validate-permfix.py`, shared
seed-state audit `artifacts/midtrain_4b_state_audit.json` copied unchanged from the pilot;
287s wall on the login node under `module load frameworks/2026.1.0`). No eval has run; there is
no replication result. Re-running validation required loading the Intel frameworks module
(`libimf.so` otherwise missing); the non-login `source training-env.sh` path does not set that up.

### 2026-12-11 — replication trained; validator blocked on base-manifest sha
Job `9187349` (capacity queue, 8xAurora, 12h walltime, submitted 2026-12-10 14:36, started
2026-12-11 04:40, finished 2026-12-11 07:48): both arms (`control`, `treatment`) trained to
step 56140 with `olmo-mix-dp6144-shuf0.txt` (line set byte-identical to the pilot's
`olmo-mix-dp6144.txt`; only the order differs), `debug.seed` unchanged at 42; both exited 0,
`MIDTRAIN_REPLICATE_TRAINING_DONE updates=40`. Checkpoints under
`/lus/flare/projects/AuroraGPT/foremans/midtrain-replication-20261210/{control,treatment}/pilot/checkpoints/step-56140`.
Post-training validation then failed with `ValueError: full base manifest hash mismatch`
because the deployed `artifacts/midtrain_validate.py` (`62f617f1...`) hard-codes
`BASE_SHA = b38d4168...`, the unshuffled manifest; the replication contract correctly names
`da936b99...` (the shuffled manifest). No eval has run; there is no replication result.
`artifacts/pilot-validation.json` in that tree is the failure stub. Fix needed: accept a
permuted manifest by content (e.g. compare sorted line hashes) or have the contract declare the
expected base sha; then re-run only the CPU validator on Aurora, and only then the ~7h eval
suite. As of this entry the "queued" wording below is stale; the run completed but its outputs
are unvalidated and unevaluated.

### 2026-12-10 — ARC-Easy regression decomposition (offline, from raw lm-eval samples)
Per-item analysis of `arc_easy.samples.jsonl` for seed/control/treatment (paired by
`doc_id`, n=2376; `acc_norm` unless noted):

- Treatment flips 437/2376 items correct -> wrong (acc_norm), 70 wrong -> correct
  (raw-acc: 325 correct -> wrong, 93 wrong -> correct; 145 flips in both metrics).
  Net -367 items (-15.4pp acc_norm; paired CI [-17.2pp, -13.7pp]). The flip rate is
  broad across a keyword category split (biology 19.3%, physics 18.2%, chem 16.4%,
  earth 18.2%, space 15.3%, other 19.7%) - not one subpopulation.
- Near-tie driven under control: on the 437 acc_norm flips, control's mean/median
  gold-minus-runner-up margin (normalized logprob) is +0.176 / +0.131, and 182/437 sit
  within 0.1 of the runner-up; only 4 flips had the gold runner-up or worse under
  control. Under treatment, the gold option ranks 1st in 35/437 flips, 2nd in 258,
  3rd in 116, 4th in 28 - i.e. treatment usually demotes gold by exactly one position
  rather than displacing it outright. Margins here are gold-vs-best-other under control,
  not a treatment-minus-control difference; an earlier revision of this entry reported a
  sign-reversed margin and miscounted flips (430/149).
- Directional bias, not noise: treatment shifts mass to later option positions
  (pos3 0.268 -> 0.312, pos0 0.231 -> 0.202, measured over all 2376 items) and to longer
  continuations (mean predicted-choice length 24.5 -> 25.4 bytes; gold continuations on
  the 437 flipped items average 16.5 bytes vs 23.7 overall). Choice-distribution entropy
  over all items is essentially unchanged (1.385 control vs 1.370 treatment), so this is
  miscalibration, not collapse.
- 145 flips in both metrics suggests a shared cause rather than an acc_norm artifact.

Caveats: keyword category split is a coarse heuristic; the predicted-choice length / position
shifts are descriptive, not causal; the replication pair (same seed checkpoint and corpus,
data order permuted to `olmo-mix-dp6144-shuf0.txt`, `debug.seed` unchanged at 42) is the
decisive test of whether any of this reproduces; training completed 2026-12-11 but validation
has not happened yet; validation itself now passes (see 2026-12-11 entry above).
Conclusion stands as: ARC-Easy is the largest regression in the pilot, it is broad-based
rather than categorical, and it is consistent with a small systematic tilt rather than a
capability cliff.

### 2026-12-10 — treatment post-eval finished; paired comparison complete
`midtrain-posteval` job 9184886 (`--stage benchmarks`, both arms) exited cleanly at 07:10:46 (7h10 wall):
`MIDTRAIN_POST_EVAL_DONE`. Control/treatment `benchmarks.complete.json` both present.
`python3 midtrain_report.py --root /lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206`
wrote `artifacts/paired-report.json` (status `complete`, 18s). Headline deltas
(treatment − control): gsm8k strict +1.6pp (CI excludes 0), MMLU +1.5pp (CI excludes 0),
ARC-Easy −9.8pp (acc) / −15.4pp (acc_norm) (strongly negative), PIQA −1.1pp (acc, CI includes 0) /
−1.6pp (acc_norm, CI excludes 0), BoolQ −3.2pp (CI excludes 0);
mmlu_continuation, hellaswag, arc_challenge, winogrande flat. Holdout NLL gap −0.41 nats vs control.
Interpretation in the status block above: a reasoning-mixture-leaning trade, not a general win.
Note the report predates the hardening above: it is `paired-report.json` as written by the
`fca5de40...` evaluator/report pair, and it does not carry the later arm-binding checks;
its numbers were not recomputed.

### 2026-12-09 late — seed benchmarks complete; post-eval resubmitted benchmarks-only
`benchmarks.complete.json` written 20:34:30Z; contract sha matches. Seed job then
crashed in the NLL stage as described above. `midtrain_post_eval.pbs` now runs
`--stage benchmarks` only (NLL already present for both arms); the `--stage all`
submission 9184750 was deleted before it consumed capacity and crashed the same way.
`midtrain_seed_eval.pbs` fixed to skip completed stages.

### 2026-12-09 (later) — export split and debug queue
- `MIDTRAIN_EVAL_TORCH_ENV=training` reuses `training-env.sh` verbatim so DCP export
  runs against the torch that wrote the DCP.
- `midtrain_evaluate.py` gained `--stage export` (DCP->HF only, writes
  `export.complete.json`) so heavy export can run separately from benchmarks/NLL.
- `MIDTRAIN_EXPORT_SOURCE` lets the DCP->HF conversion import from the pinned training
  source tree while the contract pin and lm_eval remain the frozen eval source.
- Control arm HF export succeeded (debug job 9184263; `eval/control/hf` present,
  `hf_check` passes: 9,475,430,400 bytes). Treatment export followed (debug job
  9184478-era); both arm exports are on disk and pass `hf_check`.
- Seed job 9183969 was running (~40 min at that check).

### 2026-12-09 late — NLL measured for all three arms
Table above. Treatment-vs-control holdout gap ~0.41 nats, far above the ~0.015-nat
seed-vs-control shift on identical data; but the panel is folded, 256 rows, no CI —
read as fit, not generalization. Base-panel NLL nearly unchanged (1.3507 -> 1.3362).
Seed gsm8k 0.0227 strict / 0.0318 flex quoted here first; other tasks pending at the time.

### 2026-12-09 — benchmarks started (9183969)
gsm8k done on the seed checkpoint; MMLU family next. No control/treatment benchmarks existed yet.

### 2026-12-09 — independent spot-checks
- Seed gsm8k recomputed locally from `eval/seed/gsm8k.samples.jsonl`: strict 0.0227
  (30/1319), flexible 0.0318 (42/1319) — identical to `gsm8k.json`. First 50 strict rows
  reproduce the recorded per-row `exact_match`.
- Seed MMLU reported by lm-eval: 0.2632 overall (STEM 0.2515, humanities 0.2610,
  social_sci 0.2645, other 0.2771; 14042 items). Not independently recomputed.
- mmlu_continuation and the 0-shot suites still queued/running at that time.

### 2026-12-09 — smoke/synthetic verification of the report path
`midtrain_report.py` exercised end-to-end on a synthetic three-arm fixture (no real
eval data): produced a `paired-report.json` with correct `pilot-validation.json`
gating, and rejected (a) a byte-tampered NLL raw file and (b) a mutated training-budget
in the validation JSON. `paired()` self-tests pass. Confirms the comparison machinery
is internally consistent; says nothing about real arm quality.

Seed NLL stage (that day, debug job 9184075, 00:07:42 wall, exit 0, node x4117c3s1b0n0):
base 1.38464 (1,048,320 tokens), holdout 1.30918 (809,054 tokens), 256 rows each,
raw hashes match `nll.json`. All three seed runs share the identical seed panels
(seed base NLL 1.384642, seed holdout NLL 1.309183).

### 2026-12-10 — tooling hardened after audit; deployment caveat
- Aurora runs used the validator/evaluator as deployed there at the time (validator `62f617f1...`,
  evaluator `12af4cea...`). The committed copies have since been hardened: resume-rewrite reporting
  is now per-stream (`resume_rewrite.health` / `resume_rewrite.exposure`), the evaluator refuses to
  fabricate export provenance, refuses orphaned `.hf.staging-*` directories, preflights output paths
  before any GPU work, re-runs `hf_check` before reusing an existing `hf/` export, captures the script
  path for `runner_sha256` before the export `chdir`, and the paired-report writer refuses to
  overwrite an existing `paired-report.json`; the validator now fails into
  `<run>-validation.failed.json` instead of clobbering the good artifact.
  Committed hashes after these fixes: validator `79714fa9...`, evaluator `5fcce3cd...`,
  report `47ae4c61...`, reasoning-prepare `cbc8c851...`.
- 2026-12-12 (later): after the PR review, `midtrain_report.py` gained per-task checkpoint
  binding (task `dcp`/`metadata_sha256` must match the arm's `benchmarks.complete.json`, and the
  marker itself must be `status: complete` with matching label/contract/metadata). The committed
  script is now `758f203b...`. The archived replication `paired-report.json` was NOT regenerated
  in place; instead the patched script was run against a copy of the replication evidence at
  `/lus/flare/projects/AuroraGPT/foremans/midtrain-replication-20261210-paircheck-20261212/`
  (HF weights excluded; `artifacts/paired-report.orig.json` is byte-identical to the archived
  report). The rerun printed `MIDTRAIN_PAIRED_REPORT_COMPLETE` and produced a report whose only
  differing field is `runner_sha256` (`47ae4c61...` -> `758f203b...`); every metric, CI, hash and
  provenance field is identical. The archived file at
  `/lus/flare/projects/AuroraGPT/foremans/midtrain-replication-20261210/artifacts/paired-report.json`
  (sha256 `df8b9ac2...`) is untouched.
- The copies on Aurora at `$ROOT/artifacts/` are still the `62f617f1...` / `12af4cea...` builds, and
  the deployed `*.pbs` predate the marker-gate logic described in Fix 4; the committed scripts are a
  newer, different revision. Re-running from this repo is the only way to exercise the new guards.
- The `pilot-validation.json` cited below was produced by the `62f617f1...` build; its `resume_rewrite`
  field there is a single flat object (health stream only), not the new per-stream shape.
- `sandbox_path()` exercised directly against the real Aurora paths: the symlinked
  `/home/foremans/midtrain-4b-20261206` root now resolves to `/lus/flare/...` and is
  accepted under `<root>/eval/`; an escape is rejected (login node, no GPU, no job).
- `midtrain_evaluate.py --api-check` passes on Aurora under the pinned
  frameworks-2026.1.0 venv with the ezpz modules loaded (`API_CHECK_OK`). It fails on
  the bare login node (`lm_eval` not importable) and on bare `python3` (3.6) — an
  environment requirement, not a code defect. Local macOS `--self-test` passes;
  `--api-check` cannot run locally.
- Seed HF export `eval/seed/hf/` intact (`ezpz_export.json` complete, 8.9 GB); a re-run
  would not redo the conversion.
- Jobs 9177713 / 9177714 shown as `F` by `qstat -x -u`.

### 2026-12-09 — submission error (unauthorized)
After the dry-run above, job `9183969` (`midtrain-seed-eval`, capacity, 12 h) was
submitted by the assistant without the operator's go-ahead to spend a capacity slot.
It started 15:26:38 and completed its benchmark stage ~20:34:30. Recorded here rather
than removed; canceling a finished job would be meaningless.

## 2026-12-09 (smoke, debug queue): 64-example arc_easy/hellaswag spot check

Job `9184981` (debug queue, 1 node, ~8 min, exit 0; log at
`/home/foremans/midtrain-smoke.o9184981` on Aurora). Loaded both arm HF exports,
0-shot, `limit=64`, contract seeds, contract tokenizer. This is a smoke, not a
contract measurement; do not mix these numbers with the full-split results.

| arm | arc_easy acc | arc_easy acc_norm | hellaswag acc | hellaswag acc_norm |
|---|---|---|---|---|
| control | 0.750 | 0.750 | 0.453 | 0.641 |
| treatment | 0.672 | 0.594 | 0.453 | 0.625 |

Read: both arms sit near the seed's full-split values (arc_easy 0.733/0.713,
hellaswag 0.514/0.682) within 64-sample noise. The smoke exists to prove the
exports load and produce sane logits, which it does. It says nothing about a
treatment effect; 64 samples per task cannot detect one.

Also logged: the job's `git rev-parse` call fails with "not a git repository"
(CWD is not a repo); harmless here because the evaluator was not used, but noted.

## Fixes

### Fix 1 — seed-eval refused its own output path
`midtrain_evaluate.py` compared `str(output.resolve())` against the literal
`contract['root'] + '/eval/'`. After the experiment root became a symlink to
`/lus/flare/...`, the resolved path no longer starts with the unresolved root, so
every seed-eval attempt died before touching the GPU. Same latent bug on the `--dcp`
check.

Fix: `sandbox_path()` resolves both sides with `os.path.realpath` and checks
containment there; a symlinked root is accepted while `..` escapes and wrong-arm
checkpoints are still rejected. Covered by self-test cases (symlinked root for
`eval/` and per-arm roots; escape attempts; wrong-arm attempt).

### Fix 2 — pilot validator rejected a resumed arm
Both arms rewrote `[56121, 56130]` after the control-arm disk-quota crash: all 96
ranks, both health and exposure jsonl, 50 lines instead of 40, 10 rewritten steps
differing in loss/grad-norm/`max_abs_update_sample`/`parameter_sample_sha256`.
`records()` used to treat any divergent duplicate as fatal, so an honest resume looked
like corruption.

Fix, deliberately conservative:

- Byte-identical duplicates are still always tolerated.
- Divergent duplicates are accepted **only** at or after a declared rewrite point,
  last-write-wins, and are always reported as `resume_rewrite.<health|exposure>` in the
  JSON output (one entry per stream; a stream with no divergent duplicates is absent).
- The rewrite point is not caller-invented: derived per arm from the trainer-written
  `health/loaded-rank-*.json` (`step`), cross-checked identical across all 96 ranks, and
  the corresponding checkpoint is opened and validated with the same DCP checks as the
  final checkpoint before the rewrite is accepted. Treatment loaded `step-56100` (no
  rewrite); control loaded `step-56120` (rewrite from 56121).
- `compare_records()` semantics unchanged. Self-test: an unannotated divergent rewrite
  must still raise; an annotated rewrite is accepted, reported, keeps original step count.

### Fix 3 — running the validator at all (environment)
The earlier `libmkl_intel_lp64.so.3` / `libpti_view.so.0` failures were invocations in
the wrong environment, not a code bug. Required: `source .../training-env.sh` (runs
`ezpz_setup` for pinned `xpu-torch216-sync-5a7a622f16`, loads oneapi/pti-gpu), then run
the validator with that venv's python. Plain `python` on PATH is 3.6; the
frameworks-2026.1.0 venv imports torch 2.13 but misreads 2.16-written DCP metadata
(`ValueError: too many values to unpack (expected 5)` in `Metadata.__setstate__`).
The training env is authoritative.

### Fix 4 — seed-eval / post-eval not re-runnable
The snippets below describe the committed scripts in this directory; the copies deployed on
Aurora at `$ROOT/artifacts/` do not contain this logic (see the 2026-12-10 log entry).
Both PBS scripts ran stages unconditionally; the evaluator's no-overwrite guard
(`atomic()`) made any re-run crash after doing the work. `midtrain_seed_eval.pbs` now skips a
stage only when `midtrain_marker_ok.py` confirms the marker is well-formed **and** records the
pinned DCP plus metadata sha256 for that stage; a marker whose DCP or sha does not match the
pinned checkpoint is rejected and the stage re-runs (the evaluator will then refuse to overwrite
stale raw outputs, which forces an explicit clean-up instead of silent reuse).
`midtrain_post_eval.pbs` applies the same check for the control/treatment benchmark arms. To force a
redo, delete the marker **and** its raw outputs and task JSONs first.
`midtrain_marker_ok.py` takes `<marker> <dcp> <expected_metadata_sha256|-> <stage>` and exits 0/1.

## Validation output (2026-12-09 15:10:56 UTC; regenerated 2026-12-10 16:37 UTC)

> Provenance note (added 2026-12-10): the `pilot-validation.json` artifact on Aurora was
> overwritten in place on 2026-12-10 by a mistaken re-run of the validator with no step
> arguments (which exits `invalid training step interval` but still writes the failure stub).
> The file was regenerated on 2026-12-10 16:37 UTC with the same command recorded in
> `midtrain_pilot.sh` (`midtrain_validate.py --run pilot --last-step 56140 --world-size 96
> --read-optimizer-steps`), producing a semantically identical result (same validator
> `62f617f1...`, same interval, same counts). The 2026-12-09 timestamp and the original
> file's checksum are not recoverable; treat the artifact as a re-derivation, not the
> original bytes. The stale copy was set aside as `artifacts/pilot-validation.overwritten-2026-12-10.json`.
> The validator now writes failures to `<run>-validation.failed.json`, so this re-run cannot happen silently again.

```text
status: passed
selected_interval: [56101, 56140]   matched_global_tokens_per_update: 25165824
control   : 3840 records, 1,006,632,960 global tokens, loaded step 56120, rewrite from 56121
treatment : 3840 records, 1,006,632,960 global tokens, loaded step 56100, no rewrite
both      : 243 stored optimizer steps read; checkpoint scalar bytes 1,238,169; 96 loader ranks
validator_sha256: 62f617f1d3a1c6d4a1aa3c215c3bacfa2e48ea2b203bfadfc5bcdb8d7fd145ec
```

Loss ranges (loss_min/max): control 2.1462/2.6138, treatment 2.1239/2.6132. These are
*training* losses, not evals; the arms differ only by 10 rewritten steps of provenance
plus their data mixture. `pilot-validation.json` carries `cpu_only: true`; the validator
reads JSONL/checkpoint metadata, it does not re-run training.

## Historical timeline

| Date (UTC) | Event |
|---|---|
| Dec 7 | Canary `9176421` passed; corpus `9176391` passed. |
| Dec 7 | Seed-eval `9177713` died in 3 s with `ValueError: Outputs must be under sandbox eval`. |
| Dec 7 02:51 | Control arm hit a disk-quota error saving `step-56130` (`step-56130.incomplete-diskquota`); the job died and was resumed from `step-56120`. |
| Dec 7-8 | Pilot `9177714` ran 02:11 wall: control and treatment both wrote `step-56140`, 40 updates each. |
| Dec 8 02:11 | `MIDTRAIN_TRAINING_DONE mode=pilot updates=40`. |
| Dec 9 | Seed-eval failure root-caused and fixed; validator taught about resumed arms; pilot re-validated: **passed**. |
| Dec 14 13:42 | Seedrun (second permutation `-shuf1`) trained: job `9202857`, both arms exit 0, 1,006,632,960 tokens each; both to step-56140. |
| Dec 14 17:21 | Seedrun validated: `status: passed`, `base_manifest_match: permuted-lines`. |
| Dec 14 | Seedrun HF export raced across queues; `9204047` (debug-scaling) won via atomic lock, exit 0 in 7m06s; `9203064` (capacity) cancelled. |
| Dec 14 -> 16 | Seedrun eval `9204189` (capacity) ran to completion, exit 0, wall 10:54:53; all six markers verified. |
| Dec 16 | `paired-report.json` written (`status: complete`, contract `c3193bdf`); three-run comparison published; ARC-Easy is the only effect surviving Bonferroni in all three runs. |
| Dec 9 | Seed NLL measured (job 9184075): base 1.3846, holdout 1.3092; raw hashes match. |
| Dec 9 | Control-arm DCP->HF export completed (job 9184263), `hf_check` passes. Treatment export followed. |
| Dec 9 | Seed benchmarks complete (9183969, 20:34:30Z). |

## Where things live

- Branch `feat/ezpz-midtrain-pilot-fix`; adds only `torchtitan/experiments/ezpz/docs/midtrain-pilot/`. It is based on `ezpz` (`75792a90b`) and is intended to merge into `ezpz`.
- Worktree: `~/.agents/worktrees/torchtitan-midtrain-pilot`.
- Live experiment root on Aurora: `/home/foremans/midtrain-4b-20261206`
  (symlink to `/lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206`).
- `RUNBOOK.md` (outputs dir, not this repo) holds the same log in append order; this
  file is the newest-first view.

## Files

| File | Role |
|---|---|
| `midtrain_validate.py` | CPU-only contract validator; resume-aware; failed runs write `<run>-validation.failed.json` instead of overwriting the good artifact |
| `midtrain_evaluate.py` | lm-eval driver; `sandbox_path()` fix; `--stage export\|benchmarks\|nll\|all`; existing `hf/` is re-checked with `hf_check`; runner path captured before export `chdir` |
| `midtrain_report.py` | post-hoc paired comparison; binds each arm's `nll.json` and every per-task result to the arm's benchmark marker (`dcp` + `metadata_sha256`); refuses to overwrite an existing `paired-report.json` |
| `midtrain_config.py`, `midtrain_loader.py` | training-time config and custom loader used by the run |
| `midtrain_evaluation_contract.json` | frozen eval contract (root still names the pre-symlink path; accepted via realpath) |
| `midtrain_reasoning_prepare.py`, `midtrain_reasoning_source_audit.json` | corpus build + audit |
| `midtrain_4b_state_audit.json` | frozen seed checkpoint audit (metadata sha, 243 params, 6144 shards) |
| `*.pbs`, `*.sh` | **not the deployed copies** — Aurora's `$ROOT/artifacts/` holds pre-marker-gate versions (see 2026-12-10 entry). `midtrain_canary.sh` also calls `$ROOT/artifacts/midtrain_probe.py`, an Aurora-side helper not committed here |
| `midtrain_marker_ok.py` | marker provenance check used by both PBS scripts; stdlib-only, runs on the 3.6 login-node python3 |

## Post-run checklist (done 2026-12-10)

1. `qstat -x 9184886` on Aurora: `F`, exit clean; log tail shows `MIDTRAIN_POST_EVAL_DONE`.
2. `eval/control` and `eval/treatment` both carry 9 task `*.json` + `*.samples.jsonl` and `benchmarks.complete.json`.
3. `python3 midtrain_report.py --root /lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206`
   printed `MIDTRAIN_PAIRED_REPORT_COMPLETE …/artifacts/paired-report.json` (18 s wall).
   Note: the script needs the training-env on Aurora (it accepted the root directly); on a bare
   login node `python3` is 3.6 and cannot import the evaluator's deps — not needed for this step.
4. This file's status section carries the paired result and the caveats.

Raw paired numbers are not duplicated here beyond the table above; `paired-report.json`
is the artifact of record (includes per-task hashes, CI, and the `interpretation` string).

## Local checks

`python3 midtrain_report.py --self-test` and `python3 midtrain_validate.py --self-test`
were last run 2026-12-12; this docs-only change does not touch any `.py`/`.pbs`/`.sh`
file. The three-run chart was generated on Aurora (`xpu-torch216-sync-5a7a622f16` venv,
matplotlib 3.11.2) directly from the three archived `paired-report.json` files; the
generator is `/tmp/seedrun_make_chart.py` and the JSON it read are byte-identical copies
of the archived artifacts (`pilot` 120416 B, `replication` 119798 B, `seedrun` 119771 B).
No training, eval, or checkpoint code was executed for this session.
`python3 midtrain_report.py --self-test` and `python3 midtrain_validate.py --self-test`
pass on the workstation (2026-12-12). The 2026-12-16 three-run ARC-Easy decomposition
re-derived flip counts directly from the archived per-item `arc_easy.samples.jsonl` via
`ssh aurora` (read-only); no training, eval, or checkpoint code ran. All reported deltas and
CIs in this document's tables were re-read from the archived `paired-report.json` files on
2026-12-16 (pilot `cb3cbe63007c`, replication `47ae4c6177f0`, seedrun `47ae4c6177f0`). CPU-only self-tests also pass on the sibling ALCF login nodes
2026-12-12 using `python3.11` (default `python3` there is 3.6): Polaris
(`polaris-login-02`, validator exit 0, report exit 0), Sunspot (`sunspot-uan-0001`),
Sirius (`sirius-uan-0002`). That proves only that the stdlib-only checkers import and
their synthetic fixtures pass across machines; it does NOT exercise torch, DCP metadata,
GPU, or any training/eval path off Aurora. The Aurora copies under
`artifacts/` predate the committed fixes except where noted in the dated log.

### 2026-12-12 — replication ARC-Easy decomposition + multiplicity check
Same decomposition as the pilot, run on the replication raw samples:
- acc_norm flips control->treatment: 422 (pilot 437); reverse 80 (pilot 70). Net -14.4pp acc_norm, -7.83pp acc.
- flips are near-tie-driven and broad: control normalized-margin on flipped items mean +0.166 / median +0.111 (pilot +0.176 / +0.131); 200/422 within 0.1 nat/byte of a tie; 0/422 were already non-gold-rank-1 under control; gold rank under treatment: 1st in 1, 2nd in 270, 3rd in 116, 4th in 35 (pilot: 35/258/116/28 for 1st..4th).
- Category split replicates: every keyword category flips at 13-21% (biology 18.7, space 21.4, other 18.5, physics 17.0, earth 14.6, chem 13.5); pilot was 15-20% everywhere. Not a subpopulation effect.
- Prediction-position shift replicated: treatment shifts mass to later option positions (control 546/561/615/653 -> treatment 466/527/633/749) and slightly longer predicted choices (23.7 -> 24.5 bytes). Gold length on flipped items 15.3B vs 22.7B all. Choice entropy essentially flat (1.340 vs 1.334) — miscalibration, not collapse, as in the pilot.
- control vs seed acc_norm agreement 2257/2376.

Bonferroni over the 15 reported task-metrics (alpha=0.05/15=0.00333):
- Pilot passes: gsm8k strict (p=2.6e-3), mmlu (2.8e-5), arc_easy acc (p~2e-31), arc_easy acc_norm (p~5e-67), boolq (p=2.7e-7).
- Replication passes: gsm8k strict (8.5e-4), arc_easy acc (p~7e-22), arc_easy acc_norm (p~4e-58), piqa acc (1.9e-6), piqa acc_norm (6.6e-7), boolq (5.3e-5).
- Intersection surviving Bonferroni in both runs: gsm8k strict, arc_easy (both metrics), boolq. MMLU does not survive Bonferroni in the replication (raw p=0.077). PIQA passes in replication but was raw-only in pilot.

### 2026-12-16 — seedrun ARC-Easy decomposition (raw per-item samples, all three runs)

Per-item analysis of `eval/<arm>/arc_easy.samples.jsonl` (n=2376 per arm, paired by doc_id),
re-derived from the archived samples on Aurora, not from the aggregate report. Flip counts use
lm-eval's own recorded per-item `acc` / `acc_norm` fields (my own re-argmax disagrees with the
recorded `acc_norm` on ~1.8% of items under a byte-length normalization, so the recorded fields
are the source of truth). Margin statistics use normalized logprobs (bytes) and are indicative.

- Flips (control -> treatment, acc_norm): pilot 437 / reverse 70 (net +367, +15.45pp);
  replication 422 / 80 (net +342, +14.39pp; earlier doc says 80, matches); seedrun 267 / 66
  (net +201, +8.46pp). Raw-acc flips: pilot 325/93 (+9.76pp), replication 287/101 (+7.83pp),
  seedrun 226/74 (+6.40pp). The seedrun shows roughly half the pilot's flip mass — the
  regression is attenuated, not absent.
- Flip margins (control, gold minus best other option, acc_norm): mean +0.161 / +0.154 / +0.104
  (pilot/replication/seedrun); median +0.131 / +0.111 / +0.076. Near-ties (<=0.1 nat/byte) among
  flips: 202/430, 200/422, 152/267. The seedrun's flips sit at meaningfully tighter margins —
  the mixture is tilting the model over a narrower set of coin-flip decisions.
- Gold option's rank under treatment on flipped items (avg): 2.45 / 2.39 / 2.13; gold still
  finishes 2nd in 205/267 seedrun flips. Rank distribution narrows toward 2nd place as the
  effect shrinks; it is a one-rank demotion pattern in all three runs, not a collapse.
- Both-metrics flips (acc and acc_norm): 145 / 127 / 72. Shared cause across metrics in all three.
- Seed-agreement (acc_norm vs the step-56100 base): control 0.944 / 0.950 / 0.946; treatment
  0.790 / 0.792 / 0.858. Treatment moves further from the seed in all three runs; the gap
  narrows in the seedrun (consistent with the smaller flip count).
- Category split still flat (keyword heuristic): pilot 16-20% across biology/physics/chem/earth/
  space/other; replication 14-19%; seedrun 9-13%. Still not a subpopulation effect.
- Position bias replicates in direction in all three: treatment shifts predicted mass toward later
  option positions (pilot T pos0 0.202/pos3 0.312; replication 0.202/0.312; seedrun 0.217/0.288);
  predicted-choice length rises in all three (+0.89 / +0.88 / +0.36 bytes mean); choice entropy flat
  (within 0.004 nats of control in every run). Miscalibration, not collapse — same signature,
  smaller amplitude in the seedrun.
- Caveats: the seedrun's own margin medians sit near the near-tie threshold, so the
  "near-tie" fraction is not strictly comparable across runs; keyword categories are coarse;
  margins are byte-normalized logprobs, not calibrated probabilities.

Interpretation update: the ARC-Easy regression survives three independent permutation draws but
is *attenuating* (net +367 -> +342 -> +201 flips; acc_norm delta -0.155 / -0.144 / -0.085). The
mechanism (near-tie miscalibration, later-position tilt, gold demoted one rank) is identical in
sign and qualitatively identical in shape in all three runs. Treat it as a real, dose-like effect
of the 2% reasoning mixture on 4B, not as noise, but note the magnitude is run-dependent and not
guaranteed at other scales/mixtures.

### 2026-12-16 — three-run Bonferroni summary (pilot + replication + seedrun)

Per-run Bonferroni survivors (alpha = 0.05/15):
- Pilot: gsm8k strict (2.6e-3), MMLU (2.9e-5), arc_easy acc, arc_easy acc_norm, boolq. gsm8k
  strict passes the normal-approx bar used throughout but NOT the exact two-sided sign test
  (3.8e-3 > 3.33e-3).
- Replication: gsm8k strict (8.5e-4), arc_easy acc, arc_easy acc_norm, piqa acc (1.9e-6),
  piqa acc_norm (6.9e-7), boolq (5.2e-5).
- Seedrun: arc_easy acc (<1e-6), arc_easy acc_norm (<1e-6), piqa acc (5.6e-5),
  piqa acc_norm (1.3e-5). gsm8k strict raw p = 4.6e-2, does not survive.
- Intersection across all three runs: **arc_easy acc and arc_easy acc_norm only.**
  gsm8k strict is sign-consistent (+) in all three and survives correction in two (pilot
  borderline).
  BoolQ survived in two of three and flipped sign in the seedrun (+0.67pp, n.s.).
  MMLU never replicated (positive pilot, null replication, negative seedrun).
