# Continued Pre-Training (CPT) — 2B olmo x dolmino mixing-ratio sweep

> **Update 2026-12-04:** the kind-shift CPT (`agpt_2b_mds_mix_owm_edu_6040`, **40% open-web-math / 60% FineWeb-Edu**, `agpt/config_registry.py` `_agpt_2b_mds_mix_blend(0.40, 0.60, ...)`) **finished at `step-190734`** (`12485861`, 2026-12-01 08:25 UTC). Versus the MDS parent on the locked 14,042-item MMLU: letters +1.74 pts (CI +0.77..+2.71), per-token answer text +0.16 pts (CI -0.35..+0.67); five-task panel no gain ([2026-11-30-agpt-2b-mcq-sft.md](../../experiments/agpt/sunspot/2026-11-30-agpt-2b-mcq-sft.md#cpt-final-step-190734)). Earlier ledgers calling the `max(CF,MCF)` 0.302-0.317 "inside" the 0.2295-0.2689 band were wrong: that band is a letter-format null ([run-ledger/12-sft-mcq-template-probe.md](../../run-ledger/12-sft-mcq-template-probe.md) correction). The 60/40 edu-heavy mix departs from the July owm75/edu25 recommendation; see [fineweb-edu-60-40-kind-shift.md](../sft/fineweb-edu-60-40-kind-shift.md) "Mix vs the July data-mix result" (unresolved, deciding run listed there).
>
> **2026-12-17 checkpoint check:** Sunspot still has a nonempty `.metadata`
> at `~/torchtitan/outputs/outputs/checkpoints/agpt-2b-cpt-fineweb-edu-n4-gbs64/step-190734`.
>
> **Historical snapshot (2026-11-14):** kind-shift CPT `60/40 FineWeb-Edu` was at `75k/190k` (`12483799 R` `step-75000` `39.4%` budget, `MFU ~18%`, `12h` walltime `99e918b342`, HFs `74000/74200` `3.7G`) — see `POST-TRAINING-2B.md` `2026-11-14`.
>
> Last updated: 2026-12-07
>
> **If you arrived here from the "2B 512N stage-2 dolmino" row of the
> [production status page](../README.md), this is the wrong page for that
> chain.** That chain is the pure-dolmino stage-2 arm
> (`agpt-2b-stage2-dolmino-n512-gbs12288`), seeded from 2B-512 step-46429 and
> tracked with the umbrella; its position and status live in
> [`../README.md`](../README.md) and [`../dispatch-log.md`](../dispatch-log.md).
> The stage-2 chain described at the bottom of THIS page is a different,
> earlier arm (`olmo50-dolmino50` at constant 2e-6) that stopped in July and
> whose step-3801..6600 checkpoints are NaN-poisoned. Do not read one for the
> other.
>
> **Nothing else on this page is running.** The two 300B pilots finished
> 2026-07-06 and are the durable result. Everything launched after them
> stopped in July and none of it has restarted: the olmo50-dolmino50
> constant-2e6 stage-2 chain last wrote a checkpoint 2026-07-18, the
> dolmino-100 gentle-LR retry last wrote one 2026-07-10, and the
> `olmo25-dolmino75` arm never ran at all.
>
> **This page tracks the `864xxxx` job family only.** The
> [2026-07 sync notes](../../meeting-notes/agpt-sync.md) record a LATER
> gentle-LR relaunch under different umbrellas -- `8663177`
> (olmo50-dolmino50 @ 2e-6 constant) and `8662867` (dolmino-100 gentle-LR)
> -- which this page does not track and whose status is not asserted here.
> Read "nothing is running" as scoped to the jobs named above, not as a
> claim that the LR-shock hypothesis was abandoned. Check the sync notes
> and Aurora before concluding the gentle-LR question is dead. Per the
> [2026-07 sync notes](../../meeting-notes/agpt-sync.md), the ratio
> sweep was superseded by the data-mix experiment; the gentle-LR arms
> are kept as reference, not as an active front. Read the sections
> below as a record of what was tried, not of what is in flight.

## Motivation

The 2B 256N base **completed** stage-1 pretraining at step-92,859 (4.674T
tokens, 100%) and **plateaued**: over the final ~635B tokens its benchmarks
were dead flat (HellaSwag 0.560, ARC-Easy 0.651) and validation loss saturated
at **~2.80** on the olmo-mix-1124 distribution. See
[`docs/evals/agpt/2b`](../../evals/agpt/2b/README.md). More olmo-mix tokens
cannot help a saturated 2B, so the next lever is **continued pre-training on a
different, higher-quality data distribution.**

This sweep forks the plateaued base and continues training on varying blends of
olmo-mix-1124 x **dolmino-mix-1124** (the OLMo stage-2 high-quality
mid-training mix), to answer: *does a distribution shift move the plateau, and
does more dolmino help?*

## Result (pilot complete 2026-07-05)

![2B CPT loss curves](figures/cpt_loss.svg)

Both pilots forked the base (model-weights-only via
`--checkpoint.initial-load-path`, fresh optimizer + LR) and ran the full
~300B-token budget (step-5,960, 60 checkpoints each).

| Mix | CPT jobs | Start loss | End train loss | **Final val loss** | vs olmo-100 |
|-----|----------|-----------:|---------------:|-------------------:|------------:|
| **dolmino-100** | 8638977 + 8638979 | 7.27 | 2.480 | **2.492** | **-0.31** |
| **olmo50-dolmino50** | 8638978 + 8638980 | 7.24 | 2.590 | **2.601** | **-0.20** |
| olmo25-dolmino75 | never ran | — | — | — | — |
| olmo-100 (control) | (base plateau) | — | ~2.80 | ~2.80 | 0 |

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "Final val loss by CPT mix vs olmo-100 control"
    x-axis ["dolmino-100", "olmo50-dolmino50", "olmo-100 control (approx)"]
    y-axis "Final val loss" 0 --> 3
    bar [2.492, 2.601, 2.80]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "End train loss by CPT mix vs olmo-100 control"
    x-axis ["dolmino-100", "olmo50-dolmino50", "olmo-100 control (approx)"]
    y-axis "End train loss" 0 --> 3
    bar [2.480, 2.590, 2.80]
```

> [!WARNING]
> **The loss numbers are MISLEADING -- downstream eval (2026-07-06, job
> 8647850) shows this CPT recipe DEGRADES benchmarks.** dolmino-100
> step-5960: HellaSwag **0.486** (vs olmo-100 plateau 0.560, **-7.4pp**),
> ARC-Easy **0.547** (vs 0.651, **-10.4pp**), PIQA 0.687 (vs 0.733). The
> decline is monotonic over CPT steps, and olmo50-dolmino50 tanks
> **similarly** (HS ~0.49) -- i.e. the damage is ~independent of the dolmino
> ratio. Lower dolmino train-loss just reflects dolmino's lower-entropy
> (DCLM-heavy) distribution; the model over-specializes AWAY from the eval
> distribution. **Root cause hypothesis: the recipe re-warmed the converged
> base back to the FULL peak LR (2.28e-5), disrupting it (downstream
> forgetting).** The MDS reference ran continuous SophiaG @ 2.17e-5 and never
> re-warmed to peak for stage-2. **A gentler retry (dolmino-100 @
> LR=2e-6 constant, warmup=20, job 8648114) was launched to test this** --
> if it held the plateau the recipe was the culprit; if it also tanked,
> dolmino is wrong for downstream. **It never got far enough to settle
> the question:** the arm's ckpt dir
> (`agpt-2b-cpt-dolmino100-gentleLR2e6-n256-gbs6144`) holds 12
> checkpoints, topping out at step-1200 of the 5,960-step budget, last
> written 2026-07-10, and no eval of it is recorded here. The hypothesis
> is still open and nothing is queued to close it.

### Downstream eval (job 8647850, full 12-point screen)

![2B CPT downstream eval](figures/cpt_eval.svg)

| Task | olmo-100 base | dolmino-100 (5960) | olmo50-dolmino50 (5960) |
|------|--------------:|-------------------:|------------------------:|
| HellaSwag (acc_norm) | **0.560** | 0.486 (-7.4pp) | 0.491 (-6.9pp) |
| ARC-Easy (acc) | **0.651** | 0.547 (-10.4pp) | **0.610 (-4.1pp)** |
| PIQA (acc_norm) | **0.733** | 0.687 | ~0.69 |

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "HellaSwag acc_norm, base vs CPT step 5960"
    x-axis ["olmo-100 base", "dolmino-100 (5960)", "olmo50-dolmino50 (5960)"]
    y-axis "HellaSwag acc_norm (fraction)" 0 --> 1
    bar [0.560, 0.486, 0.491]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "ARC-Easy acc, base vs CPT step 5960"
    x-axis ["olmo-100 base", "dolmino-100 (5960)", "olmo50-dolmino50 (5960)"]
    y-axis "ARC-Easy acc (fraction)" 0 --> 1
    bar [0.651, 0.547, 0.610]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "PIQA acc_norm, base vs CPT step 5960"
    x-axis ["olmo-100 base", "dolmino-100 (5960)", "olmo50-dolmino50 (approx)"]
    y-axis "PIQA acc_norm (fraction)" 0 --> 1
    bar [0.733, 0.687, 0.69]
```

> [!IMPORTANT]
> **No CPT checkpoint has ever been scored on MMLU.** The 12-point screen
> above is HellaSwag / ARC-Easy / PIQA and the other commonsense tasks. So
> the intervention with the strongest published MMLU effect -- OLMo-2's 1B
> gains **MMLU 26.9 -> 44.3 (+17.4) from Dolmino mid-training alone**
> (arXiv:2501.00656 Table 9), on the same `olmo-mix-1124` base we use --
> has never been measured here on the metric it is supposed to move.
>
> That matters because the damage modes below are both on tasks that score
> ANSWER TEXT, while MMLU as we run it scores LETTERS. A recipe can degrade
> one and move the other; nothing in this table rules that out. Every
> AuroraGPT MMLU number is at chance for reasons that are about letter
> binding, not knowledge -- see
> [`evals/mmlu-letter-prior-at-chance.md`](../../evals/mmlu-letter-prior-at-chance.md).
> Scoring the existing CPT checkpoints (both `mmlu` and `mmlu_continuation`)
> costs eval time only, no training, and would close this.

**Two distinct damage modes:**
1. **Immediate, ratio-independent HellaSwag drop** (~-6-7pp at step-1000, both
   mixes, never recovers) -- consistent with the **LR-spike/re-warm shock** on
   the converged base (the recipe). This is what the gentle-LR retry was
   meant to test; it stopped at step-1200 without an eval.
2. **Slow, ratio-DEPENDENT ARC-Easy bleed:** dolmino-100 collapses monotonically
   (0.619 -> 0.547) while **olmo50-dolmino50 HOLDS (~0.61)**. Keeping olmo in
   the mix prevents the ARC-Easy bleed -> pure dolmino is specifically bad here.

So both levers matter: **gentler LR** (for the shock) AND **keeping some olmo**
(for the bleed). The gentle retry was designed to isolate the LR lever on
dolmino-100 -- it stopped at step-1200 and was never evaluated, so that
lever is still unmeasured.

**Loss-only findings (do NOT imply capability gains -- see the eval warning above):**
1. **The distribution shift is real.** Both runs started at ~7.2 -- far above
   the base's 2.8 plateau -- because dolmino is genuinely out-of-distribution
   for the olmo-trained base.
2. **CPT beats the plateau ON LOSS** (but not on benchmarks): dolmino-100 to
   **2.49**, olmo50-dolmino50 to **2.60** vs olmo-100's 2.80.
3. **More dolmino = lower loss, monotonically.** dolmino-100 (2.49) <
   olmo50-dolmino50 (2.60) < olmo-100 (2.80). ~0.31 nats gained at 100%
   dolmino. The `olmo25-dolmino75` arm (data-list built) will fill in the
   ratio curve between 50 and 100.

> **Caveat:** these are training/validation-loss numbers on each run's *own*
> mixture, so cross-mix loss is not a perfectly apples-to-apples quality
> metric (dolmino may simply be lower-entropy). The decisive comparison is
> **downstream benchmark eval** of the CPT checkpoints vs the flat olmo-100
> tail -- pending (see Next steps).

## Method

- **Fork:** `--checkpoint.initial-load-path=<base step-92859>` +
  `--checkpoint.initial-load-model-only` (default) -> loads model weights only;
  fresh optimizer / LR schedule / step counter. The base's nested
  (pre-#3623) optimizer format is irrelevant (discarded).
- **Batch held:** 256N, LBS=2, GAS=1 -> **GBS=6144** (matches the base, so the
  LR=2.28e-5 calibration stays valid -- LR is batch-dependent).
- **Schedule:** LR 2.28e-5, re-warm 200 steps, then linear decay
  (`decay_ratio=0.8`). ~300B tokens (`TRAINING_STEPS=5960`).
- **Launcher:** `scripts/submit_agpt_2b_autoretry.sh` from the main clone
  (has `initial_load_path`), with CPT flags injected via `EXTRA_ARGS` and
  **`CHECKPOINT_ASYNC_MODE=disabled`** (the async `new_group(gloo)` path is
  XPU-broken on this torch build).
- **Data-lists** (`utils/build_cpt_mixes.py`): each source block renormalized
  to its target fraction so the blendcorpus weight column encodes the exact
  olmo:dolmino ratio (verified 0.50/0.50, 0.25/0.75; all `.bin` present).
- **Checkpoints:** `outputs/checkpoints/agpt-2b-cpt-<mix>-n256-gbs6144/`
  (note the `outputs/` prefix from `job.dump_folder=./outputs`). Base is
  read-only; each mix has a distinct dir (no collision); `keep-latest-k=0`.

## Token budget: pilot (300B) vs the reference stage-2 (2.4T)

The pilots run **~300B tokens** each -- this is a deliberately small **ratio
screen**, NOT a full stage-2. The MDS 2B reference recipe (which our v2 base
mirrors up to its stage-1 boundary) did a much larger stage-2:

| MDS stage | tokens | cumulative |
|-----------|-------:|-----------:|
| stage-1 (base pretrain) | 4.673T | 4.673T |
| **stage-2 (mid-training)** | **2.391T** | 7.064T |
| stage-3 (final anneal) | 0.706T | 7.770T |

Our completed v2 2B base = **4.674T = exactly the MDS stage-1 boundary**, so
the direct stage-2 analog is **~2.391T tokens** (~8x the 300B pilot). See
[`docs/evals/agpt/2b-mds`](../../evals/agpt/2b-mds/README.md).

## Plan: two-phase (screen cheap, scale the winner)

> **Historical -- this plan was not carried out past step 1.** Step 1 (the
> eval screen) ran as job 8647850 and is the "Downstream eval" section
> above. Step 2 (`olmo25-dolmino75`) never ran. Step 3 was attempted once,
> as the stage-2 chain below, and stopped in July. The 2026-07 sync notes
> record the sweep as superseded by the data-mix experiment, which answers
> "what data for stage 2" more directly.

1. **Eval the 300B pilot checkpoints** (step-5,960 each: dolmino-100 +
   olmo50-dolmino50, + olmo25-dolmino75 once it runs) on the downstream
   benchmark suite, overlaid vs the olmo-100 flat tail -- the real quality
   test that decides the winning olmo:dolmino ratio.
2. **Fan out `olmo25-dolmino75`** (data-list ready) so the ratio screen covers
   0/50/75/100% dolmino.
3. **Scale ONLY the winning ratio to the full ~2.391T** (TRAINING_STEPS ~47,500
   at GBS=6144) -- the principled stage-2 match to the MDS reference. This
   two-phase approach (cheap 300B screen -> one expensive 2.4T run at the best
   mix) avoids paying the full stage-2 cost x3 across all ratios.

> **Why not run 2.4T up front:** at GBS=6144 a 2.391T run is ~47,500 steps
> (~5x the 512N 12h window -> multi-day, chained). Running that for 3 ratios
> before knowing which wins would be ~7T tokens of compute; the 300B screen
> costs ~1/8 of one and identifies the winner first.

## Stage-2 launched 2026-07-10 via the chained umbrella -- and stopped

> **Outcome (verified 2026-08-30):** this chain reached **step-6,600** of
> its ~47,500-step budget and stopped. Its ckpt dir holds 66 checkpoints,
> the newest written **2026-07-18**, and nothing has been submitted
> against it since. Note also that job 8663177 NaN-diverged at step 3,801
> and ran ~370 unbounded NaN steps afterwards, so **checkpoints from
> step-3801 to step-6600 are NaN-poisoned** and should not be resumed or
> evaluated. The seat this chain occupied in the umbrella was later
> reassigned to a pure-dolmino stage-2 arm
> (`agpt-2b-stage2-dolmino-n512-gbs12288` / `-n256-gbs6144`), which is
> tracked with the umbrella, not here.

Rather than pure dolmino-100 (the pilot DEGRADED benchmarks: HellaSwag -7.4pp,
ARC-Easy -10.4pp -- see the warning above), stage-2 uses **olmo50-dolmino50**
(the blend that HELD ARC-Easy in the pilot) at **gentle CONSTANT LR = 2e-6**
(`--lr-scheduler.decay-ratio=0.0 --min-lr-factor=1.0 --warmup-steps=20`),
model-only forked from the completed stage-1 base (step-92,859).

It runs in the **reclaimed 2B-256 slot of the multi-chain umbrella**: the
2B-256 base finished stage-1 at 100%, so umbrella trainer-2 was wasting ~256
nodes re-running a done chain. `submit_agpt_multi_autoretry.sh` was extended
with per-trainer overrides (dfl_name|lr|initial_load_path|decay_ratio|
min_lr_factor|train_tokens) so trainer-2 does stage-2 while the other three
keep their olmo-mix chains. Smoke-validated 0/4 (job 8663111: overrides
applied, model-only fork loaded, trainers 0/1/3 regression-clean).

- **Ckpt dir:** `outputs/checkpoints/agpt-2b-stage2-olmo50dolmino50-const2e6-n256-gbs6144`
  (fresh -- never touches the stage-1 dir).
- **Budget:** train_tokens=2.391e12 -> ~47,500 steps at GBS=6144 (the MDS
  stage-2 analog); spans many 12h umbrella windows, resuming the stage-2
  ckpt dir each run.
- **Launch:** chained umbrella `8663177` (H on `afterany:8648363`), which
  dispatched when the then-current umbrella walltimed. The 3 standalone
  chains it covered (8647383, 8661117, 8647386) were qheld to avoid
  ckpt-dir collision. 8663177 is the job that NaN-diverged at step 3,801.
- **Second arm:** the standalone dolmino-100 constant-2e6 CPT retry
  (`8662867`, distinct dir) tested the pure-dolmino gentle-LR lever. It
  also stopped -- 12 checkpoints, last at step-1200 on 2026-07-10.

## Cross-refs

- Launch/mechanism report:
  [`../../experiments/agpt/aurora/20260701-2b-cpt-olmo-dolmino-sweep.md`](../../experiments/agpt/aurora/20260701-2b-cpt-olmo-dolmino-sweep.md)
- Base plateau evidence: [`../../evals/agpt/2b`](../../evals/agpt/2b/README.md)
- Reproduce plot: `python3 docs/production/cpt/plot_cpt_loss.py --data-dir <tsv-dir>`
