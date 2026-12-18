# v2 4B/10B evals on Sunspot (2026-12-17)

HF-export evals of the `agpt-v2-*` 4B/10B production chains, run on Sunspot
(`workq`, `-A datascience`, one 12-tile PVC node) because Aurora `capacity`
was saturated and Aurora→Sunspot Globus DTN is the supported data path for
this size class. This is a second measurement series, not a replacement for
the Aurora ladder; on the three checkpoints both sides have run, the two
match to within 0.01 on every metric (mostly within 0.005), so cross-site
comparisons are safe for these harness settings.

Source artifacts live on Sunspot, not in the repo:

- HF exports: `/lus/tegu/projects/datascience/foremans/projects/saforem2/agpt-v2-eval/hf/<label>/`
- Per-checkpoint `results.json`: `.../agpt-v2-eval/evals/<label>/results.json`
- Aggregate CSV/Markdown: `.../agpt-v2-eval/summary/eval_summary.{csv,md}`
- Runner: `.../agpt-v2-eval/run_eval_tiles.sh` (one `lm_eval` process per tile,
  `ZE_AFFINITY_MASK=<tile>`, `device=xpu:0`, bf16, batch 16, `HF_HUB_OFFLINE=1`
  with a pre-warmed `hf_cache/`; `HF_HUB_OFFLINE=1` is mandatory - 12 workers
  against the shared egress IP hit HTTP 429 from huggingface.co otherwise.)

PBS jobs: probe `12488567`, parity `12488570`, first sweep `12488574`
(cancelled after 4 min), final sweep `12488575` (`F`, `failures: 0`).

## Harness

`lm_eval` on `frameworks/2026.1.0`, HF backend. Tasks and shots:

| task | shots | metric |
|---|---|---|
| hellaswag, arc_easy, winogrande, piqa, openbookqa, boolq | 0 | acc (acc_norm for hellaswag/arc_easy/piqa/openbookqa) |
| arc_challenge | **25** | acc_norm |
| mmlu | **5** | acc |
| gsm8k | 5 | exact_match, flexible-extract |

GSM8K only ran for `4b-v2-step83400`, `4b-v2-cooldown-step66100`,
`10b-v2-step30600`, `10b-v2-step32400`; `-` in the tables means not run, not
zero. ARC-C was also topped up at 0-shot (job 12488582) into the same
`results.json` files as `arc_challenge@0shot`; the bare `arc_challenge` key
remains the 25-shot result.

## Parity vs Aurora (same HF exports, same harness)

| label | hellaswag | arc_easy | arc_challenge | mmlu | gsm8k | max abs delta |
|---|---|---|---|---|---|---|
| 4b-v2-step48800 | +0.0007 | +0.0000 | +0.0000 | +0.0000 | - | 0.0063 (winogrande -0.0063) |
| 4b-v2-step83400 | -0.0007 | -0.0004 | +0.0000 | +0.0000 | +0.0000 | 0.0080 (openbookqa +0.0080) |
| 10b-v2-step30600 | -0.0001 | -0.0004 | +0.0000 | +0.0000 | +0.0023 | 0.0022 (piqa -0.0022) |

Full per-metric deltas: see the `Delta vs Aurora` block in
`summary/eval_summary.md` (local copy: `/tmp/eval_summary.md`).

## Results (Sunspot, this sweep)

acc / acc_norm as labelled by harness; mmlu is MCF `acc,none` (see
[mmlu-letter-prior-gating.md](mmlu-letter-prior-gating.md) before reading it
as signal). The table is 0-shot commonsense + ARC-C 25-shot + MMLU-5 + GSM8K-5
(where present). ARC-C 0-shot is a separate top-up; see below.

| label | HS | ARC-E | PIQA | Wino | OBQA | BoolQ | ARC-C25 | MMLU5 | GSM8K-5 |
|---|---|---|---|---|---|---|---|---|---|
| 4b-v2-step40000 | 0.671 | 0.706 | 0.762 | 0.631 | 0.380 | 0.660 | 0.450 | 0.263 | - |
| 4b-v2-step45000 | 0.669 | 0.712 | 0.763 | 0.630 | 0.400 | 0.654 | 0.443 | 0.288 | - |
| 4b-v2-step48800 | 0.676 | 0.721 | 0.764 | 0.637 | 0.388 | 0.681 | 0.450 | 0.267 | - |
| 4b-v2-step50000 | 0.676 | 0.727 | 0.763 | 0.641 | 0.402 | 0.693 | 0.468 | 0.261 | - |
| 4b-v2-step55000 | 0.687 | 0.728 | 0.775 | 0.635 | 0.388 | 0.690 | 0.467 | 0.275 | - |
| 4b-v2-step60000 | 0.679 | 0.712 | 0.765 | 0.636 | 0.398 | 0.687 | 0.466 | 0.259 | - |
| 4b-v2-step65000 | 0.683 | 0.712 | 0.774 | 0.637 | 0.404 | 0.692 | 0.468 | 0.297 | - |
| 4b-v2-step70000 | 0.682 | 0.731 | 0.767 | 0.655 | 0.406 | 0.691 | 0.471 | 0.302 | - |
| 4b-v2-step75000 | 0.685 | 0.723 | 0.770 | 0.647 | 0.400 | 0.693 | 0.484 | 0.335 | - |
| 4b-v2-step80000 | 0.687 | 0.719 | 0.774 | 0.646 | 0.396 | 0.691 | 0.470 | 0.373 | - |
| 4b-v2-step83400 | 0.687 | 0.720 | 0.778 | 0.639 | 0.394 | 0.698 | 0.467 | 0.357 | 0.038 |
| 4b-v2-cooldown-step56100 | 0.682 | 0.713 | 0.770 | 0.644 | 0.406 | 0.703 | 0.462 | 0.260 | - |
| 4b-v2-cooldown-step60000 | 0.684 | 0.718 | 0.767 | 0.646 | 0.394 | 0.692 | 0.474 | 0.274 | - |
| 4b-v2-cooldown-step62500 | 0.687 | 0.729 | 0.777 | 0.639 | 0.400 | 0.702 | 0.470 | 0.279 | - |
| 4b-v2-cooldown-step65000 | 0.690 | 0.732 | 0.774 | 0.639 | 0.402 | 0.697 | 0.467 | 0.287 | - |
| 4b-v2-cooldown-step66100 | 0.691 | 0.732 | 0.776 | 0.649 | 0.394 | 0.697 | 0.473 | 0.289 | 0.042 |
| 10b-v2-step30600 | 0.700 | 0.732 | 0.778 | 0.651 | 0.416 | 0.695 | 0.468 | 0.269 | 0.038 |
| 10b-v2-step32400 | 0.702 | 0.726 | 0.784 | 0.662 | 0.412 | 0.692 | 0.472 | 0.275 | 0.043 |

Observations, not conclusions:

- MMLU letter climbs late in the 4B main run (0.259 @60000 -> 0.373 @80000,
  softening to 0.357 @83400). Winogrande and HellaSwag move much less.
- The cooldown branch MMLU (0.260-0.289) sits within the main-run envelope at
  the same steps; no clean separation. Treat the small offsets as noise until
  replicated.
- GSM8K is ~0.04 across the board: no signal at this scale.
- ARC-C is flat in both shot counts: 25-shot ~0.44-0.48, 0-shot ~0.41-0.44.
  No movement worth trading on.

MMLU-5 (MCF) for the 4B main run; the jump is late and mostly in the last
10k steps, and softened at the final checkpoint:

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 280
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
xychart-beta
    title "4B v2 MMLU-5 by checkpoint"
    x-axis ["40k", "45k", "48.8k", "50k", "55k", "60k", "65k", "70k", "75k", "80k", "83.4k"]
    y-axis "MMLU-5 acc (fraction)" 0.24 --> 0.40
    line [0.263, 0.288, 0.267, 0.261, 0.275, 0.259, 0.297, 0.302, 0.335, 0.373, 0.357]
```

0-shot ARC-C acc_norm (bar) trails the 25-shot value (line) at every
checkpoint. The two shot counts are not interchangeable for ranking: the
best checkpoint flips (10b-v2-step32400 at 0-shot 0.4445 vs 4b-v2-step75000
at 25-shot 0.4838), and e.g. 4b-v2-step65000 > 4b-v2-step70000 at 0-shot
(0.4428 vs 0.4206) but < at 25-shot (0.4684 vs 0.4710). Do not use the two
as substitutes:

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 920
    height: 280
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
      plotColorPalette: "#2196F3,#E91E63"
---
xychart-beta
    title "ARC-C acc_norm: 0-shot bar vs 25-shot line"
    x-axis ["4b-40k", "4b-45k", "4b-48.8k", "4b-50k", "4b-55k", "4b-60k", "4b-65k", "4b-70k", "4b-75k", "4b-80k", "4b-83.4k", "cd-56.1k", "cd-60k", "cd-62.5k", "cd-65k", "cd-66.1k", "10b-30.6k", "10b-32.4k"]
    y-axis "acc_norm (fraction)" 0.39 --> 0.49
    bar [0.4147, 0.4087, 0.4164, 0.4283, 0.4377, 0.4206, 0.4428, 0.4206, 0.4403, 0.4266, 0.4198, 0.4206, 0.4249, 0.4283, 0.4283, 0.4317, 0.4241, 0.4445]
    line [0.4497, 0.4428, 0.4505, 0.4676, 0.4667, 0.4659, 0.4684, 0.4710, 0.4838, 0.4701, 0.4667, 0.4616, 0.4744, 0.4701, 0.4667, 0.4727, 0.4684, 0.4718]
```

### ARC-C 0-shot top-up (job 12488582)

A separate 0-shot pass ran on the same tegu HF exports and added
`arc_challenge@0shot` to every `results.json` without touching the existing
25-shot keys. Merge integrity was verified against pre-top-up snapshots
(0 mismatched pre-existing keys). `n-shot` records `arc_challenge@0shot: 0`;
the bare `arc_challenge` key still points at the 25-shot result.

| label | ARC-C 0-shot acc_norm | ARC-C 25-shot acc_norm | ARC-C 0-shot acc | ARC-C 25-shot acc |
|---|---|---|---|---|
| 4b-v2-step40000 | 0.4147 | 0.4497 | 0.3805 | 0.4113 |
| 4b-v2-step45000 | 0.4087 | 0.4428 | 0.3823 | 0.4104 |
| 4b-v2-step48800 | 0.4164 | 0.4505 | 0.3823 | 0.4121 |
| 4b-v2-step50000 | 0.4283 | 0.4676 | 0.4010 | 0.4181 |
| 4b-v2-step55000 | 0.4377 | 0.4667 | 0.4061 | 0.4454 |
| 4b-v2-step60000 | 0.4206 | 0.4659 | 0.3899 | 0.4317 |
| 4b-v2-step65000 | 0.4428 | 0.4684 | 0.3951 | 0.4309 |
| 4b-v2-step70000 | 0.4206 | 0.4710 | 0.3959 | 0.4326 |
| 4b-v2-step75000 | 0.4403 | 0.4838 | 0.4002 | 0.4445 |
| 4b-v2-step80000 | 0.4266 | 0.4701 | 0.3874 | 0.4249 |
| 4b-v2-step83400 | 0.4198 | 0.4667 | 0.3959 | 0.4317 |
| 4b-v2-cooldown-step56100 | 0.4206 | 0.4616 | 0.3925 | 0.4241 |
| 4b-v2-cooldown-step60000 | 0.4249 | 0.4744 | 0.3916 | 0.4309 |
| 4b-v2-cooldown-step62500 | 0.4283 | 0.4701 | 0.3985 | 0.4249 |
| 4b-v2-cooldown-step65000 | 0.4283 | 0.4667 | 0.3942 | 0.4283 |
| 4b-v2-cooldown-step66100 | 0.4317 | 0.4727 | 0.3968 | 0.4292 |
| 10b-v2-step30600 | 0.4241 | 0.4684 | 0.4104 | 0.4420 |
| 10b-v2-step32400 | 0.4445 | 0.4718 | 0.4206 | 0.4480 |

## Early checkpoints (Aurora, not part of this Sunspot sweep)

These ran earlier on Aurora (`outputs/evals/4b-v2/step-*`,
`outputs/evals/10b-v2/step-*`, same harness and metric definitions) and were
not re-run here. They are included for completeness of the 4B/10B curves.
MMLU is the same MCF `acc,none` aggregate as the Sunspot `MMLU5` column;
there is no GSM8K at these steps. ARC-C 0-shot values were backfilled into
`results.json` on 2026-12-17 (jobs `9223267` 4b-30000, `9223395`/`9223456`/
`9223565`/`9223582` 10b-10000/15000/20000/25000; 4b-5000..25000 and
10b-5000 done by the same pass earlier in the day). `4b-v2-step35000` is
still queued behind job `9223268` and is marked `pending`; the 25-shot
column is final everywhere.

| label | HS | ARC-E | PIQA | Wino | OBQA | BoolQ | ARC-C25 | MMLU5 | ARC-C0 |
|---|---|---|---|---|---|---|---|---|---|
| 4b-v2-step5000 | 0.465 | 0.513 | 0.700 | 0.519 | 0.306 | 0.581 | 0.294 | 0.259 | 0.282 |
| 4b-v2-step10000 | 0.568 | 0.604 | 0.730 | 0.549 | 0.352 | 0.591 | 0.371 | 0.248 | 0.343 |
| 4b-v2-step15000 | 0.611 | 0.657 | 0.745 | 0.600 | 0.348 | 0.612 | 0.390 | 0.246 | 0.381 |
| 4b-v2-step20000 | 0.635 | 0.682 | 0.750 | 0.618 | 0.362 | 0.633 | 0.420 | 0.252 | 0.383 |
| 4b-v2-step25000 | 0.647 | 0.684 | 0.754 | 0.614 | 0.374 | 0.597 | 0.416 | 0.253 | 0.390 |
| 4b-v2-step30000 | 0.655 | 0.682 | 0.763 | 0.635 | 0.400 | 0.660 | 0.440 | 0.275 | 0.399 |
| 4b-v2-step35000 | 0.661 | 0.679 | 0.760 | 0.642 | 0.388 | 0.650 | 0.445 | 0.252 | pending |
| 10b-v2-step5000 | 0.489 | 0.556 | 0.701 | 0.541 | 0.308 | 0.572 | 0.317 | 0.268 | 0.265 |
| 10b-v2-step10000 | 0.612 | 0.663 | 0.752 | 0.594 | 0.370 | 0.636 | 0.404 | 0.258 | 0.363 |
| 10b-v2-step15000 | 0.652 | 0.686 | 0.766 | 0.619 | 0.382 | 0.654 | 0.439 | 0.248 | 0.395 |
| 10b-v2-step20000 | 0.675 | 0.718 | 0.776 | 0.628 | 0.404 | 0.663 | 0.451 | 0.254 | 0.416 |
| 10b-v2-step25000 | 0.686 | 0.723 | 0.783 | 0.653 | 0.394 | 0.682 | 0.488 | 0.254 | 0.439 |

Note: no 10B cooldown checkpoints exist on Aurora or tegu; the only cooldown
results are the 4B ones already in the main table. `10b-v2-step30600/32400`
are the final 10B steps, not cooldowns.

## Caveats

- One run per checkpoint, no seed variance. Deltas under ~0.01 are noise.
- ARC-C 0-shot and 25-shot are both present. Keep them distinct;
  `arc_challenge@0shot` is the top-up, bare `arc_challenge` is 25-shot.
- HF backend, not vLLM. Numbers are comparable to prior Aurora HF-backend
  results, not to future vLLM numbers.
- tegu also carries ~190 GB of redundant `sharded/` dirs from the first Globus
  transfer (index.json in each export points at the consolidated
  `model-*.safetensors`). Not yet deleted.
- Results live only on tegu + local copies; Aurora `outputs/evals/` was not
  modified by this sweep.
