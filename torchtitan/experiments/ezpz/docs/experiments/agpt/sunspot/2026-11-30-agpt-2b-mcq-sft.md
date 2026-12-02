# AuroraGPT-2B answer selection and MMLU on Sunspot

Date `2026-11-30`. This experiment measures whether choice-order consistency improves answer selection, and whether an existing continued-pretraining checkpoint improves answer-text scoring. The SFT campaign uses `agpt-2b-v2-256n` step `92859`. The CPT comparison uses a separate MDS lineage with its own parent.

## Matched MMLU results

The four runs use the same 14,042 questions and five-shot prompts. Answer-text scores use per-token normalization.

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 400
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
    title "MMLU accuracy by answer format"
    x-axis ["AGPT base letters", "Consistency letters", "Retention letters", "SmolLM3 base letters", "AGPT base text", "Consistency text", "Retention text", "SmolLM3 base text"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.12, 32.35, 34.57, 61.69, 35.42, 33.03, 34.5, 48.31]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 330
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
      plotColorPalette: "#4CAF50, #838383"
---
xychart-beta
    title "AGPT change vs base"
    x-axis ["Consistency letters", "Retention letters", "Consistency text", "Retention text"]
    y-axis "Percentage points" -4 --> 12
    bar [7.24, 9.46, -2.39, -0.92]
    line [0, 0, 0, 0]
```

## Baselines

| Checkpoint | Original-order five-shot letters BF16 | FP32 output projection | BF16 top-score ties | Same letter on all four rotations | Full MMLU answer text, raw / per-token |
|---|---:|---:|---:|---:|---:|
| MDS stage 1 step `92850` | 24.65% | 26.01% | 56.64% | 98/127 | 33.48% / 36.20% |
| TorchTitan 256N step `92859` | 24.55% | 25.10% | 55.75% | 100/127 | 33.12% / 35.29% |
| TorchTitan 512N step `46429` | 25.21% | 25.86% | 41.33% | 87/127 | Pending |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU letter accuracy by output precision"
    x-axis ["MDS 92850 - BF16", "TT 256N 92859 - BF16", "TT 512N 46429 - BF16", "MDS 92850 - FP32", "TT 256N 92859 - FP32", "TT 512N 46429 - FP32"]
    y-axis "Percent" 0 --> 100
    bar [24.65, 24.55, 25.21, 26.01, 25.10, 25.86]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU ties and fixed-letter predictions"
    x-axis ["MDS 92850 - Top-score tie", "TT 256N 92859 - Top-score tie", "TT 512N 46429 - Top-score tie", "MDS 92850 - Same letter", "TT 256N 92859 - Same letter", "TT 512N 46429 - Same letter"]
    y-axis "Percent" 0 --> 100
    bar [56.64, 55.75, 41.33, 77.17, 78.74, 68.50]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 235}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU baseline answer-text accuracy"
    x-axis ["MDS 92850 - Raw", "TT 256N 92859 - Raw", "MDS 92850 - Per-token", "TT 256N 92859 - Per-token"]
    y-axis "Percent" 0 --> 100
    bar [33.48, 33.12, 36.20, 35.29]
```

Full-split results use 14,042 `cais/mmlu` test items and five subject-specific dev examples. The rotation audit uses the first 16 test rows in each of eight subjects. It excludes astronomy item 4 from rotations because an option refers to its own answer letters. All three checkpoints followed the same answer through four permutations on `0/127` items. Roughly 97% of the squared, mean-centered A–D logit differences stayed fixed across rotations. All 1,986,054,144 MDS stage 1 weights were finite. MDS layer 0 attention output row `2027` had a 21× median row norm. Zeroing that channel just before the output projection changed its rotation score from `120/508` to `127/508`. The letter failure also appears in TorchTitan.

Local evidence is in `~/Downloads/agpt-2b-mmlu-mds-vs-torchtitan/`. Files include `full-test.csv`, `paired-sample.csv`, `full-answer-text.csv`, `full-answer-text-results.json`, `weights-and-letter-activations.json`, and `outlier-weight-rows.json`. In the raw full-split answer-text comparison, MDS got 50 more questions right than TorchTitan 256N. The paired 95% interval for the MDS lead was −0.26 to +0.97 percentage points.

## Sunspot pilots

Base export SHA-256 `2600c2b71746f4cc06f35dc9395894f12cac9424eb7803ecfc5d97c00400c3d5`. Gemma SentencePiece SHA-256 `61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2`. The 768 unique ARC training questions yielded 3,072 supervised examples with 768 correct labels per letter. Each arm trained a rank-16 LoRA on 84 attention and MLP projections for 192 AdamW steps at `1e-4`, with a frozen base and FP32 vocabulary projection. Both used one Sunspot node and one XPU tile. MMLU dev examples were used only in evaluation prompts. Exact normalized question matches against the local MMLU test and dev splits were filtered before ARC sampling.

| Job | Source | Supervision | ARC rotation correct | MMLU rotation correct | ARC text correct | MMLU text correct | Exit |
|---|---|---|---:|---:|---:|---:|---:|
| `12485815` | `73ff124b7f1f5f6ccf52a8ff2382a0bdcd8e572a` | Full-vocabulary next-letter CE | 125 → 180/512 | 122 → 146/508 | 60 → 53/128 | 57 → 52/128 | 0 |
| `12485816` | `6f485f306ed61e7b514bb4a503e9b2cd998d866c` | Letter CE + 0.5 × answer-text CE | 126 → 134/512 | 122 → 127/508 | 60 → 69/128 | 57 → 54/128 | 0 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 327}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Sunspot pilots - rotated letters"
    x-axis ["ARC 12485815 - Before", "ARC 12485815 - After", "ARC 12485816 - Before", "ARC 12485816 - After", "MMLU 12485815 - Before", "MMLU 12485815 - After", "MMLU 12485816 - Before", "MMLU 12485816 - After"]
    y-axis "Correct (%)" 0 --> 100
    bar [24.41, 35.16, 24.61, 26.17, 24.02, 28.74, 24.02, 25.00]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 327}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Sunspot pilots - answer text"
    x-axis ["ARC 12485815 - Before", "ARC 12485815 - After", "ARC 12485816 - Before", "ARC 12485816 - After", "MMLU 12485815 - Before", "MMLU 12485815 - After", "MMLU 12485816 - Before", "MMLU 12485816 - After"]
    y-axis "Correct (%)" 0 --> 100
    bar [46.88, 41.41, 46.88, 53.91, 44.53, 40.63, 44.53, 42.19]
```

Each job uses its own base control. Letter-only SFT got all four permutations correct on 5/128 ARC items and 1/127 MMLU items. Mixed supervision got zero on both. Letter-only SFT improved ARC rotation accuracy by 10.7 points (question-paired bootstrap 95% interval +5.9 to +16.2 points). Its raw ARC answer-text accuracy fell by 5.5 points (−10.2 to −1.6 points). Selecting between these objectives on 128 MMLU items would overfit that sample.

The Sunspot artifacts are under `/home/foremans/mcq-binding-92859-pilot/results/{12485815,12485816}/pilot/`. Each directory has `adapter.pt`, `train.jsonl`, `base-scores.json`, `sft-scores.json`, and `results.json`. The job directory also has `exit_status`, `job.log`, and the two-step smoke outputs. Local paired bootstrap results are in `~/Downloads/agpt-2b-sunspot-mcq-sft/effects.json`. ARC source and license are documented in its [dataset card](https://huggingface.co/datasets/allenai/ai2_arc).

## Matched SFT campaign

Use the same frozen step `92859` base, data, order, permutations, optimizer, steps, adapter targets, and seed for both training arms. Generate four orders per item with the correct answer in each slot exactly once. Randomize distractor order. The control uses full-vocabulary next-letter cross-entropy. The experimental arm adds generalized Jensen–Shannon divergence over the four restricted A–D distributions after mapping each permutation back to canonical answer identity. Cross-entropy supplies correctness even if an incorrect option has consistent scores.

Select on held-out non-MMLU data. Report rotation accuracy, fully correct four-order groups, same-letter frequency, original-order accuracy, and raw and normalized answer-text scores. Use the question as the paired statistical unit. Run the full MMLU split with locked prompts, metrics, and adapters after selection. Preserve full per-item results and the FP32 vocabulary projection. Treat text accuracy as a guardrail. The eight-subject MMLU audit remains a diagnostic for continuity with the earlier run.

## CPT and SmolLM3 reference

The FineWeb-Edu CPT path starts from MDS `global_step138650` and reaches `step-136800` after 71,722,598,400 tokens at 524,288 per step. Its source curriculum is 60% FineWeb-Edu and 40% OpenWebMath. Evaluate it alongside its own parent with the same prompts and normalization. The [archived CPT run record](../../../run-ledger/12-cot-136800-eval.md) reported 30.2% to 31.7% under the historical scoring stack. The matched evaluation measures the delta under a fixed recipe.

`SmolLM3-3B-Base` reports 44.13% cloze MMLU after 11.2T pretraining tokens. The LightEval task is pinned `cais/mmlu` with `CFFormulation` and token- and character-normalized likelihood. The published value and our five-shot score use different evaluation implementations. Run both with the same pinned task before treating their difference as the measured model gap. See the [model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base), [training recipe](https://huggingface.co/blog/smollm3), and [evaluation code](https://raw.githubusercontent.com/huggingface/smollm/main/text/evaluation/smollm3/tasks.py).

Use new CPT compute only after measuring the existing checkpoint and its parent. Use RL with a verifiable rationale-and-answer reward after SFT establishes parseable, permutation-stable held-out answers. The initial training comparison directly supervises every answer slot.

## Evaluation artifacts

The locked full-split JSON contains 57 subjects, 14,042 test rows, and 285 dev rows. SHA-256 `6d532059df3fa96a7bca0b0c0847146cd99b94843941b3aa6731c2faa0b195b9`. Source test Parquet SHA-256 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`. Source dev Parquet SHA-256 `2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f`. Report the original-order score separately from rotation diagnostics. Use non-MMLU validation for recipe selection.

## Execution record

Campaign started on `2026-11-30`. Source data preparation, the SFT ablation, and CPT conversion/evaluation are in progress. Job IDs, exact commands, dataset pins, and terminal checks will be recorded here.

### Broad SFT data and launch

The pool has 11,200 training items, 2,800 per domain across ARC, MathQA, CommonsenseQA, and CosmosQA. Validation has 320 items from official source validation splits and 160 held-out CODAH items. The filter removed 24 normalized exact or lexical near matches against MMLU test and dev. It does not measure semantic overlap or original pretraining contamination. The 1,024-step rung samples 4,096 unique items under seed 491, four permutations per item. Training data SHA-256 `18c6101c2392ced3814f877556527013bf2e18ad4c22c536c68077596dffdf80`. The source manifests, all source licenses, and tokenizer checks are under `/lus/tegu/projects/datascience/foremans/outputs/evals/agpt-mcq-20261130/`.

Initial SFT and SmolLM3 jobs `12485824` and `12485825` passed login-node preflight and exited 1 before creating application artifacts. PBS left both stdout files in the pinned source checkout. The retries use a fresh checkout, a separate PBS output directory, and job-local logging before source guards. The initial logs and checkout are retained.

### Matched CPT result

Sunspot job `12485823` ended with PBS exit 0 and application exit 0. The launcher ran from TorchTitan `af46f8a2bff02c4955e7a5e387a7af99ed7664cb` with `xpu-torch216-sync-5a7a622f16`. It re-exported the exact parent DCP and used the existing child HF export. Both scored identical MMLU test/dev Parquet hashes, five shots, BF16 backbone, FP32 output projection.

| Checkpoint | Letters | Answer text raw | Answer text per token |
|---|---:|---:|---:|
| MDS global step 138650 parent | 3,635 / 14,042 | 4,939 / 14,042 | 5,308 / 14,042 |
| FineWeb-Edu CPT step 136800 | 3,890 / 14,042 | 5,001 / 14,042 | 5,359 / 14,042 |
| Child minus parent | +1.82 pp | +0.44 pp | +0.36 pp |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Matched CPT - MMLU accuracy"
    x-axis ["Parent - Letters", "CPT 136800 - Letters", "Parent - Raw text", "CPT 136800 - Raw text", "Parent - Per-token text", "CPT 136800 - Per-token text"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.89, 27.70, 35.17, 35.61, 37.80, 38.16]
```

The CPT result sets a measured baseline for a new curriculum. Artifacts, converted parent, logs, and per-item scores live under `/lus/tegu/projects/datascience/foremans/agpt-mcq-20261130-cpt/results/12485823/`. The existing child is at `/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan/outputs/evals/cpt-fwe/step-136800/hf`.

### Restarted jobs

| Job | Purpose | Checkout |
|---|---|---|
| `12485848` | Matched ordinary and permutation-consistency SFT | `1df412d764a3f2d4e2df6d56ee55d48a7a056766` |
| `12485849` | Matched SmolLM3 reference at model revision `d78a42f79198603e614095753484a04c10c2b940` | `1df412d764a3f2d4e2df6d56ee55d48a7a056766` |

Both passed the repository submission wrapper. The source checkout is `/lus/tegu/projects/datascience/foremans/outputs/evals/agpt-mcq-20261130/source-retry/`. PBS output is in its sibling `pbs/` directory and application artifacts are in `results/<job-id>/`. The [data manifest](2026-11-30-agpt-2b-mcq-sft/manifest.json), [fetch script](2026-11-30-agpt-2b-mcq-sft/fetch.py), [preparation script](2026-11-30-agpt-2b-mcq-sft/prepare.py), and [tokenizer audit](2026-11-30-agpt-2b-mcq-sft/tokenizer-validation.json) pin the training inputs and transformations.

### SFT holdout results

Job `12485848` exited 0 after both two-step canaries and both 1,024-step arms. The paired audit matched dataset, training order and permutations, step count, seed, and validation IDs. The primary holdout contains 160 CODAH items. The four-order unit is one original question.

| Arm | All four correct | Rotated letters correct | Same letter in all orders | Raw text correct | Per-token text correct |
|---|---:|---:|---:|---:|---:|
| Ordinary base | 0/160 | 166/640 | 79/160 | 65/160 | 55/160 |
| Ordinary SFT | 61/160 | 336/640 | 2/160 | 68/160 | 54/160 |
| Consistency base | 0/160 | 165/640 | 81/160 | 65/160 | 55/160 |
| Consistency SFT | 70/160 | 344/640 | 0/160 | 68/160 | 56/160 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 327}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CODAH holdout - rotation accuracy"
    x-axis ["Ordinary base - All four", "Ordinary SFT - All four", "Consistency base - All four", "Consistency SFT - All four", "Ordinary base - Rotated letters", "Ordinary SFT - Rotated letters", "Consistency base - Rotated letters", "Consistency SFT - Rotated letters"]
    y-axis "Percent" 0 --> 100
    bar [0.00, 38.13, 0.00, 43.75, 25.94, 52.50, 25.78, 53.75]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 235}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CODAH holdout - fixed-letter predictions"
    x-axis ["Ordinary base - Same letter", "Ordinary SFT - Same letter", "Consistency base - Same letter", "Consistency SFT - Same letter"]
    y-axis "Percent" 0 --> 100
    bar [49.38, 1.25, 50.63, 0.00]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 327}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CODAH holdout - answer-text accuracy"
    x-axis ["Ordinary base - Raw", "Ordinary SFT - Raw", "Consistency base - Raw", "Consistency SFT - Raw", "Ordinary base - Per-token", "Ordinary SFT - Per-token", "Consistency base - Per-token", "Consistency SFT - Per-token"]
    y-axis "Percent" 0 --> 100
    bar [40.63, 42.50, 40.63, 42.50, 34.38, 33.75, 34.38, 35.00]
```

The held-out result selected the consistency adapter for full MMLU. Its SHA-256 is `9204ce61945323f2445cb2df31d378b836beb0f8f4a48862c103ed33a16aeea5`. Jobs `12485850` (base) and `12485851` (adapter) use the same pinned checkout and locked 14,042-item benchmark. The [paired holdout effects](2026-11-30-agpt-2b-mcq-sft/sft-effects.json) include intervals by validation split and base repeatability.

### Locked full MMLU

Both TorchTitan jobs finished with PBS exit 0. The paired audit matched all 14,042 question IDs and gold choices. Both used a BF16 backbone and FP32 output projection. The legacy rotation diagnostic covers 127 items.

| Model | Sunspot job | Letters | Raw answer text | Per-token answer text | All four rotations correct |
|---|---|---:|---:|---:|---:|
| base | `12485850` | 3,527/14,042 (25.12%) | 4,662/14,042 (33.20%) | 4,973/14,042 (35.42%) | 0/127 |
| adapter | `12485851` | 4,543/14,042 (32.35%) | 4,262/14,042 (30.35%) | 4,638/14,042 (33.03%) | 21/127 |
| SmolLM3-3B-Base | `12485849` | 8,662/14,042 (61.69%) | 6,418/14,042 (45.71%) | 6,784/14,042 (48.31%) | 57/127 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 356}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Locked MMLU - accuracy"
    x-axis ["Base - Letters", "Consistency - Letters", "SmolLM3 - Letters", "Base - Raw text", "Consistency - Raw text", "SmolLM3 - Raw text", "Base - Per-token text", "Consistency - Per-token text", "SmolLM3 - Per-token text"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.12, 32.35, 61.69, 33.20, 30.35, 45.71, 35.42, 33.03, 48.31]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 235}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Locked MMLU - all four orders correct"
    x-axis ["Base - All four", "Consistency - All four", "SmolLM3 - All four"]
    y-axis "Correct (%)" 0 --> 100
    bar [0.00, 16.54, 44.88]
```

The adapter gained 7.24 percentage points on letters (paired 95% interval +6.18 to +8.29), while raw text fell 2.85 points (−3.48 to −2.22) and per-token text fell 2.39 points (−3.01 to −1.77). Same-letter behavior fell from 96/127 to 15/127. The source-held-out CODAH text guardrail did not predict the MMLU regression. The adapter establishes a gain in answer selection with an answer-text cost. See the [paired estimates](2026-11-30-agpt-2b-mcq-sft/mmlu-paired-effects.json).

SmolLM3 job `12485849` exited 0. The reference used its native tokenizer, the same prompt text and five examples per subject, and an FP32 output projection. All three prediction files matched on 14,042 question IDs and gold choices. SmolLM3 kept the same letter across all rotations on 0/127 items. The matched SmolLM3 evaluation uses this campaign’s recipe. Its model card reports a separate LightEval aggregate.

## Follow-up campaign

Retain the original MMLU recipe and checkpoint controls. Compare the consistency adapter with a matched adapter trained on the same letter batches plus frozen-base distillation over four length-normalized answer-text scores. Use disjoint non-MMLU questions for retention and model selection. Use the existing FineWeb-Edu `step-166400` DCP to measure how far the current curriculum moved since `step-136800`. The parent remains `global_step138650`.

The expanded suite reports capability-specific metrics. Retain established commonsense tests for regression detection. Add numeric reasoning with generation and answer extraction, evidence-grounded reading, and instruction compliance. Separate base completion prompts from instruction prompts and record the template in each run. Compare per-item predictions with the same scoring policy. Keep new public datasets out of training and select adapters on non-MMLU held-out data.

### Four-choice calibration

Apply softmax to the four candidate scores. Report mean negative log likelihood, multiclass Brier score, and ten-bin top-label ECE. These probabilities are conditional on the provided choices. The raw-text and length-normalized scores define separate forecasts. Eval harness: [mcq_calibration.py](../../../../eval/mcq_calibration.py).

| Model | Letter NLL | Letter Brier | Letter ECE | Per-token text NLL | Per-token text Brier | Per-token text ECE |
|---|---:|---:|---:|---:|---:|---:|
| TorchTitan base | 1.3960 | 0.7549 | 0.0442 | 1.4495 | 0.7463 | 0.1068 |
| Consistency SFT | 1.3761 | 0.7427 | 0.0744 | 1.5239 | 0.7732 | 0.1278 |
| SmolLM3-3B-Base | 0.9065 | 0.4829 | 0.0080 | 1.2277 | 0.6390 | 0.0152 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU calibration - NLL"
    x-axis ["Base - Letters", "Consistency - Letters", "SmolLM3 - Letters", "Base - Per-token text", "Consistency - Per-token text", "SmolLM3 - Per-token text"]
    y-axis "NLL" 0 --> 1.6
    bar [1.3960, 1.3761, 0.9065, 1.4495, 1.5239, 1.2277]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU calibration - Brier score"
    x-axis ["Base - Letters", "Consistency - Letters", "SmolLM3 - Letters", "Base - Per-token text", "Consistency - Per-token text", "SmolLM3 - Per-token text"]
    y-axis "Brier score" 0 --> 0.8
    bar [0.7549, 0.7427, 0.4829, 0.7463, 0.7732, 0.6390]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU calibration - ECE"
    x-axis ["Base - Letters", "Consistency - Letters", "SmolLM3 - Letters", "Base - Per-token text", "Consistency - Per-token text", "SmolLM3 - Per-token text"]
    y-axis "ECE" 0 --> 0.14
    bar [0.0442, 0.0744, 0.0080, 0.1068, 0.1278, 0.0152]
```

All rows include 14,042 questions. Letter-only NLL for a uniform four-choice forecast is `ln(4) = 1.3863` and Brier is `0.75`. The consistency adapter improves letter accuracy and Brier while its top-label calibration error increases. The adapter also worsens all three per-token answer-text metrics. See the per-bin results for [base](2026-11-30-agpt-2b-mcq-sft/base-calibration.json), [adapter](2026-11-30-agpt-2b-mcq-sft/adapter-calibration.json), and [SmolLM3](2026-11-30-agpt-2b-mcq-sft/smollm3-calibration.json).

### Follow-up job pins

| Sunspot job | Arm | Source | Artifact root |
|---|---|---|---|
| `12485862` | CPT `166400` read-only conversion and evaluation | TorchTitan `af46f8a2bff02c4955e7a5e387a7af99ed7664cb`, launcher SHA-256 `7afc62c0adc90356cd9fbc39357a6fe99712fb597640f15f082906bf25aaecf2` | `/lus/tegu/projects/datascience/foremans/agpt-mcq-20261130-cpt/results/12485862/` |
| `12485863` | Consistency SFT plus retention | `dce416b87bdce92efa84b9845bd17d69cfe90ae3` | `/lus/tegu/projects/datascience/foremans/outputs/evals/agpt-mcq-retention-20261130/results/12485863/` |

Both use one Sunspot node and `xpu-torch216-sync-5a7a622f16`. The CPT job uses the same locked 14,042-question suite and 127-item rotation subset as the earlier CPT comparison. The DCP source is `/home/foremans/torchtitan/outputs/checkpoints/agpt-2b-cpt-fineweb-edu-n4-gbs64/step-166400/`.

The retention job repeats the previous consistency arm’s 4,096 letter-training IDs, permutations, seed 491, and 1,024 steps. Replay uses four disjoint cloze items per step, temperature 1, and KL weight 1.0 over normalized answer-text distributions from the frozen base. Replay ordered-ID SHA-256 `3e450fbc3928e4f9c517dfe87c8515b7fff824bc0d9c53aa2566553ac8a0e888`. The original 480 validation questions and 640 additional untrained items evaluate retention at steps 256, 512, and 1,024. The prespecified eligibility rules allow at most two percentage points of per-token answer-text loss on either validation set and three points of CODAH rotation loss against the previous consistency adapter. Among eligible checkpoints, rank all-four CODAH correctness first and then answer-text accuracy. Select before scoring locked MMLU.

### Expanded behavioral suite

Sunspot job `12485864` runs the suite canary on TorchTitan `92859`. It uses one node and one visible tile, source `7b65e897e824b7dea2781478ae095c0f958c3684` at `/home/foremans/agpt-behavior-20261130/source`, and job-local outputs at `/home/foremans/agpt-behavior-20261130/results/12485864/`. The compute runtime is `frameworks/2026.1.0` with `lm-eval 0.4.12`, `transformers 5.14.1`, and Intel `torch 2.13`. An isolated overlay supplies IFEval task dependencies. The repository preflight wrapper checked its dependency floor using the separate XPU 2.16 runtime.

| Capability | Benchmark and protocol |
|---|---|
| Numeric reasoning | GSM8K five-shot generation with exact extracted answer |
| Grounded reading and arithmetic | DROP zero-shot generation with exact match and token F1 |
| Verifiable instruction following | IFEval zero-shot strict prompt-level and instruction-level scores |
| Commonsense regression | HellaSwag zero-shot normalized likelihood accuracy |
| Science regression | ARC-Easy zero-shot normalized likelihood accuracy. Six exact normalized training/question overlaps were detected in the full test split, outside the canary. |

The runner retains per-example scoring artifacts, dataset revisions, limits, and generator settings. A canary checks load, inference, scoring and artifact completeness. Report model comparisons on the same fixed evaluation items. Document generation and completion prompts separately.

### CPT step 166400 and retention selection

Job `12485862` exited 0 in PBS and in the application. The `step-166400` export loaded all 111 tensors. Safetensors SHA-256 `a0f8cafe69043ddec0399171a29bc2db8f303e09130038b3249611c2c178904d`.

| CPT checkpoint | Letters correct | Raw answer text correct | Per-token answer text correct |
|---|---:|---:|---:|
| Parent `global_step138650` | 3,635/14,042 | 4,939/14,042 | 5,308/14,042 |
| `step-136800` | 3,890/14,042 | 5,001/14,042 | 5,359/14,042 |
| `step-166400` | 3,798/14,042 | 4,976/14,042 | 5,340/14,042 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 356}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CPT checkpoints - MMLU accuracy"
    x-axis ["Parent - Letters", "136800 - Letters", "166400 - Letters", "Parent - Raw text", "136800 - Raw text", "166400 - Raw text", "Parent - Per-token text", "136800 - Per-token text", "166400 - Per-token text"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.89, 27.70, 27.05, 35.17, 35.61, 35.44, 37.80, 38.16, 38.03]
```

The additional 29,600 steps yielded 19 fewer per-token correct answers than step `136800`. The step `166400` result is 32 questions above the parent on that metric. The rotation canary got 120/508 rotated answers right, with 0/127 all-four groups correct.

Retention job `12485863` exited 0 and used the exact prior letter-question and permutation digest. The two-step smoke measured finite nonzero KL and gradients. The prespecified holdout gates selected step `1024`.

| Step | Original validation per-token text | Separate diagnostic per-token text | CODAH rotations | CODAH all four | Eligible |
|---|---:|---:|---:|---:|---:|
| 256 | 37.29% | 36.25% | 25.94% | 0/160 | No |
| 512 | 38.33% | 38.28% | 50.16% | 33/160 | No |
| 1024 | 37.29% | 37.19% | 53.13% | 65/160 | Yes |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Retention selection - per-token text"
    x-axis ["Step 256 - Validation", "Step 512 - Validation", "Step 1024 - Validation", "Step 256 - Diagnostic", "Step 512 - Diagnostic", "Step 1024 - Diagnostic"]
    y-axis "Correct (%)" 0 --> 100
    bar [37.29, 38.33, 37.29, 36.25, 38.28, 37.19]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Retention selection - CODAH rotations"
    x-axis ["Step 256 - Rotated letters", "Step 512 - Rotated letters", "Step 1024 - Rotated letters", "Step 256 - All four", "Step 512 - All four", "Step 1024 - All four"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.94, 50.16, 53.13, 0.00, 20.63, 40.63]
```

The expanded suite's first canary `12485864` exited 1 because the fast tokenizer returned no EOS ID. The second, `12485865`, resolved EOS from the native model config and generated all four GSM8K responses. Its result validator exited 1 because generation emits one item record per output filter. Source `682c291` validates the expected item IDs per filter.

Canary `12485886` passed all five tasks with 4 items per task and complete item/filter records. The reusable [behavior runner](../../../../eval/behavior/README.md) pins the harness task revisions and the seeded trial panel.

| Sunspot job | Follow-up evaluation | Inputs |
|---|---|---|
| `12485887` | Retention step `1024` on locked MMLU | `12485863/retention/adapter.pt`, original locked MMLU JSON, existing Sunspot evaluation recipe |
| `12485892` | Behavior panel, base | TorchTitan `92859` |
| `12485893` | Behavior panel, consistency | Prior `12485848/consistency/adapter.pt` |
| `12485894` | Behavior panel, retention | `12485863/retention/adapter.pt` |

Panel launcher source `682c291464c09a7dab79207043889fe7589d1a8f` at `/home/foremans/agpt-behavior-20261130/source-v6/`. Panel SHA-256 `de1e3c6171897eefcd6584e108d5764710ad36fb1e0e7bd186e9f9348ad6b3de`. Results are under the campaign's `results/<job-id>/evaluation/`. The locked MMLU job uses source `1df412d764a3f2d4e2df6d56ee55d48a7a056766` and artifacts under `/lus/tegu/projects/datascience/foremans/outputs/evals/agpt-mcq-20261130/results/12485887/mmlu/`.

### Locked retention result

Job `12485887` exited 0. The per-question audit matched the question IDs and gold choices across all three TorchTitan artifacts.

| Model | Letters | Raw answer text | Per-token answer text | All four rotations correct |
|---|---:|---:|---:|---:|
| Base | 3,527/14,042 (25.12%) | 4,662/14,042 (33.20%) | 4,973/14,042 (35.42%) | 0/127 |
| Consistency | 4,543/14,042 (32.35%) | 4,262/14,042 (30.35%) | 4,638/14,042 (33.03%) | 21/127 |
| Consistency + retention | 4,855/14,042 (34.57%) | 4,501/14,042 (32.05%) | 4,844/14,042 (34.50%) | 24/127 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 356}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Locked retention - MMLU accuracy"
    x-axis ["Base - Letters", "Consistency - Letters", "Retention - Letters", "Base - Raw text", "Consistency - Raw text", "Retention - Raw text", "Base - Per-token text", "Consistency - Per-token text", "Retention - Per-token text"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.12, 32.35, 34.57, 33.20, 30.35, 32.05, 35.42, 33.03, 34.50]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 235}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Locked retention - all four orders correct"
    x-axis ["Base - All four", "Consistency - All four", "Retention - All four"]
    y-axis "Correct (%)" 0 --> 100
    bar [0.00, 16.54, 18.90]
```

Retention gained 2.22 points on letters (paired 95% interval +1.51 to +2.94) and 1.47 points on per-token text (+0.93 to +2.00) against the prior adapter. Per-token text stayed 0.92 points below base (−1.37 to −0.47). Same-letter behavior was 5/127 with retention, 15/127 with the previous adapter, and 96/127 on the base. The number of correct responses across all 508 rotations was 199 for both adapters. See the [paired estimates](2026-11-30-agpt-2b-mcq-sft/retention-effects.json) and [retention calibration](2026-11-30-agpt-2b-mcq-sft/retention-calibration.json).

The CPT `166400` per-token score changed +0.23 points relative to its parent (paired 95% interval −0.29 to +0.74) and −0.14 versus `136800` (−0.46 to +0.19). These estimates use the same 14,042 items with identical answer keys.

### Matched behavior panel results

Jobs `12485892`, `12485893`, and `12485894` all exited 0. Each arm scored 64 items per task. The paired audit matched document, prompt, and target hashes for every item. Generation used greedy completion without a chat template.

| Task | Metric | Base | Consistency | Retention |
|---|---|---:|---:|---:|
| GSM8K | Flexible exact match | 0/64 | 0/64 | 1/64 |
| DROP | Token F1 × 100 | 2.50 | 1.27 | 3.22 |
| HellaSwag | Normalized accuracy | 32/64 | 33/64 | 32/64 |
| ARC-Easy | Normalized accuracy | 39/64 | 25/64 | 37/64 |
| IFEval | Strict prompt accuracy | 13/64 | 10/64 | 14/64 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Behavior panel - HellaSwag and IFEval"
    x-axis ["HellaSwag - Base", "HellaSwag - Consistency", "HellaSwag - Retention", "IFEval - Base", "IFEval - Consistency", "IFEval - Retention"]
    y-axis "Correct (%)" 0 --> 100
    bar [50.00, 51.56, 50.00, 20.31, 15.63, 21.88]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 235}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Behavior panel - GSM8K flexible exact match"
    x-axis ["GSM8K - Base", "GSM8K - Consistency", "GSM8K - Retention"]
    y-axis "Correct (%)" 0 --> 3
    bar [0.00, 0.00, 1.56]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 235}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Behavior panel - DROP token F1"
    x-axis ["DROP - Base", "DROP - Consistency", "DROP - Retention"]
    y-axis "Token F1 x 100" 0 --> 5
    bar [2.50, 1.27, 3.22]
```


```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 330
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
    title "ARC-Easy behavior panel"
    x-axis ["AGPT base", "Consistency", "Retention"]
    y-axis "Correct out of 64" 0 --> 64
    bar [39, 25, 37]
```

Consistency SFT lost 21.88 percentage points on normalized ARC-Easy accuracy against base (paired bootstrap 95% interval −34.38 to −9.38). Retention restored 12 of those 14 correct items on net. Its remaining delta versus base was −3.13 points (−10.94 to +4.69). These are 64-item diagnostics. GSM8K and DROP show that the base and both adapters struggle to generate task answers under these completion prompts. They leave open how performance changes with reasoning SFT and an instruction template.

Per-task aggregates are available for [base](2026-11-30-agpt-2b-mcq-sft/behavior-panel-base.json), [consistency](2026-11-30-agpt-2b-mcq-sft/behavior-panel-consistency.json), and [retention](2026-11-30-agpt-2b-mcq-sft/behavior-panel-retention.json). [Paired panel effects](2026-11-30-agpt-2b-mcq-sft/behavior-panel-effects.json) include item-level bootstrap intervals. Per-item model outputs remain in the Sunspot job directories.

## Worked-solution SFT pilot

The earlier GSM8K panel yielded 58/64 strict parses for base, 56/64 for consistency, and 58/64 for retention. Exact correct was 0/64, 0/64, and 1/64, respectively. These runs usually produced an extractable number. The worked-solution pilot trains on calculations and final numeric answers.

Sunspot job `12485935` runs one node and one Intel Max 1550 tile with `xpu-torch216-sync-5a7a622f16`. Source `8d89cbc867333c0d98abbcaddf87832ade0ebda9` at `/home/foremans/agpt-reasoning-20261130/source/`. Launcher `reasoning.pbs`. Artifacts are in sibling `results/12485935/`; PBS output is in `pbs/`. The job runs a two-step smoke, then two matched arms with 192 optimizer steps each. Both freeze TorchTitan step `92859` and use rank-16 LoRA, AdamW at `5e-5`, and FP32 output projection. One arm initializes a fresh adapter. The other loads the step-1024 retention adapter from `12485863`. Both see the exact same 768 worked solutions and final answers, four per step.

The builder uses [MathQA](https://huggingface.co/datasets/allenai/math_qa) train data at Parquet revision `fafb9f7ee5b9ec4da9499f9c4177a4c91389f2d6`. It evaluates supported arithmetic expressions using exact fractions, requires agreement with the labeled numeric option, and writes recomputed calculation steps. It removes exact and lexical near-duplicates of all pinned GSM8K train/test and MMLU dev/test questions. This check covers lexical overlap. The arithmetic subset has 406 general, 161 physics, 129 gain, 55 other, 16 geometry, and one probability item. Locked dataset SHA-256 `cd4f061754fab28e55f759fa43c11497711ee29378e71d60a5e0b44ab39019ee`.

Evaluate each initialization before and after training. The primary diagnostic uses 192 GSM8K test items sampled with seed 641, two pinned train demonstrations, greedy decoding, and a 192-token cap. The answer parser records explicit-format parse rate, exact numeric match, flexible numeric match, and generation length. The regression checks use 128 MMLU items and the 63 four-choice ARC-Easy items from the behavior panel. GSM8K evaluation source is [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) at `740312add88f781978c0658806c59bc2815b9866`.

A checksum-verified archive in `~/Downloads/agpt-2b-reasoning-and-retention-archive/` holds the previous retention run, raw five-task panel outputs, locked retention MMLU outputs, and pinned source bundles. The local archive contains experiment data and model adapters.

### Reasoning pilot results

Job `12485935` exited 0 in PBS and in the application. Both arms finished 192 updates and all before/after evaluations. The paired audit verified all 192 GSM8K question IDs and gold answers across both arms.

| Initialization | Phase | GSM8K explicit numeric parse | GSM8K strict correct | GSM8K flexible correct | At 192-token cap | MMLU per-token text | ARC-Easy per-token text |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Before | 23/192 | 0/192 | 3/192 | 192/192 | 53/128 | 38/63 |
| Base | After | 29/192 | 1/192 | 6/192 | 163/192 | 52/128 | 34/63 |
| Retention | Before | 8/192 | 1/192 | 2/192 | 192/192 | 47/128 | 41/63 |
| Retention | After | 89/192 | 1/192 | 2/192 | 104/192 | 50/128 | 41/63 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 327}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Reasoning pilot - GSM8K flexible correctness and token cap"
    x-axis ["Base before - Flexible correct", "Base after - Flexible correct", "Retention before - Flexible correct", "Retention after - Flexible correct", "Base before - At cap", "Base after - At cap", "Retention before - At cap", "Retention after - At cap"]
    y-axis "Percent" 0 --> 100
    bar [1.56, 3.13, 1.04, 1.04, 100.00, 84.90, 100.00, 54.17]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 327}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Reasoning pilot - regression checks"
    x-axis ["Base before - MMLU", "Base after - MMLU", "Retention before - MMLU", "Retention after - MMLU", "Base before - ARC-Easy", "Base after - ARC-Easy", "Retention before - ARC-Easy", "Retention after - ARC-Easy"]
    y-axis "Correct (%)" 0 --> 100
    bar [41.41, 40.63, 36.72, 39.06, 60.32, 53.97, 65.08, 65.08]
```


```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 330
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
    title "GSM8K explicit numeric parses"
    x-axis ["Base before", "Base after", "Retention before", "Retention after"]
    y-axis "Parsed out of 192" 0 --> 192
    bar [23, 29, 8, 89]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 330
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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "GSM8K strictly correct answers"
    x-axis ["Base before", "Base after", "Retention before", "Retention after"]
    y-axis "Correct out of 192" 0 --> 6
    bar [0, 1, 1, 1]
```

The retention arm produced 81 more explicit numeric answers. Strict correctness stayed at one and flexible correctness stayed at two. The intervention taught the response form without a measured correctness gain on GSM8K. The base arm gained three flexible matches, with four fewer correct answers on the ARC-Easy slice. The subset results do not support promoting either reasoning adapter. The training distribution consists of filtered MathQA arithmetic traces with integer answers. A broader worked-solution recipe remains untested in this pilot.

[Paired estimates](2026-11-30-agpt-2b-mcq-sft/reasoning-paired-effects.json) include per-question comparisons for both arms. The verified archive now also contains `agpt-reasoning-12485935.tar` with the new adapters, job log, per-item generations, and regression outputs. See `REASONING-SHA256SUMS.txt`.

## Answer-only and worked-solution ablation

Job `12485940` uses one Sunspot node, one XPU tile, and source `367a2a31e71ba8e35600fdc285a57880f4bc91a4` at `/home/foremans/agpt-answer-ablation-20261130/source/`. Runtime `xpu-torch216-sync-5a7a622f16`. Launcher `ablation.pbs`, job-local outputs `results/12485940/`, scheduler output `pbs/`.

Both arms start from the step-1024 retention adapter from `12485863`. They see the same 1,536 GSM8K training questions in the same order, with four questions per step for 384 AdamW updates at `5e-5`. The control target is the number alone. The auxiliary arm sees that same number followed by the dataset's natural-language worked solution. Both predict the number first so the answer-only evaluation uses the same opening target. The auxiliary arm sees more supervised tokens. This experiment tests auxiliary explanation supervision and leaves inference-time chain-of-thought untested.

The builder checks every calculator annotation in each retained solution with exact rational arithmetic and requires the final annotation to match the labeled answer. It excludes lexical duplicates against GSM8K test, both SVAMP splits, and MMLU dev/test. This verifies the annotations and numeric labels. It leaves semantic contamination and the unannotated prose outside that check. Locked input SHA-256 `038478723ed74433d6d152016f3011c77ad65497ccddee885e98e95deccf91a3`. GSM8K revision `740312add88f781978c0658806c59bc2815b9866`. SVAMP revision `5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef`.

Evaluation uses 256 seeded GSM8K test questions, all 300 SVAMP test questions, four demonstrations from each task's train split, greedy answer-only generation with a 32-token cap, and a numeric parser that reads the start of the answer. The `SmolLM3-3B-Base` positive control must get at least 8 of 32 items correct on each task before training. The two-step smoke checks finite loss and nonzero gradients for each arm. Terminal model evaluation includes the 128-question MMLU slice and 63-question ARC-Easy regression slice. Both adapters must be compared against the untouched retention checkpoint on the same questions.

### Ablation results

Job `12485940` exited 0 in PBS and in the application. The `SmolLM3-3B-Base` control scored 11/32 on GSM8K and 22/32 on SVAMP. Both AGPT arms finished 384 updates. The answer-only arm used 8,185 supervised tokens. The worked-solution arm used 144,651.

| Model | GSM8K parsed | GSM8K correct | SVAMP parsed | SVAMP correct | MMLU per-token text | ARC-Easy per-token text |
|---|---:|---:|---:|---:|---:|---:|
| Retention start | 250/256 | 5/256 | 300/300 | 6/300 | 46/128 | 41/63 |
| Answer only | 256/256 | 5/256 | 300/300 | 6/300 | 43/128 | 37/63 |
| Answer + solution | 255/256 | 5/256 | 300/300 | 4/300 | 49/128 | 37/63 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Answer ablation - numeric parse rate"
    x-axis ["Start - GSM8K", "Answer only - GSM8K", "With solution - GSM8K", "Start - SVAMP", "Answer only - SVAMP", "With solution - SVAMP"]
    y-axis "Parsed (%)" 0 --> 100
    bar [97.66, 100.00, 99.61, 100.00, 100.00, 100.00]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 400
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
    title "Numeric exact match"
    x-axis ["GSM8K Start", "GSM8K Answer only", "GSM8K With solution", "SVAMP Start", "SVAMP Answer only", "SVAMP With solution"]
    y-axis "Correct (%)" 0 --> 4
    bar [1.95, 1.95, 1.95, 2.0, 2.0, 1.33]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 400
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
      plotColorPalette: "#4CAF50, #838383"
---
xychart-beta horizontal
    title "SFT change vs retention start"
    x-axis ["GSM8K answer", "GSM8K solution", "SVAMP answer", "SVAMP solution", "MMLU answer", "MMLU solution", "ARC-Easy answer", "ARC-Easy solution"]
    y-axis "Percentage points" -8 --> 4
    bar [0, 0, 0, -0.67, -2.34, 2.34, -6.35, -6.35]
    line [0, 0, 0, 0, 0, 0, 0, 0]
```

The starting adapter parsed 550/556 math answers. Answer-only SFT raised that to 556/556 and emitted an end token on every item. Its exact-match counts stayed fixed on both tasks. The worked-solution arm tied answer-only on GSM8K and scored two fewer exact matches on SVAMP (−0.67 points, paired bootstrap 95% interval −2.33 to +0.67). Both arms lost four net ARC-Easy answers relative to the starting adapter. The MMLU slice moved in opposite directions by three net answers per arm. Its paired 95% intervals relative to the starting adapter both cross zero. Keep the starting retention adapter for this recipe. [Paired estimates](2026-11-30-agpt-2b-mcq-sft/answer-ablation-paired-effects.json)

The checksum-verified Downloads archive contains `agpt-answer-ablation-12485940.tar`, `agpt-answer-ablation-source.bundle`, and the paired estimates. See `ABLATION-SHA256SUMS.txt`.

## CPT step 186000 follow-up

Training job `12485852` was still running at submission. Step `186000` was the newest completed save at inspection, with 32 DCP shards and metadata SHA-256 `600c1b93f221e2dc8d228bd438cb07a11d7666de1cba05018b43fe3ba3c2a140`. The job reads the save at `/home/foremans/torchtitan/outputs/checkpoints/agpt-2b-cpt-fineweb-edu-n4-gbs64/step-186000`.

- `12485964` exports the DCP to BF16 HF weights and runs the locked 14,042-item MMLU protocol. Compare letters, raw answer text, and per-token answer text against the exact MDS parent and CPT `166400` using the existing per-item outputs. Checkout `af46f8a2bff02c4955e7a5e387a7af99ed7664cb`, runtime `xpu-torch216-sync-5a7a622f16`, launcher `mmlu.pbs`.
- `12485965` starts after `12485964` exits successfully. It scores all three exports on the pinned five-task, 64-item-per-task behavior panel. Checkout `682c291464c09a7dab79207043889fe7589d1a8f`, runtime `frameworks/2026.1.0`, launcher `panel.pbs`.

Both launchers, input checksums, and job-local outputs are under `/home/foremans/agpt-cpt-followup-20261130/`. The evaluation jobs each use one Sunspot node and one XPU tile.

## CPT final step 190734

CPT finished at step `190734` (100% of the 100B budget); job `12485861` saved the final checkpoint at 2026-12-01 08:25 UTC. Job `12485976` ran the same `mmlu.pbs` with only the step, job name, and output directory changed. DCP metadata SHA-256 `3f4417c4e6f2f30bbe08407c377495d72378e8a1fbd588dc8a0237d5602efa8e`. Launcher and outputs: `/home/foremans/agpt-cpt-final-20261201/`.

| Checkpoint | Job | Letter | Answer text (raw) | Answer text (per-token) |
|---|---|---:|---:|---:|
| MDS parent | `12485823` | 0.2589 | 0.3517 | 0.3780 |
| CPT `166400` | `12485862` | 0.2705 | 0.3544 | 0.3803 |
| CPT `186000` | `12485964` | 0.2718 | 0.3543 | 0.3787 |
| CPT `190734` (final) | `12485976` | 0.2762 | 0.3533 | 0.3796 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 450}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CPT checkpoints - locked MMLU"
    x-axis ["Parent letters", "166400 letters", "186000 letters", "190734 letters", "Parent raw text", "166400 raw text", "186000 raw text", "190734 raw text", "Parent per-token text", "166400 per-token text", "186000 per-token text", "190734 per-token text"]
    y-axis "Correct (%)" 0 --> 100
    bar [25.89, 27.05, 27.18, 27.62, 35.17, 35.44, 35.43, 35.33, 37.8, 38.03, 37.87, 37.96]
```

All four runs used 14,042 questions and five shots. Jobs `12485964`, `12485965`, and `12485976` exited 0 in PBS and in the application. The paired audit matched question IDs, answer keys, and answer-token counts. Final CPT gained **1.74 points** on letters (paired 95% interval +0.77 to +2.71) and **0.16 points** on per-token answer text (−0.35 to +0.67) versus the parent. Step `186000` gained **0.07 points** on per-token text (−0.44 to +0.58).

The five-task panel completed for the parent, `166400`, and `186000`, with 64 questions per task. Final-checkpoint panel job `12485984` reused the same tasks and inputs and exited 0 in PBS and in the application.

| Metric | Parent | 166400 | 186000 | 190734 |
|---|---:|---:|---:|---:|
| GSM8K flexible exact match | 5/64 | 2/64 | 3/64 | 3/64 |
| DROP token F1 × 100 | 7.41 | 3.06 | 1.63 | 1.38 |
| HellaSwag normalized accuracy | 33/64 | 36/64 | 36/64 | 36/64 |
| ARC-Easy normalized accuracy | 40/64 | 38/64 | 38/64 | 36/64 |
| IFEval strict prompt accuracy | 14/64 | 14/64 | 11/64 | 14/64 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 450}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CPT five-task panel - accuracy"
    x-axis ["GSM8K Parent", "GSM8K 166400", "GSM8K 186000", "GSM8K 190734", "HellaSwag Parent", "HellaSwag 166400", "HellaSwag 186000", "HellaSwag 190734", "ARC-Easy Parent", "ARC-Easy 166400", "ARC-Easy 186000", "ARC-Easy 190734", "IFEval Parent", "IFEval 166400", "IFEval 186000", "IFEval 190734"]
    y-axis "Correct (%)" 0 --> 100
    bar [7.81, 3.13, 4.69, 4.69, 51.56, 56.25, 56.25, 56.25, 62.5, 59.38, 59.38, 56.25, 21.88, 21.88, 17.19, 21.88]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "CPT five-task panel - DROP"
    x-axis ["Parent", "166400", "186000", "190734"]
    y-axis "Token F1 x 100" 0 --> 10
    bar [7.41, 3.06, 1.63, 1.38]
```

The final checkpoint gained three HellaSwag answers and lost two GSM8K and four ARC-Easy answers versus the parent. IFEval strict prompt accuracy tied the parent. Each task has 64 items.

## Matched CPT data-mix pilot

The control uses FineWeb-Edu. The treatment replaces 25% of packed training rows with filtered `Cosmopedia` auto-math and OpenStax text. Grain mixes fixed-length rows, so the target weight is a token share. This pure FineWeb-Edu control is a new comparison arm. The historical 100B CPT run used its own data recipe.

Both arms fork the model-only MDS `global_step138650` DCP with fresh AdamW, 20 warmup steps, and a constant `2e-6` learning rate afterward. The pilot uses 24 XPU tiles on two Sunspot nodes, 8,192 tokens per rank per update, and 512 updates for **100,663,296 training tokens per arm**. Checkout `af46f8a2bff02c4955e7a5e387a7af99ed7664cb`, runtime `xpu-torch216-sync-5a7a622f16`. The training jobs save a separate DCP, export BF16 weights, and score all 14,042 locked MMLU questions with an FP32 output projection. Per-token answer-text accuracy is primary. Letters and raw answer text are secondary. The paired comparison checks matching question IDs, labels, and token counts. Run the five-task panel before selecting an arm for retention SFT.

Corpus prep pins `HuggingFaceTB/cosmopedia` at `0ae6ec63f91742bd2d1eaef4f02232c55d719385` and selects the first auto-math and OpenStax train shards. It removes normalized exact MMLU dev/test question matches of at least 40 characters from the added corpus. This checks literal overlap with those splits. The prep job records the raw and filtered data hashes and row counts.

Sunspot workspace `/home/foremans/agpt-cpt-mix-20261201/`. See `source.sha256`, `parent.sha256`, `prepared.sha256` once prep completes, and `results/<job-id>/` for job-local outputs.

| Stage | Sunspot job | Dependency |
|---|---|---|
| Corpus prep | `12485988` | None |
| Control smoke, 10 updates | `12485989` | Corpus prep |
| Textbook smoke, 10 updates | `12485990` | Corpus prep |
| Control pilot, 512 updates | `12485991` | Both smokes |
| Textbook pilot, 512 updates | `12485992` | Both smokes |

Submission verified. Training and evaluation results are pending.

Corpus prep exited 0. It retained 100,352 auto-math rows and 63,159 OpenStax rows, and removed seven OpenStax rows with exact normalized question overlap. Both original smokes exited 139 at `MPI_Init_thread` before training, with `PMIX_Init returned -25`. The dependent pilot jobs did not run.

Launcher `train-v2.pbs` starts Python under Sunspot PALS `mpiexec` with explicit distributed ranks. It uses the same training source and prepared data. Replacement smokes `12485995` (control) and `12485996` (textbook) gate replacement pilot jobs `12485997` and `12485998`. See `retry.sha256` and `retry-submissions.txt` in the Sunspot workspace.

The direct PALS smokes also exited 1 before training. Both launcher logs were empty. The corresponding dependent pilot jobs did not run. The first failure occurred in MPI initialization during the pilot's Python launch bootstrap. The earlier 100B CPT job `12485861` completed using `ezpz launch` on Sunspot with the same venv, which verifies a working path on this system.

Smokes `12486001` and `12486002` restore `ezpz launch` in `train-v3.pbs`. They match the earlier job's module order and library search order, and write diagnostics directly to per-job logs. The MPI root cause remains unverified. Wait for both 10-step runs and their checkpoints before releasing the 512-step arms.

Both v3 jobs stopped at the clean-checkout assertion. The shared checkout contained two untracked core dumps from the original MPI startup crashes. This confirms why v3 stopped and is consistent with the silent v2 exits at the same guard. The direct MPI retry did not establish that its worker launcher ran.

Smokes `12486005` and `12486006` use `train-v4.pbs` and a clean campaign-local checkout at the same SHA. They use `ezpz launch` with core dumps disabled. The original dumps remain in the shared checkout.

The v4 jobs launched all workers through `ezpz launch`. The custom wrapper skipped TorchTitan's distributed entry point, so device selection stopped at `LOCAL_RANK`. V5 jobs `12486011` and `12486012` used the normal entry point and reached trainer construction. Both stopped because the isolated checkout lacked the relative tokenizer path.

Launcher `train-v6.pbs` uses the absolute `global_step138650` tokenizer path. The tokenizer JSON matches the earlier CPT tokenizer byte for byte, with SHA-256 `c15eb04bc5ad609fb26533e8525302c5640a945e5f67f65b7c849900acda7d99`. Smokes `12486014` and `12486015` gate the 512-step control `12486016` and textbook arm `12486017`. See `retry-v6.sha256` and `retry-v6-submissions.txt`.

The v6 smokes failed while Hugging Face Datasets opened materialized Arrow files. Multiple ranks in both arms hit truncated reads. Each arm had built a roughly 56 GiB cache. Neither full job ran.

Cache prep `12486024` takes the first 16,384 documents from each of the same 16 FineWeb-Edu shards and writes a text-only Parquet slice. One process materializes both datasets in a shared cache and checks row counts before releasing the workers. Both arms use the same reduced FineWeb-Edu pool, and the optimizer schedule, replacement fraction, and token budget stay fixed. Smokes `12486025` and `12486026` gate full pilots `12486027` and `12486028`. See `retry-v7.sha256`, `retry-v7-submissions.txt`, and `fwe-v7.sha256` after preparation completes.

Shared cache prep `12486024` exited 0 with 262,144 FineWeb-Edu and 163,511 textbook rows. Smokes `12486025` and `12486026` loaded the MDS parent, completed 10 optimizer updates, and saved model-only DCPs with 24 nonempty shards each. The trainer and `ezpz launch` completed successfully. The PBS wrapper exited 1 because its final assertion looked for the checkpoint outside `checkpoints/exports/`. The held v7 pilots did not run.

Launcher `train-v8.pbs` checks and converts `checkpoints/exports/step-512`. The verified smokes cleared the training gate, and full pilot jobs `12486034` (control) and `12486035` (textbook) were submitted. See `retry-v8.sha256` and `retry-v8-submissions.txt`.

### Pilot results

Jobs `12486034` and `12486035` exited 0 in PBS and in the application. Both saved step `512` and scored all 14,042 locked MMLU questions. The paired audit matched question IDs, gold choices, and answer-token counts.

| Arm | Letters | Raw answer text | Per-token answer text |
|---|---:|---:|---:|
| FineWeb-Edu control | 3,700/14,042 (26.35%) | 4,942/14,042 (35.19%) | 5,289/14,042 (37.67%) |
| 25% textbook mix | 3,504/14,042 (24.95%) | 4,919/14,042 (35.03%) | 5,193/14,042 (36.98%) |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 269}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "Matched 100.7M-token CPT pilot"
    x-axis ["Control letters", "Textbook letters", "Control raw text", "Textbook raw text", "Control per-token text", "Textbook per-token text"]
    y-axis "Correct (%)" 0 --> 100
    bar [26.35, 24.95, 35.19, 35.03, 37.67, 36.98]
```

The textbook mix lost **0.68 percentage points** on the primary per-token metric versus control (paired 95% interval −1.13 to −0.23). It lost **1.40 points** on letters (−2.13 to −0.66) and **0.16 points** on raw answer text (−0.60 to +0.27). This is one seed at 100.7M tokens. Keep the existing retention adapter for letter scoring. The textbook arm did not clear the MMLU gate for a follow-up retention run. [Paired estimates](2026-11-30-agpt-2b-mcq-sft/cpt-mix-pilot-paired-effects.json)

## Supervised answer-text ranking SFT

Sunspot jobs `12486083` (retention control) and `12486084` (retention plus answer-text ranking) start from the TorchTitan `92859` base with fresh rank-16 adapters. Both run a two-step smoke before 1,024 updates with the original retention setup. Seed `491`, AdamW at `1e-4`, four letter questions and four disjoint answer-text replay questions per update, unit consistency and retention KL weights, and FP32 output projection. The training JSON is byte-identical to historical retention job `12485863`.

The treatment adds weight-1 cross-entropy over the four per-token answer-text scores, using the labeled correct option on the same replay questions. The control has weight 0. Both use the same training examples, permutations, and replay order. Compare the fixed step `1024` adapters on all 14,042 locked MMLU questions. Per-token answer-text accuracy is primary. Report paired letter accuracy and the 63-item ARC-Easy text slice as regression checks, and compare the control with the prior retention run.

Source `596ed965e68e0bdd9d6ea5b584fdc4f57d5ad57c`, runtime `xpu-torch216-sync-5a7a622f16`, one node and one XPU tile per arm. Launcher `source/campaign.pbs`, checksums `inputs.sha256`, and job-local artifacts `results/<job-id>/` live under `/home/foremans/agpt-answer-rank-20261201/`.

### Answer-text ranking results

Both jobs exited 0 in PBS and in the application, completed 1,024 updates, and matched on the ordered training and permutation digest. The paired audit matched evaluation item IDs, labels, and continuation token counts.

| Metric | Retention control | + Answer-text ranking | Paired delta (95% interval), pp |
|---|---:|---:|---:|
| MMLU per-token text | 4,875/14,042 | 5,188/14,042 | +2.23 (+1.58 to +2.88) |
| MMLU letters | 4,845/14,042 | 4,206/14,042 | −4.55 (−5.54 to −3.56) |
| ARC-Easy per-token text | 37/63 | 44/63 | +11.11 (+1.08 to +21.14) |
| ARC-Easy letters | 46/63 | 39/63 | −11.11 (−26.55 to +4.32) |

```mermaid
---
config: {"fontFamily":"Iosevka25, Iosevka, monospace","xyChart":{"width":900,"height":320},"themeVariables":{"xyChart":{"backgroundColor":"transparent","titleColor":"#838383","xAxisLabelColor":"#838383","yAxisLabelColor":"#838383","yAxisTitleColor":"#838383","plotColorPalette":"#2196F3"}}}
---
xychart-beta horizontal
    title "Locked answer selection by scoring format"
    x-axis ["MMLU text control", "MMLU text ranking", "MMLU letters control", "MMLU letters ranking", "ARC text control", "ARC text ranking", "ARC letters control", "ARC letters ranking"]
    y-axis "Correct (%)" 0 --> 100
    bar [34.72, 36.95, 34.50, 29.95, 58.73, 69.84, 73.02, 61.90]
```

The control scored 31 more MMLU text items and 10 fewer letters than historical retention job `12485887`. The ranking arm gained 215 per-token text answers versus the untouched TorchTitan base. Keep the retention adapter for letter scoring. Lower ranking weights are the next test for a joint adapter. [Paired effects](2026-11-30-agpt-2b-mcq-sft/answer-ranking-paired-effects.json)

### Ranking-weight sweep

Sunspot jobs `12486121`, `12486122`, and `12486123` test answer-text ranking weights `0.10`, `0.25`, and `0.50`. Source `1840897a872c1ae9404e7b5f4a8aa6ff8f1286d4` adds these values to the argument parser. All arms use the same frozen `92859` base, seed, replay order, optimizer schedule, and 1,024 updates. Each runs a two-step smoke, the locked MMLU evaluation, and the 63-item ARC-Easy check. Compare against the completed weight-`0` and weight-`1` runs. Compare both MMLU scoring formats before selecting a joint adapter.

Launcher `sweep-source/campaign.pbs`, runtime `xpu-torch216-sync-5a7a622f16`. See `sweep-submissions.txt`, `inputs.sha256`, and `results/<job-id>/` under `/home/foremans/agpt-answer-rank-20261201/`.

All three sweep jobs exited 0 in PBS and in the application. All five arms completed 1,024 updates with identical training permutation and replay digests. The paired audit matched item IDs, answer keys, and continuation token counts. Intervals are paired 95% normal intervals over evaluation questions for one training seed.

| Weight | Job | MMLU text | MMLU text delta, pp | MMLU letters | MMLU letter delta, pp | ARC-Easy text | ARC-Easy letters |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `12486083` | 4,875/14,042 | — | 4,845/14,042 | — | 37/63 | 46/63 |
| `0.10` | `12486121` | 4,903/14,042 | +0.20 (−0.17 to +0.57) | 4,597/14,042 | −1.77 (−2.46 to −1.08) | 42/63 | 45/63 |
| `0.25` | `12486122` | 4,958/14,042 | +0.59 (+0.16 to +1.02) | 4,634/14,042 | −1.50 (−2.18 to −0.83) | 41/63 | 43/63 |
| `0.50` | `12486123` | 5,049/14,042 | +1.24 (+0.68 to +1.80) | 4,779/14,042 | −0.47 (−1.23 to +0.29) | 44/63 | 44/63 |
| `1.0` | `12486084` | 5,188/14,042 | +2.23 (+1.58 to +2.88) | 4,206/14,042 | −4.55 (−5.54 to −3.56) | 44/63 | 39/63 |

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 385}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "MMLU answer-text ranking sweep"
    x-axis ["0 per-token answer text", "0.10 per-token answer text", "0.25 per-token answer text", "0.50 per-token answer text", "1.0 per-token answer text", "0 letters", "0.10 letters", "0.25 letters", "0.50 letters", "1.0 letters"]
    y-axis "Correct (%)" 0 --> 100
    bar [34.72, 34.92, 35.31, 35.96, 36.95, 34.5, 32.74, 33.0, 34.03, 29.95]
```

```mermaid
---
config: {"fontFamily": "Iosevka25, Iosevka, monospace", "xyChart": {"width": 900, "height": 385}, "themeVariables": {"xyChart": {"titleColor": "#838383", "xAxisTitleColor": "#838383", "xAxisLabelColor": "#838383", "xAxisTickColor": "#838383", "xAxisLineColor": "#838383", "yAxisLabelColor": "#838383", "yAxisTitleColor": "#838383", "yAxisTickColor": "#838383", "yAxisLineColor": "#838383", "backgroundColor": "transparent", "plotColorPalette": "#2196F3"}}}
---
xychart-beta horizontal
    title "ARC-Easy answer-text ranking sweep"
    x-axis ["0 per-token answer text", "0.10 per-token answer text", "0.25 per-token answer text", "0.50 per-token answer text", "1.0 per-token answer text", "0 letters", "0.10 letters", "0.25 letters", "0.50 letters", "1.0 letters"]
    y-axis "Correct (%)" 0 --> 100
    bar [58.73, 66.67, 65.08, 69.84, 69.84, 73.02, 71.43, 68.25, 69.84, 61.9]
```

Every tested positive weight lost MMLU letter accuracy versus the retention control. At weight `0.50`, MMLU answer text gained 174 items and letters lost 66. ARC-Easy answer text gained seven items on the 63-item slice. Keep weight `0` for letter scoring. Weight `0.50` is the candidate for a follow-up that requires retaining most of the letter score while improving answer-text ranking. Verify it across seeds and on a separate evaluation set before selecting a joint adapter. [Paired estimates](2026-11-30-agpt-2b-mcq-sft/answer-ranking-sweep-paired-effects.json)
