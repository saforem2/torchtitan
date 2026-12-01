# MMLU letter vs answer text, all production chains (2026-12-01)

Every production head, scored on MMLU twice: by the answer letter (`mmlu`,
MCF) and by the answer text (`mmlu_continuation`, CF). Both are 5-shot, full
14,042 questions, no `--limit`. Commonsense tasks were run alongside for the
models exported this round.

The letter score is at chance for every model. Chance is a band, not 0.25:
always answering D scores 0.2689 and always answering A scores 0.2295
([mmlu-letter-prior-at-chance.md](mmlu-letter-prior-at-chance.md)). The answer-text
score separates the models.

## Results

| Model | Checkpoint | Tokens | MMLU letter | MMLU answer text | HellaSwag (norm) | ARC-E | ARC-C 25-shot (norm) | PIQA (norm) | Winogrande |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2B 512N | `step-46429` (final) | 4.674T | 0.2521 | 0.3203 | 0.5385 | 0.6519 | 0.3549 | 0.7171 | 0.5241 |
| 2B 256N | `step-92859` (final) | 4.674T | 0.2460 | 0.3321 | 0.5600 | 0.6490 | 0.3737 | 0.7323 | 0.5501 |
| 2B 512N const-LR fork | `step-43300` | 4.359T | 0.2434 * | 0.3223 * | | | | | |
| v2-4B (OLMo-3, 4K) | `step-38000` | 956B | 0.2640 | 0.3630 | 0.6717 | 0.7172 | 0.4437 | | |
| v2-10B (OLMo-3, 4K) | `step-16300` | 410B | 0.2436 | 0.3607 | 0.6607 | 0.7159 | 0.4300 | | |
| 20B 256N | `step-22900` | 1,152.6B | 0.2698 | **0.3794** | **0.7006** | **0.7492** | **0.4642** | 0.7840 | **0.6354** |
| 20B 512N | `step-11500` | 1,157.6B | 0.2612 | 0.3721 | 0.6948 | 0.7361 | 0.4505 | **0.7856** | 0.6014 |
| 20B fork (from 3000) | `step-3500` | 352.3B | 0.2661 | 0.3294 | 0.5894 | 0.6696 | 0.3797 | 0.7497 | 0.5525 |

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 332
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
    title "MMLU answer text (5-shot) by model"
    x-axis ["2B 512N final", "2B 256N final", "2B 512N const-LR fork", "v2-4B step-38000", "v2-10B step-16300", "20B 256N step-22900", "20B 512N step-11500", "20B fork step-3500"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.3203, 0.3321, 0.3223, 0.3630, 0.3607, 0.3794, 0.3721, 0.3294]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 332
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
    title "MMLU letter (5-shot) by model, chance band 0.23-0.27"
    x-axis ["2B 512N final", "2B 256N final", "2B 512N const-LR fork", "v2-4B step-38000", "v2-10B step-16300", "20B 256N step-22900", "20B 512N step-11500", "20B fork step-3500"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.2521, 0.2460, 0.2434, 0.2640, 0.2436, 0.2698, 0.2612, 0.2661]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 298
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
    title "HellaSwag acc_norm (0-shot) by model"
    x-axis ["2B 512N final", "2B 256N final", "v2-4B step-38000", "v2-10B step-16300", "20B 256N step-22900", "20B 512N step-11500", "20B fork step-3500"]
    y-axis "acc_norm (fraction)" 0 --> 1
    bar [0.5385, 0.5600, 0.6717, 0.6607, 0.7006, 0.6948, 0.5894]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 298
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
    title "ARC-Challenge acc_norm (25-shot) by model"
    x-axis ["2B 512N final", "2B 256N final", "v2-4B step-38000", "v2-10B step-16300", "20B 256N step-22900", "20B 512N step-11500", "20B fork step-3500"]
    y-axis "acc_norm (fraction)" 0 --> 1
    bar [0.3549, 0.3737, 0.4437, 0.4300, 0.4642, 0.4505, 0.3797]
```

All rows are lm-eval 0.4.12 on Sunspot, except `*` (lm-eval 0.4.10 on Aurora).
Tokens are steps x GBS x sequence length.

- **Letter:** every model is inside the 0.2295--0.2689 band. 20B 256N (0.2698)
  sits on its upper edge, no further above always-D than the 2B runs are below it.
- **Answer text:** 20B (0.372--0.379) > v2-4B / v2-10B (0.361--0.363) > 2B finals
  (0.320--0.332). The 20B chains get there on a quarter of the 2B tokens.
- **v2-10B ~= v2-4B** at 43% of the 4B's tokens.
- **20B fork at 352B** trails the parent chains on every task, as expected from its
  token count.
- **Commonsense:** at a quarter of the 2B tokens, 20B 256N leads the 2B finals by
  14-16 points on HellaSwag (0.701 vs 0.539-0.560), 10 on ARC-E and 9-11 on ARC-C.
  The 2B commonsense rows are job `12486022` (Sunspot, same harness and shots).

## Harness version check

The 2B finals were scored on both clusters. lm-eval 0.4.10 (Aurora,
frameworks/2025.3.1) and 0.4.12 (Sunspot, frameworks/2026.1.0) agree to within
0.008:

| Model | Letter 0.4.10 | Letter 0.4.12 | Answer text 0.4.10 | Answer text 0.4.12 |
|---|---:|---:|---:|---:|
| 2B 512N `step-46429` | 0.2525 | 0.2521 | 0.3197 | 0.3203 |
| 2B 256N `step-92859` | 0.2435 | 0.2460 | 0.3314 | 0.3321 |

## Artifacts

| Host | Path |
|---|---|
| Sunspot | `/lus/tegu/projects/datascience/foremans/evals-20261130/{2b,v2,20b}/<model>/` |
| Aurora | `/flare/AuroraGPT/foremans/scratch/evals-20261130/2b/<model>/{mmlu_letter_5shot,mmlu_cont_5shot}/` |

Each model directory holds `results.json` per task group and the `sanity.json`
loss gate that ran before scoring.
