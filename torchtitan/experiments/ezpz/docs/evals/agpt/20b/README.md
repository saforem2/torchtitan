# Evaluation Results — agpt 20B

> **Living document** — updated as new eval results come in.
>
> Last updated: 2026-12-07
>
> **Training curves:** see [`docs/production/agpt/20b/`](../../../production/agpt/20b/README.md)
> for loss / throughput / MFU dashboards (v1 256N + v1 512N).
>
> **Note:** the historical v1 results are from the bf16-tainted
> 20B 256N SophiaG run (steps 100-2,500), where RMSNorm.weight was
> frozen at 1.0 due to sub-ULP master-weight updates (see
> [`docs/guides/training-dtype-bf16-norm-freeze.md`](../../../guides/training-dtype-bf16-norm-freeze.md)).
> All v1 scores hover near random — this is consistent with the model
> having no trainable normalization. The fp32-master v1 run
> (`agpt-20b-v2`, 512N) advanced cleanly through step-4,500 (453B
> tokens, 2026-06-10), with monotonic per-benchmark progression
> throughout.
>
> **Current endpoint coverage:** 20B-512 step 11,100 (`8880564`) and 20B-256
> step 17,500 (`8880658`) both have accepted seven-measurement artifacts. The
> six ordinary tasks are 0-shot; ARC-Challenge is 25-shot and remains labeled
> separately. Generated charts are pending a data-complete Aurora rerender so
> these two endpoint rows are not silently omitted.

> [!WARNING]
> Tail backfill `8878144` for 20B-512 step 11,100 produced no result. Conversion
> failed before loading the checkpoint because its bare
> `frameworks/2025.3.1` Python lacked `spmd_types`; the wrapper masked that
> failure and PBS recorded `Exit_status=0`. The identical queued 20B-256
> step-17,000 job `8878145` was cancelled before allocation. Neither checkpoint
> has a fresh accepted eval from this attempt.
>
> Corrected retries `8880289` (20B-512 step 11,100) and `8880292` (20B-256
> step 17,500) used the pinned Torch 2.15 conversion runtime and propagated
> failure nonzero, but still produced no result. Both opened the DCP metadata
> and then failed because the current fused-QKV model requested
> `layers.0.attention.qkv_linear.wqkv.weight`, which is absent from the
> historical checkpoint state schema. A historical-schema-compatible converter
> is now required; no fresh tail score is accepted.
>
> Historical-schema canary `8880334` finished after 00:20:55 with PBS
> `Exit_status=143` and `Stageout_status=1`. It entered single-process DCP
> conversion from source `25ab092c6c`, but the log stopped inside checkpoint
> loading and it produced neither HF safetensors nor `results.json`. A follow-up
> revision `2f2787faf7` pins the large conversion/eval outputs to Flare.
> Replacement canary `8880485` finished after 00:28:47 with PBS
> `Exit_status=1`. Conversion from immutable source `2f2787faf7` succeeded and
> wrote a 38.6-GiB HF shard plus its index under the Flare output root. The
> wrapper then resolved `config.json` and the `tt-lm-eval` overlay relative to
> that output root rather than a checkout: the config copy and activation both
> failed, and Transformers rejected the export because it had no `model_type`.
> No `results.json` was produced. The export is reusable after its config and
> tokenizer assets are repaired, but the 20B-256 step-17,500 sibling remains
> gated on a successful semantic eval.
>
> Eval-only control `8880551` reused that verified 38.6-GiB shard and reached
> lm-eval, but finished after 44 seconds with PBS `Exit_status=1` and
> `Stageout_status=1`: the HF directory still lacked `config.json`, so
> Transformers again rejected it before model loading. It produced no
> No `results.json` was produced. Asset-repair retry `8880564`, pinned to immutable source
> `975e43931a`, finished after 01:20:11 with PBS `Exit_status=0` (and a
> non-semantic `Stageout_status=1`). It reused the 38.6-GiB export, repaired its
> HF assets, and produced a fresh nonempty `results.json`. All seven requested
> measurements were finite: HellaSwag `acc_norm=0.6875`, ARC-Easy
> `acc_norm=0.6814`, Winogrande `acc=0.5983`, PIQA `acc_norm=0.7682`,
> OpenBookQA `acc_norm=0.3740`, BoolQ `acc=0.6303`, and ARC-Challenge 25-shot
> `acc_norm=0.4437`. This cleared the semantic gate; step-17,500 sibling
> `8880658` finished after 01:41:37 with PBS `Exit_status=0` (and a non-semantic
> `Stageout_status=1`) and produced a fresh 3,012-byte `results.json` with all
> seven measurements finite: HellaSwag `acc_norm=0.6786`, ARC-Easy
> `acc_norm=0.6646`, Winogrande `acc=0.5699`, PIQA `acc_norm=0.7671`,
> OpenBookQA `acc_norm=0.3780`, BoolQ `acc=0.6199`, and ARC-Challenge 25-shot
> `acc_norm=0.4505`. Its SHA-256 is
> `9d326a9c37d2c1df75855e3891e61ad1bbbcbd6518203b0bc0905fea1f4ba06f`.
> Both current tail checkpoints now have accepted semantic evals.
>
> **ARC-Easy metric note (verified 2026-12-04):** the banner quotes ARC-Easy
> `acc_norm`; the tables below quote `acc`. Both are correct. Step-17,500
> `results.json` (SHA-256 prefix `9d326a9c37d2c1df`, matches the hash above;
> Aurora `torchtitan-production-reporting-3d252867c0/outputs/evals/agpt-20b-v2-256n/step-17500/results/results.json`)
> holds `acc=0.6814` and `acc_norm=0.6646`. That 17,500 `acc` equals 11,100
> `acc_norm` (0.6814) is a coincidence (1,619/2,376 questions), not a copy
> error.

## Setup

| Field | Value |
|-------|-------|
| Model | agpt_20b (20.7B params) |
| Tokenizer | google/gemma-7b (vocab_size=256128) |
| Training data | olmo-mix-1124 (4.67T tokens) |
| Training config | 512N, GBS=12288, SophiaG LR=2.28e-5, sync ckpt mode |
| Eval tasks | hellaswag, arc_easy, arc_challenge, winogrande, **piqa, openbookqa, boolq** (3 new added 2026-06-09) |
| Eval backend | lm-eval 0.4.10, HF backend, XPU, dtype=bfloat16 |
| Checkpoints | DCP → HF safetensors via `eval/convert_to_hf.py` |

## Benchmark accuracy overview

Four trajectories per panel:

- **v1 256N** (gray circles) — bf16-master, broken, frozen RMSNorm
- **v1 256N** (orange triangles) — fp32-master, per-token comparator
  dispatch from 2026-05-22 (3 ckpts at steps 100/200/300)
- **v1 512N sync** (red diamonds) — fp32-master, canonical 20B chain
- **2B-MDS SophiaG reference** (black dashed crosses, *different
  model size*) — pre-torchtitan 2B run trained to 7.77T tokens.

v1 hovers within ~1pp of the random baseline on every task across the
full 2,500-step run (frozen RMSNorm). v1 lifts cleanly off the noise
band on every benchmark.

Re-render with new v1 ckpts as they become available:

```bash
python3 torchtitan/experiments/ezpz/docs/evals/agpt/20b/plot_eval_overview.py
```

![20B benchmark accuracy overview](figures/eval_overview.svg)

Rebuilt on 2026-12-18 with the corrected Aurora RoPE results. See the
[verified backfill scores](../../aurora-rope-stage2-backfill.csv).

### MMLU-5, letter format (Aurora backfill, 2026-12-04/05)

All 20 checkpoints score 0.246-0.281, within 0.023 of answering "D" every time
(0.2689), with no trend over training. The same models score 0.372-0.379 when
MMLU is scored on answer text, so the letter format hides what they know. Data:
[`mmlu5-20261204.json`](mmlu5-20261204.json), collected from the per-step
`mmlu5.json` files. Write-up:
[`2026-12-04-20b-mmlu-aurora-oom.md`](../../2026-12-04-20b-mmlu-aurora-oom.md).
Re-render (reads the tracked JSON, so it runs off-cluster):
`python3 torchtitan/experiments/ezpz/docs/evals/agpt/20b/plot_mmlu5.py`.

![20B MMLU-5 letter format vs tokens](figures/mmlu5_letter.svg)

## 🏁 Headline finding (2026-06-10)

> **Current (2026-07-24):** 20B-512 is now at step-6,050 (loss ~2.44) and
> 20B-256 is LIVE at ~step-5,900; both have the modern eval suite (mmlu 5-shot
> / gsm8k 5-shot / arc_challenge 25-shot) backfilled. The step-4,400-vs-69,900
> comparison below is the dated 2026-06-10 finding, kept as the record.
>
> **Superseded 2026-08-31 -- neither chain is LIVE.** Both stopped 2026-08-26
> and production has not trained since. Disk-audited heads are **20B-256
> step-12,000** (loss 2.24577 last logged) and **20B-512 step-10,600** (2.41076
> at step 10,699). The step figures in this paragraph are a July TRAINING
> snapshot, not the eval coverage; see
> [`production/agpt/20b/README.md`](../../../production/agpt/20b/README.md) for
> the authoritative chain state.

> [!CAUTION]
> **RoPE-permute correction (2026-08-16): every 20B eval past the switch is
> too LOW, but the headline tables on this page are NOT affected.**
>
> Both 20B chains changed RoPE convention mid-flight and the eval scripts kept
> converting with the complex flavor, so those exports were wrongly permuted.
> Switch points: **20B-512 at step 4,401**, **20B-256 at step 3,101**.
>
> The two comparison tables immediately below cite **step-4,400** and
> **step-900** -- both *before* the 512N switch -- so they are clean and stand
> as written. The affected numbers are in the per-step trajectory tables
> further down.
>
> MEASURED correction (same checkpoint, same harness, only `--model_flavor`
> differing -- job `8760246`):
>
> | step | metric | published | corrected |
> |---|---|---|---|
> | 5000 | arc_challenge acc | 0.3123 | **0.3575** |
> | 6000 | arc_challenge acc | 0.2713 | **0.3660** |
>
> Note the penalty GROWS with training (+0.045 -> +0.095 on ARC-C) while
> ARC-Easy's stays flat at +0.036. **The apparent post-4,400 ARC-C decay is
> entirely an artifact** -- corrected, the model improves monotonically.
>
> **Updated 2026-08-17: confirmed on 13 matched pairs, not two.** The re-eval
> sweep has covered 20B-256 steps 4000-5800 continuously, and the two series
> net in OPPOSITE directions over the same checkpoints:
>
> | series | step 4000 | step 5800 | net |
> |---|---|---|---|
> | published (corrupted) | 0.3481 | 0.2969 | **-0.0512** |
> | corrected | 0.3635 | 0.3857 | **+0.0222** |
>
> By step 5800 the published number sits within noise of the 0.25 ARC-C random
> baseline for a model actually at 0.3857. "Lower bound" understates the
> problem: because the penalty is monotone in training progress, the published
> TREND is inverted, not merely depressed.
>
> 74 affected results are being re-run (jobs `8760920`/`8760921`/`8760922`);
> this page will be updated from them. Until then, treat any 20B-512 number at
> step >= 4,401 and any 20B-256 number at step >= 3,101 as a lower bound whose
> direction is also unreliable.
>
> Full account:
> [`20260816-arc-c-decay-vs-rope-permute.md`](../../../experiments/agpt/aurora/20260816-arc-c-decay-vs-rope-permute.md)
> and [`rope-flavor-mismatch.md`](../../../guides/known-bugs/rope-flavor-mismatch.md).

**20B 512N sync at step-4,400 beats 2B 256N async at step-69,900 on
every benchmark per token** — the bigger model continues to outperform
the smaller one at vastly fewer tokens (442B vs 3.52T, ~8× more
token-efficient). Latest 7-task results compared to 2B 256N at its
current step-69,900:

| Task | 20B step-4,400 (~443B tok) | 2B step-69,900 (~3.52T tok) | Δ |
|------|---:|---:|--:|
| HellaSwag (`acc_norm`) | **0.6339** | 0.5555 | **+7.8pp** |
| ARC-Easy (`acc`) | **0.6932** | 0.6490 | **+4.4pp** |
| ARC-Challenge (`acc_norm`) | **0.3823** | 0.3336 | **+4.9pp** |
| Winogrande (`acc`) | **0.5912** | 0.5580 | **+3.3pp** |
| PIQA (`acc_norm`) | **0.7650** | 0.7323 | **+3.3pp** |
| OpenBookQA (`acc_norm`) | **0.3640** | 0.3380 | **+2.6pp** |
| BoolQ (`acc`) | ~0.5969 | 0.5829 | +1.4pp |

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
    title "20B step-4,400 accuracy by task"
    x-axis ["HellaSwag acc_norm", "ARC-Easy acc", "ARC-Challenge acc_norm", "Winogrande acc", "PIQA acc_norm", "OpenBookQA acc_norm", "BoolQ acc"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.6339, 0.6932, 0.3823, 0.5912, 0.7650, 0.3640, 0.5969]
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
    title "2B step-69,900 accuracy by task"
    x-axis ["HellaSwag acc_norm", "ARC-Easy acc", "ARC-Challenge acc_norm", "Winogrande acc", "PIQA acc_norm", "OpenBookQA acc_norm", "BoolQ acc"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.5555, 0.6490, 0.3336, 0.5580, 0.7323, 0.3380, 0.5829]
```

The lift from step-900 → step-4,400 across all 7 benchmarks:

| Task | step-900 | step-4,400 | Δ |
|------|---------:|-----------:|--:|
| ARC-Easy (`acc`) | 0.4621 | **0.6932** | **+23.1pp** |
| ARC-C (`acc_norm`) | 0.2244 | **0.3823** | **+15.8pp** |
| HellaSwag (`acc_norm`) | 0.2971 | **0.6339** | **+33.7pp** |
| Winogrande (`acc`) | 0.4996 | **0.5912** | **+9.2pp** |
| PIQA (`acc_norm`) | 0.6262 | **0.7650** | **+13.9pp** |
| OpenBookQA (`acc_norm`) | 0.2600 | **0.3640** | **+10.4pp** |
| BoolQ (`acc`) | 0.6128 | ~0.5969 | -1.6pp |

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
    title "20B step-900 accuracy by task"
    x-axis ["ARC-Easy acc", "ARC-C acc_norm", "HellaSwag acc_norm", "Winogrande acc", "PIQA acc_norm", "OpenBookQA acc_norm", "BoolQ acc"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.4621, 0.2244, 0.2971, 0.4996, 0.6262, 0.2600, 0.6128]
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
    title "20B step-4,400 accuracy by task"
    x-axis ["ARC-Easy acc", "ARC-C acc_norm", "HellaSwag acc_norm", "Winogrande acc", "PIQA acc_norm", "OpenBookQA acc_norm", "BoolQ acc"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.6932, 0.3823, 0.6339, 0.5912, 0.7650, 0.3640, 0.5969]
```

The 20B is **token-efficient in a way the 2B has begun to saturate**.
The sustained monotonic descent (no plateau, no oscillation, no sign
of optimizer instability) is the strongest live signal yet that the
fp32-master + sync-mode stack is the right operational combination for
20B at scale.

## Historical sweep table

This table preserves the original evaluation results, including post-switch
exports that used the old RoPE convention. For corrected scores, use the
[verified backfill table](../../aurora-rope-stage2-backfill.csv) and
[updated overview](figures/eval_overview.svg). Tokens computed as `step × GBS × seq_len`:
v1 256N (`GBS=3072`, `seq=8192`), v1 256N (`GBS=6144`,
`seq=8192`), and v1 512N (`GBS=12288`, `seq=8192`).

Metric: `acc_norm,none` for HellaSwag / ARC-C / PIQA / OpenBookQA;
`acc,none` for ARC-Easy / Winogrande / BoolQ (the ones without
`acc_norm`).

**Backfill complete (2026-06-10):** all 36 v1 512N sync ckpts now have
7-task data. Backfill ran across 5 jobs: 8533610 (part1, walltimed),
8533611 (part2, walltimed), 8534628 (part1 resume), 8534655 (part2
resume), 8535041 (single step-2400), 8535121 (step-4200 + step-4300).

| Run | Step | Tokens (B) | HellaSwag | ARC-Easy | ARC-Chall | Winogrande | PIQA | OpenBookQA | BoolQ |
|-----|-----:|-----------:|----------:|---------:|----------:|-----------:|-----:|-----------:|------:|
| BF16-master 256N | 100 | 2.5 | 0.2650 | 0.2571 | 0.2560 | 0.4957 | — | — | — |
| BF16-master 256N | 500 | 12.6 | 0.2562 | 0.2712 | 0.2355 | 0.4886 | — | — | — |
| BF16-master 256N | 1,000 | 25.2 | 0.2549 | 0.2647 | 0.2440 | 0.5178 | — | — | — |
| BF16-master 256N | 1,500 | 37.7 | 0.2505 | 0.2681 | 0.2398 | 0.4807 | — | — | — |
| BF16-master 256N | 2,000 | 50.3 | 0.2480 | 0.2740 | 0.2543 | 0.5020 | — | — | — |
| BF16-master 256N | 2,500 | 62.9 | 0.2462 | 0.2736 | 0.2483 | 0.5193 | — | — | — |
| **BF16-master 256N** | **100** | **5.0** | **0.2559** | **0.2715** | **0.2355** | **0.4925** | — | — | — |
| **BF16-master 256N** | **200** | **10.1** | **0.2522** | **0.2917** | **0.2304** | **0.5051** | — | — | — |
| **BF16-master 256N** | **300** | **15.1** | **0.2549** | **0.2976** | **0.2159** | **0.5067** | — | — | — |
| **v1 256N g6144** | **500** | **25.2** | **0.2638** | **0.3367** | **0.2227** | **0.4838** | **0.5740** | **0.2420** | **0.6162** |
| **v1 256N g6144** | **1,000** | **50.3** | **0.3058** | **0.4179** | **0.2363** | **0.5130** | **0.6224** | **0.2560** | **0.6190** |
| **v1 256N g6144** | **2,000** | **100.7** | **0.4475** | **0.5328** | **0.2910** | **0.5399** | **0.6937** | **0.3000** | **0.5468** |
| **v1 256N g6144** | **3,000** | **151.0** | **0.5566** | **0.5829** | **0.3157** | **0.5304** | **0.7165** | **0.3400** | **0.6107** |
| **v1 256N g6144** | **4,000** | **201.3** | **0.5581** | **0.6077** | **0.3242** | **0.5730** | **0.7372** | **0.3480** | **0.6015** |
| **v1 256N g6144** | **4,200** | **211.4** | **0.5627** | **0.6128** | **0.3379** | **0.5770** | **0.7405** | **0.3560** | **0.5917** |
| **v1 512N sync** | **100** | **10.1** | **0.2541** | **0.2660** | **0.2312** | **0.4846** | **0.5114** | **0.2660** | **0.3783** |
| **v1 512N sync** | **200** | **20.1** | **0.2578** | **0.2883** | **0.2278** | **0.5114** | **0.5250** | **0.2460** | **0.3783** |
| **v1 512N sync** | **300** | **30.2** | **0.2538** | **0.3022** | **0.2287** | **0.4925** | **0.5337** | **0.2480** | **0.5343** |
| **v1 512N sync** | **400** | **40.3** | **0.2592** | **0.3363** | **0.2244** | **0.5004** | **0.5598** | **0.2400** | **0.6141** |
| **v1 512N sync** | **500** | **50.3** | **0.2657** | **0.3594** | **0.2210** | **0.5012** | **0.5816** | **0.2400** | **0.6089** |
| **v1 512N sync** | **600** | **60.4** | **0.2698** | **0.3935** | **0.2227** | **0.4972** | **0.5930** | **0.2560** | **0.6193** |
| **v1 512N sync** | **700** | **70.5** | **0.2807** | **0.4352** | **0.2150** | **0.4964** | **0.6017** | **0.2640** | **0.6021** |
| **v1 512N sync** | **800** | **80.5** | **0.2840** | **0.4411** | **0.2193** | **0.5012** | **0.6045** | **0.2740** | **0.6070** |
| **v1 512N sync** | **900** | **90.6** | **0.2971** | **0.4621** | **0.2244** | **0.4996** | **0.6262** | **0.2600** | **0.6128** |
| **v1 512N sync** | **1,000** | **100.7** | **0.3048** | **0.4701** | **0.2363** | **0.5099** | **0.6300** | **0.2700** | **0.5899** |
| **v1 512N sync** | **1,200** | **120.8** | **0.3339** | **0.4920** | **0.2304** | **0.5107** | **0.6431** | **0.2900** | **0.5924** |
| **v1 512N sync** | **1,400** | **140.9** | **0.3618** | **0.5307** | **0.2585** | **0.5114** | **0.6730** | **0.3080** | **0.6021** |
| **v1 512N sync** | **1,600** | **161.1** | **0.3917** | **0.5606** | **0.2619** | **0.5083** | **0.6719** | **0.3180** | **0.6061** |
| **v1 512N sync** | **1,800** | **181.2** | **0.4159** | **0.5505** | **0.2654** | **0.5122** | **0.6774** | **0.3180** | **0.5969** |
| **v1 512N sync** | **2,000** | **201.3** | **0.4516** | **0.5939** | **0.2816** | **0.5107** | **0.6910** | **0.3180** | **0.5502** |
| **v1 512N sync** | **2,200** | **221.5** | **0.4757** | **0.6124** | **0.3046** | **0.5257** | **0.7029** | **0.3240** | **0.6049** |
| **v1 512N sync** | **2,400** | **241.6** | **0.5025** | **0.6195** | **0.2978** | **0.5280** | **0.7100** | **0.3180** | **0.5416** |
| **v1 512N sync** | **2,600** | **261.7** | **0.5251** | **0.6305** | **0.3080** | **0.5470** | **0.7149** | **0.3460** | **0.5398** |
| **v1 512N sync** | **2,700** | **271.8** | **0.5302** | **0.6385** | **0.3089** | **0.5359** | **0.7242** | **0.3340** | **0.5110** |
| **v1 512N sync** | **2,800** | **281.9** | **0.5460** | **0.6444** | **0.3166** | **0.5541** | **0.7301** | **0.3540** | **0.5618** |
| **v1 512N sync** | **2,900** | **291.9** | **0.5561** | **0.6528** | **0.3217** | **0.5422** | **0.7323** | **0.3500** | **0.5150** |
| **v1 512N sync** | **3,000** | **302.0** | **0.5624** | **0.6574** | **0.3268** | **0.5406** | **0.7312** | **0.3500** | **0.5080** |
| **v1 512N sync** | **3,100** | **312.1** | **0.5748** | **0.6469** | **0.3268** | **0.5588** | **0.7437** | **0.3460** | **0.4911** |
| **v1 512N sync** | **3,200** | **322.1** | **0.5733** | **0.6633** | **0.3225** | **0.5738** | **0.7399** | **0.3460** | **0.5550** |
| **v1 512N sync** | **3,300** | **332.2** | **0.5796** | **0.6637** | **0.3268** | **0.5643** | **0.7503** | **0.3680** | **0.5526** |
| **v1 512N sync** | **3,400** | **342.3** | **0.5931** | **0.6717** | **0.3387** | **0.5683** | **0.7519** | **0.3760** | **0.5511** |
| **v1 512N sync** | **3,500** | **352.3** | **0.5921** | **0.6755** | **0.3328** | **0.5541** | **0.7443** | **0.3560** | **0.5875** |
| **v1 512N sync** | **3,600** | **362.4** | **0.6012** | **0.6658** | **0.3353** | **0.5588** | **0.7524** | **0.3400** | **0.5434** |
| **v1 512N sync** | **3,700** | **372.5** | **0.6022** | **0.6768** | **0.3396** | **0.5817** | **0.7476** | **0.3500** | **0.5661** |
| **v1 512N sync** | **3,800** | **382.5** | **0.6107** | **0.6768** | **0.3524** | **0.5777** | **0.7584** | **0.3380** | **0.5621** |
| **v1 512N sync** | **3,900** | **392.6** | **0.6116** | **0.6806** | **0.3456** | **0.5699** | **0.7601** | **0.3800** | **0.5810** |
| **v1 512N sync** | **4,000** | **402.7** | **0.6139** | **0.6827** | **0.3609** | **0.5817** | **0.7524** | **0.3600** | **0.5850** |
| **v1 512N sync** | **4,100** | **412.7** | **0.6196** | **0.6881** | **0.3584** | **0.5730** | **0.7552** | **0.3540** | **0.5789** |
| **v1 512N sync** | **4,200** | **422.8** | **0.6185** | **0.6915** | **0.3660** | **0.5864** | **0.7486** | **0.3560** | **0.5878** |
| **v1 512N sync** | **4,300** | **432.9** | **0.6271** | **0.6961** | **0.3635** | **0.5919** | **0.7601** | **0.3580** | **0.5673** |
| **v1 512N sync** | **4,400** | **442.9** | **0.6339** | **0.6932** | **0.3823** | **0.5912** | **0.7650** | **0.3640** | **0.5969** |
| **v1 512N sync** | **4,500** | **453.0** | **0.5915** | **0.6679** | **0.3422** | **0.5691** | **0.7481** | **0.3440** | **0.5924** |
| **v1 512N sync** | **4,600** | **463.1** | **0.5831** | **0.6738** | **0.3456** | **0.5659** | **0.7579** | **0.3600** | **0.5697** |
| **v1 512N sync** | **4,700** | **473.1** | **0.5881** | **0.6582** | **0.3396** | **0.5817** | **0.7508** | **0.3620** | **0.5569** |
| **v1 512N sync** | **4,800** | **483.2** | **0.5891** | **0.6662** | **0.3601** | **0.5722** | **0.7557** | **0.3540** | **0.6119** |
| **v1 512N sync** | **4,900** | **493.3** | **0.5921** | **0.6692** | **0.3601** | **0.5864** | **0.7579** | **0.3440** | **0.5758** |
| **v1 512N sync** | **5,000** | **503.3** | **0.5925** | **0.6688** | **0.3430** | **0.5817** | **0.7492** | **0.3520** | **0.5801** |
| **v1 512N sync** | **5,100** | **513.4** | **0.6040** | **0.6709** | **0.3532** | **0.5919** | **0.7617** | **0.3680** | **0.5927** |
| **v1 512N sync** | **5,200** | **523.4** | **0.6056** | **0.6654** | **0.3541** | **0.5793** | **0.7671** | **0.3740** | **0.5813** |
| **v1 512N sync** | **5,300** | **533.5** | **0.6060** | **0.6751** | **0.3541** | **0.5848** | **0.7655** | **0.3760** | **0.5976** |
| **v1 512N sync** | **5,400** | **543.6** | **0.6103** | **0.6671** | **0.3490** | **0.5706** | **0.7699** | **0.3640** | **0.6104** |
| **v1 512N sync** | **6,000** | **604.0** | **0.6086** | **0.6481** | **0.3635** | **0.5825** | **0.7563** | **0.3640** | **0.5807** |
| **BF16-master 256N** | **16,000** | **805.3** | **0.6809** | **0.7054** | **—** | **0.6117** | **0.7693** | **0.3740** | **0.6248** |
| **v1 512N const-LR** | **10,900** | **1,097.2** | **0.6804** | **0.6965** | **—** | **0.5777** | **0.7726** | **0.3440** | **0.6321** |
| **BF16-master 256N** | **17,500** | **880.8** | **0.6786** | **0.6814** | **—** | **0.5699** | **0.7671** | **0.3780** | **0.6199** |
| **v1 512N const-LR** | **11,100** | **1,117.4** | **0.6875** | **0.7050** | **—** | **0.5983** | **0.7682** | **0.3740** | **0.6303** |

**Endpoint coverage:** production-tail backfills now cover the disk heads at
**20B-512 step 11,100** and **20B-256 step 17,500**. The six 0-shot values are
included in the historical table above, and the separately measured 25-shot
ARC-Challenge values are recorded below.

### Production-tail backfills (2026-09-21 and 2026-09-30)

Both jobs finished with `Exit_status=0`, wrote complete `results.json` files,
and converted with the post-switch `20b_real` RoPE flavor. The six ordinary
commonsense tasks are 0-shot; ARC-Challenge is 25-shot and is kept separate
from the 0-shot trajectory curves rather than silently mixing shot counts.

| Run | Job | Step | Tokens | HellaSwag acc_norm (0s) | ARC-Easy acc (0s) | ARC-C acc_norm (25s) | Winogrande acc (0s) | PIQA acc_norm (0s) | OpenBookQA acc_norm (0s) | BoolQ acc (0s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20B 256N | `8846651` | 16,000 | 805.3B | 0.6809 | 0.7054 | 0.4420 | 0.6117 | 0.7693 | 0.3740 | 0.6248 |
| 20B 512N const-LR | `8846649` | 10,900 | 1,097.2B | 0.6804 | 0.6965 | 0.4334 | 0.5777 | 0.7726 | 0.3440 | 0.6321 |
| 20B 256N | `8880658` | 17,500 | 880.8B | 0.6786 | 0.6814 | 0.4505 | 0.5699 | 0.7671 | 0.3780 | 0.6199 |
| 20B 512N const-LR | `8880564` | 11,100 | 1,117.4B | 0.6875 | 0.7050 | 0.4437 | 0.5983 | 0.7682 | 0.3740 | 0.6303 |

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
    title "HellaSwag acc_norm 0-shot by tail checkpoint"
    x-axis ["20B 256N step 16,000", "20B 512N const-LR 10,900", "20B 256N step 17,500", "20B 512N const-LR 11,100"]
    y-axis "HellaSwag acc_norm (fraction)" 0 --> 1
    bar [0.6809, 0.6804, 0.6786, 0.6875]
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
    title "ARC-Easy acc 0-shot by tail checkpoint"
    x-axis ["20B 256N step 16,000", "20B 512N const-LR 10,900", "20B 256N step 17,500", "20B 512N const-LR 11,100"]
    y-axis "ARC-Easy acc (fraction)" 0 --> 1
    bar [0.7054, 0.6965, 0.6814, 0.7050]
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
    title "ARC-C acc_norm 25-shot by tail checkpoint"
    x-axis ["20B 256N step 16,000", "20B 512N const-LR 10,900", "20B 256N step 17,500", "20B 512N const-LR 11,100"]
    y-axis "ARC-C acc_norm (fraction)" 0 --> 1
    bar [0.4420, 0.4334, 0.4505, 0.4437]
```

The aggregate production-eval chart and the 20B overview must be rerendered on
Aurora after importing the two `tail-current` artifacts. ARC-Challenge remains
absent from the 0-shot curves at these four tail points because only the
separately labeled 25-shot measurement was run.

### Δ vs v1 ceiling

v1's flat noise band across 100-2,500 steps establishes the
counterfactual: with the bf16 RMSNorm freeze, this model never learns
beyond random regardless of training tokens. At the latest v1 512N
sync ckpt (step-4,400 / ~443B tokens):

| Task | BF16-master best (any step) | v1 512N step-4,400 | Δ |
|------|--------:|-----------:|--:|
| HellaSwag (`acc_norm`) | 0.2650 | **0.6339** | **+36.9pp** |
| ARC-Easy (`acc`) | 0.2740 | **0.6932** | **+41.9pp** |
| ARC-Challenge (`acc_norm`) | 0.2560 | **0.3823** | **+12.6pp** |
| Winogrande (`acc`) | 0.5193 | **0.5912** | +7.2pp |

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
    title "v1 best accuracy by task (any step)"
    x-axis ["HellaSwag acc_norm", "ARC-Easy acc", "ARC-Challenge acc_norm", "Winogrande acc"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.2650, 0.2740, 0.2560, 0.5193]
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
    title "v2 512N step-4,400 accuracy by task"
    x-axis ["HellaSwag acc_norm", "ARC-Easy acc", "ARC-Challenge acc_norm", "Winogrande acc"]
    y-axis "Accuracy (fraction)" 0 --> 1
    bar [0.6339, 0.6932, 0.3823, 0.5912]
```

The bf16-master fix is decisively validated at 20B: +37-42pp on the
easier tasks vs v1's flat noise band, climbing monotonically with no
sign of saturation.

<a id="v2-256n-vs-v2-512n--per-step-parity-at-early-steps"></a>

### v1 256N vs v1 512N — per-step parity at early steps

At matched **step counts**, the two v1 trajectories are nearly
identical at the early steps where both have data (within lm-eval
stderr):

| Step | 256N HellaSwag | 512N HellaSwag | 256N ARC-Easy | 512N ARC-Easy |
|-----:|---------------:|---------------:|--------------:|--------------:|
|  100 | 0.2559 | 0.2541 | 0.2715 | 0.2660 |
|  200 | 0.2522 | 0.2578 | 0.2917 | 0.2883 |
|  300 | 0.2549 | 0.2538 | 0.2976 | 0.3022 |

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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v2 256N HellaSwag by step"
    x-axis ["100", "200", "300"]
    y-axis "HellaSwag (fraction)" 0 --> 1
    line [0.2559, 0.2522, 0.2549]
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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v2 512N HellaSwag by step"
    x-axis ["100", "200", "300"]
    y-axis "HellaSwag (fraction)" 0 --> 1
    line [0.2541, 0.2578, 0.2538]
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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v2 256N ARC-Easy by step"
    x-axis ["100", "200", "300"]
    y-axis "ARC-Easy (fraction)" 0 --> 1
    line [0.2715, 0.2917, 0.2976]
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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v2 512N ARC-Easy by step"
    x-axis ["100", "200", "300"]
    y-axis "ARC-Easy (fraction)" 0 --> 1
    line [0.2660, 0.2883, 0.3022]
```

**The strong per-step parity mirrors what we saw at 2B** (256N == 512N
per-update). At matched tokens, 256N would win — but the 20B 256N
chain hasn't been extended further, so the comparison stops at
step-300. The large-batch under-training hypothesis generalizes from
2B to 20B: at matched optimizer steps the two batch sizes produce
equivalent learning, so 512N gets there in 2× the wall-clock but
spends 2× the tokens.

### Step-900 unavailable (in older async chain)

8481645 (failover wrapper, 20B 512N) logged step 1000 on 2026-05-14
but the async checkpoint save was killed mid-write by a bad-node
crash. The empty step-900 ckpt dir was later overwritten by the
sync-mode dispatch — step-900 in the table above comes from
`8505258`'s clean sync save.

<details>
<summary><strong>v1 detailed results (bf16-tainted, kept for record) — click to expand</strong></summary>

### Benchmark Accuracy vs Training Step (v1)

![20B v1 Eval Results](figures/eval_20b_v2.png)

### Results (v1)

| Step | Tokens | Loss | HellaSwag | ARC-Easy | ARC-Chall | Winogrande |
|------|--------|------|-----------|----------|-----------|------------|
| 100 | 2.5B | 11.84 | 26.50 | 25.71 | 25.60 | 49.57 |
| 500 | 13B | 7.35 | 25.62 | 27.12 | 23.55 | 48.86 |
| 1,000 | 25B | 5.73 | 25.49 | 26.47 | 24.40 | 51.78 |
| 1,500 | 38B | 5.25 | 25.05 | 26.81 | 23.98 | 48.07 |
| 2,000 | 50B | 5.03 | 24.80 | 27.40 | 25.43 | 50.20 |
| 2,500 | 63B | 4.85 | 24.62 | 27.36 | 24.83 | 51.93 |
| 3,000+ | — | 4.59 | *(no later v1 ckpts evaluated; bf16-tainted run abandoned)* | | | |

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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v1 training loss by step"
    x-axis ["100", "500", "1,000", "1,500", "2,000", "2,500", "3,000+"]
    y-axis "Loss" 4 --> 12.5
    line [11.84, 7.35, 5.73, 5.25, 5.03, 4.85, 4.59]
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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v1 HellaSwag by step"
    x-axis ["100", "500", "1,000", "1,500", "2,000", "2,500"]
    y-axis "HellaSwag (%)" 0 --> 100
    line [26.50, 25.62, 25.49, 25.05, 24.80, 24.62]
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
      plotColorPalette: "#4CAF50"
---
xychart-beta
    title "v1 ARC-Easy by step"
    x-axis ["100", "500", "1,000", "1,500", "2,000", "2,500"]
    y-axis "ARC-Easy (%)" 0 --> 100
    line [25.71, 27.12, 26.47, 26.81, 27.40, 27.36]
```

**Notes:**
- All HF checkpoints converted (6 total)
- 20B model trained at ~2 steps/min on 256N
- Tokens = step × GBS(3072) × seq_len(8192)

</details>
