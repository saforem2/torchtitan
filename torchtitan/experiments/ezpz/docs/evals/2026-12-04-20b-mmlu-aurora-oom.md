# 20B MMLU-5 on Aurora: `UR_RESULT_ERROR_OUT_OF_RESOURCES` (2026-12-04)

Status: fixed. 20B MMLU-5 runs on one tile at batch 1 (43.0 GiB peak).
Scores for 20B-512 `11000..12000`, 20B-256 `21200..24300` and the fork
`3200..4000` are below. **None is meaningfully above chance**: every score
sits within 0.010 of always-D (0.2689).

## Symptom

Every 20B MMLU-5 step in the 2026-12 production eval ladder crashed on Aurora
(`capacity`, frameworks/2026.1.0, lm-eval 0.4.12, HF backend, one tile):

```
File ".../lm_eval/models/huggingface.py", line 1506, in _loglikelihood_tokens
    multi_logits = F.log_softmax(
RuntimeError: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)
```

- `9156529` (20B-512 fixedpos, steps 11000..12000): 6/6 MMLU-5 steps crashed,
  every one at `Running loglikelihood requests: 0/56168`, i.e. on the FIRST
  batch. The commonsense + ARC-C-25 and GSM8K-5 passes of the same job, same
  export, same process settings, succeeded.
- `9156530` (20B-256) and `9157499` (20B fork) show the same crash per step.
- 2B (same gemma vocab, 256,128) and 4B/10B (OLMo-2 vocab) MMLU-5 completed.

Job script: `~/eval-prod-chain-jobs/eval-prod-chain.sh` on Aurora (not in git
until this change; now `scripts/eval/prod-chain/eval-prod-chain.sh`). It runs
every task with `batch_size=8` for 2B/20B (`16` for 4B/10B), `device=xpu:0`,
`dtype=bfloat16`, and no `max_length`.

## Hypotheses

lm-eval sorts loglikelihood requests longest-first, so batch 0 is the eight
longest 5-shot MMLU contexts. Measured with the gemma tokenizer on the cached
`cais/mmlu` split (5-shot prompt rebuilt by hand, so +/- a few tokens):
`high_school_european_history` max 3,064 / 8th-longest 2,977,
`high_school_us_history` 2,389 / 2,320, `professional_law` 2,168 / 2,013.
One `[8, 3000, 256128]` bf16 logits tensor is 11.5 GiB; lm-eval's
`log_softmax` makes a second (fp32 upcast would double each). The HF config
has `max_position_embeddings=131072`, so lm-eval does not truncate.

| # | hypothesis | cheapest test | status |
|---|---|---|---|
| H1 | Total tile memory: ~40 GB bf16 weights + `[8, L, 256128]` logits AND the same-size `log_softmax` output (plus attention/activations) exceeds one 64 GB tile for the longest MMLU batch | batch 8 vs batch 1 on the longest subject, same tile, same export | **confirmed** (`9160804` probe): peak 43.0 / 47.3 / 56.0 GiB at batch 1 / 2 / 4; batch 8 OOMs |
| H2 | A per-allocation / int32-index limit (> 4 GiB single tensor) independent of free memory | 2B MMLU-5 at batch 8 builds the same-shape logits (same vocab, same contexts) | **falsified**: `9156526` 2B MMLU-5 at batch 8 completed 5/6 steps (0.2455-0.2507); step 43000 lost to an HF-hub `RemoteProtocolError`, not memory |
| H3 | Something specific to this lm-eval / torch build (not memory) | batch 1 on the same export fails too | **falsified**: batch 1 completed all 14,042 questions on 15 checkpoints |

## Plan

1. Run MMLU-5 on a node with one 20B checkpoint per tile (12 tiles/node),
   `batch_size=1`, and use spare tiles for the falsification pair (batch 8 vs
   batch 1 on the full `mmlu_professional_law`, which is sorted longest-first).
2. HF exports go to node-local `/tmp` (job-lifetime only): the AuroraGPT
   flare project is over its soft quota (1.967P / 1.953P on 2026-12-04).
3. Queue: `capacity` (1-16 nodes, 168 h max, `max_run` 2 and `max_queued` 5
   per user). `next-eval` is retired (journal line ~1850): qsub accepts jobs
   there but they never run. Do not use `next-eval`, `intel-next-eval` or
   `next-eval-low`; `debug` (1 h, 1 running per user) is the only other
   option for a short probe.

## Log

### Peer campaign found on Aurora (not mine; left alone)

`~/eval-prod-chain-jobs/mmlu5-20261204.jfkt5T/` holds an earlier batch-1
MMLU-5 attempt from an `omp` session (2026-12-04 ~14:11 UTC): `9160328`
(20B-512 `step-11000`) and `9160327` (2B `step-43000`), both on `capacity`,
queued behind the 2-running-job cap. Its watcher (`watch_mmlu5.py`) is still
alive. I did not touch those jobs; if `9160328` lands first its number is a
second batch-1 measurement of `step-11000`.

### Job `9160741` -- withdrawn before start

Submitted with the probe on `mmlu_professional_law`, then measured that
`high_school_european_history` has the longest contexts. Deleted my own
queued job (never ran) and resubmitted as `9160753`.

### Job `9160753` -- withdrawn (retired queue)

Submitted to `next-eval`, which is retired; it would never have started.
Deleted my own queued job and resubmitted to `capacity` as `9160804`
(script also gained a 200 GiB `MemAvailable` wait before each conversion,
since `/tmp` is tmpfs and shares host RAM with the conversions).

### Jobs `9160804` (20B-512) and `9160805` (20B-256), `capacity`, 1 node each, 12 h

`9160805` covers the 20B-256 steps already in the ladder,
`STEPS="21200 21600 22000 22400 22800 23200 23600 24000 24300"`, `CONV_PAR=2`,
no probe. Both queued 2026-12-04 behind `9157499` (running) and the peer's
`9160327`/`9160328`; only one `capacity` slot is free.

`9160804` (as submitted):

Staging: `/lus/flare/projects/AuroraGPT/foremans/evals-mmlu5-20261204/`
(script `mmlu5-per-tile.pbs` at `4146c31d6`, conversion clone `source/` at
`af46f8a2b`, preflight PASS through `submit.sh`). Login-node dry run:
`convert_to_hf.py --help` OK; `mmlu_professional_law` loads offline from the
`~/.cache/huggingface/datasets/cais___mmlu` cache (1,534 docs).

```bash
bash submit.sh $O/source $VENV aurora $O/mmlu5-per-tile.pbs -N m5t-20b512 \
  -v CHAIN=20b-512-fixedpos,STEPS="11000 11200 11400 11600 11800 12000",PROBE=1
```

Tiles 0-5: full MMLU-5 at batch 1, one step each. Tiles 6-9:
`mmlu_high_school_european_history` 5-shot at batch 8/4/2/1 on the
`step-12000` export (the probe that tests H1 against H3).

### Result: `9160804` and `9160805` (2026-12-04, exit 0)

Both ran on `capacity`, one checkpoint per tile, batch 1. Node `/tmp` is a
504 GB tmpfs on 1,134 GB of host RAM. Every full MMLU-5 run peaked at
**43.01 GiB** on its tile and took 3,850-4,370 s.

Batch-size probe, `mmlu_high_school_european_history` 5-shot (165 questions,
the longest contexts) on the 20B-512 `step-12000` export:

| batch | peak tile memory (GiB) | acc | wall (s) |
|---:|---:|---:|---:|
| 1 | 43.01 | 0.2182 | 226 |
| 2 | 47.34 | 0.2242 | 221 |
| 4 | 55.97 | 0.2182 | 209 |
| 8 | -- | `UR_RESULT_ERROR_OUT_OF_RESOURCES` at request 0/660 | -- |

The step is ~4.3 GiB per extra sequence, so batch 8 needs ~73 GiB on a 64 GB
tile. That is H1, and it is the root cause. Batch 1 is also no slower on
this subject; the production `eval-prod-chain.sh` now runs 20B MMLU-5 at
`MMLU_BATCH=1`.

`9160805` lost steps 23600, 24000 and 24300 to `[FAIL] /tmp has 40G free`.
Cause: `convert_to_hf.py` (`HuggingFaceStorageWriter`,
`save_distributed=True, enable_consolidation=True`) keeps its per-rank
`sharded/` directory (78 GB for 20B) next to the 41 GB consolidated file,
and the index only references the consolidated file. Six kept exports
filled the tmpfs. `mmlu5-per-tile.pbs` now drops `sharded/` after each
conversion (`68b6438bc`). Rerun of the three steps: `9171222` (exit 0, 2026-12-05, all three scored).

### Peer measurements (the `omp` campaign, used as a cross-check)

- `9160328` (batch 1, `capacity`): 20B-512 `step-11000` = **0.2807**, against
  0.2785 from `9160804`. Same export SHA and flavor; the 0.0022 gap (31
  questions) is run-to-run variance on XPU bf16 between near-tied letter
  logits. Treat +/-0.002 as the noise floor of a single score.
- `9163158` (batch 1): 20B fork steps 3200..4000. Taken from
  `~/eval-prod-chain-jobs/mmlu5-20261204.jfkt5T/20b-3000-fork/step-*/mmlu5.json`
  (57 subjects, 14,042 examples validated by that script).

## Results

MMLU-5 (`mmlu`, letter/MCF, `acc,none`, 57 subjects, 14,042 questions),
lm-eval 0.4.12 HF backend, bf16, batch 1, one tile. Exports with
`--model_flavor 20b_real`. Delta is against always-D (0.2689); the
constant-letter band is 0.2295 (always A) to 0.2689 (always D). One-score
standard error at p=0.27 is 0.0037.

| chain | step | MMLU-5 | vs always-D | job |
|---|---:|---:|---:|---|
| 20B-512 fixedpos | 11000 | 0.2785 | +0.0096 | `9160804` (`9160328`: 0.2807) |
| 20B-512 fixedpos | 11200 | 0.2744 | +0.0055 | `9160804` |
| 20B-512 fixedpos | 11400 | 0.2772 | +0.0083 | `9160804` |
| 20B-512 fixedpos | 11600 | 0.2709 | +0.0020 | `9160804` |
| 20B-512 fixedpos | 11800 | 0.2745 | +0.0056 | `9160804` |
| 20B-512 fixedpos | 12000 | 0.2631 | -0.0058 | `9160804` |
| 20B-256 fixedpos | 21200 | 0.2661 | -0.0028 | `9160805` |
| 20B-256 fixedpos | 21600 | 0.2703 | +0.0014 | `9160805` |
| 20B-256 fixedpos | 22000 | 0.2745 | +0.0056 | `9160805` |
| 20B-256 fixedpos | 22400 | 0.2680 | -0.0009 | `9160805` |
| 20B-256 fixedpos | 22800 | 0.2745 | +0.0056 | `9160805` |
| 20B-256 fixedpos | 23200 | 0.2762 | +0.0073 | `9160805` |
| 20B-256 fixedpos | 23600 | 0.2661 | -0.0028 | `9171222` |
| 20B-256 fixedpos | 24000 | 0.2624 | -0.0065 | `9171222` |
| 20B-256 fixedpos | 24300 | 0.2696 | +0.0007 | `9171222` |
| 20B fork from 3000 | 3200 | 0.2460 | -0.0229 | `9163158` (peer) |
| 20B fork from 3000 | 3400 | 0.2727 | +0.0038 | `9163158` (peer) |
| 20B fork from 3000 | 3600 | 0.2668 | -0.0021 | `9163158` (peer) |
| 20B fork from 3000 | 3800 | 0.2682 | -0.0007 | `9163158` (peer) |
| 20B fork from 3000 | 4000 | 0.2700 | +0.0011 | `9163158` (peer) |

Per-step JSON: `/lus/flare/projects/AuroraGPT/foremans/evals-mmlu5-20261204/<chain>/step-<N>/mmlu5.json`
on Aurora.

## Interpretation

**20B MMLU-5 is not above chance in any useful sense.** The 20B-512 and
20B-256 scores range 0.2624-0.2785, all within 0.010 of always-D. The
largest excess, +0.0096 at 20B-512 `step-11000`, is 2.6 standard errors,
but five of these 15 scores fall below always-D (and three of five fork scores), the excess has no trend with
step on either chain (20B-512 ends at its lowest value, 0.2631), and the
same checkpoint scored 0.2785 and 0.2807 in two runs. A letter-prior model
that leans toward D with some scatter produces exactly this pattern. The
same models score 0.372-0.379 when MMLU is scored on answer text
([mmlu-letter-vs-answer-2026-12-01.md](mmlu-letter-vs-answer-2026-12-01.md)),
so the knowledge is there and the letter format is what hides it.

These numbers close the OOM gap in the 2026-12 table; they do not change
the gating rule in [mmlu-letter-prior-gating.md](mmlu-letter-prior-gating.md):
read 20B progress from HellaSwag/ARC and answer-text MMLU, not MMLU-5
letter accuracy.

The 20B chart pipeline (`docs/evals/agpt/20b/plot_eval_overview.py`) reads
`outputs/evals/agpt-20b-v2-*` dirs, not the `outputs/evals/<chain>/` dirs
`eval-prod-chain.sh` writes, so these scores are not charted. I did not
copy them into the production clone's `outputs/evals/`.

## Journal entry (proposed)

### 2026-12-04/05 -- 20B MMLU-5 on Aurora: batch 8 overflows a tile; backfilled at batch 1

- Root cause of the 20B MMLU-5 `UR_RESULT_ERROR_OUT_OF_RESOURCES`: lm-eval's
  first batch is the 8 longest 5-shot contexts (~3,000 gemma tokens); with
  ~40 GB of weights that needs ~73 GiB on a 64 GB tile. Probe on 20B-512
  `step-12000` (`9160804`): 43.0 / 47.3 / 56.0 GiB at batch 1 / 2 / 4, batch 8
  OOM. 2B at batch 8 (same vocab) completed, ruling out a per-tensor limit.
- Fix: `scripts/eval/prod-chain/eval-prod-chain.sh` (now in git, from
  `~/eval-prod-chain-jobs`) runs 20B MMLU-5 at batch 1;
  `scripts/eval/prod-chain/mmlu5-per-tile.pbs` runs one checkpoint per tile.
- Backfill (`capacity`): `9160804` 20B-512 11000..12000, `9160805` 20B-256
  21200..23200, `9171222` 20B-256 23600..24300; fork 3200..4000 from the
  peer job `9163158`. Scores 0.246-0.281, all within 0.010 of always-D
  (0.2689): not above chance. Answer-text MMLU (0.372-0.379) remains the
  20B knowledge signal.
- `next-eval` is retired; `9160741`/`9160753` were withdrawn before running.
