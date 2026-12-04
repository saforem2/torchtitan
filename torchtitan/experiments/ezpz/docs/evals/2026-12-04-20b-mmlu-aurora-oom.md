# 20B MMLU-5 on Aurora: `UR_RESULT_ERROR_OUT_OF_RESOURCES` (2026-12-04)

Status: in progress.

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
| H1 | Total tile memory: ~40 GB bf16 weights + `[8, L, 256128]` logits AND the same-size `log_softmax` output (plus attention/activations) exceeds one 64 GB tile for the longest MMLU batch | batch 8 vs batch 1 on the longest subject, same tile, same export | open |
| H2 | A per-allocation / int32-index limit (> 4 GiB single tensor) independent of free memory | 2B MMLU-5 at batch 8 builds the same-shape logits (same vocab, same contexts) | **falsified**: `9156526` 2B MMLU-5 at batch 8 completed 5/6 steps (0.2455-0.2507); step 43000 lost to an HF-hub `RemoteProtocolError`, not memory |
| H3 | Something specific to this lm-eval / torch build (not memory) | batch 1 on the same export fails too | open |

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
