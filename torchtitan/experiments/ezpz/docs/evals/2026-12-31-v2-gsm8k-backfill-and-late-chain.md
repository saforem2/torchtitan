# v2 eval gap fill: GSM8K on the Sunspot sweep + late-chain Aurora ladder (2026-12-31)

Two gaps in the v2 eval picture, addressed in this pass. Part A is complete;
part B is queued/in-flight on Aurora and is filled in as results land.

## A. GSM8K backfill for the 2026-12-17 Sunspot sweep (DONE)

The 2026-12-17 sweep (`2026-12-17-v2-sunspot-sweep.md`) ran GSM8K only on the
four final checkpoints (`4b-v2-step83400`, `4b-v2-cooldown-step66100`,
`10b-v2-step30600`, `10b-v2-step32400`). The other 14 labels had `gsm8k: "-"`.

Backfill on 2026-12-31 with the same harness (`frameworks/2026.1.0`, HF
backend, bf16, `ZE_AFFINITY_MASK` one tile per `lm_eval` process,
`HF_HUB_OFFLINE=1`, `num_fewshot=5`, `batch_size=16`, flexible-extract and
strict-match both recorded). Runner:
`agpt-v2-eval/run_gsm8k_topup.sh` (12 tiles, one label per tile, writes
`evals-gsm8k-topup/<label>/results.json`); merge into the canonical
`evals/<label>/results.json` via `agpt-v2-eval/merge_gsm8k.py`, which copies
the pre-merge file to `evals-gsm8k-topup/backups/<label>.results.json` and
adds only the `gsm8k`, `gsm8k@5shot`, and the two `n-shot` entries. Verified:
`n-shot` in merged files differs from backup only by `gsm8k`/`gsm8k@5shot`,
and every other key is byte-identical to the backup.

PBS jobs: `12491321` (first attempt, failed 14/14 on a shell bug — an
`IFS=$'\t'` written as `IFS=$t` in the tile worker, so every tile got an
empty `hf_dir`; no results were produced by that job) and `12491322`
(`eval-v2-gsm8k`, workq, 1 node, ~4.4 h wall, 14/14 OK).

GSM8K-5 results (flexible-extract / strict-match; n=1319):

| label | GSM8K flex | GSM8K strict |
|---|---|---|
| 4b-v2-step40000 | 0.0273 | 0.0212 |
| 4b-v2-step45000 | 0.0243 | 0.0182 |
| 4b-v2-step48800 | 0.0318 | 0.0243 |
| 4b-v2-step50000 | 0.0326 | 0.0258 |
| 4b-v2-step55000 | 0.0311 | 0.0235 |
| 4b-v2-step60000 | 0.0409 | 0.0303 |
| 4b-v2-step65000 | 0.0258 | 0.0197 |
| 4b-v2-step70000 | 0.0311 | 0.0212 |
| 4b-v2-step75000 | 0.0356 | 0.0265 |
| 4b-v2-step80000 | 0.0341 | 0.0273 |
| 4b-v2-step83400 | 0.0379 | 0.0273 |
| 4b-v2-cooldown-step56100 | 0.0258 | 0.0197 |
| 4b-v2-cooldown-step60000 | 0.0432 | 0.0318 |
| 4b-v2-cooldown-step62500 | 0.0432 | 0.0296 |
| 4b-v2-cooldown-step65000 | 0.0356 | 0.0273 |
| 4b-v2-cooldown-step66100 | 0.0417 | 0.0334 |
| 10b-v2-step30600 | 0.0379 | 0.0258 |
| 10b-v2-step32400 | 0.0432 | 0.0349 |

All 18 swept labels now carry GSM8K. Values are flat and low (0.02–0.04
flexible-extract) across the board, in line with the four originally measured
points; no trend with step count, no separation between the 4B main and
cooldown branches. Treat GSM8K at this scale as "no signal" rather than as a
ranking metric.

## B. Late-chain Aurora evals (BLOCKED - no results produced)

Attempted 2026-12-31. Three jobs were submitted to Aurora `capacity`
(`ev-4b-late` 9296397, `ev-10b-late` 9296399, `ev-4b-cd` 9296398). All
conversion steps failed with `OSError: [Errno 122] Disk quota exceeded`
while writing the HF export (`torch/distributed/checkpoint/filesystem.py`
`_write_files_from_queue`). No HF exports were produced and no results.json
was written; the only artifacts are empty `results/` dirs and ~2.7 GB of
`.hf.staging-*` directories under `outputs/evals/<chain>/` (left in place;
nothing was deleted).

Root cause: the AuroraGPT project (`20149`) is over its Lustre quota on
`/lus/flare`.

- used 2.219 PB vs soft quota 2.147 PB; hard limit 2.362 PB
- grace period: expired
- consequence: all writes to `/lus/flare` are rejected with EDQUOT
  (project group shows the same usage)

This is a project-wide block, not specific to these jobs, and predates this
work (the 2026-12-17 and earlier evals ran before the quota was exceeded).

`ev-4b-cd` (4B cooldown, 37 steps) was still running and failing every
convert 11.7 h after submission; it was deleted (`qdel`) as it could produce
nothing and was holding a capacity-queue slot. `9296397` and `9296399` had
already exited with status 1 on their own. No results were lost (none
existed). See the caveat section of this file and the chat report for the
deletion disclosure.

### Interim path (2026-12-31, in progress)

`myprojectquotas` (not `lfs quota` eyeballing) shows the real numbers:
AuroraGPT 2.019P/1.953P (expired), `datascience` 424T/500T, `datascience_collab`
35.05T/50T. `/lus/flare/projects/datascience` (project 2297) has ~76 TiB
headroom, so it is the interim target for HF exports. A guarded driver
(`~/eval-late-ds/eval-late-datascience.sh` (under `/home/foremans`, because `~/eval-prod-chain-jobs` is a symlink into the over-quota AuroraGPT flare and rejects writes with EDQUOT), PBS job `9297331` (an earlier submission, `9297024`, died instantly on an `lmod`/`set -u` clash: `ZSH_EVAL_CONTEXT` was unset),
queue `capacity`) exports in priority order (4B-114800 head, cooldown-66000
head, 10B-52800 head, then 4B-110000, 10B-50000, 4B-105000, cooldown-65500,
10B-45000, 4B-100000, cooldown-65000, 10B-40000, 4B-95000, cooldown-64500,
10B-35000, 4B-90000, cooldown-64000, 4B-85000), stops if headroom to the
`datascience` soft quota drops below 15 GiB, keeps the HF exports under
`/lus/flare/projects/datascience/foremans/eval-exports-v2/<chain>/step-<N>/hf`,
and merges eval results there too (nothing on `/lus/flare/projects/AuroraGPT`
is written). GSM8K runs only at the three chain heads.

### What is still needed for the full sweep

1. Storage owner raises the AuroraGPT project quota or grants a new grace
   period, OR
2. export the full late-chain set to `datascience` as above (job 9297024 is
   doing this in priority order and will stop at the 15 GiB guard), then
   resume remaining steps after quota recovery or after acceptance of the
   partial set.
3. Step lists used:
   - `4b-v2`: 85000 90000 95000 100000 105000 110000 114800 (GSM8K at 114800)
   - `4b-v2-cooldown`: 56250..66000 step 250 (GSM8K at 66000)
   - `10b-v2`: 35000 40000 45000 50000 52800 (GSM8K at 52800)

## C. What is not done

- No Aurora eval numbers exist for the late-chain steps above.
- Nothing was copied to tegu; tegu's `evals/` contains only the 18
  2026-12-17 labels (now with GSM8K).
- PR #162 (lr-finder gap-fill) is unchanged by this work.

## Verification

- GSM8K merge: pre-merge backup compared key-by-key against merged files
  (see above); all 18 `results.json` parse and contain `gsm8k`.
- Aurora jobs: `qstat -x` shows 9296397 and 9296399 finished with
  Exit_status=1 (EDQUOT), 9296398 deleted. No results.json written for the
  late-chain steps; see section B.
- Numbers in section A come from `evals-gsm8k-topup/*/results.json` after job
  `12491322` (all 14 tiles rc=0; the `failures: 14` line in the PBS output
  was a broken `python -c` quoting bug in the summary step, not a task
  failure).
