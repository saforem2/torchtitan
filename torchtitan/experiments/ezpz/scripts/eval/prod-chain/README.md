# Production-chain eval jobs (Aurora)

Eval jobs for the 2026-12 production heads. Until 2026-12-04 these lived only
in `~/eval-prod-chain-jobs/` on Aurora (`foremans`); they are copied here so
the published numbers in `docs/evals/README.md` can be reproduced.

| file | what it runs | provenance |
|---|---|---|
| `eval-prod-chain.sh` | per step: DCP -> HF (bf16), 0-shot commonsense + ARC-C-25, MMLU-5, GSM8K-5 on the last step; merges into `outputs/evals/<LABEL>/step-<N>/results/results.json` in the production clone | `~/eval-prod-chain-jobs/eval-prod-chain.sh` (2026-12-03 05:10), jobs `9156526`..`9156530`, `9157499`. One change: 20B MMLU-5 runs at batch 1 (`MMLU_BATCH`) |
| `mmlu5-per-tile.pbs` | MMLU-5 only, one 20B checkpoint per tile (up to 12 per node), batch 1, HF exports on node-local `/tmp`, results in a separate `OUT_ROOT` | new 2026-12-04, backfill for the 20B MMLU-5 crash |

Why the batch change: at batch 8, lm-eval's first loglikelihood batch is the
eight longest 5-shot MMLU contexts. With the gemma vocab (256,128) the logits
and their `log_softmax` copy, on top of ~40 GB of 20B bf16 weights, do not fit
one 64 GB tile and every step died with `UR_RESULT_ERROR_OUT_OF_RESOURCES`.
Details and measurements: `docs/evals/2026-12-04-20b-mmlu-aurora-oom.md`.

## Environment

Both scripts use the production training runtime, not the older lm-eval venv:

- `module load frameworks/2026.1.0` (lm-eval 0.4.12 ships in the module)
- the Lustre overlay venv
  `$MAIN/venvs/aurora/torchtitan-ezpz-aurora_frameworks-2026.1.0`
- `PYTHONPATH=~/eval-prod-chain-jobs/pylibs`, which holds `spmd_types` 0.3.1
  and `torch_remat` 0.2.0 built from `meta-pytorch/remat@6c05e8d`
  (`6c05e8d8d6895a60dcc02674af0774b28155b5af`). `convert_to_hf.py` imports
  both; the overlay venv has neither.

`MAIN` is the production clone
`/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz`.
`mmlu5-per-tile.pbs` converts from a clean clone of it pinned to
`af46f8a2b` (`$OUT_ROOT/source`), the SHA the 2026-12 ladder used.

The 20B chains all convert with `--model_flavor 20b_real` (every 2026-12
fixedpos seat trains `agpt_20b_real`; see
`docs/guides/known-bugs/rope-flavor-mismatch.md`).

## Submitting

`capacity` allows 2 running jobs per user (`max_run = [u:PBS_GENERIC=2]`) and
5 queued. Go through the preflight wrapper:

```bash
O=/lus/flare/projects/AuroraGPT/foremans/evals-mmlu5-20261204
M=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
cd $O
PREFLIGHT_SOURCE_SHA=af46f8a2bff02c4955e7a5e387a7af99ed7664cb \
PREFLIGHT_TOKENIZER_PATH=$M/assets/hf/gemma-7b/tokenizer.json \
ZE_FLAT_DEVICE_HIERARCHY=FLAT \
bash submit.sh $O/source $M/venvs/aurora/torchtitan-ezpz-aurora_frameworks-2026.1.0 aurora \
  $O/mmlu5-per-tile.pbs -v CHAIN=20b-512-fixedpos,STEPS="11000 11200 11400 11600 11800 12000"
```

(The login node needs `module load frameworks/2026.1.0 pti-gpu` for the
preflight's `import torch`.)
