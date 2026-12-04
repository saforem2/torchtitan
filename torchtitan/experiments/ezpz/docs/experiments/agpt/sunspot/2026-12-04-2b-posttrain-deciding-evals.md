# AGPT-2B post-training: deciding evals (2026-12-04)

Puts the two 2B post-training lineages on one GSM8K harness and one IFEval
harness, so one of them can be named the deliverable. Background and the
lineage table: [POST-TRAINING-2B.md "Two post-training lineages"](../../../production/POST-TRAINING-2B.md#two-post-training-lineages-read-first-2026-12-04).

Machine: Sunspot. Status: **in progress** (sections below are appended per job).

## Checkpoints (verified on disk 2026-12-04)

| label | path | model SHA-256 (prefix) | notes |
|---|---|---|---|
| B2 (lineage A) | `/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan/outputs/sft/agpt2b-gsm8k-r1cot-2n/checkpoint-93-hf` | recorded in job log | re-consolidated 2026-11-05 from `checkpoint-93/` (FSDP shards, still present); chat template is the literal AGPT training template (no BOS, `<start_of_turn>user` / `<start_of_turn>model`), `generation_config.eos_token_id=[1,1,107]` |
| alpha65 (lineage B) | `/lus/tegu/projects/datascience/foremans/reproductions/agpt2b-mds154391-broad-grain-sft900/stage4/accepted/agpt2b-stage4-metamath-alpha65` | `1e647d86d6c942f5` | accepted 2026-09-26 |
| lineage-B stage-1 step 600 | `.../agpt2b-mds154391-broad-grain-sft900/evals/step-600/hf` | recorded in job log | broad Grain SFT, the interpolation anchor of alpha65 |
| `checkpoint-900` (lineage A stage-1) | `.../projects/saforem2/torchtitan/outputs/sft/agpt-2b-gs138650-tulu-math-uc-mix-8n-gbs6144/checkpoint-900/` | -- | 96 DCP shards; fresh export below |
| `checkpoint-900-hf` (existing) | same run dir, `checkpoint-900-hf` | `001cccc6331bca9c` | **exists** (written 2026-11-04), contrary to docs that call it gone; SHA equals the "Reconstructed AGPT model" in [torch214-reproduction.md](../../../production/rl/grpo/torch214-reproduction.md#artifacts-and-environment), i.e. the repaired re-export, not the July artifact. Not modified |
| base `global_step138650` | `/home/foremans/global_step138650` | -- | IFEval control (July 0.179 / June 0.1645) |
| stage-7 reanchor (lineage B) | `.../agpt2b-mds154391-broad-grain-sft900/stage7/accepted/agpt2b-stage7-reanchor900-alpha65` | `cc525910076dbb26` | found on disk, **not in any doc**: `EVALUATION.json` says accepted 2026-09-27, GSM8K 386/1,319, IFEval (vLLM) prompt-strict 0.1996. Included as a bonus row |

## Harnesses

### GSM8K (lineage-B harness, the one behind alpha65's 385/1,319)

- Script: `rl/scripts/sft/agpt2b_stage4_eval_1n.pbs` at `65b7e175e58000aa104beb0e4a181d5c35f98b54` (the `source_code_sha` in alpha65's `EVALUATION.json`; the 2026-09-26 full eval `12478779` printed `commit=65b7e175e5...`).
- Calls `scripts/eval/eval_cot_gsm8k.py --limit 1319 --dtype float32 --max-tokens 768`: explicit AGPT prompt `<start_of_turn>user\n{q}\nReason step by step inside <think></think>, then give the final answer inside <answer>\boxed{}</answer>.<end_of_turn>\n<start_of_turn>model\n`, greedy, vLLM `0.29.1rc1.dev481+gdc479a2d8.xpu`, `max_model_len=2048`, `enforce_eager`, stop token IDs `[1, 107]`, dataset `openai/gsm8k` test (HF offline cache).
- Venv: `/lus/tegu/projects/datascience/foremans/venvs/rl-monarch-torch214` (torch `2.14.0+xpu`, transformers `5.17.0`).
- Pinned clone (mine): `/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan-deciding-evals-65b7e175e5`.
- Promotion-gate thresholds overridden to `MIN_CORRECT=0 MIN_FORMAT=0 MAX_UNCLOSED=1319` so the script's REJECT line cannot mask a written result; scoring is unchanged.
- B2's training serialization equals this prompt (same turn markers, no BOS), so the harness does not disadvantage B2. The July harness (`a7174c4338`) rendered the same template via `apply_chat_template` and stopped on the string `</answer>`.

### IFEval (July harness behind `checkpoint-900` 0.253 and base 0.179)

July (`rl/scripts/sft/eval_ifeval_sft_vs_baseline.sh`, jobs `12470889`/`12470896`): `lm_eval --model hf --model_args pretrained=<dir> --tasks ifeval --num_fewshot 0 --batch_size 4 --device xpu:0`, no chat template (raw IFEval prompts), task-default generation (greedy, `max_gen_toks=1280`), lm-eval `0.4.10` + transformers `4.50.1` on `frameworks/2025.3.1`.

That environment no longer loads: `module load frameworks/2025.3.1` fails on the login node (`requires loading "intel-oneapi-runtime/2026.1.0-sesoxjw"`) and its venv dies on `ModuleNotFoundError: No module named 'idna.core'`. Plan: same lm-eval CLI arguments on `frameworks/2026.1.0` (lm-eval `0.4.12`, HF backend), with the base model and a July-interface `checkpoint-900` export run in the same job as controls. If those two reproduce 0.179 and 0.253 within one stderr (~0.016-0.019), the harness is treated as equivalent.

The Sep 2026 lineage-B IFEval numbers (alpha65 0.190, stage-7 0.1996) used a different backend (lm-eval `0.4.9.2` vLLM fp32, `max_model_len=4096`) and are not directly comparable to July.

## Plan

1. GSM8K full 1,319, lineage-B harness: B2 and alpha65 (control, must reproduce 385/1,319), one 1-node job each with the unchanged stage-4 script.
2. Fresh `checkpoint-900` export into a new directory (never `checkpoint-900-hf`): `accelerate merge-weights` of `pytorch_model_fsdp_0/`, config + tokenizer from `global_step138650` (the July export interface), then a second copy repaired with `rl/scripts/repair_agpt_hf_artifact.py`. Compare the merged SHA with `001cccc6...`; generate a few prompts and read them before any IFEval.
3. IFEval, one node, one tile per model in parallel: base, `checkpoint-900` (July interface), `checkpoint-900` (repaired), alpha65, step 600, B2, stage-7.

Outputs: `/lus/tegu/projects/datascience/foremans/reproductions/deciding-evals-20261204/`.
