# AGPT-2B post-training: deciding evals (2026-12-04)

Puts the two 2B post-training lineages on one GSM8K harness and one IFEval
harness, so one of them can be named the deliverable. Background and the
lineage table: [POST-TRAINING-2B.md "Two post-training lineages"](../../../production/POST-TRAINING-2B.md#two-post-training-lineages-read-first-2026-12-04).

Machine: Sunspot. Status: **complete** (2026-12-04). Outcome: lineage B; alpha65 for math, step 600 for general instruct ([Outcome](#outcome)).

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

## Environment finding: `core.py` files deleted from several tegu venvs

The venv the stage-4 harness used, `venvs/rl-monarch-torch214`, no longer imports torch: `ModuleNotFoundError: No module named 'torch.fx.experimental.unification.core'`. The file is gone, and so is `idna/core.py`. The directories holding them have mtime `Sep 27 14:14`, so every file named `core.py` was removed on 2026-09-27 (a `core`-dump cleanup matching `core.*` would do this; **unverified inference**). Survey of `/lus/tegu/projects/datascience/foremans/venvs/*` on 2026-12-04:

| venv | `torch/.../unification/core.py` | `idna/core.py` |
|---|---|---|
| `rl-monarch-torch214` | missing | missing |
| `xpu-torch214` | missing | missing |
| `projects/saforem2/torchtitan/venvs/sunspot/torchtitan-aurora_frameworks-2025.3.1` (July IFEval venv) | missing | missing |
| `rl-monarch-torch214-locality-20261001` | present | present |
| `xpu-torch214-fixedlr-v2-20260927`, `xpu-torch215`, `xpu-torch216-sync-5a7a622f16`, `rl-monarch-torch216-sync-20261112` | present | present |

`rl-monarch-torch214-locality-20261001` has the same dist-info set as `rl-monarch-torch214` plus `blendcorpus` (torch `2.14.0+xpu`, vLLM `0.29.1rc1.dev481+gdc479a2d8`, transformers `5.17.0`), so the GSM8K jobs use it via `-v V=...`. Nothing was repaired or deleted.

## Jobs

### GSM8K full, lineage-B harness: `12486538` (B2), `12486539` (alpha65)

Submitted 2026-12-04 through `alcf-job-preflight/submit.sh` (PREFLIGHT PASS, pinned SHA `65b7e175e5`), from the pinned clone so `PBS_O_WORKDIR` is that clone:

```bash
qsub -N gsm8k-<label> -o $RR/logs/gsm8k-<label>.out \
  -v MODEL=<dir>,RESULT=$RR/gsm8k-full/<label>,EXPECTED_COMMIT=65b7e175e58000aa104beb0e4a181d5c35f98b54,V=/lus/tegu/projects/datascience/foremans/venvs/rl-monarch-torch214-locality-20261001,LIMIT=1319,MIN_CORRECT=0,MIN_FORMAT=0,MAX_UNCLOSED=1319 \
  torchtitan/experiments/ezpz/rl/scripts/sft/agpt2b_stage4_eval_1n.pbs
```

(`RR=/lus/tegu/projects/datascience/foremans/reproductions/deciding-evals-20261204`.) Login-node dry run: the offline `openai/gsm8k` cache loads 1,319 rows, and both tokenizers pass `build_prompts` (first IDs `[106, 1645, 108]`).

### `checkpoint-900` export: `12486540`

Script `scripts/eval/export_sft_fsdp_ckpt_hf.sh` at `e2f088be00` (pinned clone `projects/saforem2/torchtitan-deciding-evals-e2f088be00`), venv `projects/saforem2/torchtitan/venvs/sunspot/torchtitan-aurora_frameworks-2026.1.0` on `frameworks/2026.1.0`. `CKPT=.../checkpoint-900` (96 shards), `SRC_MODEL=/home/foremans/global_step138650`, `OUT=$RR/ckpt900-export`, `REF_SHA256=001cccc6...`.

#### Result (both `Exit_status=0`, walltime 3:50 / 4:00; files written 2026-12-04 16:21-16:22 UTC, 1,319 rows each)

| model | model SHA-256 (prefix) | correct / 1,319 | acc | strict format | truncated | first 200 |
|---|---|---:|---:|---:|---:|---:|
| B2 `checkpoint-93-hf` | `6a93c1a3f9ebf384` | **238** | **18.04%** | 1,308 | 10 | 46/200 |
| alpha65 (control) | `1e647d86d6c942f5` | **385** | **29.19%** | 1,295 | 23 | -- |
| lineage-B stage-2 ckpt 93 (Sep run, `baseline-2d38bfdb88`, for reference) | -- | 269 | 20.39% | 1,304 | 14 | 43/200 |

- **Control reproduces exactly:** 385/1,319, the same as `12478779` on 2026-09-26. 1,305/1,319 generations are byte-identical to the Sep run and 1,317/1,319 have the same correctness label (the 14 text diffs are fp32 kernel noise; the two label flips cancel).
- **alpha65 vs B2, paired on all 1,319 items:** 229 alpha65-only correct, 82 B2-only correct, exact McNemar p = 3e-17. Net +147 items, **+11.15 pp**.
- B2 vs lineage-B's re-run of B2's recipe (269): 101 B2-only vs 132 repro-only, p = 0.049. The two lineages' stage-2 models are close, so the bridge in POST-TRAINING-2B.md roughly holds: B2 is slightly *weaker* than lineage B's stage-2.
- B2 scored 46/200 on the first 200 under this harness (July harness: 41/200), but 18.04% on the full set. The first 200 items are easier than the full test set for this model, so 200-item numbers overstate full-set accuracy.

**Verdict (math):** alpha65 is the GSM8K deliverable. On one harness it beats B2 by 147 net items out of 1,319.

### `checkpoint-900` export, attempt 1: `12486540` -- failed (`Exit_status=21`)

`accelerate merge-weights` succeeded (7,944,229,288-byte `model.safetensors` in `$RR/ckpt900-export/july-interface`), then `repair_agpt_hf_artifact.py` died importing transformers: `ImportError: huggingface-hub>=1.5.0,<2.0 is required ... found huggingface-hub==2.2.0`. The overlay venv `torchtitan-aurora_frameworks-2026.1.0` carries transformers `5.15.1` plus hub `2.2.0`, so it cannot import transformers at all. Bare `frameworks/2026.1.0` (transformers `5.14.1`, hub `1.16.1`, accelerate `1.14.0`, lm-eval `0.4.12`) imports transformers, the repaired tokenizer, `HFLM`, and the ifeval utils on the login node. The IFEval script defaulted to the same venv and would have failed the same way.

Fix `7433996982` (`fix(ezpz)`): both scripts default to bare `frameworks/2026.1.0`, and `VENV` is opt-in. `$RR/ckpt900-export` is left as is.

### `checkpoint-900` export, attempt 2: `12486542`

Same arguments, pinned clone `projects/saforem2/torchtitan-deciding-evals-7433996982`, `OUT=$RR/ckpt900-export-v2`. Preflight against bare frameworks BADs only `ezpz`/`blendcorpus` imports, which this job does not use. Submitted through `submit.sh` with the overlay venv as the preflight venv: same interpreter, adds those two packages; PASS.

#### Result (`Exit_status=0`, 2:03 walltime)

- **Merged weights SHA-256 = `001cccc6331bca9c6695cb559e923d54640b845a755fe5191667ea2a6925b58e`** (`EXPORT_SHA256_MATCHES_REF`). `accelerate merge-weights` is deterministic, and the 2026-11-04 `checkpoint-900-hf` holds the same tensors. The July export's SHA was never recorded, so byte-identity with it is still unproven, though both come from the same 96 shards.
- `july-interface`: config/tokenizer from `global_step138650` (bos 1 / eos 2 inherited, no chat template). `repaired`: same weights, `repair_agpt_hf_artifact.py` validated (template, `eos_token_id=[1,107]`).
- Greedy generation, HF `transformers 5.14.1`, fp32 XPU, 128 new tokens (`$RR/ckpt900-export-v2/generation_check.txt`):
  - **raw prompts** (what July's lm-eval IFEval sent): on-topic but unbounded. "Paris is the capital..." then loops "What is the capital of France? / The capital of France is Paris."; the haiku degenerates into "ocean waves" x40; the colors prompt lists 20 colors. The repaired view stops at token 107 on 1/5 prompts; the July view never stops.
  - **AGPT chat template** (repaired view): 5/5 short, correct, and stopped at 107: "The capital of France is Paris.", a 3-line haiku, "Red, blue, and yellow", 40 mph with `\boxed{40}`, a one-sentence comma-free summary.
- So `checkpoint-900` is a working instruct model **under its training template**. torch214-reproduction.md's "semantically malformed" verdict was about the alphabet-sort task, not general instruction following.

### IFEval: `12486545`

Script `scripts/eval/eval_ifeval_multi_sunspot.sh` at `ad33ef5901` (pinned clone `projects/saforem2/torchtitan-deciding-evals-ad33ef5901`), bare `frameworks/2026.1.0`: lm-eval `0.4.12`, transformers `5.14.1`, torch `2.13.0a0+gitcf30153`, plus `langdetect 1.0.9` / `immutabledict 4.3.1` in `$RR/control/pyoverlay` and `punkt_tab` in `$RR/control/nltk_data`. One node, 12 tiles, one model per tile.

Per model: `lm_eval --model hf --model_args pretrained=<dir>,dtype=float32 --tasks ifeval --num_fewshot 0 --batch_size 4 --device xpu:0 --log_samples`. Task defaults: greedy, `max_gen_toks=1280`, 541 prompts. This is July's command except `dtype=float32` (the same as `auto` for the fp32 checkpoints; it upcasts the bf16 step-600 export). `@chat` rows add `--apply_chat_template --gen_kwargs until=<end_of_turn>`. A login-node CPU dry run (`--limit 2`) confirmed the rendered prompt `<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n` (no BOS) and that the task's greedy settings survive the override.

Rows: raw = `base` (`global_step138650`), `c900july`, `c900rep`, `alpha65`, `step600`, `b2`, `stage7`; chat = `c900rep@chat`, `alpha65@chat`, `step600@chat` (metadata view `$RR/views/step600-chat`, weights symlinked, repaired), `b2@chat`, `stage7@chat`. The base and `c900july` raw rows are the controls against July's 0.179 / 0.253.

#### Result (`Exit_status=0`, 54:39 walltime; 12/12 `rc=0`, 12 fresh `results_*.json`, n=541 each)

IFEval, 0-shot, 541 prompts. Prompt-level strict is the headline; stderr ~0.015-0.019.

| model | lineage | prompt strict (raw) | inst strict (raw) | prompt loose (raw) | prompt strict (chat) | inst strict (chat) | prompt loose (chat) |
|---|---|---:|---:|---:|---:|---:|---:|
| base `global_step138650` (control; July 0.179, June 0.1645) | -- | 0.1701 | 0.2866 | 0.1774 | -- | -- | -- |
| `checkpoint-900`, July interface (control; July 0.253) | A stage-1 | **0.2551** | 0.3849 | 0.2791 | -- | -- | -- |
| `checkpoint-900`, repaired | A stage-1 | 0.2495 | 0.3825 | 0.2773 | **0.2736** | 0.4101 | 0.3050 |
| B2 `checkpoint-93-hf` | A stage-2 | 0.1368 | 0.2698 | 0.1460 | 0.1590 | 0.2830 | 0.1719 |
| step 600 | B stage-1 | 0.2311 | 0.3633 | 0.2514 | **0.2680** | 0.3885 | 0.2810 |
| alpha65 | B stage-4 merge | 0.1978 | 0.3261 | 0.2126 | 0.2033 | 0.3393 | 0.2255 |
| stage-7 reanchor | B | 0.1978 | 0.3333 | 0.2218 | 0.2015 | 0.3381 | 0.2348 |

Paired exact McNemar on prompt-level strict (same 541 prompts):

| comparison | A-only | B-only | p |
|---|---:|---:|---:|
| `c900july` vs base | 77 | 31 | 1e-5 |
| `c900july` vs `c900rep` (raw) | 5 | 2 | 0.45 |
| `c900rep@chat` vs `step600@chat` | 56 | 53 | **0.85** |
| `c900july` vs `step600` (raw) | 66 | 53 | 0.27 |
| `c900rep@chat` vs `alpha65@chat` | 82 | 44 | 0.0009 |
| `step600@chat` vs `alpha65@chat` | 80 | 45 | 0.002 |
| `alpha65` vs `stage7` (raw) | 14 | 14 | 1.0 |
| `alpha65` vs `b2` (raw) | 74 | 41 | 0.003 |

Readings:

1. **The harness is equivalent to July's.** On lm-eval `0.4.12` / transformers `5.14.1`, the base scores 0.1701 and the `checkpoint-900` export 0.2551, both within one stderr of July's 0.179 / 0.253. The interface repair changes nothing on raw prompts (7 discordant prompts, p = 0.45). The July 0.253 was not an artifact of the defective export metadata.
2. **The two stage-1 models tie.** `checkpoint-900` 0.274 vs step 600 0.268 with the chat template (56 vs 53 discordant), and 0.255 vs 0.231 raw (p = 0.27).
3. **Math specialization costs instruction following, in both lineages.** alpha65 is 6.5 pp below its own anchor step 600 under the template (p = 0.002). B2 is 11-12 pp below `checkpoint-900`.
4. The chat template helps every SFT model a little (+1 to +4 pp); significance is marginal per model (p = 0.08-0.28).
5. stage-7 reanchor = alpha65 on IFEval (14 vs 14) and on GSM8K (386 vs 385 per its `EVALUATION.json`). It adds nothing.
6. The Sep lineage-B vLLM IFEval numbers (alpha65 0.190, stage-7 0.1996) agree with the raw HF numbers here (0.1978 / 0.1978) to within stderr.

## Outcome

| model | GSM8K full (lineage-B harness) | IFEval prompt strict, raw / chat |
|---|---:|---:|
| alpha65 (B) | **385/1,319 = 29.19%** | 0.198 / 0.203 |
| B2 (A) | 238/1,319 = 18.04% | 0.137 / 0.159 |
| step 600 (B stage-1) | -- (43/200 for its stage-2 child) | 0.231 / **0.268** |
| `checkpoint-900` (A stage-1) | -- | **0.255** / **0.274** |

**Recommendation: lineage B.**

- **Math deliverable: alpha65.** +147 net correct over B2 on one harness (229 vs 82 discordant, p = 3e-17). B2 trails even lineage B's reproduction of B2's recipe (238 vs 269).
- **General-instruct deliverable: lineage-B step 600** (`.../evals/step-600/hf`; serve it with the AGPT template, e.g. the `$RR/views/step600-chat` metadata). It ties `checkpoint-900` on IFEval (p = 0.85). Choosing it keeps both deliverables on one base (`global_step154391`) and one SFT stack. `checkpoint-900` is an equivalent fallback; its repaired export `$RR/ckpt900-export-v2/repaired` (SHA `001cccc6...`) is verified.
- **No single model wins both.** alpha65 gives up 6.5 pp of IFEval for +8.8 pp GSM8K relative to its lineage. If only one artifact can ship, ship alpha65 and state that cost.
- Retire B2 and the stage-7 reanchor from "best model" lists.

## Artifacts

All under `/lus/tegu/projects/datascience/foremans/reproductions/deciding-evals-20261204/`: `gsm8k-full/{b2,alpha65}/{eval.log,generations.jsonl}`, `ckpt900-export-v2/{july-interface,repaired,generation_check.txt}`, `views/step600-chat`, `ifeval/<label>/{eval.log,**/results_*.json,**/samples_ifeval_*.jsonl}`, `logs/*.out`. The failed attempt-1 export `ckpt900-export/` is kept as is.

## Journal entry (proposed)

```
## 2026-12-04 -- 2B post-training deliverable decided: lineage B

GSM8K full (stage-4 harness `65b7e175e5`, stop IDs [1,107], fp32 vLLM): B2 `checkpoint-93-hf` 238/1,319 (18.04%, `12486538`); alpha65 control reproduced 385/1,319 exactly (`12486539`, 1,305/1,319 generations byte-identical to Sep). Paired: 229 vs 82, p=3e-17.
`checkpoint-900` re-exported from its 96 DCP shards (`12486542`): SHA `001cccc6...`, the same as the 2026-11-04 `checkpoint-900-hf` (which still exists). Coherent and bounded under the AGPT template.
IFEval (`12486545`, lm-eval 0.4.12 HF backend, July args + fp32): controls base 0.170 and `checkpoint-900` 0.255 reproduce July's 0.179/0.253. `checkpoint-900` 0.274 vs lineage-B step 600 0.268 with the template (p=0.85); alpha65 0.203, B2 0.159.
Deliverables: alpha65 (math), lineage-B step 600 (general instruct). Doc: docs/experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md
Env: every core.py was purged from venvs/rl-monarch-torch214, xpu-torch214 and the frameworks-2025.3.1 venv on 2026-09-27 (torch import fails); the tegu frameworks-2026.1.0 overlay venv cannot import transformers (hub 2.2.0).
```
