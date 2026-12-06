# AGPT-2B post-trained release (2026-12-04)

Packages the two 2B post-training deliverables decided in
[deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md#outcome)
as self-contained Hugging Face directories on Sunspot. Background:
[POST-TRAINING-2B.md "Two post-training lineages"](POST-TRAINING-2B.md#two-post-training-lineages-read-first-2026-12-04).
Both releases are uploaded to **private** HF repos in the `argonne-private` org (2026-12-05, from `mbph`; the Sunspot token lacks write access to that org): `argonne-private/AuroraGPT-2B-Math-alpha65` and `argonne-private/AuroraGPT-2B-Instruct-SFT600`. Files are byte-identical to the release dirs (`SHA256SUMS` verified before upload); `MODEL_CARD.md` is also uploaded as `README.md`. No public release.

**Base models (2026-12-05).** `argonne-private` hit its private storage limit (87.5 GB used), so both 2B bases went to private repos on the personal account. Each has a model card (`README.md`), `generation_config.json` and `SHA256SUMS`, and the Hub LFS SHA-256 of each weight matches the source:

| repo | source | tokens | weights SHA-256 |
|---|---|---|---|
| `samforeman/AuroraGPT-2B-Base-MDS` | Megatron-DeepSpeed `stage3-mix/global_step154391` HF export (Aurora `outputs/evals/agpt-2b-mds-7771T/stage3-mix/step-154391/hf`). It is byte-identical to the Sunspot `artifacts/agpt-2b-mds-stage3-mix-step154391-hf` that both post-trained releases were fine-tuned from | 7.771T | `df4a7289d4eddb57c380d14ceb4c510d7ee6c55b5b79a7ef0f96a3a61e644fd1` |
| `samforeman/AuroraGPT-2B-Base-TT` | TorchTitan 2B 512N canonical chain `step-46429`, corrected RoPE export (`outputs/evals/agpt-2b-v2-512n-ropefix/step-46429/hf`) | 4.674T | `b04998dfb9ab34c07dd949d2c9c3f1f197350366482be6b78941f7f70770a077` |

Later the same day, `argonne-private/AuroraGPT-DPO-UFB-0225`'s weights (both revisions, 23.73 GB of LFS) were archived to `/lus/flare/projects/AuroraGPT/foremans/hf-archive/AuroraGPT-DPO-UFB-0225/` (SHA-256 verified on Aurora), then purged from the Hub. Its model card now points to that path. That freed enough space to upload both bases to the org as well: `argonne-private/AuroraGPT-2B-Base-MDS` and `argonne-private/AuroraGPT-2B-Base-TT` (private; same weight hashes). The `samforeman/` copies are duplicates.

Release root (Sunspot, tegu):
`/lus/tegu/projects/datascience/foremans/reproductions/deciding-evals-20261204/release-20261204/`
(`$REL` below). Both dirs are readable by the `datascience` group.

## Release table

| | math | general instruct | fallback (no release dir) |
|---|---|---|---|
| dir | `$REL/agpt2b-math-alpha65` | `$REL/agpt2b-instruct-step600` | `.../projects/saforem2/torchtitan/outputs/sft/agpt-2b-gs138650-tulu-math-uc-mix-8n-gbs6144/checkpoint-900-hf` (repaired re-export also at `deciding-evals-20261204/ckpt900-export-v2/repaired`) |
| internal name | `agpt2b-stage4-metamath-alpha65` (lineage B) | lineage-B stage-1 step 600 | lineage-A stage-1 `checkpoint-900` |
| base | MDS `global_step154391` | MDS `global_step154391` | MDS `global_step138650` |
| `model.safetensors` SHA-256 | `1e647d86d6c942f57d9a326b33fa5a9c431c13c2d6daeccef66042ee8ab8b138` (fp32, 7.9 GB) | `9c7cef381b4879ee7cb04ff359b077c8408a7aef587f5227983024f20ffe79c3` (bf16, 4.0 GB) | `001cccc6331bca9c6695cb559e923d54640b845a755fe5191667ea2a6925b58e` |
| `SHA256SUMS` SHA-256 | `4b2850726774af1f6896af3092211dfadebd89ccdde5236397f3e30f6b7df198` | `5cc5c2cc2ca46289d47098904b2df8147b1a068cb65c621d32245e71c2313cae` | -- |
| GSM8K, all 1,319 (stage-4 harness `65b7e175e5`) | **385 = 29.19%** (`12486539`) | **317 = 24.03%** (`12486575`) | not run |
| IFEval prompt-strict, chat / raw (`12486545`) | 0.203 / 0.198 | **0.268** / 0.231 | 0.274 / 0.255 |

Each dir holds `model.safetensors`, `config.json`, `generation_config.json`
(`eos_token_id=[1, 107]`, greedy), `tokenizer.json`, `tokenizer.model`,
`special_tokens_map.json`, `tokenizer_config.json` with the AGPT
`chat_template` bundled, `MODEL_CARD.md` (lineage, intended use, evals with job
IDs, known limits), `SMOKE.json`, and `SHA256SUMS` over everything else
(`sha256sum -c SHA256SUMS` passes in both). The source model dirs were not
modified.

- `agpt2b-instruct-step600`: every file except `tokenizer_config.json`,
  `generation_config.json` and the three new files is a hardlink of
  `agpt2b-mds154391-broad-grain-sft900/evals/step-600/hf`; its one weight
  shard `model-00001-of-00001.safetensors` is linked as `model.safetensors`.
- `agpt2b-math-alpha65`: metadata hardlinked from `stage4/accepted/...alpha65`.
  `model.safetensors` is a verified byte copy, because the source file is mode
  `0600` and a hardlink shares that mode. Making the source readable would have
  modified it.

Built with `scripts/eval/release_2b_posttrain.py build` (`962b9b601`), then
`MODEL_CARD.md` and `SMOKE.json` were added and `SHA256SUMS` regenerated.

## How to load and prompt

Tested with transformers `5.17.0` (venv
`venvs/rl-monarch-torch214-locality-20261001`). Every eval ran in fp32.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "/lus/tegu/projects/datascience/foremans/reproductions/deciding-evals-20261204/release-20261204/agpt2b-instruct-step600"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()

messages = [{"role": "user", "content": "What is the capital of France?"}]
inputs = tok.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
)
# generation_config.json already stops on <end_of_turn> (107) and <eos> (1), greedy.
out = model.generate(**inputs, max_new_tokens=256)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# -> The capital of France is Paris.
```

The template renders `<start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n`
with no BOS (the SFT serialization). Don't call `tok(text)` on a rendered
prompt: the tokenizer's `add_bos_token=True` would prepend a BOS that training
never saw. For math with `agpt2b-math-alpha65`, append the instruction the
GSM8K eval used:
`\nReason step by step inside <think></think>, then give the final answer inside <answer>\boxed{}</answer>.`

With vLLM, pass `SamplingParams(temperature=0, stop_token_ids=[1, 107])`. The
GSM8K harness fed vLLM the rendered string, so its prompts got vLLM's default
BOS. Both models were scored that way.

## Step 600 on full GSM8K: `12486575`

Same script, commit, venv, and gate overrides as alpha65's `12486539`, run on
the release dir itself. Submitted through `alcf-job-preflight/submit.sh`
(PREFLIGHT PASS) from the pinned clone `torchtitan-deciding-evals-65b7e175e5`:

```bash
qsub -N gsm8k-step600 -o $HO/logs/gsm8k-step600.out \
  -v MODEL=$REL/agpt2b-instruct-step600,RESULT=$HO/gsm8k-full/step600,EXPECTED_COMMIT=65b7e175e58000aa104beb0e4a181d5c35f98b54,V=/lus/tegu/projects/datascience/foremans/venvs/rl-monarch-torch214-locality-20261001,LIMIT=1319,MIN_CORRECT=0,MIN_FORMAT=0,MAX_UNCLOSED=1319 \
  torchtitan/experiments/ezpz/rl/scripts/sft/agpt2b_stage4_eval_1n.pbs
```

`HO=/home/foremans/reproductions-overflow/deciding-evals-20261204`: at submit
time tegu project 2297 was over its hard limit (below), so the result went to
home. After space came back it was copied to
`deciding-evals-20261204/gsm8k-full/step600/` and `logs/gsm8k-step600.out`
(`cmp`-identical).

Result: `Exit_status=0`, walltime 4:03, files written 18:24 UTC, 1,319 rows,
`model_sha=9c7cef38...` in the log header.

| model | correct / 1,319 | acc | strict format | truncated | first 200 |
|---|---:|---:|---:|---:|---:|
| alpha65 (`12486539`) | 385 | 29.19% | 1,295 | 23 | -- |
| step 600 (`12486575`) | **317** | **24.03%** | **0** | 90 | 53/200 |
| B2 `checkpoint-93-hf` (`12486538`) | 238 | 18.04% | 1,308 | 10 | 46/200 |

Paired, exact McNemar, same 1,319 prompts (asserted identical):

| comparison | A-only | B-only | both | p |
|---|---:|---:|---:|---:|
| alpha65 vs step 600 | 191 | 123 | 194 | **1.5e-4** |
| step 600 vs B2 | 192 | 113 | 125 | 7e-6 |

- alpha65 is +68 net items (+5.16 pp) over its own anchor. The math release is
  better at math on this harness, as intended.
- Step 600 never uses the `<think>`/`<answer>` envelope (strict format 0). The
  scorer falls back to a `\boxed{}` outside the envelope, and step 600 emits one
  in 1,051/1,319 generations. All 317 correct answers come from that fallback.
- Step 600 beats B2 (317 vs 238) and lineage B's own stage-2 ckpt 93 (269/1,319).
  Stage-2 GSM8K-CoT SFT taught the envelope and cost accuracy; the 2026-09-24
  journal saw the same on 200 items (52 -> 43).
- 53/200 on the first 200 reproduces the 2026-09-24 raw eval (52/200).

## Smoke test

`release_2b_posttrain.py smoke` on each release dir: transformers `5.17.0`,
torch `2.14.0+xpu` on the login node CPU, fp32, greedy, `max_new_tokens=256`.
It asserts the template renders the exact AGPT string without BOS and that
every generation ends on `<end_of_turn>`. 6/6 stopped on 107. Records:
`$REL/*/SMOKE.json`.

| prompt | step 600 | alpha65 |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. (8 tokens) | The capital of France is Paris. Paris is the largest city in France and is the cultural, political, and economic center of the country. It is also the most populous city in the country, with a population of over 12 million people. (51) |
| Natalia clips (GSM8K train item, no CoT instruction) | ... 48 / 2 = 24 clips. So in total, Natalia sold 48 + 24 = 72 clips ... `\boxed{72}` ... (81) | ... 48/2 = 24 clips. In total, Natalia sold 48 + 24 = 72 clips in April and May. (61) |
| Write a haiku about the ocean. | The ocean's roar / Echoes through the waves / Nature's symphony (17) | The ocean is vast and deep, / A place where life abounds, / And all creatures play their part. (23) |

## Environment finding: tegu project quota hit its hard limit

At 18:14 UTC, `lfs quota -p 2297 /lus/tegu` (`/lus/tegu/projects/datascience/foremans`)
read 35,434,365,900 KB used against a 35,433,480,192 KB hard limit (soft
32,212,254,720): over the hard limit, not at 28.5/30 TB. A 64 MB `dd` probe
wrote 10 MB and then failed with `Disk quota exceeded`. Two `foremans` jobs not
started here were running and writing to tegu (`12486515` `fw-agpt_2b_looped_fineweb_100b`,
`12486574` `i2-bisect`). By 18:26 UTC usage was 29,992,013,248 KB (someone freed
~5 TB) and `df` showed 2.1 TB free. The probe dir is kept as
`reproductions/-20261204-181602.quota-probe-20261204` (zero-length files).

## HF Hub: what a public release would still need

Nothing was pushed. To publish, someone has to decide:

1. **Org and repo names.** Suggested: `<org>/AuroraGPT-2B-Math-alpha65` and
   `<org>/AuroraGPT-2B-Instruct-SFT600`. The org (e.g. an `argonne-lcf` or
   AuroraGPT account) and visibility (private first) are open.
2. **License.** None is chosen. Constraints: the tokenizer is Gemma's
   (`google/gemma-7b`, Gemma Terms of Use); SFT data per their cards: Tulu-3
   SFT mixture ODC-BY with per-source terms, OpenMathInstruct-2 CC-BY-4.0,
   UltraChat-200k MIT, GSM8K MIT, MetaMathQA MIT; the R1-generated GSM8K CoT
   traces need checking. The base pre-training data license also applies.
   Needs Argonne/AuroraGPT sign-off.
3. **Card.** `MODEL_CARD.md` becomes `README.md` with HF YAML front matter:
   `license`, `language: en`, `library_name: transformers`,
   `pipeline_tag: text-generation`, `datasets`, `base_model` (no public base
   repo exists, so it would be omitted or the base published first), and
   `model-index` entries for GSM8K and IFEval. Remove the internal Sunspot
   paths, or keep them as provenance.
4. **Files.** Upload everything except `SMOKE.json` and `SHA256SUMS` (optional).
   Consider a bf16 copy of alpha65 (7.9 GB fp32) after checking bf16 numerics,
   which were never evaluated.
5. **Safety.** No safety or red-team evaluation exists; a public card should
   say so, or one should be run first.

## Not done

- No public HF release (private `argonne-private` repos only, above).
- No release dir for the fallback `checkpoint-900`; it exists and is verified
  (SHA `001cccc6...`) but has no card.
- No safety/toxicity/bias evaluation.
- No bf16 or transformers 4.x load test; only fp32 on transformers `5.14.1`
  (IFEval) and `5.17.0` (smoke), and vLLM `0.29.1rc1.dev481` (GSM8K, step 600
  only from the release dir).
- alpha65's GSM8K and IFEval ran on the source dir. Its release weights are a
  byte copy (same SHA-256) and the smoke ran on the release dir; the evals were
  not re-run on it.
- Scratch left on tegu: `deciding-evals-20261204/release-scratch-backup-20261204-181913`
  (one hardlink of the step-600 weights plus a 2 KB probe file, from a first
  build attempt). Remove it with `backup` or leave it; it costs no blocks.

## Journal entry (proposed)

```
## 2026-12-04 -- 2B post-trained release dirs built (alpha65 math, step 600 instruct)

GSM8K full on lineage-B step 600 (`12486575`, stage-4 harness `65b7e175e5`, same settings as alpha65's `12486539`): 317/1,319 (24.03%), strict format 0 (all 317 from the \boxed fallback), 90 truncated. Paired vs alpha65 385: 123 vs 191, p=1.5e-4 (+5.16 pp for alpha65). Step 600 also beats B2 238 (192 vs 113, p=7e-6).
Release dirs: reproductions/deciding-evals-20261204/release-20261204/{agpt2b-math-alpha65,agpt2b-instruct-step600}: weights 1e647d86... (copied; source is 0600) / 9c7cef38... (hardlinked), AGPT chat template bundled, generation_config eos [1,107], MODEL_CARD.md, SHA256SUMS verified. Smoke 6/6 stop on <end_of_turn> under apply_chat_template, no BOS.
Env: tegu project 2297 was over its hard limit at 18:14 UTC (35.43e9 KB vs 35.43e9 limit; dd probe failed with EDQUOT), ~5 TB freed by 18:26.
Doc: docs/production/2b-posttrain-release-20261204.md. Uploaded privately to `argonne-private` (see top).
```
