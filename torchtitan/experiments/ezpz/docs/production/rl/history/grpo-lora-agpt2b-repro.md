# GRPO+LoRA on XPU: agpt-2b (Llama) port for SFT checkpoint-900

> [!WARNING]
> **Historical reproduction.** The environment and launch commands below
> predate the current production multi-host path and the Aurora `next-eval`
> image (that queue is now retired).
> Start from [`../monarch.md`](../monarch.md).

**Goal:** repeat the reproduced Qwen3-0.6B alphabet_sort GRPO+LoRA smoke, but with
the SFT deliverable **checkpoint-900** (AuroraGPT-2B) in the loop, so the reward
signal reflects a trained model instead of base Qwen (which scored 0).

## Status: PORT COMPLETE + CORRECT; generation fidelity NOT yet resolved

checkpoint-900 is `LlamaForCausalLM` (agpt-2b: dim2048/12L/16H/4KV, vocab256000,
ffn11008, gemma tokenizer), NOT Qwen3. The smoke config is Qwen3-only, so this
required an architecture port of the upstream `torchtitan.experiments.rl` path.

### The port (all in the fork ~/rl-repro/, outside the repo) -- verified correct
1. **agpt-2b llama3 flavor** (`torchtitan/models/llama3/__init__.py`): `_agpt2b`
   builder + `"agpt-2b"` registered in `llama3_configs`. Exact ckpt-900 params:
   dim2048/12L/16H/4KV, vocab256000, hidden_dim=11008 (literal -- does NOT fall
   out of compute_ffn_hidden_dim for dim2048), rope theta=**50000**,
   scaling=**"none"**, tie_word_embeddings=**False** (these three differ from
   stock llama3 flavors, which use theta=500000 + llama scaling -- using a stock
   flavor would silently corrupt generation).
2. **RL registry + config** (`experiments/rl/examples/alphabet_sort/config_registry.py`):
   `_llama3_rl_model_registry` (mirrors the qwen3 helper; appends LMHeadCastConverter,
   wraps `llama3.model_registry`) + `rl_grpo_lora_agpt_2b()` (LoRA wqkv+wo,
   renderer=auto, bf16, max_tokens=700, num_groups=4).
3. **parallelize_llama skip_dp fix** (`torchtitan/models/llama3/parallelize.py`):
   added `skip_dp: bool = False` + the `if skip_dp: return model` guard before FSDP,
   mirroring `parallelize_qwen3`. This was a REAL fork gap -- the RL generator path
   passes skip_dp=True (FSDP hooks are incompatible with vLLM inference_mode), and
   llama3's signature lacked it. Without this the generator actor crashes at init.
4. **Chat template staging** (`~/rl-repro/run/agpt2b-ckpt900/`): symlinked weights +
   config, COPIED tokenizer with the SFT gemma chat_template injected (the ckpt
   tokenizer ships an EMPTY chat_template, so renderer name="auto" fails without
   it). Original SFT deliverable never mutated.

### What is VERIFIED correct (extensive isolation testing)
- **HF transformers greedy-gen on ckpt-900 = coherent** ("The capital of France
  is" -> " Paris"; understood the sort task). Checkpoint is good.
- **Tokenizer** md5-identical to google/gemma-7b (the SFT tokenizer). Correct.
- **Weight adapter round-trip** HF->TT->HF = bit-exact (max_abs_diff 0.000, all
  layers). Permute/RoPE-layout conversion correct.
- **Fused-QKV load**: model's `wqkv` receives real weights via the merge hook
  (`still-random? False`, missing=0/unexpected=0). Correct.
- **TorchTitan model forward (CPU, MATH attention) single-token = MATCHES HF**:
  argmax 7127 (" Paris"), top-5 nearly identical. Model math + RoPE correct.
- Full RL pipeline runs: weights load (4.49 GiB), KV cache 81 GiB, gen ~3000 tok/s,
  TorchStore weight sync, Train Step 1/2/3 fire.

### The unresolved residual (the honest gap)
Multi-token greedy generation degenerates into repetition
(`</divisible_sorted_sorted_sorted...`), reward 0. Per-position HF-vs-TT logit A/B
(teacher-forced) shows **cosine ~1.0 at almost every position** (0.98-1.00) with
ONE sharp outlier (pos 11: cos 0.454). This rules out a gross bug (wrong RoPE
would give cos~0 everywhere) -- the port is fundamentally right. The residual is a
SMALL divergence that compounds under long low-temperature greedy decode.
Persists in fp32 (so not simply bf16). Caveat: the CPU MATH-attention used for
these probes is a hand-rolled GQA reimplementation (repeat_interleave) and may
itself contribute to the pos-11 outlier -- a clean vLLM-path numerical trace is
needed to separate harness from model.

Also found (secondary): **double-BOS** -- the gemma chat_template emits `<bos>` and
`add_special_tokens=True` prepends another (`[2,2,...]`). And config.json's
bos=1/eos=2 is SWAPPED vs the gemma tokenizer's actual bos=2/eos=1.

### Ruled out (each cost a probe)
torch.compile (gibberish persists with --compile.no-enable); double-RoPE (vLLM
Attention built with no rotary; single RoPE via TorchTitan ComplexRoPE); fused-QKV
mismatch (merge hook works); wrong tokenizer (md5-identical); bad checkpoint (HF
coherent); adapter permute (bit-exact round-trip); gross RoPE convention (cos~1).

### Next session (bounded)
1. Fix double-BOS: renderer template shouldn't emit `<bos>`, OR set
   add_special_tokens=False in the render path. Re-check with the corrected eos.
2. Numerical fidelity: instrument the ACTUAL vLLM generator forward (not a CPU
   reimpl) -- dump first-layer q/k after RoPE vs HF, and logits at pos 11 -- to
   separate harness artifact from a real per-layer diff. Compare against a
   known-good llama3 (e.g. a stock Llama-3-8B HF ckpt) through the same fork path
   to confirm the fork's llama3+vLLM path is correct for a reference model.
3. Consider that ckpt-900 is OOD for alphabet-sort (SFT was tulu/math/ultrachat);
   even a perfect port may need the arithmetic task (its SFT domain) to show
   rising reward. The TRL vllm-serve GRPO path already does agpt-2b arithmetic.

### Reproduction scorecard
| Piece | Status |
|-------|--------|
| agpt-2b flavor + RL config + skip_dp fix | DONE, correct |
| Chat-template staging | DONE |
| Weight load (adapter, fused-QKV, sync) | VERIFIED correct |
| Model math / RoPE (single-token vs HF) | VERIFIED correct (Paris) |
| Multi-token coherent generation | NOT yet (small compounding residual) |
| Rising reward on alphabet_sort | NOT yet (blocked on above + likely OOD) |

## ROOT CAUSE FOUND 2026-07-19 PM: bf16 precision in the vLLM path (fp32 fixes it)

The agpt-2b gibberish is a **bf16 numerical-precision failure in the vLLM
inference path** -- NOT the port, adapter, RoPE, RL harness, or weight-sync.

**Decisive test -- bare vLLM (no Monarch, no RL loop, no LoRA, no weight-sync),
same prompt/weights/engine, only dtype differs:**
```
dtype=bfloat16 -> "5.ciptakan,. Đóeld. Đóeld. Đóeldmanshipally, formulates..."   GIBBERISH
dtype=float32  -> "Here is a Python solution using the built-in sort function:
                   def sort_names(names): return sorted(names, key=lambda x: x[1])..."   COHERENT
```
The fp32 output matches HF's greedy completion (HF also answered with a Python
`sort_names`). So agpt-2b runs correctly in fp32 and breaks in bf16 through vLLM.

This reconciles ALL prior evidence: the per-position teacher-forced HF-vs-TT logit
A/B was cos~1.0 almost everywhere (tiny per-op bf16 error) with occasional flips;
those tiny errors **compound over autoregressive greedy decode** in bf16 into
divergence, while fp32 has the headroom to stay coherent. The single-token prefill
test passed (one step, no compounding); multi-token generation failed (compounding).

**Why agpt-2b and not Qwen3-0.6B (which works in bf16):** agpt-2b has vocab 256000
(vs Qwen ~151k) + larger FFN (11008) -> bigger matmuls accumulate more bf16 error,
and a flatter logit distribution where bf16 rounding flips the greedy argmax.

**FIX:** run the generator in fp32 (`--generator.model-dtype=float32`). The trainer
already casts the lm_head to fp32 (LMHeadCastConverter) for logprob/KL; the
generator's vLLM forward needs fp32 too for coherent sampling. Verified in bare
vLLM; RL smoke re-run with `--generator.model-dtype=float32
--trainer.training.dtype=float32` (job 12471035).

Credit: the user proposed both the bare-vLLM trace and the fp32 test -- together
they cracked it.

## RESOLVED 2026-07-19: SFT checkpoint-900 runs in the GRPO loop (fp32)

The full alphabet_sort GRPO+LoRA smoke runs end-to-end with SFT checkpoint-900
(AuroraGPT-2B) once the generator runs in **fp32** (job 12471035, 2-tile COMPOSITE):

```
Train | Step: 1   86.6 tok/s   (compile warmup)
Train | Step: 2   2163 tok/s
Train | Step: 3   2169 tok/s
reward_mean=0.0012   nonzero=14/40   max=0.019
```

- **Completions are coherent** (vs bf16 gibberish): "The task is to sort names in
  alphabetical order... I will write a Python script..." -- fluent, on-topic,
  matching HF. Contrast the bf16 run: "5.ciptakan,. Đóeld. Đóeld...".
- **Reward is real and non-zero** (14/40 rollouts > 0), where base Qwen and bf16
  agpt-2b both gave a flat 0. The full loop closes: coherent gen -> scoring ->
  advantage -> GRPO step -> TorchStore weight sync.

### Why reward is still LOW (not a bug)
checkpoint-900 answers CONVERSATIONALLY (Python scripts, even HTML) instead of the
rubric's strict `<alphabetical_sorted>...</alphabetical_sorted>` XML block, so
`RewardAlphabetSort` gives only partial credit. This is expected: the SFT mix was
tulu/math/ultrachat, NOT alphabet-sort -- the task is out-of-domain for the format.
The point of the smoke (a trained model producing real reward signal in the XPU
GRPO loop) is achieved; making reward CLIMB would need either GRPO training for
many steps (it starts near 0 and rises) or the model's actual SFT domain
(arithmetic, via the TRL vllm-serve path).

### The recipe (committed launcher `s4_agpt2b.sh`)
Everything from the port PLUS: `--generator.model-dtype=float32
--trainer.training.dtype=float32`. The generator fp32 is the essential fix (bf16
compounds tiny per-op error over greedy decode into gibberish for agpt-2b's large
vocab/FFN); trainer fp32 is belt-and-suspenders.

### Full reproduction scorecard -- agpt-2b (Llama) GRPO+LoRA on XPU
| Piece | Status |
|-------|--------|
| agpt-2b flavor + RL config + skip_dp fork fix | DONE |
| Chat-template staging (gemma) | DONE |
| Weight load (adapter, fused-QKV, sync) | VERIFIED correct |
| Model math / RoPE (vs HF) | VERIFIED correct |
| Coherent generation (fp32) | DONE |
| Non-zero reward signal | DONE (14/40, max 0.019) |
| GRPO train steps + weight sync | DONE (~2170 tok/s) |
| Rising reward on alphabet_sort | needs many steps / in-domain task (OOD here) |

Known follow-ups (non-blocking): double-BOS in the gemma template; config.json
bos/eos swapped vs the tokenizer; CompiledFxGraph `__del__` cleanup warning
(non-fatal). fp32 generation is ~30% slower than bf16 but correct.

## Many-step GRPO training result 2026-07-19: reward CLIMBS when the task is in-reach

After confirming the SFT ckpt-900 runs coherently in the loop (fp32 fix), ran a
controlled 3-way GRPO+LoRA training comparison on agpt-2b (XPU, 2-tile, 100-step,
fp32 gen, one-shot format example, linear reward `similarity_power=1`). All three
share that base; each changes ONE variable:

| run | change | reward trend (64-rollout bin means) | format-hit% | verdict |
|-----|--------|-------------------------------------|-------------|---------|
| v4 | default task, lr 2e-5 | 0.14 0.13 0.13 0.13 0.13 (FLAT) | 50 -> 81% | null: format learned, reward not |
| v5 | **easy task (1 turn, <=3 names)**, lr 2e-5 | 0.17 0.18 0.19 0.19 0.20 (RISING) | 50 -> 62% | **LEARNS** (+18% and climbing) |
| v6 | default task, **lr 5e-5** | 0.15 0.13 0.14 0.10 (FLAT/down) | 50 -> 61% | null: higher LR did not help |

**Finding: GRPO+LoRA on agpt-2b demonstrably improves the policy on XPU when the
task is within the model's reach (v5: mean reward 0.17 -> 0.20+, monotonic), and
stays flat when it is not (v4/v6 ~0.13).** The lever that mattered was TASK
DIFFICULTY, not learning rate.

**Key control -- v4 disproves the "format saturation converts to reward"
hypothesis:** v4's format-hit% climbed 50 -> 81% with ZERO reward gain. Optimizing
the shallow format axis is a dead end; only sort-QUALITY (achievable often enough
on the easy task) moves the reward. Cranking LR (v6) added noise, not learning.

This is the end-to-end payoff of the whole agpt-2b port: SFT checkpoint in a
GRPO+LoRA loop on Intel XPU, with a real rising reward curve when the task is
learnable -- the full Monarch + TorchStore + vLLM + FSDP stack working as an RL
system, not just a smoke.

### Live dashboard tooling (committed under rl/scripts/grpo_lora_agpt2b_patches/)
`rl_dash3.py` -- kitcat inline rendering (matplotlib -> kitty graphics), ambivalent
+ transparent + Iosevka styling, auto-fit to terminal, 3-run overlay of mean reward
vs policy_version. `rl_feed3.sh` pulls the reward stream over SSH and aggregates by
`max_policy_version` (the model-version = training-step axis). uv venv with
kitcat + ambivalent + matplotlib==3.9.2 (ambivalent needs style.core, removed in
mpl 3.10+) + ipython (ambivalent needs it or styles silently fail to load).

### v5 learning curve (actual numbers, by policy version)

```
v0 : 0.167  (baseline, untrained ckpt-900 on the easy task)
v10: 0.221
v20: 0.210
v30: 0.224
v40: 0.240
v50: 0.244
v51: 0.268  (peak so far)
```

Mean reward climbs 0.167 -> ~0.25 over 52 policy versions -- a clean GRPO learning
curve on Intel XPU (full Monarch + TorchStore + vLLM + FSDP stack). recent_mean
crossed 0.25 (+50% over baseline) at n~1978 rollouts.

**Honest nuance:** the fraction of near-perfect sorts (reward >= 0.5) actually
DROPPED toward 0% while the mean rose. GRPO is raising the FLOOR (more
partially-correct sorts), not producing more perfect ones -- the expected behavior
of optimizing a linear-reward average: the cheapest average gain is lifting the
many low-scorers, not perfecting the few high-scorers. So "reward climbs" here
means "the typical answer got moderately better," not "it learned to sort
perfectly more often." A rank/step-function reward (or KL-annealing) would push
toward the latter; left as a follow-up.

v4 (default task) and v6 (lr 5e-5) stayed flat at ~0.13 throughout -- the easy
task (v5) is the only run that learned.

## In-tree recipe (2026-07-19): run GRPO+LoRA from OUR repo, no ~/rl-repro fork needed

The whole path is now vendored into `experiments/ezpz/` as a THIN overlay -- it
drives the CURRENT-UPSTREAM `torchtitan.experiments.rl` engine with OUR
`ezpz.agpt` model. Zero edits to `experiments/rl/` or `torchtitan/models/**`
(core). torchstore/monarch/vllm remain external venv build-deps.

### What was added (all under experiments/ezpz/)
1. **`ezpz/agpt/` gaps** (`14f6a0c39`): `model_registry(converters=...)` (deepcopy-safe
   so it does not corrupt the shared prebuilt config; applies LoRAConverter +
   LMHeadCastConverter), `parallelize_llama(skip_dp=False)` (vLLM generator passes
   skip_dp=True), and `agpt_configs["2b-rl"]` (vocab 256000 to match ckpt-900 exactly
   vs stock 2B's 256128 padding; fuse_qkv=True so LoRA targets ["wqkv","wo"]).
2. **`ezpz/rl/train_upstream.py`** refresh (`f3bfc0c45`): the bridge was stale
   (imported RLTrainer / _compute_world_size, both gone). Now targets current
   upstream (Controller / .run() / _compute_trainer_world_size +
   _compute_generator_world_size). Keeps EzpzPerHostProvisioner + bootstrap_command
   (current upstream still uses that mechanism). `xpu_overrides.apply_all_xpu_patches()`
   verified to still apply cleanly against current upstream (init_distributed PALS,
   XPU attention backend, current_stream alias, FSDP2 SUM-reduce, etc.).
3. **`ezpz/rl/alphabet_sort_agpt/`** overlay (`cf9747b92`): `config_registry.py` with
   `rl_grpo_lora_agpt_2b()` (stock task) + `rl_grpo_lora_agpt_2b_easy()` (1 turn/3
   names + lr 2e-5 -- the learning config). Backs the upstream engine with
   `ezpz.agpt.model_registry("2b-rl", converters=[LoRA, LMHeadCast])`. Winning
   settings baked in: **fp32 gen+trainer** (the coherence fix), **linear reward**
   (similarity_power=1), **one-shot format env** (few_shot_env.py). sdpa attention.
4. **Launcher + provisioning** (`d3904e340`): `scripts/grpo/agpt2b_grpo.sh` +
   `build_rl_grpo_lora_venv.sh` Step 8b (installs saforem2/ezpz --no-deps -- agpt
   imports ezpz -- and applies the vllm mem-info fallback via
   `grpo_lora_agpt2b_patches/patch_vllm_xpu_mem.py`).

### How to run (from the repo, once venvs/rl-grpo-lora is built + ckpt staged)
```bash
# stage: symlink ckpt weights + inject the gemma chat_template into a COPIED tokenizer
bash torchtitan/experiments/ezpz/rl/scripts/grpo/stage_agpt2b.sh
# 2-tile GRPO (from a compute node); config defaults to the easy-task learning run
bash torchtitan/experiments/ezpz/rl/scripts/grpo/agpt2b_grpo.sh
# CONFIG=rl_grpo_lora_agpt_2b for the stock-task short smoke
```

### Critical cwd detail (why the launcher cd's to the repo root)
The `rl-grpo-lora` venv's editable `torchtitan` maps to the FORK
(`~/rl-repro/torchtitan-fork`, which has NO experiments/ezpz). Running from the repo
ROOT makes our cwd-local `torchtitan` win, so BOTH `experiments.ezpz` (overlay +
agpt) AND `experiments.rl` (current-upstream engine) resolve from our repo, while
monarch/torchstore/vllm still come from the venv. Running from a neutral cwd (e.g.
~/rl-repro/run) instead picks the fork and `ModuleNotFoundError: torchtitan.experiments.ezpz`.

### vLLM patches -- DO NOT fork/PR
Upstream vLLM (commit 91055efd3) already fixes the XPU free-mem bug with
`get_mem_info_wrapper` (vllm/platforms/xpu.py) routing
`torch.accelerator.get_memory_info` -> `_C_cache_ops.getMemoryInfo`. Our inline
`mem_utils.py` patch is the same fix in a worse shape; it is kept ONLY as a
documented, idempotent fallback for kernel builds where the wrapper still returns
free=0. The `xpu_worker.py` EZPZMEM diagnostic was reverted (debug scaffolding).

### Verification status
- All 4 increments import-checked on the login node: agpt gaps build + deepcopy-safe;
  bridge imports resolve against current upstream; overlay config builds to a
  `Controller.Config` (flavor=2b-rl, vocab=256000, LoRA+lm_head-cast applied,
  dtype=float32, similarity_power=1); full `--module` dotted-path invocation parses
  from the repo root.
- **Compute-node 2-tile smoke: PENDING** (v4/v5/v6 study occupying nodes). The final
  proof is reproducing the v5 rising-reward curve from OUR repo (no ~/rl-repro fork
  on the invocation), which the parse-level checks strongly indicate will work.

## VERIFIED 2026-07-19: vendored overlay runs end-to-end from OUR repo (job 12471049)

The thin overlay reproduces GRPO+LoRA on agpt-2b (SFT ckpt-900) on Intel XPU
driving the CURRENT-UPSTREAM `torchtitan.experiments.rl` engine -- launched from
OUR repo, NO ~/rl-repro fork on the invocation:

```
Train | Step: 1/2/3   ~1765 tok/s (steady state)
reward_mean=0.1607   nonzero=53%   max=1.000
```

matching the fork-based v5 baseline (0.167 start), so the vendored path has the
same learning dynamics. Command:
`bash torchtitan/experiments/ezpz/rl/scripts/grpo/agpt2b_grpo.sh` (runs from repo
root -> our torchtitan.experiments.ezpz + experiments.rl win over the venv's fork
editable; monarch/torchstore/vllm from the venv).

### Five integration bugs found + fixed to close the loop (all runtime patches /
### config; ZERO edits to experiments/rl/ or core)
1. sdpa attn -> RL generator asserts varlen|flex. Fixed: 2b-rl uses flex.
2. varlen -> XPU lacks aten::_flash_attention_forward_no_dropout_inplace. (Chose
   flex over varlen; flex is what the working fork used.)
3. FlexAttention max_autotune -> XPU OUT_OF_RESOURCES. Fixed: overlay config
   disables max_autotune + recompiles the flex kernel.
4. Generation `torch.cuda.current_stream()` -> "Torch not compiled with CUDA".
   Root cause: stale ezpz patch STRIPPED current_stream (written for an old vLLM
   that direct-aliased); current vLLM wraps it in functools.partial (dynamo-safe)
   and needs it set. Fixed: patch now DEFERS to upstream when it detects the
   partial form.
5. Trainer forward `create_block_mask(separate_full_blocks=...)` -> TypeError
   (torch XPU wheel lacks the kwarg; core decoder.py:312 passes it
   unconditionally). Fixed: xpu_overrides wraps the module-global
   `_compiled_create_block_mask` (NOT create_attention_mask -- decoder binds that
   by name at import) to strip the kwarg iff torch lacks it. Runs per-actor via
   the _bootstrap apply_all_xpu_patches().

### Final status: vendoring COMPLETE + VERIFIED
- torchtitan side fully in-tree under experiments/ezpz/ (agpt gaps, refreshed
  bridge, alphabet_sort_agpt overlay, launcher, build provisioning).
- ZERO diffs in experiments/rl/ and torchtitan/models/** (confirm: git status).
- monarch/torchstore/vllm stay external venv deps (build script provisions them +
  saforem2/ezpz --no-deps + the documented vllm mem fallback).
- vLLM: NOT forked/PR'd -- upstream get_mem_info_wrapper already fixes the mem bug.
