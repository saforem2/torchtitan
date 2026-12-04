#!/bin/bash --login
#PBS -A datascience
#PBS -N sft-export-hf
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -l filesystems=tegu:home
#PBS -q workq
#PBS -j oe
#
# Export a TRL/FSDP SFT checkpoint (checkpoint-N/pytorch_model_fsdp_0) to HF
# into a NEW directory, then generate from it. Same steps as
# rl/scripts/consolidate_sft_ckpt.sh, but that script always writes
# <ckpt>-hf next to the source; this one never touches the source tree.
#
# Writes two views of one merged weight file:
#   $OUT/july-interface  config + tokenizer copied from SRC_MODEL, unrepaired
#                        (what consolidate_sft_ckpt.sh produced before
#                        0f98b248e added the repair; the July 2026 exports)
#   $OUT/repaired        same weights (symlink) after
#                        rl/scripts/repair_agpt_hf_artifact.py
#
# Usage (from the pinned checkout, so PBS_O_WORKDIR is that checkout):
#   qsub -v CKPT=<.../checkpoint-900>,SRC_MODEL=<base HF dir>,OUT=<new dir>,EXPECTED_COMMIT=<sha> \
#     torchtitan/experiments/ezpz/scripts/eval/export_sft_fsdp_ckpt_hf.sh
# Optional: VENV (default: none, bare frameworks/2026.1.0),
#           REF_SHA256 (an earlier export's model.safetensors hash to compare).

set -o pipefail

WT="${PBS_O_WORKDIR:-$(pwd)}"
# Bare frameworks/2026.1.0 by default. Do not default to the tegu overlay venv
# torchtitan-aurora_frameworks-2026.1.0: its huggingface-hub 2.2.0 breaks the
# transformers import (needs <2.0; job 12486540).
VENV="${VENV:-}"
[[ -n "${CKPT:-}" && -n "${SRC_MODEL:-}" && -n "${OUT:-}" && -n "${EXPECTED_COMMIT:-}" ]] || {
    echo "FATAL submit with -v CKPT=...,SRC_MODEL=...,OUT=...,EXPECTED_COMMIT=..."; exit 10; }

module load frameworks/2026.1.0 || exit 12
module load pti-gpu
if [[ -n "$VENV" ]]; then source "$VENV/bin/activate" || exit 13; fi
cd "$WT" || exit 11
commit=$(git rev-parse HEAD) || exit 14
[[ "$commit" == "$EXPECTED_COMMIT" ]] || { echo "FATAL commit expected=$EXPECTED_COMMIT actual=$commit"; exit 14; }
git diff --quiet && git diff --cached --quiet || { echo "FATAL dirty worktree"; exit 14; }
[[ -d "$CKPT/pytorch_model_fsdp_0" ]] || { echo "FATAL $CKPT/pytorch_model_fsdp_0 missing"; exit 15; }
[[ -f "$SRC_MODEL/config.json" ]] || { echo "FATAL $SRC_MODEL/config.json missing"; exit 15; }
[[ ! -e "$OUT" ]] || { echo "FATAL refusing existing $OUT"; exit 16; }

export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=0
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

JULY="$OUT/july-interface"
FIXED="$OUT/repaired"
mkdir -p "$OUT"
echo "EXPORT_START commit=$commit ckpt=$CKPT src=$SRC_MODEL out=$OUT host=$(hostname)"
python -c "import torch, transformers, accelerate; print('torch', torch.__version__, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__)"

accelerate merge-weights "$CKPT/pytorch_model_fsdp_0" "$JULY" || { echo "EXPORT_FAILED merge-weights"; exit 20; }
cp "$SRC_MODEL/config.json" "$JULY/"
cp "$SRC_MODEL"/tokenizer* "$JULY/" 2>/dev/null || true
cp "$SRC_MODEL/special_tokens_map.json" "$JULY/" 2>/dev/null || true

mkdir -p "$FIXED"
for f in "$JULY"/*; do
    case "$(basename "$f")" in
        *.safetensors) ln -s "$f" "$FIXED/$(basename "$f")" ;;
        *) cp "$f" "$FIXED/" ;;
    esac
done
python torchtitan/experiments/ezpz/rl/scripts/repair_agpt_hf_artifact.py "$FIXED" || { echo "EXPORT_FAILED repair"; exit 21; }

ls -la "$JULY" "$FIXED"
for f in "$JULY"/*.safetensors; do
    h=$(sha256sum "$f" | cut -d' ' -f1)
    echo "EXPORT_SHA256 $(basename "$f") $h"
    [[ -n "${REF_SHA256:-}" ]] && { [[ "$h" == "$REF_SHA256" ]] && echo "EXPORT_SHA256_MATCHES_REF" || echo "EXPORT_SHA256_DIFFERS_FROM_REF $REF_SHA256"; }
done

# Greedy generation from both views. Raw prompts are what lm-eval ifeval sends
# (no chat template); templated prompts are the SFT training serialization.
python - "$JULY" "$FIXED" <<'PY' 2>&1 | tee "$OUT/generation_check.txt"
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
prompts = [
    "What is the capital of France?",
    "Write a haiku about the ocean.",
    "List three primary colors, separated by commas.",
    "If a train travels 60 miles in 1.5 hours, what is its average speed in miles per hour?",
    "Write a two-sentence summary of photosynthesis. Do not use any commas.",
]
dev = torch.device("xpu")
for path in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(dev).eval()
    print(f"=== {path} eos={model.generation_config.eos_token_id} chat_template={'yes' if tok.chat_template else 'no'}")
    for mode in ("raw", "chat"):
        if mode == "chat" and not tok.chat_template:
            continue
        for p in prompts:
            text = p if mode == "raw" else tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=128, do_sample=False)
            gen = out[0, ids.shape[1]:]
            print(f"--- [{mode}] {p!r} ntok={len(gen)} last_id={int(gen[-1]) if len(gen) else None}")
            print(tok.decode(gen, skip_special_tokens=False))
    del model
    torch.xpu.empty_cache()
PY
rc=${PIPESTATUS[0]}
[[ $rc -eq 0 ]] || { echo "EXPORT_FAILED generation rc=$rc"; exit "$rc"; }
echo "EXPORT_DONE $OUT"
