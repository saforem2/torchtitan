#!/bin/bash --login
#PBS -A datascience
#PBS -N ifeval-multi
#PBS -l select=1
#PBS -l walltime=03:00:00
#PBS -l filesystems=tegu:home
#PBS -q workq
#PBS -j oe
#
# IFEval for up to 12 HF models on one Sunspot node, one XPU tile each, in
# parallel. The lm-eval arguments are the July 2026 ones from
# rl/scripts/sft/eval_ifeval_sft_vs_baseline.sh (the run behind
# checkpoint-900 0.253 and base 0.179): HF backend, ifeval, 0-shot,
# batch 4, no chat template, task-default generation. That script's
# frameworks/2025.3.1 environment no longer loads on Sunspot, so this runs
# on frameworks/2026.1.0; include the base model as a control.
#
# Usage (from the pinned checkout):
#   qsub -v MODELS='base=/path/a;sft=/path/b',OUT=<new dir>,EXPECTED_COMMIT=<sha>,PYOVERLAY=<dir>,NLTK_DATA=<dir> \
#     torchtitan/experiments/ezpz/scripts/eval/eval_ifeval_multi_sunspot.sh
# A label ending in "@chat" (e.g. 'alpha65@chat=/path') adds
# --apply_chat_template and stops on <end_of_turn> (id 107): AGPT SFT models
# end turns with 107, while lm-eval's HF backend only stops on tokenizer.eos
# (<eos>, id 1). Without the suffix the July config is unchanged.
# dtype=float32 for every model: identical to July's dtype=auto for fp32
# checkpoints, and keeps bf16 exports (lineage-B step 600) comparable.
# PYOVERLAY holds langdetect + immutabledict (pip install --target ... --no-deps),
# which frameworks/2026.1.0 lacks; NLTK_DATA holds punkt_tab.

set -o pipefail

WT="${PBS_O_WORKDIR:-$(pwd)}"
# Bare frameworks/2026.1.0 by default. Do not default to the tegu overlay venv
# torchtitan-aurora_frameworks-2026.1.0: its huggingface-hub 2.2.0 breaks the
# transformers import (needs <2.0; job 12486540).
VENV="${VENV:-}"
[[ -n "${MODELS:-}" && -n "${OUT:-}" && -n "${EXPECTED_COMMIT:-}" && -n "${PYOVERLAY:-}" && -n "${NLTK_DATA:-}" ]] || {
    echo "FATAL submit with -v MODELS=...,OUT=...,EXPECTED_COMMIT=...,PYOVERLAY=...,NLTK_DATA=..."; exit 10; }

module load frameworks/2026.1.0 || exit 12
module load pti-gpu
if [[ -n "$VENV" ]]; then source "$VENV/bin/activate" || exit 13; fi
cd "$WT" || exit 11
commit=$(git rev-parse HEAD) || exit 14
[[ "$commit" == "$EXPECTED_COMMIT" ]] || { echo "FATAL commit expected=$EXPECTED_COMMIT actual=$commit"; exit 14; }
[[ ! -e "$OUT" ]] || { echo "FATAL refusing existing $OUT"; exit 16; }

export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME=/tegu/datasets/datasets/hf HF_DATASETS_CACHE=/tegu/datasets/datasets/hf/datasets
export PYTHONPATH="$PYOVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA
export TORCH_CPP_LOG_LEVEL=ERROR

mkdir -p "$OUT"
echo "IFEVAL_START commit=$commit host=$(hostname) out=$OUT"
python - <<'PY'
from importlib.metadata import version
for p in ("lm_eval", "transformers", "torch", "accelerate", "langdetect", "immutabledict", "nltk"):
    print(p, version(p))
import lm_eval.tasks.ifeval.utils  # fails here if a dep or punkt_tab is missing
PY
[[ $? -eq 0 ]] || { echo "IFEVAL_FAILED env"; exit 17; }

IFS=';' read -r -a entries <<< "$MODELS"
(( ${#entries[@]} <= 12 )) || { echo "FATAL at most 12 models"; exit 18; }
pids=()
labels=()
tile=0
for e in "${entries[@]}"; do
    label="${e%%=*}"
    path="${e#*=}"
    [[ -f "$path/config.json" ]] || { echo "FATAL $label: no config.json in $path"; exit 19; }
    extra=()
    if [[ "$label" == *@chat ]]; then
        extra=(--apply_chat_template --gen_kwargs "until=<end_of_turn>")
    fi
    mkdir -p "$OUT/$label"
    echo "IFEVAL_LAUNCH label=$label tile=$tile path=$path extra=${extra[*]}"
    ZE_AFFINITY_MASK=$tile python -m lm_eval \
        --model hf \
        --model_args "pretrained=$path,dtype=float32" \
        "${extra[@]}" \
        --tasks ifeval \
        --batch_size 4 \
        --num_fewshot 0 \
        --device xpu:0 \
        --log_samples \
        --output_path "$OUT/$label/" > "$OUT/$label/eval.log" 2>&1 &
    pids+=($!)
    labels+=("$label")
    tile=$((tile + 1))
done

fail=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}"
    rc=$?
    echo "IFEVAL_EXIT label=${labels[$i]} rc=$rc"
    if [[ $rc -ne 0 ]]; then
        fail=1
        tail -40 "$OUT/${labels[$i]}/eval.log"
    fi
done

python - "$OUT" "${labels[@]}" <<'PY'
import glob, json, os, sys
out, labels = sys.argv[1], sys.argv[2:]
keys = ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc"]
print("IFEVAL_TABLE label n " + " ".join(keys) + " prompt_strict_stderr")
for label in labels:
    res = sorted(glob.glob(os.path.join(out, label, "**", "results_*.json"), recursive=True))
    smp = sorted(glob.glob(os.path.join(out, label, "**", "samples_ifeval_*.jsonl"), recursive=True))
    if not res:
        print(f"IFEVAL_ROW {label} MISSING")
        continue
    r = json.load(open(res[-1]))["results"]["ifeval"]
    n = sum(1 for _ in open(smp[-1])) if smp else -1
    vals = " ".join(f"{r[k + ',none']:.4f}" for k in keys)
    print(f"IFEVAL_ROW {label} {n} {vals} {r['prompt_level_strict_acc_stderr,none']:.4f}")
PY
[[ $fail -eq 0 ]] || { echo "IFEVAL_FAILED one or more models"; exit 1; }
echo "IFEVAL_DONE $OUT"
