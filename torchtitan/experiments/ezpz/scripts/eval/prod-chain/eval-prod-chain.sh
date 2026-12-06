#!/bin/bash --login
#PBS -A AuroraGPT
#PBS -l walltime=48:00:00
#PBS -l filesystems=home:flare
#PBS -q capacity
#PBS -l select=1
#PBS -N eval-prod-chain
#PBS -j oe
# Eval ladder for an agpt production chain: converts DCP->HF (bf16), runs
#   0-shot commonsense (hellaswag, arc_easy, winogrande, piqa, openbookqa, boolq)
#   + 25-shot ARC-Challenge + 5-shot MMLU  for every STEP in STEPS,
#   + 5-shot gsm8k for the step in GSM8K_STEP (or the last STEP if unset).
# HF exports are deleted after each eval unless KEEP_HF=1 (a 20B export is ~40G).
# Results always merge into outputs/evals/<LABEL>/step-<step>/results/results.json.
# Usage: qsub -v CHAIN=4b-v2,STEPS="1000 2000" eval-prod-chain.sh
set -o pipefail

MAIN=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
CKPT_ROOT=${CKPT_ROOT:-$MAIN/outputs/checkpoints}
CFG_DIR="${CFG_DIR:-$HOME/eval-prod-chain-configs}"
cd "$MAIN" || exit 1

export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128
export HF_HUB_ENABLE_HF_TRANSFER=0

module load frameworks/2026.1.0 || exit 1
source "$MAIN/venvs/aurora/torchtitan-ezpz-aurora_frameworks-2026.1.0/bin/activate" || exit 1
export PYTHONPATH="$HOME/eval-prod-chain-jobs/pylibs${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch; print(1)' || exit 1

case "${CHAIN:?set CHAIN}" in
  2b-real)
    CKPT_NAME=agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200-REAL-fixedpos
    FLAVOR=2b_real; CFG=agpt_2b_config.json; HF_ASSETS="$MAIN/assets/hf/gemma-7b";;
  2b-512)
    # Canonical 2B-512 chain. Its checkpoints live in the run clone, so pass
    # CKPT_ROOT=/lus/flare/projects/AuroraGPT/foremans/runs/agpt-2b-v2/torchtitan-ezpz/outputs/checkpoints
    # cos_sin (2b_real) only from step 30401; earlier steps are complex
    # (docs/guides/known-bugs/rope-flavor-mismatch.md), refused below.
    CKPT_NAME=agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288
    FLAVOR=2b_real; CFG=agpt_2b_config.json; HF_ASSETS="$MAIN/assets/hf/gemma-7b";;
  20b-512-fixedpos)
    CKPT_NAME=agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000-fixedpos
    FLAVOR=20b_real; CFG=agpt_20b_config.json; HF_ASSETS="$MAIN/assets/hf/gemma-7b";;
  20b-256-fixedpos)
    CKPT_NAME=agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos
    FLAVOR=20b_real; CFG=agpt_20b_config.json; HF_ASSETS="$MAIN/assets/hf/gemma-7b";;
  20b-3000-fork)
    CKPT_NAME=agpt-20b-sophiag-olmo-mix-1124-n256-gbs12288-from3000-fixedpos
    FLAVOR=20b_real; CFG=agpt_20b_config.json; HF_ASSETS="$MAIN/assets/hf/gemma-7b";;
  4b-v2)
    CKPT_NAME=agpt-v2-4b-4k-olmo-mix-n512-20261109
    FLAVOR=5b_olmo2tok_dp12; CFG=agpt_4b_olmo2tok_config.json; HF_ASSETS="$MAIN/assets/hf/OLMo-2-1124-7B";;
  10b-v2)
    CKPT_NAME=agpt-v2-10b-4k-olmo-mix-n512-20261111
    FLAVOR=10b_olmo2tok_dp12; CFG=agpt_10b_olmo2tok_config.json; HF_ASSETS="$MAIN/assets/hf/OLMo-2-1124-7B";;
  *) echo "FATAL: unknown CHAIN=$CHAIN" >&2; exit 2;;
esac

STEPS="${STEPS:?set STEPS, e.g. '1000 2000'}"
if [[ "$CHAIN" == "2b-512" ]]; then
  for s in $STEPS; do
    (( s >= 30401 )) || { echo "FATAL: 2b-512 step $s is complex RoPE; this script converts it as $FLAVOR" >&2; exit 2; }
  done
fi
LABEL="${LABEL:-$CHAIN}"
case "$CHAIN" in 4b-v2|10b-v2) BATCH=16;; *) BATCH=8;; esac
# 20B MMLU-5 at batch 8 dies on the first (longest) batch with
# UR_RESULT_ERROR_OUT_OF_RESOURCES: ~40 GB of bf16 weights plus [8, L, 256128]
# logits and their log_softmax copy exceed one 64 GB tile.
# See docs/evals/2026-12-04-20b-mmlu-aurora-oom.md.
case "$CHAIN" in 20b-*) MMLU_BATCH=1;; *) MMLU_BATCH=$BATCH;; esac
KEEP_HF="${KEEP_HF:-0}"
LAST_STEP=$(printf '%s\n' $STEPS | sort -n | tail -1)
GSM8K_STEP="${GSM8K_STEP-$LAST_STEP}"
[ "$GSM8K_STEP" = "none" ] && GSM8K_STEP=""
echo "CHAIN=$CHAIN LABEL=$LABEL FLAVOR=$FLAVOR STEPS=$STEPS GSM8K_STEP=${GSM8K_STEP:-none} KEEP_HF=$KEEP_HF"

run_eval () {  # $1=hf_dir $2=res_dir $3=shots_spec
  HF_DIR="$1" RES_DIR="$2" SHOTS_SPEC="$3" BATCH="$BATCH" python - <<'PY'
import json, os
import transformers.modeling_utils as mu
mu.caching_allocator_warmup = lambda *a, **k: None
from lm_eval import evaluator
hf, res = os.environ["HF_DIR"], os.environ["RES_DIR"]
batch = int(os.environ.get("BATCH", "8"))
shots_spec = os.environ["SHOTS_SPEC"].strip()
groups = []
for grp in shots_spec.split(";"):
    shots_str, _, tlist = grp.partition(":")
    groups.append((int(shots_str), [t for t in tlist.split(",") if t]))
merged, n_shot = {}, {}
for shots, tset in groups:
    print(f"  [lm-eval] {shots}-shot: {','.join(tset)}", flush=True)
    out = evaluator.simple_evaluate(
        model="hf",
        model_args=f"pretrained={hf},dtype=bfloat16,trust_remote_code=True",
        tasks=tset, device="xpu:0", batch_size=batch, num_fewshot=shots,
    )
    for task, metrics in out["results"].items():
        merged[f"{task}@{shots}shot"] = metrics
        merged[task] = metrics
    for task, actual in (out.get("n-shot") or {}).items():
        n_shot[task] = actual
        n_shot[f"{task}@{shots}shot"] = actual
    for task in out["results"]:
        n_shot.setdefault(task, shots); n_shot.setdefault(f"{task}@{shots}shot", shots)
out_path = os.path.join(res, "results.json")
existing = {}
if os.path.exists(out_path):
    try: existing = json.load(open(out_path))
    except Exception: existing = {}
existing.update(merged)
prev = existing.get("n-shot") or {}
prev.update(n_shot); existing["n-shot"] = prev
with open(out_path, "w") as fh: json.dump(existing, fh, indent=2)
print("[ok]", out_path, flush=True)
PY
}

nfail=0
for step in $STEPS; do
  DCP="$CKPT_ROOT/$CKPT_NAME/step-$step"
  HF_DIR="$MAIN/outputs/evals/$LABEL/step-$step/hf"
  RES="$MAIN/outputs/evals/$LABEL/step-$step/results"
  if [[ ! -d "$DCP" ]]; then echo "[FAIL] no DCP step-$step"; nfail=$(( nfail + 1 )); continue; fi
  mkdir -p "$RES"
  echo "=== [$CHAIN] step $step: convert ($FLAVOR) ==="
  if [[ ! -f "$HF_DIR/model.safetensors.index.json" && ! -f "$HF_DIR/model.safetensors" ]]; then
    rm -rf "$HF_DIR"; mkdir -p "$HF_DIR"
    if ! ( cd "$MAIN" && PYTHONPATH=".:${PYTHONPATH:-}" python torchtitan/experiments/ezpz/eval/convert_to_hf.py \
        "$DCP" "$HF_DIR" --model_name experiments.ezpz.agpt \
        --model_flavor "$FLAVOR" --export_dtype bfloat16 --hf_assets_path "$HF_ASSETS" ); then
      echo "[FAIL] convert step-$step"; rm -rf "$HF_DIR"; nfail=$(( nfail + 1 )); continue
    fi
    if [ -f "$CFG_DIR/$CFG" ]; then
      cp "$CFG_DIR/$CFG" "$HF_DIR/config.json" || exit 1
    elif [ -f "$MAIN/torchtitan/experiments/ezpz/eval/configs/$CFG" ]; then
      cp "$MAIN/torchtitan/experiments/ezpz/eval/configs/$CFG" "$HF_DIR/config.json" || exit 1
    else
      echo "FATAL: $CFG not found in $CFG_DIR or $MAIN/torchtitan/experiments/ezpz/eval/configs" >&2; exit 1
    fi
    for f in tokenizer.json tokenizer_config.json special_tokens_map.json tokenizer.model; do
      [[ -f "$HF_ASSETS/$f" ]] && cp "$HF_ASSETS/$f" "$HF_DIR/$f"
    done
  else
    echo "[reuse] existing HF export at $HF_DIR"
  fi
  if [[ "${SKIP_EVAL:-0}" == "1" ]]; then echo "[skip-eval] HF_DIR=$HF_DIR"; continue; fi
  echo "=== [$CHAIN] step $step: commonsense+ARC-C25 ==="
  run_eval "$HF_DIR" "$RES" '0:hellaswag,arc_easy,winogrande,piqa,openbookqa,boolq;25:arc_challenge' || { echo "[FAIL] eval step-$step"; nfail=$(( nfail + 1 )); }
  echo "=== [$CHAIN] step $step: MMLU-5 ==="
  BATCH="$MMLU_BATCH" run_eval "$HF_DIR" "$RES" '5:mmlu' || { echo "[FAIL] mmlu step-$step"; nfail=$(( nfail + 1 )); }
  if [[ "$step" == "$GSM8K_STEP" ]]; then
    echo "=== [$CHAIN] step $step: gsm8k-5 ==="
    run_eval "$HF_DIR" "$RES" '5:gsm8k' || { echo "[FAIL] gsm8k step-$step"; nfail=$(( nfail + 1 )); }
  fi
  if [[ "$KEEP_HF" != "1" ]]; then rm -rf "$HF_DIR"; fi
  echo "[done] step $step"
done
echo "=== [$CHAIN] DONE, $nfail failure(s) ==="
(( nfail == 0 )) || exit 1
