#!/bin/bash --login
set -eo pipefail
ROOT=/home/foremans/midtrain-4b-20261206
MAIN=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
SOURCE=/home/foremans/eval-prod-chain-jobs/mmlu5-20261204.jfkt5T/source
# Set MIDTRAIN_EXPORT_SOURCE to the DCP-writing tree (e.g. the pinned training source)
# when the pinned eval source cannot import the active torch build; the eval source
# remains authoritative for lm_eval and the contract pin check.
EXPORT_SOURCE=${MIDTRAIN_EXPORT_SOURCE:-$SOURCE}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == af46f8a2bff02c4955e7a5e387a7af99ed7664cb ]] || { echo 'FATAL: evaluation source pin changed' >&2; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=0
export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128
ulimit -c 0
if [ "${MIDTRAIN_EVAL_TORCH_ENV:-frameworks}" = "frameworks" ]; then
  module load frameworks/2026.1.0
  source "$MAIN/venvs/aurora/torchtitan-ezpz-aurora_frameworks-2026.1.0/bin/activate"
fi
export MIDTRAIN_EXPORT_SOURCE="$EXPORT_SOURCE"
cd "$SOURCE"
if [ "${MIDTRAIN_EVAL_TORCH_ENV:-frameworks}" = "training" ]; then
  # The export path must read DCP metadata written by the training torch;
  # reuse the exact environment the training job ran under.
  source "$ROOT/training-env.sh" || { echo 'FATAL: training-env.sh failed' >&2; exit 1; }
fi
export PYTHONPATH="$SOURCE:/home/foremans/eval-prod-chain-jobs/pylibs${PYTHONPATH:+:$PYTHONPATH}"
exec python "$HERE/midtrain_evaluate.py" "$@"
