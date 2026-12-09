#!/bin/bash --login
set -eo pipefail
MAIN=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
SOURCE=/home/foremans/eval-prod-chain-jobs/mmlu5-20261204.jfkt5T/source
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == af46f8a2bff02c4955e7a5e387a7af99ed7664cb ]] || { echo 'FATAL: evaluation source pin changed' >&2; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=0
export http_proxy=http://proxy.alcf.anl.gov:3128 https_proxy=http://proxy.alcf.anl.gov:3128
ulimit -c 0
module load frameworks/2026.1.0
source "$MAIN/venvs/aurora/torchtitan-ezpz-aurora_frameworks-2026.1.0/bin/activate"
export PYTHONPATH="$SOURCE:/home/foremans/eval-prod-chain-jobs/pylibs${PYTHONPATH:+:$PYTHONPATH}"
cd "$SOURCE"
exec python "$HERE/midtrain_evaluate.py" "$@"
