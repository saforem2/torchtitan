#!/bin/bash --login
#PBS -A datascience
#PBS -N cpt-2575-4n
#PBS -l walltime=12:00:00
#PBS -l filesystems=tegu:home
#PBS -l select=5
#PBS -q workq
#PBS -j oe
# select=5 = NHOSTS_TRAIN=4 + 1 spare; submit: qsub -l select=5 -v NHOSTS_TRAIN=4 torchtitan/experiments/ezpz/scripts/cpt_olmo25_dolmino75_4n.sh
# pack: 4N(FWE)+4N(2575)+4N(SFT)+2N(GRPO)+2N(test.sh)=16N active; spares not counted toward 16N
#
# Status: NEVER RAN (wired in 685ce083b, no job; docs/AURORAGPT_STATE.md).
#
# What it runs: --config=agpt_2b_mds_mix_edu, i.e. _agpt_2b_mds_mix_base ->
# _agpt_2b_mds_anneal_base (agpt/config_registry.py): the MDS gs138650 step-0
# base (flavor 2b-mds, vocab 256000, F=11008), model weights only, fresh AdamW
# at LR 2e-6, constant after warmup 20 (decay_ratio 0.0, min_lr_factor 1.0).
# The config fails at build time unless MDS_ANNEAL_BASE names a DCP step with
# .metadata, so it is exported below with the same Sunspot default as
# cpt_fineweb_edu_4n.sh (override it on Aurora).
#
# It does NOT fork the 2B-256 step-92859 base that the dolmino-100 /
# olmo50-dolmino50 pilot arms used (docs/production/cpt/README.md), so a run
# of this script is not a point on that 0/50/75/100 curve. Forking step-92859
# needs a different config (agpt_2b flavor, vocab 256128): passing
# --checkpoint.initial-load-path alone would load a 256128-vocab checkpoint
# into the 256000-vocab 2b-mds model.
#
# Data: torchtitan/experiments/ezpz/data-lists/aurora/olmo25-dolmino75.txt
#   1762 lines (1438 olmo + 324 dolmino), weights 0.25 olmo / 0.75 dolmino,
#   built by utils/build_cpt_mixes.py. The .bins live on Aurora /flare. If the
#   first .bin is missing (always on Sunspot) the script falls back to the
#   config's fineweb_edu_local (Grain parquet on Tegu), i.e. it then trains the
#   same data as agpt_2b_mds_mix_edu. To run the true blend, qsub on Aurora:
#   qsub -A AuroraGPT -q prod -l filesystems=flare:home -l select=5 \
#     -v NHOSTS_TRAIN=4,MDS_ANNEAL_BASE=<abs step-0 dir> ...
#
# Ranks: PPN=8 (not 12). The 2b-mds w13 rows (11008 = 2^8 * 43) divide a
#   32-rank FSDP shard degree (4N x 8) but not 48 (4N x 12), which falls back
#   to padded Shard(0) (agpt/parallelize.py; cpt_fineweb_edu_4n.sh runs PPN=8
#   for the same reason). NGPU_PER_HOST is not used: ezpz_setup_job sets it to
#   12 on every Intel node; override with CPT_PPN.
# GBS: LBS=2 * PPN=8 * 4N = 64 (TP=1), tokens/step = 64 * 8192 = 524288;
#   TRAIN_TOKENS 100B -> 190734 steps.
# Checkpoints: checkpoints/<name>, which resolves under job.dump_folder to
#   outputs/checkpoints/<name> (an outputs/ prefix would nest as
#   outputs/outputs/, see cpt_fineweb_edu_4n.sh).
# Extra: EXTRA_ARGS passthrough for one-off torchtitan flags.

export MDS_ANNEAL_BASE="${MDS_ANNEAL_BASE:-/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan/outputs/checkpoints/agpt-2b-mds-gs138650/step-0}"
if [[ -z "${NHOSTS_TRAIN:-}" ]]; then echo "ERROR: NHOSTS_TRAIN required (qsub -v NHOSTS_TRAIN=4)"; exit 1; fi

export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ONEAPI_DEVICE_SELECTOR="level_zero:gpu"
export CCL_PROCESS_LAUNCHER=pmix
export CCL_OP_SYNC=1
export TORCH_CPP_LOG_LEVEL=ERROR
export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"
export ftp_proxy="${ftp_proxy:-http://proxy.alcf.anl.gov:3128}"
export no_proxy="${no_proxy:-localhost,127.0.0.1,*.alcf.anl.gov,*.aurora.alcf.anl.gov}"

SUBMIT_DIR="${PBS_O_WORKDIR:-$(pwd)}"
cd "${SUBMIT_DIR}" || exit 1

# Pinned ezpz-utils (like B2v2 + data_resume working jobs)
source "${SUBMIT_DIR}/torchtitan/experiments/ezpz/scripts/load_pinned_ezpz_utils.sh"
load_pinned_ezpz_utils || exit $?
ezpz_load_modules
ezpz_setup_job

# CPT VENV: xpu-torch216 with Grain 0.2.18 + torch_remat (verified; fw-2026.1 lacks remat)
VENV="${VENV:-/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16}"
# LD-first: venv libs win over system for UR/SYCL (same as data_resume job)
if [[ -d "${VENV}/lib" ]]; then
  _ld_first="${SUBMIT_DIR}/.cache/xpu-ld-first/$(basename "${VENV}")"
  if [[ ! -e "${_ld_first}/.complete" ]]; then
    mkdir -p "${_ld_first}"
    for _lib in "${VENV}"/lib/libur_* "${VENV}"/lib/libsycl.so* "${VENV}"/lib/libumf* "${VENV}"/lib/libtcm*; do
      [[ -e "${_lib}" ]] && ln -sf "${_lib}" "${_ld_first}/"
    done
    touch "${_ld_first}/.complete"
  fi
  export LD_LIBRARY_PATH="${_ld_first}:${LD_LIBRARY_PATH:-}"
fi
export VIRTUAL_ENV="${VENV}"
export PATH="${VENV}/bin:/opt/pbs/bin:${PATH}"
hash -r
[[ "$(command -v python)" == "${VENV}/bin/python" ]] || { echo "FATAL: venv python mismatch: $(command -v python) != ${VENV}/bin/python" >&2; exit 93; }
python3 -c "import torch_remat, grain; print('CPT venv ok:', grain.__version__)" || { echo "FATAL: CPT venv missing deps" >&2; exit 1; }

PPN="${CPT_PPN:-8}"  # CPT_PPN, not PPN/NGPU_PER_HOST: see header "Ranks"
NGPUS_ACTIVE=$(( NHOSTS_TRAIN * PPN ))
NNODES="$NHOSTS_TRAIN"
LBS=2; GAS=1; SEQ_LEN=8192; TP=1; PP=1; CP=1
GBS=$(( NGPUS_ACTIVE * LBS * GAS / (TP * PP * CP) ))
TRAIN_TOKENS=100000000000
TRAINING_STEPS=$(( TRAIN_TOKENS / (GBS * SEQ_LEN) ))
CKPT_INTERVAL=200
CKPT_KEEP_LATEST_K=0
CKPT_DIR="${CKPT_DIR:-checkpoints/agpt-2b-cpt-olmo25-dolmino75-n${NNODES}-gbs${GBS}}"

extra_args=()
[[ -n "${EXTRA_ARGS:-}" ]] && read -ra extra_args <<< "${EXTRA_ARGS}"

# Resolve olmo25 list; detect Sunspot blocker (flare not mounted) and fallback to fineweb_edu_local gentle anneal.
DFL_OLMO25="torchtitan/experiments/ezpz/data-lists/aurora/olmo25-dolmino75.txt"
DFL_FIRST_BIN=""
if [[ -f "${DFL_OLMO25}" ]]; then
  DFL_FIRST_BIN=$(awk 'NF>=2{print $2; exit}' "${DFL_OLMO25}" 2>/dev/null || true)
fi
if [[ -n "${DFL_FIRST_BIN}" && -f "${DFL_FIRST_BIN}" ]]; then
  DATASET="blendcorpus"
  DATASET_PATH="${DFL_OLMO25}"
  echo "[cpt-2575] using olmo25-dolmino75 blend: ${DFL_OLMO25} (first bin exists: ${DFL_FIRST_BIN})"
else
  DATASET="fineweb_edu_local"
  DATASET_PATH=""
  echo "[cpt-2575] BLOCKER: ${DFL_FIRST_BIN:-<no bin>} not on Sunspot (/flare not mounted); falling back to gentle-LR anneal on fineweb_edu_local (Grain TEGU parquet, 16 shards verified)"
  echo "[cpt-2575] To run true 25/75 blend, qsub on Aurora: qsub -A AuroraGPT -q prod -l filesystems=flare:home -l select=5 -v NHOSTS_TRAIN=4 $0"
fi

# Build dataset flags
if [[ "${DATASET}" == "blendcorpus" ]]; then
  DATASET_FLAGS=(--dataloader.dataset=blendcorpus --dataloader.dataset-path="${DATASET_PATH}")
else
  DATASET_FLAGS=(--dataloader.dataset=fineweb_edu_local)
fi

ezpz launch --nproc "${NGPUS_ACTIVE}" --nproc_per_node "${PPN}" --auto-retry --spare-nodes auto --timeout 1800 -- \
  python3 -m torchtitan.experiments.ezpz.train --module=ezpz.agpt --config=agpt_2b_mds_mix_edu \
  --checkpoint.interval="${CKPT_INTERVAL}" \
  --checkpoint.keep-latest-k="${CKPT_KEEP_LATEST_K}" \
  --checkpoint.folder="${CKPT_DIR}" \
  "${DATASET_FLAGS[@]}" \
  --validator.enable --validator.freq=100 --validator.steps=10 \
  --training.steps="${TRAINING_STEPS}" \
  "${extra_args[@]}" \
  "$@"
