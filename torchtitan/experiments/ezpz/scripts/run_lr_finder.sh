#!/bin/bash --login
# LR Finder sweep for agpt models across optimizers.
# Runs LR finder for each (model, optimizer) combination.
#
# Usage (inside a PBS allocation):
#   bash torchtitan/experiments/ezpz/scripts/run_lr_finder.sh
#
# Environment variables:
#   LRF_MODELS      — space-separated model flavors (default: "2b 20b")
#   LRF_OPTIMIZERS  — space-separated optimizers (default: "adamw muon sophiag")
#   LRF_STEPS       — total training steps for fraction calc (default: 1000)
#   LRF_FRACTION    — fraction of steps to sweep (default: 0.1)
#   LRF_INIT_LR     — starting LR (default: 1e-6)
#   LRF_MAX_LR      — max LR (default: 1.0)
#   LRF_HF_ASSETS_PATH — optional compute-visible tokenizer/assets directory
#   LRF_MODE        — custom (legacy defaults), coarse, or fine. Coarse uses a
#                     broad default window. Fine requires explicit INIT/MAX
#                     bounds obtained from a successful coarse run. Invoke the
#                     script again for fine mode: each stage then starts a new
#                     trainer process and therefore a fresh model/optimizer.
#   LRF_TIMEOUT     — per-run timeout in seconds (default: 1800)
#   LRF_DFL_NAME    — data list basename (default "books"). MUST match the
#                     config's tokenizer: books.txt is Llama2-tokenized on
#                     Aurora, so gemma configs need olmo-mix-1124.
#   LRF_SEQ_LEN     — sequence length (default 8192). GBS counts SEQUENCES, so
#                     this scales tokens/step and wall clock. Use the length the
#                     target model was measured at (30B: 4096).
#   LRF_CONFIG      — exact config flavor, overriding "agpt_<model>". Needed
#                     whenever the flavor is not just the size (e.g.
#                     agpt_30b_olmo2tok).
#   LRF_AC          — activation-checkpoint mode (e.g. "full"). Appends the
#                     tyro positional subcommand. Required at 30B/80B.
#   LRF_NO_COMPILE  — set to 1 to pass --compile.no-enable.
#   LRF_LBS         — local batch size per device (default: 1). At production
#                     N + LBS to measure the optimal LR at the actual GBS the
#                     production chain will run at (e.g. LBS=2 for 2b 256N
#                     gives GBS=6144). Converted to
#                     --training.num-tokens-per-microbatch-per-dp-rank
#                     = LRF_LBS * LRF_SEQ_LEN.
#   LRF_VENV_DIR    — venv sourced in place. On Aurora it defaults to the
#                     torch 2.16 venv xpu-torch216-sync-5a7a622f16 (HEAD needs
#                     torch >= 2.16; the checkout .venv is older).
#   LRF_ACTIVE_NODES — training nodes within a larger PBS allocation; remaining
#                     nodes are available to ezpz --spare-nodes auto.
#   LRF_EXPECTED_SHA  — fail unless the checkout is at this exact source SHA.
#   LRF_CHECKPOINT_ENABLE — set to 0 to run with --checkpoint.no-enable, so the
#     sweep writes no checkpoints at all (default 1 = enabled, resumable).
#     Use 0 for LR sweeps: they are short and have nothing worth resuming, and
#     at 20B the default interval wrote ~2 TB before dying on quota.
#   LRF_CHECKPOINT_INTERVAL — steps between checkpoint saves when enabled (default 5).

set -o pipefail

# ---------------------------------------------------------------------------
# Environment setup. HEAD needs torch >= 2.16 (journal 2026-11-16): on Aurora
# the default is the shared xpu-torch216-sync venv, sourced in place (see
# LRF_VENV_DIR below). Elsewhere the checkout .venv is yeeted unless
# LRF_VENV_DIR / LRF_VENV_SRC name another runtime.
#
# When this script is invoked via `qsub -- /bin/bash -c 'bash <this>'`,
# the inner bash is NOT a login shell, so module/MODULEPATH/lmod aren't
# initialized. Source Aurora's Cray PE init (which defines `module` AND
# populates MODULEPATH from /etc/cray-pe.d/cray-pe-configuration.sh).
# `/etc/bash.bashrc.local` is what `#!/bin/bash --login` gets via
# /etc/bash.bashrc -> /etc/bash.bashrc.local.
# ---------------------------------------------------------------------------
if ! command -v module >/dev/null 2>&1 || [[ -z "${MODULEPATH:-}" ]]; then
    if [[ -r /etc/bash.bashrc.local ]]; then
        source /etc/bash.bashrc.local
    elif [[ -r /usr/share/lmod/lmod/init/bash ]]; then
        source /usr/share/lmod/lmod/init/bash
    fi
fi
if [[ "${LRF_SKIP_MODULE_LOAD:-0}" != "1" ]]; then
    module load "${LRF_ONEAPI_MODULE:-oneapi/release/2025.3.1}" hdf5 pti-gpu
fi
# /opt/pbs/bin must be on PATH so `sh.qstat` works inside `ezpz launch`
# (ezpz.pbs.get_pbs_jobid_of_active_job calls `from sh import qstat`).
# bash --login on login node has it via /etc/profile; this re-export
# ensures it propagates through mpiexec --envall to compute nodes too.
export PATH="/opt/pbs/bin:${PATH}"
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export CCL_PROCESS_LAUNCHER=pmix
# This workload owns its collective policy. Matched 4-node / 48-rank controls
# on both Aurora and Sunspot found asynchronous oneCCL about 6x slower while
# both modes remained finite, so default this application to synchronous ops.
# Callers can still opt into a controlled async experiment with CCL_OP_SYNC=0.
export CCL_OP_SYNC="${CCL_OP_SYNC:-1}"
export CCL_ATL_SYNC_COLL="${CCL_ATL_SYNC_COLL:-1}"
export CCL_SYCL_KERNEL_SYNC="${CCL_SYCL_KERNEL_SYNC:-0}"
export CCL_KVS_MODE="${CCL_KVS_MODE:-pmi}"
echo "lr-finder: CCL_OP_SYNC=${CCL_OP_SYNC}"
export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
export TORCH_CPP_LOG_LEVEL=ERROR
export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"
export ftp_proxy="${ftp_proxy:-http://proxy.alcf.anl.gov:3128}"
export no_proxy="${no_proxy:-localhost,127.0.0.1,*.alcf.anl.gov,*.aurora.alcf.anl.gov}"

# Must cd into the repo BEFORE ezpz_setup_job (and before sourcing .venv).
# Reasons:
#   1. PBS spawns scripts in $HOME, so `source .venv/bin/activate` (relative)
#      would pick up $HOME/.venv if present, with incompatible torch.
#   2. ezpz_setup_job's `WORKING_DIR=$(pwd)` runs at script start. Calling
#      ezpz_setup_job before this cd captures WORKING_DIR=$HOME, then its
#      "WORKING_DIR doesn't match PBS_O_WORKDIR" branch OVERWRITES
#      PBS_O_WORKDIR with $HOME — defeating any subsequent cd.
cd "${PBS_O_WORKDIR:-$(pwd)}"

set +u
source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_job
set -u

# LRF_VENV_SRC names a venv tarball OUTSIDE this repo to broadcast instead of
# the local .venv (an ezpz entrypoint must sit in a .venv beside it). It was
# built for the retired next-eval queue's TEST bkc image. The repo still
# supplies the CODE; only the runtime comes from elsewhere.
LRF_VENV_SRC="${LRF_VENV_SRC:-}"
LRF_VENV_DIR="${LRF_VENV_DIR:-}"
LRF_RUNTIME_VENV=""
# Aurora default: the torch 2.16 venv the upstream-sync smokes run
# (scripts/sync_smoke_aurora.sh). It needs its UR/SYCL libs ahead of the
# system oneAPI module, hence LRF_PREPEND_VENV_LIB=1.
if [[ -z "${LRF_VENV_DIR}" && -z "${LRF_VENV_SRC}" && "$(ezpz_get_machine_name)" == aurora ]]; then
    LRF_VENV_DIR=/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16
    LRF_PREPEND_VENV_LIB="${LRF_PREPEND_VENV_LIB:-1}"
fi

if [[ -n "${LRF_VENV_DIR}" ]]; then
    if [[ ! -x "${LRF_VENV_DIR}/bin/ezpz" ]]; then
        echo "lr-finder FATAL: no ezpz entrypoint in LRF_VENV_DIR=${LRF_VENV_DIR}" >&2
        exit 2
    fi
    # A shared-filesystem venv (Aurora xpu-torch216-sync, Sunspot
    # xpu-torch214) needs no node-local broadcast.
    source "${LRF_VENV_DIR}/bin/activate"
elif [[ -n "${LRF_VENV_SRC}" ]]; then
    if [[ ! -f "${LRF_VENV_SRC}" ]]; then
        echo "lr-finder FATAL: LRF_VENV_SRC not found: ${LRF_VENV_SRC}" >&2
        exit 2
    fi
    # Activate the venv that SHIPS the tarball, not the local one -- the local
    # one is exactly what would die on a mismatched image. `ezpz` is a venv
    # entrypoint (.venv/bin/ezpz), NOT something ezpz-utils defines, so some
    # venv must be active here or this is `ezpz: command not found`.
    LRF_VENV_HOME="$(dirname "${LRF_VENV_SRC}")/.venv"
    if [[ ! -x "${LRF_VENV_HOME}/bin/ezpz" ]]; then
        echo "lr-finder FATAL: no ezpz entrypoint beside LRF_VENV_SRC " \
             "(looked for ${LRF_VENV_HOME}/bin/ezpz)" >&2
        exit 2
    fi
    source "${LRF_VENV_HOME}/bin/activate"
    log_message INFO "lr-finder: yeet-env via external tarball (${LRF_VENV_SRC})"
    ezpz yeet-env --src "${LRF_VENV_SRC}"
    # ezpz preserves the archive's environment basename: .venv.foo.tar.gz
    # stages to /tmp/.venv.foo, not /tmp/.venv.
    _venv_archive="$(basename "${LRF_VENV_SRC}")"
    LRF_RUNTIME_VENV="/tmp/${_venv_archive%.tar.gz}"
    deactivate
elif [[ -f .venv.tar.gz ]]; then
    source .venv/bin/activate
    log_message INFO "lr-finder: yeet-env via tarball (.venv.tar.gz)"
    ezpz yeet-env --src .venv.tar.gz
    deactivate
else
    source .venv/bin/activate
    log_message INFO "lr-finder: yeet-env via per-file rsync (.venv.tar.gz not present)"
    ezpz yeet-env
    deactivate
fi
if [[ -z "${LRF_VENV_DIR}" ]]; then
    source "${LRF_RUNTIME_VENV:-/tmp/.venv}/bin/activate"
fi
if [[ -n "${LRF_EXPECTED_SHA:-}" ]]; then
    _actual_sha="$(git rev-parse HEAD)"
    if [[ "${_actual_sha}" != "${LRF_EXPECTED_SHA}" ]]; then
        echo "lr-finder FATAL: expected SHA ${LRF_EXPECTED_SHA}, found ${_actual_sha}" >&2
        exit 2
    fi
fi
# A torch wheel newer than the loaded oneAPI module bundles a newer Unified
# Runtime loader; without it first, `import torch` dies with
# "libsycl.so.9: undefined symbol: urGraphGetIdExp". Link only the
# UR/SYCL/UMF/TCM set (same as sync_smoke_alcf.sh): the whole venv lib/ would
# also shadow the system MPI/libfabric and break PMIx. Sunspot's xpu-torch214
# environment does not require it.
if [[ "${LRF_PREPEND_VENV_LIB:-0}" == "1" ]]; then
    _ld_first="${PBS_O_WORKDIR:-$(pwd)}/.cache/xpu-ld-first/$(basename "${VIRTUAL_ENV}")"
    if [[ ! -e "${_ld_first}/.complete" ]]; then
        mkdir -p "${_ld_first}"
        for _lib in "${VIRTUAL_ENV}"/lib/libur_* "${VIRTUAL_ENV}"/lib/libsycl.so* \
                    "${VIRTUAL_ENV}"/lib/libumf* "${VIRTUAL_ENV}"/lib/libtcm*; do
            [[ -e "${_lib}" ]] && ln -sf "${_lib}" "${_ld_first}/"
        done
        touch "${_ld_first}/.complete"
    fi
    export LD_LIBRARY_PATH="${_ld_first}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# The external venv may be old even when its Python and torch are usable. HEAD
# imports SpmdType, introduced after spmd-types 0.2.1; check the exact runtime
# that was broadcast before spending an allocation. Importing an unrelated
# torch symbol is not a sufficient compatibility preflight.
python3 - <<'PY' || {
import importlib.metadata as metadata
import os

import grain
import torch
from spmd_types import SpmdType
from torchtitan.distributed.fsdp import DataParallelMeshDims

# Pins from requirements.txt at HEAD.
expected = {"spmd-types": "0.3.1", "grain": "0.2.18"}
for package, wanted in expected.items():
    actual = metadata.version(package)
    if actual != wanted:
        raise RuntimeError(f"expected {package} {wanted}, found {actual}")
if "+xpu" not in torch.__version__:
    raise RuntimeError(f"expected an XPU torch build, found torch {torch.__version__}")
if os.environ.get("LRF_REJECT_IMPI_RT") == "1":
    try:
        metadata.version("impi-rt")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError("impi-rt must be absent for Aurora's site MPICH/PMIx stack")

import inspect
import torch.distributed.fsdp._fully_shard._fsdp_param as fsdp_param

if "_resolve_spmd_types_for_storage" not in inspect.getsource(fsdp_param):
    raise RuntimeError("torch lacks the #181519 FSDP spmd-types consumer")
print(
    "lr-finder runtime preflight: "
    f"spmd-types={expected['spmd-types']}, grain={grain.__version__}, "
    f"torch={torch.__version__}, SpmdType={SpmdType.__name__}, "
    f"DataParallelMeshDims={DataParallelMeshDims.__name__}"
)
PY
    echo "lr-finder FATAL: broadcast venv is incompatible with repository HEAD" >&2
    exit 2
}

# The repo supplies the code even when the runtime came from elsewhere.
export PYTHONPATH="${PBS_O_WORKDIR:-$(pwd)}${PYTHONPATH:+:${PYTHONPATH}}"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# ezpz_setup_job initially reports every allocated rank. Allow an allocation to
# reserve whole nodes for --spare-nodes auto while keeping the training world
# size fixed. Without this, requesting extra PBS nodes also enlarges --nproc,
# leaving auto-retry with zero actual spares.
LRF_ACTIVE_NODES="${LRF_ACTIVE_NODES:-}"
if [[ -n "${LRF_ACTIVE_NODES}" ]]; then
    _allocated_nodes="${NHOSTS:-${SLURM_NNODES:-1}}"
    _ppn="${NGPU_PER_HOST:-12}"
    if (( LRF_ACTIVE_NODES < 1 || LRF_ACTIVE_NODES > _allocated_nodes )); then
        echo "lr-finder FATAL: LRF_ACTIVE_NODES=${LRF_ACTIVE_NODES} must be in [1, ${_allocated_nodes}]" >&2
        exit 2
    fi
    NGPUS=$(( LRF_ACTIVE_NODES * _ppn ))
fi
LRF_MODELS="${LRF_MODELS:-2b 20b}"
LRF_OPTIMIZERS="${LRF_OPTIMIZERS:-adamw muon sophiag}"
LRF_STEPS="${LRF_STEPS:-1000}"
LRF_MODE="${LRF_MODE:-custom}"
case "${LRF_MODE}" in
    coarse)
        LRF_FRACTION="${LRF_FRACTION:-0.10}"
        LRF_INIT_LR="${LRF_INIT_LR:-1e-8}"
        LRF_MAX_LR="${LRF_MAX_LR:-1e-1}"
        ;;
    fine)
        if [[ -z "${LRF_INIT_LR:-}" || -z "${LRF_MAX_LR:-}" ]]; then
            echo "lr-finder FATAL: fine mode requires caller-supplied LRF_INIT_LR and LRF_MAX_LR" >&2
            exit 2
        fi
        LRF_FRACTION="${LRF_FRACTION:-0.20}"
        ;;
    custom)
        LRF_FRACTION="${LRF_FRACTION:-0.1}"
        LRF_INIT_LR="${LRF_INIT_LR:-1e-6}"
        LRF_MAX_LR="${LRF_MAX_LR:-1.0}"
        ;;
    *)
        echo "lr-finder FATAL: LRF_MODE must be custom, coarse, or fine (got ${LRF_MODE})" >&2
        exit 2
        ;;
esac
LRF_TIMEOUT="${LRF_TIMEOUT:-1800}"
LRF_CHECKPOINT_INTERVAL="${LRF_CHECKPOINT_INTERVAL:-5}"
# Set LRF_CHECKPOINT_ENABLE=0 for a bounded, non-resumable sweep (no checkpoint
# writes at all). This is the right mode for LR finders on disk-constrained
# filesystems: a 100-step sweep has nothing worth resuming, and the default
# interval of 5 steps wrote TBs of optimizer state for 20B. The sweep is then
# not resumable; if it dies, rerun it.
LRF_CHECKPOINT_ENABLE="${LRF_CHECKPOINT_ENABLE:-1}"
LRF_LBS="${LRF_LBS:-1}"
# Sequence length. Was hardcoded to 8192 in the launch below, which is wrong
# for any model whose measurements are at another length: every 30B datapoint
# (exp05 tuning, exp06 scaling, exp07 tokenizer/LBS, exp08's convergence run)
# is at seq=4096, and GBS counts SEQUENCES -- so 8192 would double tokens/step
# and the wall clock for no calibration benefit.
LRF_SEQ_LEN="${LRF_SEQ_LEN:-8192}"
# TorchTitan sync #80 replaced sequence-count batch flags with token-count
# flags. Preserve the historical LRF_LBS/LRF_GBS interface for submit scripts,
# but derive the only CLI spellings accepted by current HEAD.
LRF_TOKENS_PER_MICROBATCH=$(( LRF_LBS * LRF_SEQ_LEN ))
LRF_TOKENS_PER_TRAIN_STEP=""
if [[ -n "${LRF_GBS:-}" ]]; then
    LRF_TOKENS_PER_TRAIN_STEP=$(( LRF_GBS * LRF_SEQ_LEN ))
fi
# Optional HSDP shape. Full SPMD initialization shards parameters on the DP
# storage mesh before FSDP. Large arbitrary world sizes (24 in smoke, 768 in
# the sweep) do not divide every fused parameter dimension; use a small shard
# degree that divides the model geometry and replicate across the remainder.
LRF_DP_SHARD="${LRF_DP_SHARD:-}"
LRF_DP_REPLICATE="${LRF_DP_REPLICATE:-}"
if [[ -n "${LRF_DP_SHARD}" && -z "${LRF_DP_REPLICATE}" ]]; then
    if (( NGPUS % LRF_DP_SHARD != 0 )); then
        echo "lr-finder FATAL: NGPUS=${NGPUS} is not divisible by LRF_DP_SHARD=${LRF_DP_SHARD}" >&2
        exit 2
    fi
    LRF_DP_REPLICATE=$(( NGPUS / LRF_DP_SHARD ))
fi
# Config flavor override. The default composes "agpt_${model}", which is right
# for 2b/20b/80b but picks the WRONG 30B: agpt_30b is the gemma-256k-vocab
# 28.1B variant, while every 30B measurement and the converged chain use
# agpt_30b_olmo2tok (26.2B, olmo2 vocab). Set this to name the flavor exactly.
LRF_CONFIG="${LRF_CONFIG:-}"
# Activation checkpointing. `full` appends the tyro positional subcommand
# activation-checkpoint:full, which MUST be the last argv token. At 30B this
# is load-bearing: exp05 found `none` OOMs and `selective` errors at this size.
LRF_AC="${LRF_AC:-}"
# Set to 1 to pass --compile.no-enable. The 80B path forces this (its compile
# is broken); 30B trains compiled and should stay compiled.
LRF_NO_COMPILE="${LRF_NO_COMPILE:-}"
# Target global batch for the sweep. The optimal LR is batch-size
# dependent, so to calibrate a production run you must sweep at THAT run's
# GBS. Empty (default) = whatever world_size*LBS/TP gives. Set e.g.
# LRF_GBS=6144 to add --training.num-tokens-per-train-step
# (= LRF_GBS * LRF_SEQ_LEN) and let the trainer derive GAS to hit it
# (GBS = dp_degree * LBS * GAS). For 80B at TP=4 the
# small-batch default (192) is ~32x below the 6144 production target and
# does NOT generalize -- always set LRF_GBS for an 80B production calibration.
LRF_GBS="${LRF_GBS:-}"
# Shared blendcorpus index-cache dir (see cache_args below). Prewarm it at
# the SAME GBS + LRF_STEPS so the hash matches and every optimizer loads
# warm. Empty = default .cache/blendcorpus (cold-build race on optimizer 1).
LRF_DATA_CACHE_PATH="${LRF_DATA_CACHE_PATH:-}"

read -ra MODELS <<< "${LRF_MODELS}"
read -ra OPTIMIZERS <<< "${LRF_OPTIMIZERS}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
NUM_NODES="${NHOSTS:-${SLURM_NNODES:-1}}"
# Include the PBS jobid so concurrent finder jobs (e.g. a GBS-trend sweep
# submitted in the same second) get DISTINCT per-run dirs. date alone is
# second-resolution and collides on simultaneous submits.
_JOBTAG="${PBS_JOBID%%.*}"
LRF_RUN_ID="${LRF_RUN_ID:-${TIMESTAMP}${_JOBTAG:+_${_JOBTAG}}}"
OUTDIR="outputs/lr_finder/${LRF_RUN_ID}"
mkdir -p "${OUTDIR}"
# The trainer writes the CSV/plot/npz under <dump_folder>/lr_finder/
# ezpz.agpt/<flavor>/<optimizer>/ -- a path keyed by model+optimizer, NOT
# by GBS. Concurrent same-(model,optimizer) jobs at different GBS therefore
# clobber each other's CSV. Set LRF_DUMP_FOLDER per job (default ./outputs)
# so a trend sweep isolates each GBS's outputs.
# Stage-specific defaults prevent a fine pass from appending to the coarse
# CSV. Explicit submitter paths remain authoritative.
LRF_DUMP_FOLDER="${LRF_DUMP_FOLDER:-outputs/lr_finder_${LRF_MODE}_${LRF_RUN_ID}}"

# Data list. The default is books.txt for historical reasons, but on Aurora
# that points at dolma/data_v1.7_Llama2Tokenizer -- LLAMA-2 token ids. Sweeping
# a GEMMA-vocab config (every agpt_* except the *_llama3tok / *_olmo2tok
# variants) against it calibrates the LR on the wrong vocabulary, and the
# resulting number does not transfer -- which is the exact failure this whole
# production-batch exercise exists to avoid. It fails SILENTLY: ids below the
# embedding size index fine and the loss curve looks plausible.
#
# Set LRF_DFL_NAME to match the config's tokenizer:
#   gemma configs (agpt_2b/20b/30b/80b)  -> olmo-mix-1124 (data_fused_gemma_eod)
#   *_llama3tok / *_olmo2tok             -> a list tokenized to match
#
# LRF_USE_CONFIG_DATALOADER=1 leaves the config's own dataloader alone, for
# configs that carry a complete one. That is the only workable route for an
# OLMo-2-vocab model on Aurora right now: EVERY blendcorpus list here is
# gemma- or Llama-2-tokenized, so the "list tokenized to match" named above
# does not exist for *_olmo2tok. The *_smoke configs read precached olmo-mix
# parquet through Grain and tokenize inline with OLMo-2 instead, which is what
# makes the geometry calibratable at all. Without this switch the hardcoded
# --dataloader.dataset below would override that and feed gemma ids to a
# 100,352 embedding -- silently, with a plausible curve, which is the whole
# failure this block warns about.
LRF_USE_CONFIG_DATALOADER="${LRF_USE_CONFIG_DATALOADER:-0}"

LRF_DFL_NAME="${LRF_DFL_NAME:-books}"
DATASET_PATH="torchtitan/experiments/ezpz/data-lists/$(ezpz_get_machine_name)/${LRF_DFL_NAME}.txt"
if [[ "${LRF_USE_CONFIG_DATALOADER}" != "1" ]] && [[ ! -f "$DATASET_PATH" ]]; then
    echo "lr-finder FATAL: data list not found: $DATASET_PATH" >&2
    exit 2
fi

# ---------------------------------------------------------------------------
# Kill stale processes
# ---------------------------------------------------------------------------
echo "--- Cleaning up cache ---"
# Never kill every torchtitan process owned by the user: other allocations may
# be training concurrently. Scheduler teardown owns stale rank cleanup.
rm -rf .cache/blendcorpus/*.npy 2>/dev/null || true
echo ""

# ---------------------------------------------------------------------------
# Job metadata
# ---------------------------------------------------------------------------
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
RUN_DATE="$(date -Iseconds)"
MACHINE_NAME="$(ezpz_get_machine_name 2>/dev/null || hostname -s)"
JOB_ID="${PBS_JOBID:-${SLURM_JOB_ID:-${COBALT_JOBID:-local}}}"
DEVICES_PER_NODE=$(( NGPUS / NUM_NODES ))
FINDER_STEPS=$(python3 -c "print(max(1, int(${LRF_STEPS} * ${LRF_FRACTION})))")

echo "============================================================"
echo " LR Finder Sweep — ${TIMESTAMP}"
echo " devices=${NGPUS}  nodes=${NUM_NODES}"
echo " models: ${LRF_MODELS}"
echo " optimizers: ${LRF_OPTIMIZERS}"
echo " mode: ${LRF_MODE} (fresh trainer process per model/optimizer)"
echo " LR range: ${LRF_INIT_LR} → ${LRF_MAX_LR}"
echo " finder steps: ${FINDER_STEPS} (${LRF_FRACTION} × ${LRF_STEPS})"
echo "============================================================"
echo ""

declare -a R_MODEL R_OPT R_STATUS R_WALL R_MIN_LOSS R_LR_AT_MIN
RUN_IDX=0

for model in "${MODELS[@]}"; do
    config="${LRF_CONFIG:-agpt_${model}}"
    # Per-model parallelism + stability flags.
    #
    # For 80B the validated stable corner is TP=4 / LBS=1 / compile OFF /
    # AC=full / pure FSDP (see docs/production/agpt/80b/README.md). TP=2
    # here would put dp_degree at 62*12/2 = 372 -- past the ~186 NaN
    # ceiling -- so every 80B sweep would NaN from the dp-degree trigger
    # rather than from the LR being swept, making the curve meaningless.
    # TP=4 keeps dp_degree=186 (safe) so the sweep actually measures the
    # LR cliff. Override the TP via LRF_TP if probing a different corner.
    tp_args=()
    ac_subcommand=()
    # Generic AC / compile knobs, applied to ANY model. These run BEFORE the
    # 80B block so that block can still override them wholesale.
    if [[ -n "${LRF_AC}" ]]; then
        ac_subcommand=("activation-checkpoint:${LRF_AC}")
    fi
    if [[ -n "${LRF_NO_COMPILE}" ]]; then
        tp_args+=(--compile.no-enable)
    fi
    if [[ "${model}" == "80b" || "${model}" == "80B" ]]; then
        tp_args=(
            --parallelism.tensor_parallel_degree "${LRF_TP:-4}"
            --parallelism.expert_parallel_degree 1
            --parallelism.data_parallel_replicate_degree 1
            --parallelism.data_parallel_shard_degree -1
            --compile.no-enable
        )
        # activation-checkpoint is a positional tyro subcommand and must
        # be the LAST argv token (after every --flag and "$@").
        ac_subcommand=("activation-checkpoint:full")
    elif [[ -n "${LRF_DP_SHARD}" ]]; then
        tp_args+=(
            --parallelism.data_parallel_replicate_degree "${LRF_DP_REPLICATE}"
            --parallelism.data_parallel_shard_degree "${LRF_DP_SHARD}"
        )
    fi

    # Optional target global batch. Current TorchTitan counts token slots:
    # num_tokens_per_train_step = GBS(sequences) * sequence length. Empty means
    # the config derives the train-step total from world size and microbatch.
    gbs_args=()
    if [[ -n "${LRF_TOKENS_PER_TRAIN_STEP}" ]]; then
        gbs_args=(--training.num-tokens-per-train-step "${LRF_TOKENS_PER_TRAIN_STEP}")
    fi

    asset_args=()
    if [[ -n "${LRF_HF_ASSETS_PATH:-}" ]]; then
        asset_args=(--hf-assets-path "${LRF_HF_ASSETS_PATH}")
    fi

    # Optional shared index-cache dir. The blendcorpus index cold-builds
    # on the FIRST optimizer of a sweep and (at TP>1) races the
    # build-then-load; the finder has no auto-retry, so a cold first
    # optimizer crashes (this is what killed adamw/muon in the GBS=192
    # run). Point all jobs at one LRF_DATA_CACHE_PATH that a small prewarm
    # built, so every optimizer loads warm. Empty = default .cache/blendcorpus.
    cache_args=()
    if [[ -n "${LRF_DATA_CACHE_PATH}" ]]; then
        cache_args=(--dataloader.data-cache-path "${LRF_DATA_CACHE_PATH}")
    fi

    # Empty when the config owns its dataloader (see LRF_USE_CONFIG_DATALOADER
    # above); otherwise the historical blendcorpus override.
    dataloader_args=()
    if [[ "${LRF_USE_CONFIG_DATALOADER}" != "1" ]]; then
        dataloader_args=(
            --dataloader.dataset blendcorpus
            --dataloader.dataset_path "${DATASET_PATH}"
        )
    fi

    for opt in "${OPTIMIZERS[@]}"; do
        label="${model}_${opt}"
        logfile="${OUTDIR}/${label}.log"

        echo "--- [${label}] LR finder (config=${config} optimizer=${opt}) ---"
        echo "    started @ $(date +%Y%m%d-%H%M%S)"
        echo "    logfile: ${logfile}"
        echo ""

        R_MODEL[$RUN_IDX]="${model}"
        R_OPT[$RUN_IDX]="${opt}"

        start_seconds=$SECONDS
        checkpoint_args=(
            --checkpoint.enable
            --checkpoint.folder "checkpoints/lr_finder_${label}"
            --checkpoint.interval "${LRF_CHECKPOINT_INTERVAL}"
            --checkpoint.no-last-save-model-only
            --checkpoint.async-mode disabled
        )
        if [[ "${LRF_CHECKPOINT_ENABLE}" == "0" ]]; then
            checkpoint_args=(--checkpoint.no-enable)
        fi

        # Use `ezpz launch --auto-retry` (the same path the production
        # submit scripts use, e.g. submit_agpt_2b_autoretry.sh) rather than
        # a bare launch. This gives the finder the retry-on-crash loop for
        # free, which self-heals the blendcorpus cold-cache build-then-load
        # race: at TP>1 the first attempt cold-builds the index on rank 0
        # while other ranks race to np.load it mid-write (EOFError / "mmap
        # length is greater than file size" / DistNetworkError); auto-retry
        # re-runs, and attempt 2 loads the now-written index warm (exactly
        # how the GBS=5952 production run recovered). `--spare-nodes auto`
        # carves spares from any nodes beyond what the sweep uses; the venv
        # is already yeeted to the whole nodefile above so a swapped spare
        # is a filesystem no-op. (Prewarming single-rank still avoids the
        # race up front; this is the in-band safety net + bad-node failover.)
        # Proper fix = a rank-0-build barrier in blendcorpus, tracked
        # separately.
        lrf_mfr=()
        [[ -n "${LRF_MAX_FAILOVER_RETRIES:-}" ]] && \
            lrf_mfr=(--max-failover-retries "${LRF_MAX_FAILOVER_RETRIES}")
        timeout "${LRF_TIMEOUT}" \
            stdbuf -oL -eL \
            env NGPU="${NGPUS}" PYTHONUNBUFFERED=1 \
            ezpz launch \
            --nproc "${NGPUS}" \
            --nproc_per_node "${NGPU_PER_HOST:-12}" \
            --auto-retry \
            --spare-nodes auto \
            --timeout "${LRF_IDLE_TIMEOUT:-1800}" \
            "${lrf_mfr[@]}" \
            -- \
            python3 -m torchtitan.experiments.ezpz.train \
            --module ezpz.agpt \
            --config "${config}" \
            "${asset_args[@]}" \
            --job.dump-folder "${LRF_DUMP_FOLDER}" \
            --optimizer "${opt}" \
            --training.steps "${LRF_STEPS}" \
            --training.num-tokens-per-microbatch-per-dp-rank "${LRF_TOKENS_PER_MICROBATCH}" \
            "${gbs_args[@]}" \
            --training.max-context-length "${LRF_SEQ_LEN}" \
            --metrics.log_freq 1 \
            "${dataloader_args[@]}" \
            "${cache_args[@]}" \
            --lr_finder.enable \
            --lr_finder.init_lr "${LRF_INIT_LR}" \
            --lr_finder.max_lr "${LRF_MAX_LR}" \
            --lr_finder.fraction "${LRF_FRACTION}" \
            "${tp_args[@]}" \
            "$@" \
            "${checkpoint_args[@]}" \
            "${ac_subcommand[@]}" \
            >"${logfile}" 2>&1
        exit_code=$?

        # Kill any leftover processes
        pkill -u "${USER}" -f "torchtitan.experiments.ezpz.train" 2>/dev/null || true
        sleep 2

        elapsed=$(( SECONDS - start_seconds ))
        R_WALL[$RUN_IDX]="${elapsed}"

        # Determine status
        if ((exit_code == 124)); then
            R_STATUS[$RUN_IDX]="TIMEOUT"
        elif grep -q 'OUT_OF_RESOURCES\|out of memory\|OOM' "${logfile}"; then
            R_STATUS[$RUN_IDX]="OOM"
        elif ((exit_code != 0)); then
            R_STATUS[$RUN_IDX]="FAIL(rc=${exit_code})"
        elif grep -q 'LR Finder complete' "${logfile}"; then
            R_STATUS[$RUN_IDX]="OK"
        elif grep -q 'Traceback\|Error\|Exception\|Fatal Python error\|terminate called\|died from signal\|ur_die:' "${logfile}"; then
            R_STATUS[$RUN_IDX]="CRASH"
        else
            R_STATUS[$RUN_IDX]="UNKNOWN"
        fi

        # Parse min loss and LR from finder output
        min_line="$(grep 'Min loss @' "${logfile}" 2>/dev/null | tail -1 || true)"
        if [[ -n "${min_line}" ]]; then
            R_LR_AT_MIN[$RUN_IDX]="$(echo "${min_line}" | sed -n 's/.*lr=\([0-9.eE+-]*\).*/\1/p')"
            R_MIN_LOSS[$RUN_IDX]="$(echo "${min_line}" | sed -n 's/.*loss=\([0-9.]*\).*/\1/p')"
        else
            # Parse from CSV if available
            csv_dir="$(grep 'saved CSV to' "${logfile}" 2>/dev/null | sed -n 's/.*saved CSV to \(.*\)/\1/p' | head -1 || true)"
            if [[ -n "${csv_dir}" && -f "${csv_dir}" ]]; then
                # Find min loss row
                min_row="$(tail -n +2 "${csv_dir}" | sort -t, -k2 -n | head -1 || true)"
                R_LR_AT_MIN[$RUN_IDX]="$(echo "${min_row}" | cut -d, -f1)"
                R_MIN_LOSS[$RUN_IDX]="$(echo "${min_row}" | cut -d, -f2)"
            else
                R_LR_AT_MIN[$RUN_IDX]="N/A"
                R_MIN_LOSS[$RUN_IDX]="N/A"
            fi
        fi

        R_LR_AT_MIN[$RUN_IDX]="${R_LR_AT_MIN[$RUN_IDX]:-N/A}"
        R_MIN_LOSS[$RUN_IDX]="${R_MIN_LOSS[$RUN_IDX]:-N/A}"

        echo "    status=${R_STATUS[$RUN_IDX]}  wall=${elapsed}s  min_loss=${R_MIN_LOSS[$RUN_IDX]}  lr@min=${R_LR_AT_MIN[$RUN_IDX]}"
        echo ""

        RUN_IDX=$(( RUN_IDX + 1 ))
    done
done

NUM_RUNS="${RUN_IDX}"

# ---------------------------------------------------------------------------
# Generate report
# ---------------------------------------------------------------------------
REPORT="${OUTDIR}/report.md"

{
    echo "# LR Finder Report"
    echo ""

    _meta_keys=("Date" "Commit" "Machine" "Job ID" "Nodes" "Devices" "Finder Steps" "LR Range")
    _meta_vals=("${RUN_DATE}" "${GIT_COMMIT}" "${MACHINE_NAME}" "${JOB_ID}" "${NUM_NODES}" "${NGPUS}" "${FINDER_STEPS}" "${LRF_INIT_LR} → ${LRF_MAX_LR}")
    _vw=5
    for _v in "${_meta_vals[@]}"; do
        (( ${#_v} > _vw )) && _vw=${#_v}
    done

    printf "| %-12s | %-${_vw}s |\n" "Field" "Value"
    printf "|-%s-|-%s-|\n" "$(printf '%0.s-' $(seq 1 12))" "$(printf '%0.s-' $(seq 1 "${_vw}"))"
    for ((_j = 0; _j < ${#_meta_keys[@]}; _j++)); do
        printf "| %-12s | %-${_vw}s |\n" "${_meta_keys[$_j]}" "${_meta_vals[$_j]}"
    done
    echo ""

    echo "## Results"
    echo ""
    printf "| %-6s | %-10s | %10s | %12s | %10s | %-8s |\n" \
        "Model" "Optimizer" "Min Loss" "LR @ Min" "Wall (s)" "Status"
    _sep() { printf '%0.s-' $(seq 1 "$1"); }
    printf "|-%s-|-%s-|-%s-|-%s-|-%s-|-%s-|\n" \
        "$(_sep 6)" "$(_sep 10)" "$(_sep 10)" "$(_sep 12)" "$(_sep 10)" "$(_sep 8)"

    for ((i = 0; i < NUM_RUNS; i++)); do
        printf "| %-6s | %-10s | %10s | %12s | %10s | %-8s |\n" \
            "${R_MODEL[$i]}" \
            "${R_OPT[$i]}" \
            "${R_MIN_LOSS[$i]}" \
            "${R_LR_AT_MIN[$i]}" \
            "${R_WALL[$i]}" \
            "${R_STATUS[$i]}"
    done

    echo ""
    echo "Logs: \`${OUTDIR}/\`"
    echo ""
    echo "LR finder curves saved under \`${LRF_DUMP_FOLDER}/lr_finder/\`"
} >"${REPORT}"

echo "============================================================"
cat "${REPORT}"
echo "============================================================"
echo ""
echo "Report saved to: ${REPORT}"
echo "Logs saved to:   ${OUTDIR}/"

# A report is not success. Propagate any failed arm to PBS so a 12-second
# import crash cannot appear as Exit_status=0. Keep all arms in the report,
# then fail once at the end.
overall_exit=0
for ((i = 0; i < NUM_RUNS; i++)); do
    if [[ "${R_STATUS[$i]}" != "OK" ]]; then
        overall_exit=1
    fi
done
exit "${overall_exit}"
