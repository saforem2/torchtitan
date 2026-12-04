#!/bin/bash --login
#PBS -A AuroraGPT
#PBS -N agpt-20b-autoretry
#PBS -l walltime=12:00:00
#PBS -l filesystems=home:flare
#PBS -q prod
#PBS -j oe

# Disable core dumps. A crashing rank dumps its whole address space, so a
# failed 20B leg writes ~45 GB per dumping rank into $HOME -- two of them from
# the 2026-08-14 exit-127 crashes filled 90 GB of home quota before anyone
# noticed (14 cores / 98.9 GB total when found). The crashes we actually chase
# are diagnosed from the .o logs, not from cores.
ulimit -c 0
# select= overridden via qsub -l select=N (e.g. 522 = 512 train + 10 spare)

# Native-auto-retry variant of submit_agpt_20b_aurora_venv_failover.sh.
#
# Uses `ezpz launch --auto-retry` EXCLUSIVELY for bad-node failover (no
# scripts/failover_lib.sh). ezpz splits the PBS allocation into active +
# spare, runs the inner command, scrapes bad-node signatures on any
# non-zero exit (incl. watchdog 124 / walltime-racing 143), swaps a spare
# in-place, and retries until success / walltime / spare-exhaustion /
# stuck-pre-training / SIGINT. See submit_agpt_2b_autoretry.sh and
# docs/guides/bad-node-failover.md (current native path).
#
# Portable: PBS headers default to Aurora (AuroraGPT / prod /
# home:flare); the data list auto-selects by machine (olmo-mix-1124 on
# Aurora, books on Sunspot), so no body edit is needed to move between.
#
# Submit (Aurora):
#   qsub -l select=522 -l walltime=12:00:00 -v NHOSTS_TRAIN=512 \
#     torchtitan/experiments/ezpz/scripts/submit_agpt_20b_autoretry.sh
#
# Sunspot: override the #PBS directives at submit time (qsub flags beat #PBS):
#   qsub -A datascience -q workq -l filesystems=tegu:home \
#     -l select=14 -l walltime=12:00:00 -v NHOSTS_TRAIN=12 \
#     torchtitan/experiments/ezpz/scripts/submit_agpt_20b_autoretry.sh
#
# Required: NHOSTS_TRAIN env var (number of nodes to actually train on).
# Optional: MAX_FAILOVER_RETRIES (default unbounded), IDLE_TIMEOUT (3600),
#           DATASET (blendcorpus | <hf-org>/<repo>), INITIAL_LOAD (fork from
#           an explicit DCP step-N dir), EXTRA_ARGS, and the training vars
#           (LBS, GAS, OPTIMIZER, LR, DECAY_RATIO, CKPT_DIR, DFL_NAME, ...).
#
# PRODUCTION does not run this script. The live 20B chains are seats 0, 1 and
# 5 of submit/aurora/umbrella-20261130.pbs: pinned pre-sync worktrees
# (dc6c150 / 151f305) on frameworks/2026.1.0 with the legacy batch flags and
# BLENDCORPUS_RESUME_CONSUMED_SAMPLES. To run one alone, submit the umbrella
# with MULTI_ONLY=<seat> (see submit/README.md). The defaults below match
# those seats (agpt_20b_real, sophiag 2.28e-5, constant LR, LBS 2, validator
# on); GBS follows the node count (6144 at 256N; the 512N-lineage forks run
# GBS 12288 on 256N with LBS 2 and GAS 2).
#
# This script runs the CHECKOUT YOU SUBMIT FROM, with HEAD's flags (token-unit
# batch flags; --optim.lr-scheduler.*, upstream #5718 / 8e4990d8c6). On HEAD:
#   - post-sync ezpz needs torch >= 2.16 (journal 2026-11-16), so VENV_DIR
#     must be a torch >= 2.16 venv.
#   - 20B w13 rows (14336 = 2^11 * 7) do not divide a 12*N FSDP shard degree;
#     pure FSDP falls back to padded Shard(0) and OOMs at every rank count
#     (journal 2026-11-16, 17.5 GiB/rank). Pass
#     EXTRA_ARGS=--parallelism.data-parallel-replicate-degree=3 (shard degree
#     4*N, a power of two at 2^k nodes; Sunspot 12483922 trained this way).
#
# Checkpoint layout: a relative CKPT_DIR resolves under job.dump_folder
# (./outputs), so checkpoints/<name> lands in outputs/checkpoints/<name>, the
# tree the umbrella names with absolute paths. DATA_CACHE_PATH is CWD-relative.
#
# Resuming a pre-counter blendcorpus checkpoint: pass
# -v BLENDCORPUS_RESUME_CONSUMED_SAMPLES=<n>. It applies only when the loaded
# checkpoint stores consumed_samples=0; a stored counter wins
# (blendcorpus_builder.py load_state_dict).

if [[ -z "${NHOSTS_TRAIN:-}" ]]; then
    echo "ERROR: NHOSTS_TRAIN env var required (use qsub -v NHOSTS_TRAIN=N)"
    exit 1
fi

# ---- Common Intel-XPU runtime env (machine-agnostic bits) ----
# Module loads are handled by ezpz_load_modules below (machine-aware).
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export CCL_PROCESS_LAUNCHER=pmix
export CCL_OP_SYNC=1
export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
export TORCH_CPP_LOG_LEVEL=ERROR
export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"
export ftp_proxy="${ftp_proxy:-http://proxy.alcf.anl.gov:3128}"
export no_proxy="${no_proxy:-localhost,127.0.0.1,*.alcf.anl.gov,*.aurora.alcf.anl.gov}"

# ---- Source ezpz-utils ----
# PBS copies the submit script into /var/spool/pbs/mom_priv/jobs/, so find
# sibling files via $PBS_O_WORKDIR (the dir from which qsub was run).
EZPZ_UTILS="${PBS_O_WORKDIR:-$PWD}/.ezpz-utils-cache/ezpz-utils.sh"
if [[ -f "$EZPZ_UTILS" ]]; then
    source "$EZPZ_UTILS"
else
    source <(curl -fsSL --max-time 30 https://bit.ly/ezpz-utils)
fi

cd "${PBS_O_WORKDIR:-$(pwd)}"

# ---- Environment setup + venv broadcast ----
# `ezpz launch --auto-retry` does NOT broadcast the venv to spare nodes --
# it only splits the nodelist + runs the retry loop. So we still yeet
# .venv.tar.gz to the FULL allocation here. Because we leave PBS_NODEFILE
# whole (ezpz does the split internally from --nproc), a plain `ezpz yeet`
# covers active + spare, so any swapped-in spare already has /tmp/.venv.
ezpz_load_modules
ezpz_setup_job
# ezpz_setup_job exports MPICH_GPU_SUPPORT_ENABLED=1, but Polaris has no
# runtime GTL (GPU Transport Layer) linked for our prebuilt torch, so GPU-aware
# MPI is *requested* and unsatisfiable -- EVERY mpiexec aborts with:
#   MPIDI_CRAY_init: GPU_SUPPORT_ENABLED is requested, but GTL library is not linked
# That kills the `ezpz yeet` broadcast -> no /tmp/.venv -> the job dies in
# seconds (exit 127). This killed legs 7405953-56 on 2026-08-12.
#
# We do GPU collectives through NCCL; MPI is only the rendezvous bootstrap, so
# GPU-aware MPICH buys us nothing here. Disabling it is the fix.
# Verified job 7434816 (2N): yeet OK, node-local import OK, 5 training steps
# logged to W&B (run fanciful-cherry-3334), exit 0, no GTL error.
# NOTE: craype-accel-nvidia80 does NOT fix this -- it only sets compile-time
# vars (CRAY_ACCEL_TARGET / CRAYPE_LINK_TYPE), not runtime GTL linkage.
export MPICH_GPU_SUPPORT_ENABLED=0
# Ask PALS to prefix every output line with `<fqdn> <rank>: ` so a rank's
# Python traceback is attributable to the node that raised it. Without this,
# a CUDA device fault reaches the log bare -- the bad-node scraper finds no
# host, failover falls back to BLIND rotation, and it swaps a HEALTHY node
# while the sick one stays in the allocation. That is exactly how job 7550301
# burned ~1h of 130 nodes for zero training steps on 2026-08-23.
# Consumed by ezpz.failover.patterns.polaris (added 2026-08-23).
export EZPZ_MPI_LABEL=1
# Polaris maintenance (2026-08-19) bumped Cray MPICH 9.0.1 -> 9.1.0, which
# DELETED libmpi_gnu_123.so.12. darshan/3.4.4 (auto-linked by the Cray `cc`
# wrapper, so it is baked into our mpi4py as NEEDED + RPATH) still requires that
# soname, so every `import mpi4py` dies with:
#   ImportError: libmpi_gnu_123.so.12: cannot open shared object file
# -> ezpz cannot start -> no yeet -> no /tmp/.venv -> exit 127 in seconds.
# This burned the whole 5-deep chain (7458292 + 7484829-32) in ~3 minutes.
# The ABI is unchanged, only the soname was renamed, so a compat symlink to the
# real 9.1.0 library resolves it. Scrubbing darshan from LD_LIBRARY_PATH does
# NOT work -- the craype wrapper links it regardless.
export LD_LIBRARY_PATH="${HOME}/.local/mpi-compat:${LD_LIBRARY_PATH}"
# VENV_DIR overridable because the two machines are on different torch.
# Aurora's .venv is the production one; Polaris's .venv is torch 2.10, which
# cannot import HEAD at all -- `from torch.distributed.fsdp import
# DataParallelMeshDims` needs 2.13. Polaris runs pass
# `-v VENV_DIR=.venv-torch213`. Unlike Aurora's ABI-welded XPU stack, Polaris
# is plain CUDA, so that venv is just a normal `torch==2.13.0` install.
VENV_DIR="${VENV_DIR:-.venv}"
if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
    echo "ERROR: no venv at ${VENV_DIR}/bin/activate" >&2
    exit 1
fi
source "${VENV_DIR}/bin/activate"
# Clear any STALE node-local venv before broadcasting. Nodes can carry a
# /tmp/.venv from an earlier job (e.g. the old conda-seeded one); if the yeet
# does not overwrite it, ranks import the stale venv and die on
# `No module named importlib.metadata`. Cheap insurance at 130 nodes.
_nnodes_all=$(wc -l < "${PBS_NODEFILE}")
# `timeout` is load-bearing: this mpiexec fans out to every node, and on a
# contended filesystem it can HANG rather than fail. `2>/dev/null || true`
# guards against a non-zero exit but NOT against hanging -- probe 7552666 sat
# here for 1h40m holding 64 nodes and produced no output at all before being
# walltime-killed. 300s is far more than a recursive rm of a node-local dir
# needs; if it is exceeded, skip the cleanup and let the yeet overwrite.
timeout 300 mpiexec -n "${_nnodes_all}" --ppn 1 \
    bash -c "rm -rf /tmp/$(basename "${VENV_DIR}")" 2>/dev/null || true
unset _nnodes_all
# Tarball name tracks VENV_DIR (`ezpz tar-env --src .venv-foo` writes
# `.venv-foo.tar.gz`). Hardcoding `.venv.tar.gz` here meant a non-default
# VENV_DIR silently fell through to per-file rsync mode -- which still
# works, but is the slow path the tarball exists to avoid, and it fails
# quietly by just being slow.
_venv_tarball="${VENV_DIR}.tar.gz"
if [[ -f "${_venv_tarball}" ]]; then
    log_message INFO "yeet: broadcasting ${_venv_tarball}"
    ezpz yeet --src "${_venv_tarball}"
else
    log_message INFO "yeet: no ${_venv_tarball}, falling back to rsync mode"
    ezpz yeet
fi
unset _venv_tarball
deactivate
# The driver must run from the broadcast venv so mpiexec points ranks at the
# node-local copy, not the Lustre one.
#
# yeet extracts to /tmp/<env-name>/, i.e. it keeps VENV_DIR's basename -- so a
# non-default VENV_DIR lands at /tmp/.venv-torch213, NOT /tmp/.venv. Sourcing
# a hardcoded /tmp/.venv would either die here or, worse, silently activate a
# STALE /tmp/.venv left by an earlier job and run production on the wrong
# torch.
_node_venv="/tmp/$(basename "${VENV_DIR}")"
if [[ ! -f "${_node_venv}/bin/activate" ]]; then
    echo "ERROR: yeet did not produce ${_node_venv}/bin/activate" >&2
    exit 1
fi
source "${_node_venv}/bin/activate"
unset _node_venv

# Kill stale palsd processes from previous runs.
_my_pids=$(ps -o pid= --ppid $$ 2>/dev/null | tr '\n' '|')
_stale_palsd=$(ps aux | grep -E "$USER.+palsd" | grep -v grep | grep -v -E "^\S+\s+($$|${_my_pids%|})\s" | awk '{print $2}')
if [[ -n "$_stale_palsd" ]]; then
    log_message INFO "Killing stale palsd processes: $_stale_palsd"
    echo "$_stale_palsd" | xargs -r kill 2>/dev/null || true
fi
unset _my_pids _stale_palsd

# ---- Active-rank arithmetic ----
# ezpz_setup_job sees the FULL allocation, so its $NGPUS counts active +
# spare. For GBS we need the ACTIVE rank count only. ezpz's --auto-retry
# keeps the active count constant across retries (in-place swap by index),
# so this is valid for the whole run; os.environ["WORLD_SIZE"] also equals it.
PPN="${NGPU_PER_HOST:-12}"
NGPUS_ACTIVE=$(( NHOSTS_TRAIN * PPN ))   # == --nproc passed to ezpz launch
NNODES="$NHOSTS_TRAIN"                    # for CKPT_DIR naming

# ---- Configuration (matches submit_agpt_20b_aurora_venv_failover.sh) ----
# MODEL is overridable so this script can drive the exp03 1B-proxy gate
# arms (agpt 2b == 0.937B non-embedding, the proxy size) without a
# forked copy. Everything else here -- the Polaris MPICH compat symlink,
# MPICH_GPU_SUPPORT_ENABLED=0, EZPZ_MPI_LABEL, --no-transfer, the guarded
# stale-venv cleanup, and the blendcorpus-vs-HF-streaming DATASET switch
# -- is machine-hardening we want identically on every Polaris arm.
MODEL="${MODEL:-20b}"
# Default to the `_real` flavor: real-valued (cos_sin) RoPE instead of the
# complex backend, which torch.compile's inductor cannot lower (it falls
# back to eager). With compile ON (the 20B default) cos_sin is faster.
# Override with CONFIG_SUFFIX= (empty) to get the plain complex flavor.
CONFIG_SUFFIX="${CONFIG_SUFFIX-_real}"
SEQ_LEN="${SEQ_LEN:-8192}"
TP="${TP:-1}"
PP="${PP:-1}"
CP="${CP:-1}"
LBS="${LBS:-2}"
GAS="${GAS:-1}"
GBS=$(( NGPUS_ACTIVE * LBS * GAS / (TP * PP * CP) ))
# ---- #4121 token-unit flags ----
# The 80th upstream sync ("fold batch dim", #4121) removed
# --training.{local,global}-batch-size and --training.seq-len. The
# replacements count TOKEN SLOTS instead of sequences:
#
#   local-batch-size  -> num-tokens-per-microbatch-per-dp-rank = LBS * SEQ_LEN
#   global-batch-size -> num-tokens-per-train-step             = GBS * SEQ_LEN
#   seq-len           -> max-context-length
#
# Derived from the SAME LBS/GAS/GBS arithmetic above rather than
# hardcoded, so the production chain keeps its exact tokens/step across
# the rename. At the chain's settings (128 nodes x 4 GPU, LBS=2, GAS=1)
# that is GBS 1024 x 8192 = 8,388,608 tokens/step -- unchanged, which is
# what makes resuming step-5600 safe.
TOKENS_PER_MICROBATCH_PER_DP_RANK=$(( LBS * SEQ_LEN ))
TOKENS_PER_TRAIN_STEP=$(( GBS * SEQ_LEN ))

TRAIN_TOKENS="${TRAIN_TOKENS:-4673780159710}"
TRAINING_STEPS="${TRAINING_STEPS:-$(( TRAIN_TOKENS / (GBS * SEQ_LEN) ))}"

OPTIMIZER="${OPTIMIZER:-sophiag}"
LR="${LR:-2.28e-5}"
# Constant-LR by default: decay-ratio=0.0 -> decay_steps=0 -> LR stays
# flat after warmup (no cosine/linear decay). Set DECAY_RATIO=0.8 to
# restore the old warmup+linear-decay schedule.
DECAY_RATIO="${DECAY_RATIO:-0.0}"

# INITIAL_LOAD: fork from an explicit DCP step dir (absolute step-N path with
# .metadata), full state, as the umbrella seeds its -fixedpos forks. An
# existing step-* in CKPT_DIR wins (checkpointer/base.py load()), so a
# resubmit resumes the fork. A bad path would otherwise train from random init.
initial_load_args=()
if [[ -n "${INITIAL_LOAD:-}" ]]; then
    if [[ "${INITIAL_LOAD}" != /* || ! -f "${INITIAL_LOAD}/.metadata" ]]; then
        echo "ERROR: INITIAL_LOAD must be an absolute DCP step dir with .metadata: ${INITIAL_LOAD}" >&2
        exit 1
    fi
    initial_load_args=(--checkpoint.initial-load-path="${INITIAL_LOAD}" --checkpoint.no-initial-load-model-only)
fi

# EXTRA_ARGS: whitespace-split passthrough of additional torchtitan flags for
# PBS submits, where trailing "$@" args are not available (same contract as
# submit_agpt_2b_autoretry.sh).
extra_args=()
[[ -n "${EXTRA_ARGS:-}" ]] && read -ra extra_args <<< "${EXTRA_ARGS}"

# Validation: run the EzpzValidator on the blendcorpus validation split
# every VALIDATOR_FREQ steps for VALIDATOR_STEPS iters. On by default;
# set VALIDATOR_FREQ to a huge number or pass --validator.no-enable to skip.
VALIDATOR_FREQ="${VALIDATOR_FREQ:-100}"
VALIDATOR_STEPS="${VALIDATOR_STEPS:-10}"

# Per-machine data default. Aurora's canonical 20B mixture is olmo-mix-1124.
# On Sunspot that list does not exist AND the dolma list points at /gila
# (not mounted on Sunspot); the resident data (/tegu .../books-dataset) is
# the `books` list, so that is the default here. DFL_NAME stays overridable.
MACHINE="$(ezpz_get_machine_name)"
case "$MACHINE" in
    aurora)  DEFAULT_DFL_NAME="olmo-mix-1124" ;;
    sunspot) DEFAULT_DFL_NAME="books" ;;
    *)       DEFAULT_DFL_NAME="books" ;;
esac
DFL_PARENT="torchtitan/experiments/ezpz/data-lists/${MACHINE}"
DFL_NAME="${DFL_NAME:-$DEFAULT_DFL_NAME}"
DFL="${DFL_PARENT}/${DFL_NAME}.txt"

# DATASET selects the dataloader path. Two shapes:
#   blendcorpus (default)                  -> BlendCorpus with $DFL data-list
#   <hf-org>/<repo> e.g. allenai/olmo-mix-1124 -> HuggingFace streaming
# blendcorpus is the production default (deterministic mix per data-list).
# HF streaming is useful for ad-hoc runs that don't need a curated mix
# (e.g. a machine without the canonical olmo-mix-1124 data list).
DATASET="${DATASET:-blendcorpus}"

# CKPT_KEEP_LATEST_K is HARDCODED to 0 (= keep all). DO NOT change.
# Setting this > 0 causes torchtitan's _purge_stale_checkpoints() to
# delete every prior step-* dir on every save, irreversibly. Lost ~334
# 2B chain ckpts on 2026-05-25 from one accidental `-v CKPT_KEEP_LATEST_K=10`
# override (job 8505252). If you legitimately need rotation, use a
# fresh CKPT_DIR override on a separate experiment -- not the canonical chain.
if [[ -n "${CKPT_KEEP_LATEST_K:-}" && "${CKPT_KEEP_LATEST_K}" != "0" ]]; then
    echo "ERROR: CKPT_KEEP_LATEST_K=${CKPT_KEEP_LATEST_K} is set but this script hardcodes it to 0." >&2
    echo "       Setting keep_latest_k>0 will destroy older ckpts in the canonical chain." >&2
    echo "       If you really want rotation, use a fresh CKPT_DIR override on a separate experiment." >&2
    exit 1
fi
CKPT_KEEP_LATEST_K=0
CKPT_INTERVAL="${CKPT_INTERVAL:-100}"
# For HF-streamed datasets the ckpt dir uses the dataset name (sanitized
# for path-safety) instead of DFL_NAME, so different datasets get distinct
# ckpt chains and don't clobber each other.
if [[ "${DATASET}" == "blendcorpus" ]]; then
    _CKPT_DATASET_SLUG="${DFL_NAME}"
else
    _CKPT_DATASET_SLUG="$(echo "${DATASET}" | tr '/' '-')"
fi
CKPT_DIR="${CKPT_DIR:-checkpoints/agpt-${MODEL}-${OPTIMIZER}-${_CKPT_DATASET_SLUG}-n${NNODES}-gbs${GBS}}"
DATA_CACHE_PATH="${CKPT_DIR}/.cache/${DFL_NAME}/index-cache"

# Idle-output watchdog (ezpz launch --timeout). DCP loads and saves print
# nothing: 20B-256 loads take ~1700-1900 s, and 1800 s killed 20B seats
# mid-load (umbrella 9144388) and mid-save (9094039; journal 2026-11-16).
# umbrella-20261130.pbs still defaults to 1800 in git (.claude/CLAUDE.md,
# "Operational facts").
IDLE_TIMEOUT="${IDLE_TIMEOUT:-3600}"

log_message INFO "==========================================="
log_message INFO "Training ${MODEL} (native --auto-retry, ${NNODES} active nodes)"
log_message INFO "-------------------------------------------"
log_message INFO "machine: ${MACHINE}"
log_message INFO "PBS allocation: $(wc -l < "${PBS_NODEFILE}") nodes total"
log_message INFO "  active (NHOSTS_TRAIN): ${NHOSTS_TRAIN}  spare: --spare-nodes auto (rest)"
log_message INFO "--nproc (active ranks): ${NGPUS_ACTIVE}  -ppn: ${PPN}"
log_message INFO "MAX_FAILOVER_RETRIES: ${MAX_FAILOVER_RETRIES:-unbounded}"
log_message INFO "IDLE_TIMEOUT: ${IDLE_TIMEOUT}"
log_message INFO "TRAINING_STEPS: ${TRAINING_STEPS}"
log_message INFO "PBS_JOBID: ${PBS_JOBID}"
log_message INFO "OPTIMIZER: ${OPTIMIZER}"
log_message INFO "LR: ${LR}  decay_ratio: ${DECAY_RATIO}"
log_message INFO "GBS: ${GBS}"
log_message INFO "tokens/microbatch/dp-rank: ${TOKENS_PER_MICROBATCH_PER_DP_RANK}"
log_message INFO "tokens/train-step: ${TOKENS_PER_TRAIN_STEP}"
log_message INFO "INITIAL_LOAD: ${INITIAL_LOAD:-<none>}"
log_message INFO "DATASET: ${DATASET}"
log_message INFO "data list: ${DFL}"
log_message INFO "Checkpoint directory: ${CKPT_DIR}"
log_message INFO "==========================================="

# Build dataloader flag set based on DATASET shape. BlendCorpus needs the
# data-list path + index cache; HF streaming takes neither. The validator
# reads the validation split of the same corpus, so for blendcorpus we
# point its dataloader at the same $DFL; for HF streaming it inherits the
# config default (no explicit path).
if [[ "${DATASET}" == "blendcorpus" ]]; then
    DATALOADER_FLAGS=(
        "--dataloader.dataset=blendcorpus"
        "--dataloader.dataset-path=${DFL}"
        "--dataloader.data-cache-path=${DATA_CACHE_PATH}"
        "--dataloader.num-workers=2"
    )
    VALIDATOR_DATA_FLAGS=(
        "--validator.dataloader.dataset-path=${DFL}"
        "--validator.dataloader.data-cache-path=${DATA_CACHE_PATH}"
    )
else
    # HF streaming. `--dataloader.dataset-path=""` is REQUIRED, not
    # cosmetic: the agpt config registry defaults dataset_path to
    # data-lists/<machine>/books.txt (config_registry.py, for the
    # blendcorpus path), and core's _validate_dataset resolves
    # `path = dataset_path or config.path` -- so a non-empty default
    # SHADOWS the registered HF repo id. Job 7554131 asked for
    # fineweb_edu and died on
    #   FileNotFoundError: Couldn't find any data file at .../books.txt
    # Passing an empty path makes the `or` fall through to the
    # registered repo id.
    DATALOADER_FLAGS=(
        "--dataloader.dataset=${DATASET}"
        "--dataloader.dataset-path="
        "--dataloader.num-workers=2"
    )
    VALIDATOR_DATA_FLAGS=()
fi

# Validator flag set, gated by VALIDATOR_ENABLE (default 1 = on). Set
# VALIDATOR_ENABLE=0 to skip validation entirely (no --validator.enable,
# no validator dataloader build) -- e.g. for batch-size/throughput studies
# or to sidestep a validator collective issue at scale.
if [[ "${VALIDATOR_ENABLE:-1}" == "1" ]]; then
    VALIDATOR_FLAGS=(
        "--validator.enable"
        "--validator.freq=${VALIDATOR_FREQ}"
        "--validator.steps=${VALIDATOR_STEPS}"
        "${VALIDATOR_DATA_FLAGS[@]}"
    )
else
    VALIDATOR_FLAGS=("--validator.no-enable")
fi

# Grad-norm runaway guard. This script defaults to OPTIMIZER=sophiag, which is
# the arm that blew up at 30B: grad_norm went 0.39 -> 100,611 in nine steps
# while loss still read 3.957, and a controlled re-run from the same weights
# AND optimizer state passed straight through -- so it is a knife-edge, not a
# reproducible step. AdamW and Mano were at 0.30-0.58 on the same nodes and
# data. See guides/known-bugs/sophiag-stochastic-divergence-30b.md.
#
# The guard compares against the run's own trailing median (healthy grad_norm
# differs ~10x across optimizers and drifts down), skips warmup, and was
# validated against four real logs: fires eight steps before the peak, clean
# on adamw/mano/the re-run. Off by default in the trainer; on here because a
# production chain running sophiag unguarded is the exact shape that burned
# job 12473783.
GRAD_NORM_ABORT="${GRAD_NORM_ABORT:-20.0}"
if [[ "${GRAD_NORM_ABORT}" != "0" && "${GRAD_NORM_ABORT}" != "0.0" ]]; then
    GRAD_NORM_FLAGS=("--grad-norm-abort=${GRAD_NORM_ABORT}")
else
    GRAD_NORM_FLAGS=()
fi

# ---- Launch with native auto-retry ----
# No preflight: ezpz's STUCK_PRE_TRAINING guard already bails (without
# burning spares) if init crashes twice with zero training progress.
# --spare-nodes auto => spares = total_pbs_nodes - NHOSTS_TRAIN, so the
# submitter sets `select = NHOSTS_TRAIN + desired_spares`.
#
# Build the optional --max-failover-retries as an ARRAY, not an inline
# ${VAR:+--flag "$VAR"} -- the latter collapses to a single argv token
# ("--max-failover-retries 3") that argparse rejects.
mfr_args=()
[[ -n "${MAX_FAILOVER_RETRIES:-}" ]] && mfr_args=(--max-failover-retries "${MAX_FAILOVER_RETRIES}")

ezpz launch \
    --nproc "${NGPUS_ACTIVE}" \
    --nproc_per_node "${PPN}" \
    --auto-retry \
    --spare-nodes auto \
    --timeout "${IDLE_TIMEOUT}" \
    "${mfr_args[@]}" \
    --no-transfer \
    -- \
    python3 -m torchtitan.experiments.ezpz.train \
    --module=ezpz.agpt \
    --config="agpt_${MODEL}${CONFIG_SUFFIX:-}" \
    --checkpoint.enable \
    --checkpoint.folder="${CKPT_DIR}" \
    --checkpoint.interval="${CKPT_INTERVAL}" \
    --checkpoint.keep-latest-k="${CKPT_KEEP_LATEST_K}" \
    --checkpoint.no-last-save-model-only \
    --checkpoint.async-mode="${CHECKPOINT_ASYNC_MODE:-disabled}" \
    "${initial_load_args[@]}" \
    "${DATALOADER_FLAGS[@]}" \
    "${VALIDATOR_FLAGS[@]}" \
    "${GRAD_NORM_FLAGS[@]}" \
    --debug.print-config \
    --optimizer="${OPTIMIZER}" \
    --optimizer.lr="${LR}" \
    --training.num-tokens-per-microbatch-per-dp-rank="${TOKENS_PER_MICROBATCH_PER_DP_RANK}" \
    --training.num-tokens-per-train-step="${TOKENS_PER_TRAIN_STEP}" \
    --training.max-context-length="${SEQ_LEN}" \
    --training.steps="${TRAINING_STEPS}" \
    --optim.lr-scheduler.decay-ratio="${DECAY_RATIO}" \
    "${extra_args[@]}" \
    "$@"
