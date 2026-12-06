#!/bin/bash --login
#PBS -A AuroraGPT
#PBS -N xccl-probe-matrix
#PBS -l select=4
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -q debug-scaling
#PBS -j oe
# Allgather integrity probe matrix (docs/production/2026-12-04-umbrella-on-merged-tree.md,
# "20B load bisect"). Runs scripts/oneoff/xccl_gather_probe.py once per
# variant on the same nodes, no checkpoint and no training:
#
#   t216-sync1         torch216 venv, CCL_OP_SYNC=1 (the smoke default)
#   t216-sync0         same, CCL_OP_SYNC=0
#   t216-agv-<algo>    same as sync1, CCL_ALLGATHERV=<algo> and
#                      CCL_ALLGATHERV_SCALEOUT=<algo>, algo in $AGV_ALGOS
#   t216-nosyclk       same as sync1, CCL_ENABLE_SYCL_KERNELS=0
#   fw2026             frameworks/2026.1.0 + the production 20B overlay venv,
#                      set up like umbrella-20261130.pbs setup_frameworks_env
#   <base>-old         base variant (t216 or fw2026) with the first probe's
#                      shape: ragged object payloads, object gathers first
#   t216-ragged        ragged object payloads, tensor gathers first
#   t216-objfirst      equal object payloads, object gathers first
#   <base>-repro       xccl_ragged_allgather_repro.py (torch only, plain
#                      mpiexec, no ezpz launch) on all nodes
#   <base>-repro1n     same on the first node only (12 ranks)
#   <base>-repro-sync0, <base>-repro-agv-<algo>
#                      repro with CCL_OP_SYNC=0, or CCL_ALLGATHERV(_SCALEOUT)=<algo>
#
#   qsub -l select=4 -v TREE=..,TREE_SHA=..,WORK=.. xccl_gather_probe_matrix.sh
set -o pipefail
ulimit -c 0
export ZE_FLAT_DEVICE_HIERARCHY=FLAT TORCH_DDP_TIMEOUT=300
export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"

: "${TREE:?}" "${TREE_SHA:?}" "${WORK:?}"
VENV="${VENV:-/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16}"
FW20_VENV="${FW20_VENV:-/flare/AuroraGPT/foremans/venvs/torchtitan-20b-frameworks-2026.1.0}"
V2_UTILS="${V2_UTILS:-/flare/AuroraGPT/foremans/scratch/diagnostics/runtime-artifacts/ezpz-utils-20261109.sh}"
VARIANTS="${VARIANTS:-t216-sync1 t216-sync0 t216-agv-direct t216-agv-ring t216-agv-naive t216-agv-multi_bcast t216-nosyclk fw2026}"
VARIANT_MAX="${VARIANT_MAX:-420}"

JOB="${PBS_JOBID%%.*}"
OUT="$WORK/probe-$JOB"
mkdir -p "$OUT" || exit 2
exec > >(tee -a "$OUT/matrix.log") 2>&1
NNODES=$(sort -u "$PBS_NODEFILE" | wc -l)
NPROC=$(( NNODES * 12 ))
echo "job=$JOB nodes=$NNODES nproc=$NPROC variants='$VARIANTS' $(date -u +%FT%TZ)"
sort -u "$PBS_NODEFILE"

cd "$TREE" || { echo "VERDICT: setup_failed (cd $TREE)"; exit 2; }
head=$(git rev-parse HEAD)
if [[ "$head" != "$TREE_SHA" || -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "VERDICT: dirty_source (HEAD=$head want=$TREE_SHA)"; exit 1
fi
PROBE="$TREE/torchtitan/experiments/ezpz/scripts/oneoff/xccl_gather_probe.py"
REPRO="$TREE/torchtitan/experiments/ezpz/scripts/oneoff/xccl_ragged_allgather_repro.py"
sort -u "$PBS_NODEFILE" > "$OUT/all.nodefile"
head -1 "$OUT/all.nodefile" > "$OUT/first.nodefile"
CPU_BIND="list:1-8:9-16:17-24:25-32:33-40:41-48:53-60:61-68:69-76:77-84:85-92:93-100"
CLEAN_PATH="$PATH"
CLEAN_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

setup_t216() {  # torch216 venv, same contract as umbrella_merged_resume_smoke.sh
  export EZPZ_UTILS_CACHE_ROOT="$WORK/ezpz-utils"
  # shellcheck disable=SC1091
  source "$TREE/torchtitan/experiments/ezpz/scripts/load_pinned_ezpz_utils.sh"
  load_pinned_ezpz_utils || return 2
  ezpz_setup "$VENV" >/dev/null 2>&1 || return 2
  local ldf
  ldf="$WORK/xpu-ld-first/$(basename "$VENV")"
  export LD_LIBRARY_PATH="$ldf:${LD_LIBRARY_PATH:-}"
  export CCL_OP_SYNC=1
  LAUNCH=(python -c 'from ezpz.cli import main; main()' launch)
}

setup_fw2026() {  # production runtime, as umbrella-20261130.pbs setup_frameworks_env
  unset VIRTUAL_ENV PYTHONPATH CONDA_PREFIX
  unset CCL_PROCESS_LAUNCHER CCL_OP_SYNC CCL_ATL_SYNC_COLL CCL_KVS_MODE CCL_SYCL_KERNEL_SYNC
  module load frameworks/2026.1.0 || return 98
  # shellcheck disable=SC1091
  source "$FW20_VENV/bin/activate" || return 98
  # shellcheck disable=SC1090
  source "$V2_UTILS" && ezpz_setup_env >/dev/null 2>&1 || return 98
  hash -r
  LAUNCH=(ezpz launch)
}

for V in $VARIANTS; do
  echo "=== VARIANT $V start $(date -u +%FT%TZ)"
  (
    export PATH="$CLEAN_PATH" LD_LIBRARY_PATH="$CLEAN_LD_LIBRARY_PATH"
    unset CCL_OP_SYNC CCL_ALLGATHERV CCL_ALLGATHERV_SCALEOUT CCL_ENABLE_SYCL_KERNELS PROBE_RAGGED PROBE_ORDER
    case "$V" in
      t216-sync1) setup_t216 || exit 2 ;;
      t216-sync0) setup_t216 || exit 2; export CCL_OP_SYNC=0 ;;
      t216-agv-*) setup_t216 || exit 2; export CCL_ALLGATHERV="${V#t216-agv-}" CCL_ALLGATHERV_SCALEOUT="${V#t216-agv-}" ;;
      t216-nosyclk) setup_t216 || exit 2; export CCL_ENABLE_SYCL_KERNELS=0 ;;
      fw2026) setup_fw2026 || exit 2 ;;
      t216-old) setup_t216 || exit 2; export PROBE_RAGGED=1 PROBE_ORDER=object_first ;;
      fw2026-old) setup_fw2026 || exit 2; export PROBE_RAGGED=1 PROBE_ORDER=object_first ;;
      t216-ragged) setup_t216 || exit 2; export PROBE_RAGGED=1 ;;
      t216-objfirst) setup_t216 || exit 2; export PROBE_ORDER=object_first ;;
      t216-repro*) setup_t216 || exit 2 ;;
      fw2026-repro*) setup_fw2026 || exit 2 ;;
      *) echo "unknown variant $V"; exit 2 ;;
    esac
    # Modifiers on repro variants: ...-repro-sync0, ...-repro-agv-<algo>.
    case "$V" in
      *-repro*-sync0) export CCL_OP_SYNC=0 ;;
      *-repro*-agv-*) export CCL_ALLGATHERV="${V##*-agv-}" CCL_ALLGATHERV_SCALEOUT="${V##*-agv-}" ;;
    esac
    export PROBE_TAG="$V"
    echo "python=$(command -v python) CCL_OP_SYNC=${CCL_OP_SYNC-unset} CCL_ALLGATHERV=${CCL_ALLGATHERV-unset} CCL_ENABLE_SYCL_KERNELS=${CCL_ENABLE_SYCL_KERNELS-unset}"
    cd "$OUT" || exit 2
    if [[ "$V" == *-repro* ]]; then
      hf="$OUT/all.nodefile"; np=$NPROC
      [[ "$V" == *-repro1n* ]] && { hf="$OUT/first.nodefile"; np=12; }
      export MASTER_ADDR WORLD_SIZE=$np; MASTER_ADDR=$(head -1 "$hf"); export MASTER_PORT=29511
      timeout "$VARIANT_MAX" mpiexec --envall -n "$np" --ppn 12 --hostfile "$hf" --cpu-bind="$CPU_BIND" \
        python "$REPRO" > "$OUT/$V.log" 2>&1
      rc=$?
      sed 's/\x1b\[[0-9;]*m//g' "$OUT/$V.log" | grep -aE "^REPRO" | grep -av "REPRO BAD" | cut -c1-300
      sed 's/\x1b\[[0-9;]*m//g' "$OUT/$V.log" | grep -aE "REPRO BAD" | head -6 | cut -c1-300
      echo "=== VARIANT $V end rc=$rc $(date -u +%FT%TZ)"
      grep -aq "REPRO done" "$OUT/$V.log" || { echo "----- tail $V"; tail -n 12 "$OUT/$V.log" | cut -c1-300; }
      exit 0
    fi
    timeout "$VARIANT_MAX" "${LAUNCH[@]}" --nproc "$NPROC" --nproc_per_node 12 -- \
      python "$PROBE" "$OUT" > "$OUT/$V.log" 2>&1
    rc=$?
    sed 's/\x1b\[[0-9;]*m//g' "$OUT/$V.log" | grep -aE "PROBE\[" | grep -av " BAD " | cut -c1-400
    sed 's/\x1b\[[0-9;]*m//g' "$OUT/$V.log" | grep -aE " BAD |EXC " | head -6 | cut -c1-300
    echo "=== VARIANT $V end rc=$rc $(date -u +%FT%TZ)"
    if ! grep -aq "PROBE\[$V\] done" "$OUT/$V.log"; then
      echo "----- tail $V (no done line)"; sed 's/\x1b\[[0-9;]*m//g' "$OUT/$V.log" | tail -n 12 | cut -c1-300
    fi
  )
done
echo "DONE $(date -u +%FT%TZ)"
