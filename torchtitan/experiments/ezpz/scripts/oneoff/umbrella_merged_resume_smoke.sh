#!/bin/bash --login
#PBS -A AuroraGPT
#PBS -N umb-merged-resume
#PBS -l select=2
#PBS -l place=scatter
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -j oe
# Load-and-continue smoke for the merged-tree umbrella
# (docs/production/2026-12-04-umbrella-on-merged-tree.md).
#
# For each seat in SEATS: load that seat's latest production checkpoint
# READ-ONLY on the pinned merged tree + torch 2.16 venv, run NSTEPS steps,
# print the per-step losses next to the production losses logged at the same
# steps. Nothing is saved: --checkpoint.load-only blocks every save, including
# the signal-forced one (BaseCheckpointManager._should_save), and the
# checkpoint folder is a scratch dir whose only entry is a symlink to the
# production step dir. The arm is also killed once it logs START+NSTEPS.
#
#   qsub -l select=N -q <queue> -v SEATS="2b 4b 10b",TREE=..,TREE_SHA=..,WORK=.. \
#     umbrella_merged_resume_smoke.sh
set -o pipefail
ulimit -c 0
export ZE_FLAT_DEVICE_HIERARCHY=FLAT CCL_OP_SYNC=1 TORCH_DDP_TIMEOUT=300
export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"

: "${SEATS:?SEATS required (any of: 20b512 20b256 2b 4b 10b 20b3k)}"
: "${TREE:?}" "${TREE_SHA:?}" "${WORK:?}"
VENV="${VENV:-/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16}"
NSTEPS="${NSTEPS:-5}"
ARM_MAX="${ARM_MAX:-1500}"
# PG timeout through load + step 1. 300 s (the default) killed the 20B-256 load
# in 9165204: under the replica-aware load only dp_replicate rank 0 reads, the
# other replicas wait in DCP's all_gather_object for the whole read.
INIT_TIMEOUT="${INIT_TIMEOUT:-3600}"
C=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz/outputs/checkpoints
SS=/flare/AuroraGPT/foremans/scratch/umbrella-smoke-20261116
OLMO_ASSETS=/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-v2-olmomix-e106d3aac/assets/hf/OLMo-2-1124-7B
GEMMA_ASSETS=/flare/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz/assets/hf/gemma-7b
# Same TRAIN_TOKENS as the 2026-11-16 load-and-continue smokes, so GBS 48
# gives 570,519,552 samples and the blendcorpus index caches in $SS/cache are
# reused instead of rebuilt.
TT_BC=4673696169984
JOB="${PBS_JOBID%%.*}"
OUT="$WORK/run-$JOB"
mkdir -p "$OUT" || exit 2
exec > >(tee -a "$OUT/driver.log") 2>&1
NNODES=$(sort -u "$PBS_NODEFILE" | wc -l)
NPROC=$(( NNODES * 12 ))
echo "job=$JOB nodes=$NNODES nproc=$NPROC seats='$SEATS' nsteps=$NSTEPS host=$(hostname) $(date -u +%FT%TZ)"
echo "env: ZE_FLAT=$ZE_FLAT_DEVICE_HIERARCHY CCL_OP_SYNC=$CCL_OP_SYNC TORCH_DDP_TIMEOUT=$TORCH_DDP_TIMEOUT"

cd "$TREE" || { echo "VERDICT: setup_failed (cd $TREE)"; exit 2; }
head=$(git rev-parse HEAD)
if [[ "$head" != "$TREE_SHA" || -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "VERDICT: dirty_source (HEAD=$head want=$TREE_SHA)"; exit 1
fi
echo "source OK: $TREE @ $TREE_SHA"

# Runtime: same contract as scripts/sync_smoke_alcf.sh (pinned utils, then the
# venv's own SYCL/UR/UMF libs first), but every cache lives under $WORK so
# the checkout stays clean.
export EZPZ_UTILS_CACHE_ROOT="$WORK/ezpz-utils"
source "$TREE/torchtitan/experiments/ezpz/scripts/load_pinned_ezpz_utils.sh"
load_pinned_ezpz_utils || { echo "VERDICT: setup_failed (ezpz utils)"; exit 2; }
ezpz_setup "$VENV" || { echo "VERDICT: setup_failed (ezpz_setup)"; exit 2; }
cd "$TREE" || exit 2
LDF="$WORK/xpu-ld-first/$(basename "$VENV")"
if [[ ! -e "$LDF/.complete" ]]; then
  mkdir -p "$LDF"
  for l in "$VENV"/lib/libur_* "$VENV"/lib/libsycl.so* "$VENV"/lib/libumf* "$VENV"/lib/libtcm*; do
    [[ -e "$l" ]] && ln -sf "$l" "$LDF/"
  done
  touch "$LDF/.complete"
fi
export LD_LIBRARY_PATH="$LDF:${LD_LIBRARY_PATH:-}"
export ZE_FLAT_DEVICE_HIERARCHY=FLAT CCL_OP_SYNC=1 TORCH_DDP_TIMEOUT=300
export TORCHINDUCTOR_CACHE_DIR="/tmp/${USER}-umbm-inductor" TRITON_CACHE_DIR="/tmp/${USER}-umbm-triton"
export WANDB_DIR="$OUT"
echo "python: $(command -v python) torch: $(python -c 'import torch;print(torch.__version__)' 2>&1 | tail -1)"

if [[ "${REPRO:-0}" == 1 ]]; then
  # Control for the oneCCL unaligned-allgather bug
  # (scripts/oneoff/XCCL_UNALIGNED_ALLGATHER_REPRO.md): the torch-only repro
  # with the default env and with CCL_ALLGATHERV(_SCALEOUT)=ring, each in a
  # subshell so the seats below keep the default env.
  for agv in default ring; do
    (
      [[ "$agv" == ring ]] && export CCL_ALLGATHERV=ring CCL_ALLGATHERV_SCALEOUT=ring
      # Rank 0 lands on the hostfile's first line, so MASTER_ADDR must come
      # from the same file mpiexec reads.
      sort -u "$PBS_NODEFILE" > "$OUT/repro.hosts"
      export MASTER_ADDR WORLD_SIZE=$NPROC MASTER_PORT=29511 REPRO_SIZES=33554432 REPRO_PADS=1:4
      MASTER_ADDR=$(head -1 "$OUT/repro.hosts")
      echo "=== REPRO agv=$agv start $(date -u +%FT%TZ)"
      timeout 600 mpiexec --envall -n "$NPROC" --ppn 12 --hostfile "$OUT/repro.hosts" \
        --cpu-bind=list:1-8:9-16:17-24:25-32:33-40:41-48:53-60:61-68:69-76:77-84:85-92:93-100 \
        python torchtitan/experiments/ezpz/scripts/oneoff/xccl_ragged_allgather_repro.py > "$OUT/repro-$agv.log" 2>&1
      echo "=== REPRO agv=$agv end rc=$?"
      grep -aE "^REPRO [A-F]|REPRO done" "$OUT/repro-$agv.log" | cut -c1-200
    )
  done
fi

if [[ "${PROBE:-0}" == 1 ]]; then
  # Per-rank comm env and all_gather_object integrity on these nodes
  # (scripts/oneoff/xccl_gather_probe.py), before any seat.
  echo "=== PROBE start $(date -u +%FT%TZ)"
  timeout 1200 python -c "from ezpz.cli import main; main()" launch --nproc "$NPROC" --nproc_per_node 12 -- \
    python torchtitan/experiments/ezpz/scripts/oneoff/xccl_gather_probe.py "$OUT" > "$OUT/probe.log" 2>&1
  echo "=== PROBE end rc=$?"
  sed "s/\x1b\[[0-9;]*m//g" "$OUT/probe.log" | grep -aE "PROBE|Error|Traceback" | head -40
fi

last_step() { sed 's/\x1b\[[0-9;]*m//g' "$1" 2>/dev/null | grep -aoE 'step: *[0-9]+ +loss' | tail -1 | grep -oE '[0-9]+' | head -1; }

for SEAT in $SEATS; do
  # TODO(ezpz-20b-xccl-diag, scratch only): seat 20b256gloo = 20b256 with the
  # replica broadcast on gloo dp_replicate groups over hsn0
  # (replica_aware_load.py EZPZ_REPLICA_BCAST_GLOO).
  unset EZPZ_REPLICA_BCAST_GLOO EZPZ_REPLICA_BCAST_GLOO_IFNAME
  if [[ "$SEAT" == 20b256gloo ]]; then
    export EZPZ_REPLICA_BCAST_GLOO=1 EZPZ_REPLICA_BCAST_GLOO_IFNAME=hsn0
  fi
  echo "arm env: EZPZ_LOAD_PROBES=${EZPZ_LOAD_PROBES:-} EZPZ_REPLICA_BCAST_GLOO=${EZPZ_REPLICA_BCAST_GLOO:-} IFNAME=${EZPZ_REPLICA_BCAST_GLOO_IFNAME:-}"
  BC=1; LRS_WARMUP=20; OPT=(--optimizer sophiag --optimizer.lr=2.28e-5); XTRA=()
  case "$SEAT" in
    20b512) STEP=12000; CFG=agpt_20b_real; SRC=$C/agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000-fixedpos
            CACHE=$SS/cache/20b512; TOK_MB=8192 ;;
    20b3k)  STEP=4000; CFG=agpt_20b_real; SRC=$C/agpt-20b-sophiag-olmo-mix-1124-n256-gbs12288-from3000-fixedpos
            CACHE=$SS/cache/20b512; TOK_MB=8192 ;;
    20b256|20b256gloo) STEP=24300; CFG=agpt_20b_real; SRC=$C/agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos
            CACHE=$SS/cache/20b256; TOK_MB=8192 ;;
    2b)     STEP=45900; CFG=agpt_2b_real; SRC=$C/agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200-REAL-fixedpos
            CACHE=$SS/cache/2b; TOK_MB=16384 ;;
    4b)     STEP=43500; CFG=agpt_v2_4b_4k_olmo_mix; SRC=$C/agpt-v2-4b-4k-olmo-mix-n512-20261109; BC=0; LR=1e-4 ;;
    10b)    STEP=27100; CFG=agpt_v2_10b_4k_olmo_mix; SRC=$C/agpt-v2-10b-4k-olmo-mix-n512-20261111; BC=0; LR=7e-5 ;;
    *) echo "FATAL: unknown seat $SEAT"; continue ;;
  esac
  [[ -f "$SRC/step-$STEP/.metadata" ]] || { echo "SEAT $SEAT FATAL: no $SRC/step-$STEP/.metadata"; continue; }
  CK="$OUT/ckpt-$SEAT"; mkdir -p "$CK"; ln -sfn "$SRC/step-$STEP" "$CK/step-$STEP"
  TARGET=$(( STEP + NSTEPS ))
  if (( BC )); then
    # 2B/20B: fused w13 rows (11008, 14336) are not divisible by 12N, so the
    # shard degree must be a power of 2 (journal 2026-11-16): replicate 3.
    # REP_BC overrides it for the 20B load bisect (e.g. 1 x 48 at 4N). GBS stays
    # 48 up to 48 ranks, then one sample per rank; 570,519,552 samples divide
    # either way, so the index caches are reused.
    REP=${REP_BC:-3}; SHARD=$(( NPROC / REP )); GBS=$(( NPROC > 48 ? NPROC : 48 ))
    DFL=torchtitan/experiments/ezpz/data-lists/aurora/olmo-mix-1124.txt
    ARGS=(--module=ezpz.agpt --config="$CFG" --hf-assets-path="$GEMMA_ASSETS"
      --dataloader.dataset=blendcorpus --dataloader.dataset-path="$DFL" --dataloader.data-cache-path="$CACHE"
      --validator.no-enable
      --training.num-tokens-per-microbatch-per-dp-rank="$TOK_MB"
      --training.num-tokens-per-train-step=$(( GBS * 8192 )) --training.max-context-length=8192
      --training.steps=$(( TT_BC / (GBS * 8192) )))
  else
    # v2: production HSDP shape (shard 12 per node). The Grain loader refuses
    # dataloader state from another DP degree, so it streams from the start of
    # the 96-file manifest (4 files per rank at dp 24).
    REP=$NNODES; SHARD=12; GBS=$(( NPROC ))
    export AGPT_V2_DATA_MANIFEST=$SS/olmo-mix-dp24.txt HF_DATASETS_CACHE=/tmp/hf-datasets-$JOB-$SEAT
    LRS_WARMUP=2000; OPT=(--optimizer adamw --optimizer.lr="$LR")
    XTRA=(--checkpoint.exclude-from-loading dataloader)
    ARGS=(--module ezpz.agpt --config "$CFG" --hf-assets-path="$OLMO_ASSETS" --validator.no-enable
      --training.num-tokens-per-microbatch-per-dp-rank=4096 --training.num-tokens-per-train-step=$(( GBS * 4096 ))
      --training.max-context-length=4096 --training.steps=$(( 4673780159710 / (GBS * 4096) )))
  fi
  LOG="$OUT/$SEAT.train.log"
  echo "=== SEAT $SEAT start $(date -u +%FT%TZ) step=$STEP target=$TARGET rep=$REP shard=$SHARD gbs=$GBS ckpt=$CK -> $SRC/step-$STEP"
  t0=$(date +%s)
  setsid python -c 'from ezpz.cli import main; main()' launch --nproc "$NPROC" --nproc_per_node 12 -- \
    python -m torchtitan.experiments.ezpz.train "${ARGS[@]}" \
    --parallelism.data-parallel-replicate-degree="$REP" --parallelism.data-parallel-shard-degree="$SHARD" \
    "${OPT[@]}" \
    --optim.lr-scheduler.warmup-steps="$LRS_WARMUP" --optim.lr-scheduler.decay-ratio=0.0 --optim.lr-scheduler.min-lr-factor=1.0 \
    --checkpoint.enable --checkpoint.load-only --checkpoint.folder="$CK" --checkpoint.interval=100000 \
    --checkpoint.keep-latest-k=0 --checkpoint.async-mode=disabled "${XTRA[@]}" \
    --comm.init-timeout-seconds="$INIT_TIMEOUT" \
    --dump-folder="$OUT/dump-$SEAT" --metrics.enable-wandb \
    > "$LOG" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 15
    s=$(last_step "$LOG"); s=${s:-0}
    (( s >= TARGET )) && { echo "SEAT $SEAT reached step $s; stopping"; break; }
    (( $(date +%s) - t0 > ARM_MAX )) && { echo "SEAT $SEAT hit ARM_MAX=${ARM_MAX}s at step $s; stopping"; break; }
  done
  kill -TERM -- "-$pid" 2>/dev/null; sleep 20; kill -KILL -- "-$pid" 2>/dev/null
  wait "$pid" 2>/dev/null; rc=$?
  el=$(( $(date +%s) - t0 ))
  # Unconditional evidence: load time, steps, and the tail.
  sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -aE 'Finished loading the checkpoint|PRE-REFACTOR|consumed_samples|Missing key|Unexpected key|Error|error:' | grep -av 'Warning' | head -20
  sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -aE 'step: *[0-9]+ +loss' | tail -n "$NSTEPS"
  echo "----- tail $SEAT"; sed 's/\x1b\[[0-9;]*m//g' "$LOG" | tail -n 15
  echo "=== SEAT $SEAT end rc=$rc elapsed=${el}s last_step=$(last_step "$LOG")"
  # The checkpoint dir must still hold only the symlink (nothing saved).
  echo "ckpt dir after: $(ls -A "$CK" | tr '\n' ' ')"
  sleep 30   # let PALS release the ranks before the next seat
done
echo "DONE $(date -u +%FT%TZ)"
