#!/bin/bash --login
set -eo pipefail
ROOT=/home/foremans/midtrain-4b-20261206
MODE=${1:?expected canary or pilot}
case "$MODE" in
  canary) RUN=canary; UPDATES=4;;
  pilot) RUN=pilot; UPDATES=40;;
  *) printf 'Unsupported midtraining mode: %s\n' "$MODE" >&2; exit 2;;
esac
export MIDTRAIN_RUN="$RUN" MIDTRAIN_ADDITIONAL_UPDATES="$UPDATES"
[[ -f "$ROOT/data/reasoning-v1/manifest.json" ]] || { echo 'FATAL: verified corpus is not ready'; exit 1; }
cd "$ROOT/source"
sort -u "$PBS_NODEFILE" > "$ROOT/artifacts/hosts-${PBS_JOBID%%.*}.txt"
HOSTFILE="$ROOT/artifacts/hosts-${PBS_JOBID%%.*}.txt"
[[ "$(wc -l < "$HOSTFILE")" == 8 ]] || { echo 'FATAL: matched configurations require exactly eight nodes'; exit 1; }
export WORLD_SIZE=96 MASTER_ADDR MASTER_PORT=29531
MASTER_ADDR=$(head -1 "$HOSTFILE")
export HF_DATASETS_CACHE="/tmp/$USER-midtrain-hf-${PBS_JOBID%%.*}"
for ARM in control treatment; do
  LOG="$ROOT/$ARM/$RUN/job-${PBS_JOBID%%.*}.log"
  mkdir -p "$(dirname "$LOG")"
  printf 'MIDTRAIN_ARM_START mode=%s arm=%s job=%s source=%s\n' "$MODE" "$ARM" "$PBS_JOBID" "$MIDTRAIN_SOURCE_SHA"
  if python -c 'from ezpz.cli import main; main()' launch --nproc 96 --nproc_per_node 12 --hostfile "$HOSTFILE" --timeout 3600 -- \
      python -m torchtitan.experiments.ezpz.train --module midtrain_config --config "$ARM" > "$LOG" 2>&1; then
    RC=0
  else
    RC=$?
  fi
  tail -n 50 "$LOG"
  printf 'MIDTRAIN_ARM_EXIT mode=%s arm=%s exit=%s\n' "$MODE" "$ARM" "$RC"
  [[ "$RC" == 0 ]] || exit "$RC"
done
printf 'MIDTRAIN_TRAINING_DONE mode=%s updates=%s job=%s\n' "$MODE" "$UPDATES" "$PBS_JOBID"
