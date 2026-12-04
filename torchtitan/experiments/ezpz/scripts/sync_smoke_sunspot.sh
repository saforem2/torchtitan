#!/bin/bash --login
#PBS -A datascience
#PBS -N ezpz-sync-smoke-sunspot
#PBS -l walltime=00:45:00
#PBS -l filesystems=tegu:home
#PBS -l select=2
#PBS -q workq
#PBS -j oe
# Thin PBS wrapper — all logic lives in sync_smoke_alcf.sh. Override the
# checkout venv with qsub -v SMOKE_VENV=/path/to/venv if needed.
#   qsub torchtitan/experiments/ezpz/scripts/sync_smoke_sunspot.sh
#   qsub -v SMOKE_VENV=/path/to/venv,SMOKE_STEPS=10 torchtitan/experiments/ezpz/scripts/sync_smoke_sunspot.sh
# Default venv = the one the sync smokes passed on (docs/upstream-sync.md,
# "Smoke script" table). sync_smoke_alcf.sh alone defaults to the checkout's
# .venv (4fdbb2b43), which on this machine cannot import post-sync HEAD.
export SMOKE_VENV="${SMOKE_VENV:-/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16}"
exec bash "${PBS_O_WORKDIR:-$(pwd)}/torchtitan/experiments/ezpz/scripts/sync_smoke_alcf.sh"
