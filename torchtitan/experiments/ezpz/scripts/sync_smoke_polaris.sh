#!/bin/bash --login
#PBS -A AuroraGPT
#PBS -N ezpz-sync-smoke-polaris
#PBS -l walltime=00:45:00
#PBS -l filesystems=home:eagle
#PBS -l select=2
#PBS -q debug
#PBS -j oe
# Thin PBS wrapper — all logic lives in sync_smoke_alcf.sh.
#   qsub torchtitan/experiments/ezpz/scripts/sync_smoke_polaris.sh
# Default venv = the one the sync smokes passed on (docs/upstream-sync.md,
# "Smoke script" table). sync_smoke_alcf.sh alone defaults to the checkout's
# .venv (4fdbb2b43), which on this machine cannot import post-sync HEAD.
export SMOKE_VENV="${SMOKE_VENV:-/eagle/AuroraGPT/foremans/venvs/cuda-torch215-cu132}"
exec bash "${PBS_O_WORKDIR:-$(pwd)}/torchtitan/experiments/ezpz/scripts/sync_smoke_alcf.sh"
