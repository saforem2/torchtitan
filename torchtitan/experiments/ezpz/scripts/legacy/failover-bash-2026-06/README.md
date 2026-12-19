# Archived: bash-failover single-chain launchers, May-June 2026

Moved here on 2026-12-04 (batch B2 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

`submit_agpt_{2b,20b,80b}_aurora_venv_failover.sh` ran the v2 Aurora chains
from 2026-05-13 until native `ezpz launch --auto-retry` replaced them on
2026-06-24. They use the torch 2.13 `.venv` broadcast with `ezpz yeet-env`,
LBS=2, and the old batch flags, so they do not run from HEAD. They are not
maintained.

Superseded by:

- production: [`submit/aurora/umbrella-20261130.pbs`](../../../submit/aurora/umbrella-20261130.pbs)
  (per-seat `ezpz launch --auto-retry`);
- single chain: `scripts/submit_agpt_{2b,20b,80b}_autoretry.sh`.

The retry loop lives in [`scripts/failover_lib.sh`](../../failover_lib.sh),
which stays in `scripts/` because `tests/failover/run_tests.sh` sources it.
These scripts find it through
`$PBS_O_WORKDIR/torchtitan/experiments/ezpz/scripts/`, so submit them from the
repo root. The `scripts/oneoff/{80b-scaling,2b-scaling-failover}/` wrappers and
`../umbrella-2026-08-10/submit_agpt_multi_aurora_venv_failover.sh` call them
here.

Design and failure taxonomy:
[`docs/guides/bad-node-failover.md`](../../../docs/guides/bad-node-failover.md).
