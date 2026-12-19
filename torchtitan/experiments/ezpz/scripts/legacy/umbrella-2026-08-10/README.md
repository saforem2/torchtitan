# Archived: multi-chain umbrella launchers, June-October 2026

Moved here on 2026-12-04 (batch B1 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical and not maintained. They pass the old batch
flags (`--training.local-batch-size`, `--training.global-batch-size`,
`--training.seq-len`, `--lr-scheduler.*`), which HEAD rejects, so they only
run from a pre-#4121 checkout. Production now runs
[`submit/aurora/umbrella-20261130.pbs`](../../../submit/aurora/umbrella-20261130.pbs):
one multi-seat PBS job, pinned worktrees, `ezpz launch --auto-retry` per seat
plus a relaunch supervisor (see [`scripts/FAILOVER.md`](../../FAILOVER.md)).

| Script | Role | In use |
|---|---|---|
| `submit_agpt_multi_aurora_venv_failover.sh` | First umbrella: N chains in one allocation, each run by a `failover-bash-2026-06/` child script | 2026-06-26 .. 2026-07-06 |
| `smoke_multi_autoretry.sh` | Small-scale smoke of the native auto-retry umbrella (job `8639375`) | 2026-07-02 |
| `submit_agpt_multi_autoretry.sh` | Native `ezpz launch --auto-retry` umbrella; per-trainer overrides (stage-2 CPT seat) | 2026-07-06 .. 2026-10 |
| `submit_agpt_successor_3seat_ezpz0292.pbs`, `submit_agpt_20b_512_256_ezpz0292.pbs` | Sept-2026 successor wrappers around `submit_agpt_multi_autoretry.sh` | 2026-09 .. 2026-10 |

Path notes:

- `submit_agpt_multi_aurora_venv_failover.sh` execs its children from
  `scripts/legacy/failover-bash-2026-06/` under each trainer's workdir.
- The two `*_ezpz0292.pbs` wrappers exec `submit_agpt_multi_autoretry.sh` at
  its old path inside the pinned clone `torchtitan-umbrella-ezpz0292` and
  check its SHA, so that path is left as it ran. Their
  `.venv-{20b,2b}-prod-ezpz0292-*` archives are gone from Aurora.

Records:
[`20260626-512n-sneak-umbrella-walltime.md`](../../../docs/experiments/agpt/aurora/20260626-512n-sneak-umbrella-walltime.md),
[`20260702-multi-autoretry-umbrella-smoke.md`](../../../docs/experiments/agpt/aurora/20260702-multi-autoretry-umbrella-smoke.md).
