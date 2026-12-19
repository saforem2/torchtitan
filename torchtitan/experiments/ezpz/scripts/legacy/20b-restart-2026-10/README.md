# Archived: October 2026 20B restart / boost campaign

Moved here on 2026-12-04 (batch B3 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They use old CLI flags and runtime archives
(`.venv-20b-prod-ezpz0292-*`, `.venv-20b-s3000-rearm`,
`.venv-20b-restart-20261029`) that no longer exist on Aurora, and they are not
maintained. The work they did now runs as umbrella seats in
`submit/aurora/umbrella-*.pbs`.

| Script | Campaign |
|---|---|
| `smoke_20b_fixedpos_restart.pbs`, `preflight_legacy_20b_restart.py` | 20B fixedpos restart canary, Oct 2026 |
| `smoke_agpt_20b_s3000_rearm.pbs`, `submit_agpt_20b_s3000_rearm.pbs` | 20B `step-3000` rearm fork, Oct 2026 |
| `smoke_position_fix.sh` | BlendCorpus resume-position smoke, Oct 2026 |
| `survey_nodes.sh`, `resubmit_rescaled.sh` | Sunspot node-reachability survey and the rescaled 80B capture resubmit (Oct 2026) |

Record: [`docs/production/2026-10-29-20b-restart.md`](../../../docs/production/2026-10-29-20b-restart.md).

`tests/test_restart_canary_preflight.py` still runs the canary's
pre-allocation guards from this directory.
