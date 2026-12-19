# Archived: 80B campaign (May-Jul 2026)

Moved here on 2026-12-04 (batch B5 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They ran the torch 2.13 checkout `.venv` with
old batch flags, so they do not run against HEAD, and they are not maintained.
80B is not in production.

| Script | Run |
|---|---|
| `submit_80b_bisect.sh`, `submit_50b_wide_2n_t213.sh` | DeviceMesh-in-saved-tensors bisect across the 80B family, May 2026 |
| `submit_80b_no_compile_t213.sh` | 4N TP=2 compile-off smoke, May-Jun 2026 |
| `smoke_agpt_tp2.sh` | 2N TP=2 smoke used during upstream syncs |
| `submit_80b_convergence.sh`, `run_80b_convergence.sh` | 80B convergence run at GBS 6144, Jun-Jul 2026 |

Records:
[`docs/experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md`](../../../docs/experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md),
[`docs/experiments/agpt/sunspot/20260602-smoke-n4-80b-tp2-xccl-workaround.md`](../../../docs/experiments/agpt/sunspot/20260602-smoke-n4-80b-tp2-xccl-workaround.md),
and `docs/journal.md` (May 2026 entries). The journal's relative links to these
scripts still point at `scripts/`; the journal is not rewritten.
