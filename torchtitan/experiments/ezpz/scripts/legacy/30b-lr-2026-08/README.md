# Archived: 30B LR / optimizer-comparison campaign (Aug-Oct 2026)

Moved here on 2026-12-04 (batch B6 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They ran the torch 2.13 checkout `.venv` with old
batch flags, read Sunspot paths that are hard-coded for that campaign, and are
not maintained.

| Script | Use |
|---|---|
| `submit_lrf_umbrella_30b.sh`, `smoke-30b-compile-lrf.sh` | 30B LR-finder umbrella and its compile smoke |
| `plot_lrfind_30b.py` | 30B LR-finder figures |
| `plot_optcmp.py`, `make_optcmp_report.py`, `gen_optcmp_report_nohdf5.py` | AdamW / Mano / SophiaG comparison figures and W&B report |
| `optcmp_probe.sh`, `pbs_quota_probe.sh`, `lm-probe.sh`, `zsmoke_report.py` | Status probes for the comparison runs |

Two scripts from this campaign stay in `scripts/`:
`fixed_lr_30b_sunspot.pbs` (named by `scripts/submit_fixed_lr_sirius.sh`) and
`submit_lr_finder_30b_aurora.sh` (pinned by
`torchtitan/experiments/ezpz/tests/test_lr_finder_fail_closed.py`).

Records:
[`docs/experiments/optimizer-comparison/README.md`](../../../docs/experiments/optimizer-comparison/README.md),
[`docs/experiments/lr-finder/agpt/2026-08-23-30b-gbs960-three-optimizers.md`](../../../docs/experiments/lr-finder/agpt/2026-08-23-30b-gbs960-three-optimizers.md),
[`docs/experiments/lr-finder/agpt/2026-08-30-30b-gbs960-muon.md`](../../../docs/experiments/lr-finder/agpt/2026-08-30-30b-gbs960-muon.md),
[`docs/summaries/2026-08-29.md`](../../../docs/summaries/2026-08-29.md).
