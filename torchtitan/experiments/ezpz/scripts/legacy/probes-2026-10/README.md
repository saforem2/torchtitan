# Archived: resolved-bug probes (Jun-Oct 2026)

Moved here on 2026-12-04 (batch B7 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. Each probed one bug that has since been resolved
or written up; they run the checkout `.venv` with old flags and are not
maintained.

| Script | Probe |
|---|---|
| `moe-tp2-probe.sh`, `agpt-vs-moe-tp2.sh`, `agpt-moe-probe.sh` | MoE TP=2 `wo` placement / 3D unflatten bug, Oct 2026 |
| `ccl-op-sync-graph.sh` | Whether `CCL_OP_SYNC=1` lets an XPU graph capture a oneCCL collective |

Record:
[`docs/guides/known-bugs/moe-tp2-wo-placement.md`](../../../docs/guides/known-bugs/moe-tp2-wo-placement.md).
