# Archived: 2B data-mix / anneal A/B and MoE smoke (Jun-Jul 2026)

Moved here on 2026-12-04 (batch B7 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They run the checkout `.venv` with old batch
flags and are not maintained.

| Script | Use |
|---|---|
| `anneal_ab.sh`, `mix_ab.sh` | 2B MDS anneal and data-mix A/B arms, Jul 2026 |
| `submit_moe_smoke.sh` | MoE xccl split-group workaround smoke, Jun 2026 |

The anneal verdict script, `scripts/eval/anneal_ab_verdict.py`, stays in place
because `scripts/eval/held_out_math_valloss.py` points to it.

Records:
[`docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md`](../../../docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md),
[`docs/experiments/moe/sunspot/20260602-smoke-n2-xccl-split-workaround.md`](../../../docs/experiments/moe/sunspot/20260602-smoke-n2-xccl-split-workaround.md).
