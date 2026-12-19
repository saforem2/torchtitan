# Archived: Polaris 20B eval tokenizer verification (Aug 2026)

Moved here on 2026-12-04 (batch B8 of
[`scripts-audit-2026-12-04.md`](../../../docs/ops/scripts-audit-2026-12-04.md)).

`polaris_20b_eval_llama2tok_verify.sh` is historical: a one-off check that the
Polaris 20B eval gibberish came from a Llama-2 vs Gemma tokenizer mismatch. It
is not maintained. Its fallback `scripts/eval/polaris_20b_eval_llama2tok_verify2.sh`
and the sweep `scripts/eval/polaris_20b_eval_sweep.sh` (named by
`scripts/eval/polaris_20b_eval_step.sh`) stay in `scripts/eval/`.

Record:
[`docs/guides/known-bugs/polaris-20b-tokenizer-mismatch.md`](../../../docs/guides/known-bugs/polaris-20b-tokenizer-mismatch.md).
