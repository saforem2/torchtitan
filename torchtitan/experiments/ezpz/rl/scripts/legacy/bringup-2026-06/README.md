# Archived: RL / GRPO bring-up on XPU (Jun-Jul 2026)

Moved here on 2026-12-04 (batch B8 of
[`scripts-audit-2026-12-04.md`](../../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They ran the 2026-06/07 bring-up stacks (the
checkout `.venv`, the early `venvs/rl-*` builds, the `next-eval` queue that
Aurora has since retired), use old flags, and are not maintained. The current
RL entry points are documented in
[`docs/production/rl/README.md`](../../../../docs/production/rl/README.md).

| Script | Use |
|---|---|
| `device.sh`, `device_baseline.sh`, `device_lustre.sh`, `device_baseline_lustre.sh`, `device_mismatch.py`, `chat_template.sh`, `sft_aurora2b.sh` | FSDP device-mismatch and chat-template diagnostics, Jun 2026 |
| `qwen3_vllm_server_smoke.sh`, `grpo_3n_multinode_validate.sh`, `aurora2b_sft_arithmetic_8n.sh`, `aurora2b_sft_arithmetic_vllm_xnode.sh`, `aurora2b_gsm8k_reason_grpo_{fast,smoke,xnode}.sh` | TRL GRPO smokes and multi-node validation, Jun-Jul 2026 |
| `monarch_smoke.{py,sh}`, `grpo_monarch_torch213_smoke.sh`, `grpo_qwen3_smoke.sh` | Monarch / upstream RL port smokes, Jun-Jul 2026 |
| `s4_agpt2b.sh`, `rl_feed.sh`, `rl_feed3.sh` | agpt-2b GRPO+LoRA repro launcher and reward feeds, Jul 2026 |

`device_mismatch.py` used to run as `python -m ...rl.scripts.diag.device_mismatch`;
this directory is not an importable package, so `device.sh` and
`device_lustre.sh` now run it by file path.

Left in their original directories because current scripts name them:
`rl/scripts/diag/grpo_aurora2b.sh` and
`rl/scripts/grpo_lora_agpt2b_patches/stage_agpt2b.sh`.

Records:
[`docs/production/rl/trl.md`](../../../../docs/production/rl/trl.md),
[`docs/production/rl/2026-07-06_multinode-grpo-root-cause.md`](../../../../docs/production/rl/2026-07-06_multinode-grpo-root-cause.md),
[`docs/production/rl/history/README.md`](../../../../docs/production/rl/history/README.md).
