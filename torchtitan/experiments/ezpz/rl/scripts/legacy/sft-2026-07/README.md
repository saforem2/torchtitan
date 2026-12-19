# Archived: earlier 2B SFT campaigns (Jun-Sep 2026)

Moved here on 2026-12-04 (batch B8 of
[`scripts-audit-2026-12-04.md`](../../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They ran the checkout `.venv` with old flags
against base checkpoints and datasets of that period, and are not maintained.

| Script | Campaign |
|---|---|
| `aurora2b_metamathqa_32n.sh` | 2B SophiaG MetaMathQA SFT, Jun 2026 |
| `aurora2b_tulu_mix_32n_gbs6144.sh`, `agpt2b_v2_256n_tulu_mix_32n_gbs6144.sh`, `_smoke_agpt_2b_hf_n2.sh` | 2B tulu-math-uc-mix SFT (MDS and v2-256N bases), Jun-Jul 2026 |
| `agpt2b_gs138650_tulu_math_uc_mix_32n_gbs6144.sh`, `_diag_bigmix_2n_len1024.sh`, `_diag_bigmix_scale_len1024.sh`, `_debug_v2base_fsdp_packing_2n.sh`, `_prebuild_openmath_mix_1n.sh`, `_smoke_pretokenize_roundtrip_1n.sh` | 32N big-mix SFT and its tokenize/oneCCL diagnostics, Jul 2026 |
| `agpt2b_metamath_gsm_pretokenize_1n.pbs`, `agpt2b_metamath_gsm_distill_2n.pbs` | Stage-4 MetaMath/GSM distill, Sep 2026 |
| `eval_ifeval_grpo_8672.sh` | IFEval wrapper for GRPO job 8672 |

Left in `rl/scripts/sft/` because current scripts name them:
`_pretokenize_tulu_math_uc_mix_1n.sh` (prerequisite of
`agpt2b_gs138650_tulu_math_uc_mix_8n_gbs6144.sh`),
`_smoke_agpt2b_v2_256n_tulu_mix_n2.sh` (named by
`scripts/sft_mcq_probe_smoke_2n.sh`) and `aurora2b_gsm8k_r1cot_sft.sh` (named
by `aurora2b_gsm8k_r1cot_sft_2n.sh`).

Records:
[`docs/experiments/agpt/sunspot/20260608-sft-2b-sophiag-metamathqa-n32.md`](../../../../docs/experiments/agpt/sunspot/20260608-sft-2b-sophiag-metamathqa-n32.md),
[`docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md`](../../../../docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md),
[`docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md`](../../../../docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md),
[`docs/production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md`](../../../../docs/production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md),
[`docs/experiments/2026-09-26-agpt2b-stage4-metamath.md`](../../../../docs/experiments/2026-09-26-agpt2b-stage4-metamath.md).
