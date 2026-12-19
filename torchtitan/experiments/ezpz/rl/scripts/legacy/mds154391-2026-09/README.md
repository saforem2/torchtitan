# Archived: MDS154391 reproduction lineage (Sep 2026)

Moved here on 2026-12-04 (batch B9 of
[`scripts-audit-2026-12-04.md`](../../../../docs/ops/scripts-audit-2026-12-04.md)).

These scripts are historical. They are the September 2026 SFT -> GRPO ->
Stage-3 STaR -> Stage-4 lineage on the 2B MDS step-154391 base, run with the
venvs and flags of that month, and they are not maintained. The current 2B
post-training path is in
[`docs/production/POST-TRAINING-2B.md`](../../../../docs/production/POST-TRAINING-2B.md).

| Script | Stage |
|---|---|
| `agpt2b_mds154391_broad_sft*`, `agpt2b_mds154391_pretokenize_tulu_math_uc_mix_1n.pbs`, `agpt2b_mds154391_alphabet_*`, `agpt2b_mds154391_b3_*`, `agpt2b_mds154391_eval_step_1n.pbs`, `agpt2b_general_sanity_1n.pbs` | Stage-1/2 SFT and evals |
| `agpt2b_mds154391_stage2_grpo20.pbs`, `agpt2b_mds154391_grpo20_eval_1n.pbs`, `agpt2b_mds154391_stage2_eval_1n.pbs`, `agpt2b_robust_v3_bounded_grpo.pbs`, `agpt2b_sft100_auto_sync.pbs`, `agpt2b_stage2_continue_gsm8k_2n.pbs`, `agpt2b_model_interpolate_1n.pbs` | Stage-2 GRPO, continuation and interpolation |
| `mds_stage3_*`, `qwen_direct_control.py`, `stage3_star_*.pbs`, `stage3_star_sft_2n.sh` | Stage-3 STaR generation, rollout and SFT |
| `agpt2b_stage4_instruction_gate_1n.pbs` | Stage-4 instruction gate |

`rl/scripts/stage3_star_generate.py` and `rl/scripts/stage3_star_verify.py`
stay in `rl/scripts/`: unit tests import them as package modules
(`torchtitan/experiments/ezpz/tests/test_stage3_star_*.py`), `rl/datasets_sft.py` names
the generator, and `stage3_star_sft_2n.sh` runs the verifier with `python -m`.

`tests/test_grain_checkpoint.py` still reads the two `broad_sft` launchers
from this directory.

Records:
[`docs/experiments/2026-09-25-mds154391-stage3-star.md`](../../../../docs/experiments/2026-09-25-mds154391-stage3-star.md),
[`docs/experiments/2026-09-26-agpt2b-stage4-metamath.md`](../../../../docs/experiments/2026-09-26-agpt2b-stage4-metamath.md),
[`docs/production/rl/grpo/torch214-reproduction.md`](../../../../docs/production/rl/grpo/torch214-reproduction.md).
