# Stale-script audit, 2026-12-04

Scope: every tracked `.sh`/`.pbs`/`.py` under `torchtitan/experiments/ezpz/{scripts,submit,rl/scripts,moe_runs}` (470 files) on `ezpz-followups-20261204`. Nothing was moved, edited or deleted; this is input for that decision.

## Summary

| Class | Files |
|---|---:|
| KEEP-CURRENT | 163 |
| FIX | 9 |
| ARCHIVE | 202 |
| DELETE-CANDIDATE | 96 |
| **Total** | **470** |

| Directory | KEEP-CURRENT | FIX | ARCHIVE | DELETE-CANDIDATE |
|---|---:|---:|---:|---:|
| `moe_runs` | 2 | 0 | 0 | 0 |
| `rl/scripts` | 45 | 0 | 69 | 10 |
| `scripts (other)` | 79 | 7 | 52 | 15 |
| `scripts/eval` | 33 | 2 | 9 | 34 |
| `scripts/legacy/root-pbs` | 0 | 0 | 21 | 32 |
| `scripts/oneoff` | 0 | 0 | 31 | 5 |
| `submit` | 4 | 0 | 20 | 0 |

### Method and caveats

- Ground truth: `docs/AURORAGPT_STATE.md` (s4 runbook, s5 post-training, s6 evals, s7 performance, s8 TODOs), `docs/production/README.md`, `submit/README.md`, `scripts/FAILOVER.md`, `docs/upstream-sync.md`, `AGENTS.md`.
- **Last touched** is `git log -1 --format=%cs`. Two mass commits distort it: `ba55af018` (2026-10-16, a squash of 365 of these files) and `57380106d` (2026-12-04, preflight-gate header sweep of 24 PBS files). The value in parentheses is the last commit that is not one of those sweeps (or `a2b6c3f45`/`6aaa4b207` chart style, `2e170d6fc` root-PBS move); `squash` means no history survives after the 2026-10-16 squash. 348 of 470 files are in that state.
- **Inbound refs** counts tracked `.md/.sh/.pbs/.py/.toml/.json/.txt` files under `experiments/ezpz/`, root `.claude/` and `AGENTS.md` that contain the basename (self excluded). It is a mention count, not a link count. `*` marks basenames that exist twice in scope (v1 `submit_agpt_*.sh` in `aurora/` and `sunspot/`, `stage_agpt2b.sh`, `__init__.py`), where the count is shared. Brace-form mentions (`submit_agpt_{2b,20b,80b}_...`) are not matched; the batch notes below add the ones that matter.
- Old batch flags were not treated as evidence on their own. Scripts that run a pinned worktree (`CLI_DIALECT` in the umbrellas, the historical-anchor benchmarks that check out old commits) are classed on their purpose.
- Cluster paths were checked read-only on 2026-12-04: one `ssh aurora` (`aurora-uan-0010`, 129 paths) and one `ssh sunspot` (`sunspot-uan-0002`, 139 paths), plus one Polaris check (`polaris-login-02`: `venvs/lm-eval` exists, so the Polaris eval scripts are fine). Findings that matter: Aurora has `/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16` (a torch 2.16 venv) and `torchtitan-ezpz/.venv` (2.13); the `.venv-{2b,20b}-prod-ezpz0292-*.tar.gz`, `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` named by B1/B3 scripts are absent from the Aurora checkout root; Sunspot has no `/opt/cray/pals/1.8/bin/mpiexec` (login node has `/opt/cray/pals/bin/mpiexec`), which three B9 `.pbs` files hard-code.
- `scripts/check_doc_links.sh` checks `](../...md)` targets and `experiments/ezpz/docs/...` paths named in code. It does **not** check links or paths that point at scripts, so it will pass after a script move that breaks docs. Use `git grep -n <basename>` over the files listed in each batch below.
- Tests that pin script paths (they fail if a pinned file moves): `tests/test_launcher_contracts.sh` (`submit_agpt_multi_autoretry.sh`, both `*_ezpz0292.pbs`, `sync_dcp_resume_sunspot.sh`, the two `probe_30b_*` scripts, the two dense/MoE `.pbs`, `agpt2b_gs138650_tulu_math_uc_mix_8n_gbs6144.sh`, both `sync_agpt2b_*weight_sync_sunspot.sh`); `tests/test_restart_canary_preflight.py` (`scripts/aurora/smoke_20b_fixedpos_restart.pbs`); `tests/failover/run_tests.sh` (`failover_lib.sh`); `tests/test_freeze_matched_dense_moe.py`.

## `next-eval` queue (retired)

Aurora retired `next-eval` (`docs/journal.md` L1850): `qsub` accepts jobs there but they never run.

Scripts in scope: no tracked script has `#PBS -q next-eval` or a `QUEUE` default of `next-eval` any more (`git grep next-eval` over the four directories, including `scripts/legacy/`). The remaining hits:

| Script | Hit | Class |
|---|---|---|
| `scripts/submit_lr_finder_olmo2tok_aurora.sh` | Header moved to `-q prod` but keeps `select=64` (below `prod`'s 256N floor per the AGENTS.md queue table) and defaults `LRF_VENV_SRC` to the next-eval TEST-image archive `.venv.next-eval.tar.gz` (L100) | FIX (see below) |
| `scripts/run_lr_finder.sh` | Comments L105, L122, L142-143 describe next-eval as a live destination | FIX (folded into its row) |
| `scripts/sync_smoke_aurora.sh` | L11 comment only ("not next-eval") | KEEP |
| `scripts/eval/prod-chain/mmlu5-per-tile.pbs` | not audited for this criterion; owned by another agent's fix in progress | KEEP |

Docs that still present `next-eval` as a current Aurora queue (not edited here):

| Doc | Line(s) | Wording |
|---|---|---|
| `docs/guides/aurora-quickstart-tarball.md` | 15 | "`-q next-eval` was required for PyTorch 2.10 on Aurora" |
| `docs/production/rl/monarch.md` | 321-371 | Section "Aurora `next-eval`: current runtime contract", with `#PBS -q next-eval` and the `.venv.next-eval` archive (contradicts its own L16 "Aurora `prod` (was `next-eval`)") |
| `docs/production/rl/README.md` | 7, 41, 153 | "`next-eval` runtime/preflight requirements", "Aurora `next-eval` has a defined runtime contract", "the Aurora `next-eval` production runtime" |
| `docs/production/rl/trl.md` | 9 | banner points to the runtime "on Aurora `next-eval`" |
| `docs/production/rl/2026-07-06_multinode-grpo-root-cause.md` | 8 | "Its runtime and Aurora `next-eval` requirements supersede..." |
| `docs/production/rl/history/README.md` | 10 | "the current Aurora `next-eval` runtime" |
| `docs/production/rl/history/{2026-06-14_monarch-torch213-deep-dive,2026-07-19_monarch-single-host-grpo,grpo-lora-agpt2b-repro,vllm-xpu-investigation,vllm-xpu-wiring-plan}.md` | 5-9 | banners pointing at the "current" Aurora `next-eval` contract |

Dated records (summaries, session-state, experiment reports, `claude-sessions.md`) mention `next-eval` as it was at the time and are not listed.

## FIX

Ordered by value. Each is still wanted and broken against HEAD or its environment.

| # | Path | Last touched | Inbound refs | Reason | Proposed fix |
|---|---|---|---|---|---|
| 1 | `scripts/submit_agpt_2b_autoretry.sh` | 2026-12-04 | 18 (`docs/AURORAGPT_STATE.md`) | HEAD flags (`dffc44439`) but hard-codes `.venv`/`.venv.tar.gz` (L135-136); Aurora `.venv` is torch 2.13, so on HEAD it cannot run. The 20B/80B siblings already take `VENV_DIR` | Port the 20B script's `VENV_DIR` block (L144-175) so a torch>=2.16 venv can be passed; verified candidate on Aurora: `/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16` |
| 2 | `scripts/run_lr_finder.sh` | 2026-10-16 (squash) | 9 (`docs/AURORAGPT_STATE.md`) | Emits HEAD token flags (L455, L544-546) but sources `.venv` (torch 2.13 on Aurora) and its comments cite the removed `submit_agpt_2b_aurora_venv.sh` (L37, L46-47) and `--training.global-batch-size` (L316) | Default `LRF_VENV_SRC`/venv to a torch>=2.16 venv (Aurora `xpu-torch216-sync-5a7a622f16` exists); rewrite the L37/L46/L316 comments to the token-unit flags |
| 3 | `scripts/submit_lr_finder_olmo2tok_aurora.sh` | 2026-10-19 | 1 (`docs/guides/running-with-newer-pytorch.md`) | Built for the retired `next-eval` queue (journal L1850). Header now says `-q prod` with `select=64`, but per the AGENTS.md queue table `prod` routes only 256-1024N (`small`), so a 64N/6h job has no valid queue (unverified inference: not submitted). `LRF_VENV_SRC` (L100) still defaults to the next-eval TEST-image archive `runs/agpt-2b-v2/torchtitan-ezpz/.venv.next-eval.tar.gz` (exists), a torch 2.13 runtime, while `run_lr_finder.sh` now emits HEAD token flags | Pick a queue that takes the shape: `prod` at >=256N, or `capacity` at <=16N (GBS 6144 = 16N x 12 x LBS 2 x GAS 16); default `LRF_VENV_SRC` to a torch>=2.16 venv; drop the next-eval rationale in L22-37 |
| 4 | `scripts/prewarm_blendcorpus_cache.sh` | 2026-10-16 (squash) | 9 (`docs/AURORAGPT_STATE.md`) | STATE s4 runbook step; runs this checkout with `--training.seq-len` (L156, rejected on HEAD) from `.venv` (2.13). The blendcorpus cache hash must match the code that later reads it, i.e. the seat's pinned worktree | Add `PREWARM_SRC` (worktree path) + `CLI_DIALECT` switch copied from `umbrella-20261130.pbs` (legacy batch flags for `dc6c150`/`151f305`, token flags for HEAD) |
| 5 | `scripts/prewarm_blendcorpus_singlerank.sh` | 2026-10-16 (squash) | 3 (`docs/experiments/agpt/aurora/20260628-80b-autoretry-blendcorpus-race-fix.md`) | Same as `prewarm_blendcorpus_cache.sh`: `--training.global-batch-size`/`--training.seq-len` (L118-119) on the checkout's `.venv` | Same `PREWARM_SRC` + `CLI_DIALECT` change; or fold into `prewarm_blendcorpus_cache.sh` as `PREWARM_NPROC=1` and delete |
| 6 | `scripts/bitwise_sync_check.sh` | 2026-10-16 (squash) | 7 ([Aurora handoff](../session-state/HANDOFF-aurora-2026-08-26.md)) | The agpt bitwise before/after gate the sync protocol asks for; both HEAD and pre-merge worktrees run old flags (L179-181) on a symlinked `.venv` (L105-106, torch 2.13). A post-#4121 pre-merge SHA rejects them | Add `CLI_DIALECT` per phase (token flags when the SHA contains #4121) and a `SMOKE_VENV` default matching `sync_smoke_sunspot.sh`; or fold into `moe_ab_check.sh` with `CONFIG=agpt_*` |
| 7 | `scripts/sft_mcq_probe_smoke_aurora.sh` | 2026-11-19 | 2 (`docs/AURORAGPT_STATE.md`) | Comment names a Sunspot base at `/lus/tegu/projects/datasets/datasets/outputs/evals/cpt-fwe/step-136800/hf` (L19) that does not exist; the job itself needs `MDS154391_SFT_BASE` (unset by default) and exits early | Fix the L19 path; stage an Aurora HF base and set the default, or mark the script Sunspot-only and point at `sft_mcq_probe_smoke_2n.sh` |
| 8 | `scripts/eval/eval_cot_sft_probe.sh` | 2026-11-18 | 1 (`docs/AURORAGPT_STATE.md`) | Usage examples `outputs/sft/agpt2b-sft-checkpoint-{93,900}-hf` (L71-72) are missing on Sunspot; the real export is `outputs/sft/agpt-2b-gs138650-tulu-math-uc-mix-8n-gbs6144/checkpoint-900-hf` (exists) | Replace the two example paths with the existing checkpoint dirs |
| 9 | `scripts/eval/eval_cpt_fwe_commonsense_sweep.sh` | 2026-12-04 (2026-11-18) | 2 (`docs/AURORAGPT_STATE.md`) | Usage example `CKPT=.../outputs/evals/cpt-fwe/step-74400/hf` (L19) does not exist on Sunspot (checked 2026-12-04) | Repoint the example to an existing export (`step-136800/hf` lives under `/home/foremans/torchtitan/outputs/evals/cpt-fwe/`, per the sibling script's comment) |

Not FIX, recorded for completeness: `eval_cpt_fwe_mmlu_{aurora,sunspot}.sh` reference `/opt/intel/pti-gpu/lib64` (absent on both machines) but guard it with `[ -d ]`; `submit_agpt_{20b,80b}_autoretry.sh` default `VENV_DIR=.venv` (2.13 on Aurora) but take a `VENV_DIR` override, and the docs already say they need a 2.16 venv.

## ARCHIVE

`scripts/legacy/` today holds one bucket, `legacy/root-pbs/` (53 files moved by #54), with a README that states the files are provenance, not templates. Two docs link into it (`docs/experiments/lr-finder/agpt/2026-08-23-30b-mano-sunspot.md`, `docs/guides/known-bugs/dead-cli-flags-in-repo-root-pbs.md`) and two scripts read from it (`scripts/cluster/*.sh`). The proposed moves follow the same pattern: one `scripts/legacy/<campaign>/` (or `rl/scripts/legacy/<campaign>/`) directory per batch, each with a short README. Rows marked `B0 archive in place` are already segregated (`submit/aurora/` earlier umbrellas, v1 launchers, `oneoff/`, `legacy/root-pbs/`) and are documented where they sit; moving them buys nothing and breaks links.

| Path | Last touched | Inbound refs | Reason | Proposed action | Batch |
|---|---|---|---|---|---|
| `scripts/eval/oneoff/eval-20b-256n-tail-6900-7800.sh` | 2026-10-16 (squash) | 1 (`scripts/eval/oneoff/eval-20b-512n-tail-6550-7100.sh`) | Eval backfill/re-eval one-off named by an eval or experiment doc | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/eval/oneoff/eval-backfill-2b-256n-tail-86500-92859.sh` | 2026-10-16 (squash) | 2 (`docs/AURORAGPT_STATE.md`) | Eval backfill/re-eval one-off named by an eval or experiment doc | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/eval/oneoff/eval-mds-mmlu-7770B.sh` | 2026-10-16 (squash) | 1 (`docs/journal.md`) | Eval backfill/re-eval one-off named by an eval or experiment doc | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/eval/oneoff/eval-mmlu-harness-check.sh` | 2026-10-16 (squash) | 2 (`docs/meeting-notes/agpt-sync.md`) | Eval backfill/re-eval one-off named by an eval or experiment doc | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/eval/oneoff/reeval-ropefix-sweep.sh` | 2026-10-16 (squash) | 6 (`docs/experiments/agpt/aurora/20260816-arc-c-decay-vs-rope-permute.md`) | Eval backfill/re-eval one-off named by an eval or experiment doc | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/eval/oneoff/ropefix_sweep_status.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260816-arc-c-decay-vs-rope-permute.md`) | Eval backfill/re-eval one-off named by an eval or experiment doc | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/legacy/root-pbs/30b_converge.pbs` | 2026-10-29 (squash) | 3 (`scripts/legacy/root-pbs/30b_long.pbs`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/30b_long.pbs` | 2026-10-29 (squash) | 2 (`docs/production/agpt/30b-exp/exp08-convergence.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/30b_long2.pbs` | 2026-10-29 (squash) | 1 (`docs/production/agpt/30b-exp/exp08-convergence.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/30b_long3.pbs` | 2026-10-29 (squash) | 1 (`scripts/legacy/root-pbs/30b_long4.pbs`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/30b_long4.pbs` | 2026-10-29 (squash) | 2 (`docs/production/agpt/30b-exp/exp08-convergence.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/30b_mano_lrfind.pbs` | 2026-10-29 (squash) | 1 (`docs/experiments/lr-finder/agpt/2026-08-23-30b-mano-sunspot.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_bisect.pbs` | 2026-10-29 (squash) | 1 (`scripts/legacy/root-pbs/80b_capture16.pbs`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_capture.pbs` | 2026-10-29 (squash) | 1 (`scripts/cluster/survey_nodes.sh`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_capture_matched.pbs` | 2026-10-29 (squash) | 1 (`docs/guides/known-bugs/warmup-clamp-silently-voids-short-reproductions.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_capture_rescaled.pbs` | 2026-10-29 (squash) | 5 ([Claude session log](../records/claude-sessions.md)) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_capture_rescaled2.pbs` | 2026-10-29 (squash) | 1 (`docs/experiments/80b-gbs-vs-dp-separation.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_depth_bisect.pbs` | 2026-10-29 (squash) | 1 (`docs/guides/known-bugs/80b-nan-what-we-know.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_gbs_arm.pbs` | 2026-10-29 (squash) | 1 (`docs/experiments/80b-gbs-vs-dp-separation.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/80b_rc_smoke.pbs` | 2026-10-29 (squash) | 1 (`scripts/legacy/root-pbs/80b_capture16.pbs`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/diagsmoke.pbs` | 2026-10-29 (squash) | 1 (`docs/guides/known-bugs/dead-cli-flags-in-repo-root-pbs.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/eval30b.pbs` | 2026-10-29 (squash) | 5 (`docs/meeting-notes/agpt-sync.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/lrfind_opt.pbs` | 2026-10-29 (squash) | 5 (`docs/experiments/lr-finder/agpt/2026-08-30-30b-gbs960-muon.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/mmlu_format.pbs` | 2026-10-29 (squash) | 1 (`scripts/legacy/root-pbs/mmlu_format_fast.pbs`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/optcmp.pbs` | 2026-10-29 (squash) | 9 (`docs/experiments/lr-finder/agpt/2026-08-30-30b-gbs960-muon.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/optcmp_smoke.pbs` | 2026-10-29 (squash) | 1 (`docs/experiments/optimizer-comparison/README.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/legacy/root-pbs/sync82_smoke.pbs` | 2026-10-29 (squash) | 2 (`docs/guides/known-bugs/dead-cli-flags-in-repo-root-pbs.md`) | Already archived (#54, 2026-10-29); referenced from docs or `scripts/cluster/*` | No action | B0 archive in place |
| `scripts/oneoff/2b-scaling-failover/n512-failover.sh` | 2026-10-16 (squash) | 1 (`scripts/oneoff/2b-scaling-failover/n256-failover-verify.sh`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n128-det.sh` | 2026-10-16 (squash) | 0 | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n128-smoke.sh` | 2026-10-16 (squash) | 0 | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n128-tp4-fp32-mp.sh` | 2026-10-16 (squash) | 1 (`docs/summaries/2026-06-12.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n16-smoke.sh` | 2026-10-16 (squash) | 5 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n256-det.sh` | 2026-10-16 (squash) | 0 | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n256-smoke.sh` | 2026-10-16 (squash) | 0 | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-det-tight-clip.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-det.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-fp32-dtype.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-fp32-mixed-precision.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-seed-shift.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-smoke-lr1e-7.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-smoke.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-tight-clip.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-tp4-fp32-mp.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-tp4-lbs1.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n32-tp4-lbs2.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n64-det.sh` | 2026-10-16 (squash) | 4 (`docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md`) | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n64-smoke.sh` | 2026-10-16 (squash) | 0 | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/80b-scaling/n64-tp4-fp32-mp.sh` | 2026-10-16 (squash) | 0 | 80B n16..n256 scaling/NaN diagnosis one-offs (docs/experiments/agpt/aurora/20260611-80b-n32-nan-diagnosis.md) | Archive in place (`oneoff/` already segregates them) | B0 archive in place |
| `scripts/oneoff/compare_fp32_norms_ablation.py` | 2026-10-16 (squash) | 3 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/convert_smoke_t4_step9500.sh` | 2026-10-16 (squash) | 1 (`scripts/oneoff/smoke-t4-converted-seed.sh`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/emb_visited_probe.py` | 2026-10-16 (squash) | 1 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/fp32_norms_ablation.py` | 2026-10-16 (squash) | 7 (`docs/experiments/mup/README.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/scale_ulp_probe.py` | 2026-10-16 (squash) | 1 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/submit_emb_freeze_probe.sh` | 2026-10-16 (squash) | 1 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/submit_fp32_norms_ablation.sh` | 2026-10-16 (squash) | 2 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/submit_fp32_norms_qknorm.sh` | 2026-10-16 (squash) | 1 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `scripts/oneoff/submit_fp32_norms_throughput.sh` | 2026-10-16 (squash) | 1 (`docs/production/agpt/30b-exp/exp02-fp32-norms-ablation.md`) | 30B fp32-norms ablation / 2B failover one-off named by docs/production/agpt/30b-exp | Archive in place (`oneoff/`) | B0 archive in place |
| `submit/aurora/followup-umbrella-boost-20261020.pbs` | 2026-10-29 | 4 (`docs/production/followup-umbrella-boost-20261020.md`) | submit/README: earlier umbrella revisions kept as the exact copies those jobs ran | Archive in place (no move): submit/README, STATE and CLAUDE.md cite them at `submit/aurora/` | B0 archive in place |
| `submit/aurora/seat-autoretry-20261111.pbs` | 2026-11-12 | 10 (`docs/AURORAGPT_STATE.md`) | submit/README: earlier umbrella revisions kept as the exact copies those jobs ran | Archive in place (no move): submit/README, STATE and CLAUDE.md cite them at `submit/aurora/` | B0 archive in place |
| `submit/aurora/submit-seats-20261111.sh` | 2026-11-12 | 5 (`docs/AURORAGPT_STATE.md`) | submit/README: earlier umbrella revisions kept as the exact copies those jobs ran | Archive in place (no move): submit/README, STATE and CLAUDE.md cite them at `submit/aurora/` | B0 archive in place |
| `submit/aurora/submit_agpt_20b.sh` | 2026-10-16 (squash) | 3* (`docs/configs/dense.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/submit_agpt_20b_n1024.sh` | 2026-10-16 (squash) | 1* (`submit/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/submit_agpt_20b_n512.sh` | 2026-10-16 (squash) | 4* (`docs/TODO.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/submit_agpt_2b.sh` | 2026-10-16 (squash) | 3* (`docs/configs/dense.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/submit_agpt_2b_n1024.sh` | 2026-10-16 (squash) | 1* (`submit/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/submit_agpt_2b_n512.sh` | 2026-10-16 (squash) | 3* (`docs/production/agpt/historical/v1-bf16/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/submit_benchmark_80b.sh` | 2026-10-16 (squash) | 2* (`submit/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/aurora/umbrella-20261116.pbs` | 2026-11-16 | 8 (`docs/AURORAGPT_STATE.md`) | submit/README: earlier umbrella revisions kept as the exact copies those jobs ran | Archive in place (no move): submit/README, STATE and CLAUDE.md cite them at `submit/aurora/` | B0 archive in place |
| `submit/aurora/umbrella-20261120.pbs` | 2026-11-20 | 9 (`.claude/CLAUDE.md`) | submit/README: earlier umbrella revisions kept as the exact copies those jobs ran | Archive in place (no move): submit/README, STATE and CLAUDE.md cite them at `submit/aurora/` | B0 archive in place |
| `submit/aurora/umbrella-2088n-20261109.pbs` | 2026-11-12 | 9 (`docs/AURORAGPT_STATE.md`) | submit/README: earlier umbrella revisions kept as the exact copies those jobs ran | Archive in place (no move): submit/README, STATE and CLAUDE.md cite them at `submit/aurora/` | B0 archive in place |
| `submit/sunspot/submit_agpt_20b.sh` | 2026-10-16 (squash) | 3* (`docs/configs/dense.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/sunspot/submit_agpt_20b_n1024.sh` | 2026-10-16 (squash) | 1* (`submit/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/sunspot/submit_agpt_20b_n512.sh` | 2026-10-16 (squash) | 4* (`docs/TODO.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/sunspot/submit_agpt_2b.sh` | 2026-10-16 (squash) | 3* (`docs/configs/dense.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/sunspot/submit_agpt_2b_n1024.sh` | 2026-10-16 (squash) | 1* (`submit/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/sunspot/submit_agpt_2b_n512.sh` | 2026-10-16 (squash) | 3* (`docs/production/agpt/historical/v1-bf16/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `submit/sunspot/submit_benchmark_80b.sh` | 2026-10-16 (squash) | 2* (`submit/README.md`) | Legacy v1 torch-2.10 launchers (submit/README 'Legacy v1'); produced the v1 bf16 trajectories | Archive in place (no move): linked from submit/README and the v1 sections of docs/production/agpt | B0 archive in place |
| `scripts/smoke_multi_autoretry.sh` | 2026-12-04 | 6 (`docs/experiments/agpt/aurora/20260702-multi-autoretry-umbrella-smoke.md`) | Header: SUPERSEDED by `umbrella-20261130.pbs`, kept to reproduce the 2026-08..10 umbrellas; old flags without a dialect switch | Move to `scripts/legacy/umbrella-2026-08-10/` with a README | B1 superseded umbrella / multi-chain launchers |
| `scripts/submit_agpt_20b_512_256_ezpz0292.pbs` | 2026-10-16 (squash) | 1 (`tests/test_launcher_contracts.sh`) | Sept-2026 umbrella successors; reference `.venv-{20b,2b}-prod-ezpz0292-f7deda7-20260929.tar.gz`, absent on Aurora (checked) | Move to `scripts/legacy/umbrella-2026-08-10/` | B1 superseded umbrella / multi-chain launchers |
| `scripts/submit_agpt_multi_aurora_venv_failover.sh` | 2026-10-16 (squash) | 5 (`docs/experiments/agpt/aurora/20260626-512n-sneak-umbrella-walltime.md`) | Header: SUPERSEDED by `umbrella-20261130.pbs`, kept to reproduce the 2026-08..10 umbrellas; old flags without a dialect switch | Move to `scripts/legacy/umbrella-2026-08-10/` with a README | B1 superseded umbrella / multi-chain launchers |
| `scripts/submit_agpt_multi_autoretry.sh` | 2026-12-04 | 23 (`README.md`) | Header: SUPERSEDED by `umbrella-20261130.pbs`, kept to reproduce the 2026-08..10 umbrellas; old flags without a dialect switch | Move to `scripts/legacy/umbrella-2026-08-10/` with a README | B1 superseded umbrella / multi-chain launchers |
| `scripts/submit_agpt_successor_3seat_ezpz0292.pbs` | 2026-10-16 (squash) | 1 (`tests/test_launcher_contracts.sh`) | Sept-2026 umbrella successors; reference `.venv-{20b,2b}-prod-ezpz0292-f7deda7-20260929.tar.gz`, absent on Aurora (checked) | Move to `scripts/legacy/umbrella-2026-08-10/` | B1 superseded umbrella / multi-chain launchers |
| `scripts/submit_agpt_20b_aurora_venv_failover.sh` | 2026-10-16 (squash) | 7 (`docs/AURORAGPT_STATE.md`) | AGENTS.md: legacy, retained to reproduce earlier Aurora runs; superseded by `*_autoretry.sh` 2026-06-24. Old flags on this checkout, so they no longer run from HEAD | Move to `scripts/legacy/failover-bash-2026-06/`; keep `failover_lib.sh` in place (tests source it) | B2 bash-failover single-chain launchers |
| `scripts/submit_agpt_2b_aurora_venv_failover.sh` | 2026-10-16 (squash) | 9 (`docs/experiments/agpt/aurora/20260523-failover-silent-hang-recovery-8505298.md`) | AGENTS.md: legacy, retained to reproduce earlier Aurora runs; superseded by `*_autoretry.sh` 2026-06-24. Old flags on this checkout, so they no longer run from HEAD | Move to `scripts/legacy/failover-bash-2026-06/`; keep `failover_lib.sh` in place (tests source it) | B2 bash-failover single-chain launchers |
| `scripts/submit_agpt_80b_aurora_venv_failover.sh` | 2026-10-16 (squash) | 30 (`docs/AURORAGPT_STATE.md`) | AGENTS.md: legacy, retained to reproduce earlier Aurora runs; superseded by `*_autoretry.sh` 2026-06-24. Old flags on this checkout, so they no longer run from HEAD | Move to `scripts/legacy/failover-bash-2026-06/`; keep `failover_lib.sh` in place (tests source it) | B2 bash-failover single-chain launchers |
| `scripts/aurora/preflight_legacy_20b_restart.py` | 2026-11-11 | 0 | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | 2026-10-29 | 1 (`tests/test_restart_canary_preflight.py`) | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/aurora/smoke_agpt_20b_s3000_rearm.pbs` | 2026-10-16 (squash) | 0 | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/aurora/submit_agpt_20b_s3000_rearm.pbs` | 2026-10-29 | 0 | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/cluster/resubmit_rescaled.sh` | 2026-10-29 (squash) | 0 | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/cluster/survey_nodes.sh` | 2026-10-29 (squash) | 3 ([Claude session log](../records/claude-sessions.md)) | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/smoke_position_fix.sh` | 2026-10-19 | 0 | Oct-2026 20B fixedpos restart / `step-3000` rearm / position-fix smokes (docs/production/2026-10-29-20b-restart.md); now run as umbrella seats 0/1/5. `.venv-20b-s3000-rearm` and `.venv-20b-restart-20261029` absent from the Aurora checkout root | Move to `scripts/legacy/20b-restart-2026-10/`; `tests/test_restart_canary_preflight.py` pins `scripts/aurora/smoke_20b_fixedpos_restart.pbs` | B3 October 20B restart / boost campaign |
| `scripts/benchmark_80b.sh` | 2026-10-16 (squash) | 4 (`submit/README.md`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/lr-finder/aurora_sweep.sh` | 2026-10-16 (squash) | 0 | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/plot_2b_100step_prod.py` | 2026-11-18 (squash) | 2 ([Claude session log](../records/claude-sessions.md)) | One-off 2B 100-step production chart (journal, claude-sessions) | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/run_benchmarks.sh` | 2026-10-16 (squash) | 3 ([Claude session log](../records/claude-sessions.md)) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/run_lr_finder_sweep.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/lr-finder/README.md`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/run_scaling_study.sh` | 2026-10-16 (squash) | 2 (`docs/TODO.md`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/run_scaling_study_aurora.sh` | 2026-10-16 (squash) | 6 (`docs/TODO.md`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/submit_2b_scaling_aurora.sh` | 2026-10-16 (squash) | 1 (`scripts/run_scaling_study_aurora.sh`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/submit_remaining_scaling.sh` | 2026-10-16 (squash) | 0 | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/submit_scaling_study.sh` | 2026-10-16 (squash) | 0 | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/submit_scaling_study_aurora.sh` | 2026-10-16 (squash) | 1 (`scripts/submit_2b_scaling_aurora.sh`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/yeet_env_scaling_test.sh` | 2026-10-16 (squash) | 3 (`docs/scaling/yeet_env/README.md`) | Torch-2.10/2.13 scaling, benchmark and early LR sweeps (docs/scaling, docs/TODO.md, journal); `--training.local_batch_size`-style flags, no pin. LR sweeps superseded by `run_lr_finder.sh` | Move to `scripts/legacy/scaling-2026-04/` | B4 2026-04..07 scaling and benchmark studies |
| `scripts/run_80b_convergence.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md`) | 80B DeviceMesh bisect / no-compile smoke / convergence runs (journal, docs/experiments/agpt/sunspot 2026-06); 80B is not in production | Move to `scripts/legacy/80b-2026-05/` | B5 80B campaign (May-Jul 2026) |
| `scripts/smoke_agpt_tp2.sh` | 2026-10-16 (squash) | 1 (`docs/upstream-sync.md`) | 80B DeviceMesh bisect / no-compile smoke / convergence runs (journal, docs/experiments/agpt/sunspot 2026-06); 80B is not in production | Move to `scripts/legacy/80b-2026-05/` | B5 80B campaign (May-Jul 2026) |
| `scripts/submit_50b_wide_2n_t213.sh` | 2026-10-16 (squash) | 1 (`docs/journal.md`) | 80B DeviceMesh bisect / no-compile smoke / convergence runs (journal, docs/experiments/agpt/sunspot 2026-06); 80B is not in production | Move to `scripts/legacy/80b-2026-05/` | B5 80B campaign (May-Jul 2026) |
| `scripts/submit_80b_bisect.sh` | 2026-10-16 (squash) | 1 (`docs/journal.md`) | 80B DeviceMesh bisect / no-compile smoke / convergence runs (journal, docs/experiments/agpt/sunspot 2026-06); 80B is not in production | Move to `scripts/legacy/80b-2026-05/` | B5 80B campaign (May-Jul 2026) |
| `scripts/submit_80b_convergence.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md`) | 80B DeviceMesh bisect / no-compile smoke / convergence runs (journal, docs/experiments/agpt/sunspot 2026-06); 80B is not in production | Move to `scripts/legacy/80b-2026-05/` | B5 80B campaign (May-Jul 2026) |
| `scripts/submit_80b_no_compile_t213.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/sunspot/20260602-smoke-n4-80b-tp2-xccl-workaround.md`) | 80B DeviceMesh bisect / no-compile smoke / convergence runs (journal, docs/experiments/agpt/sunspot 2026-06); 80B is not in production | Move to `scripts/legacy/80b-2026-05/` | B5 80B campaign (May-Jul 2026) |
| `scripts/fixed_lr_30b_sunspot.pbs` | 2026-10-16 (squash) | 2 (`docs/experiments/lr-finder/agpt/data/2026-09-30-30b-sophiag-canary/README.md`) | 30B LR-finder / optcmp / z-loss campaign; underscore old flags (`--training.local_batch_size`) without a pin. Results in docs/experiments/lr-finder and optimizer-comparison | Move to `scripts/legacy/30b-lr-2026-08/` | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/gen_optcmp_report_nohdf5.py` | 2026-10-16 (squash) | 0 | 30B LR-finder / optcmp / z-loss campaign; underscore old flags (`--training.local_batch_size`) without a pin. Results in docs/experiments/lr-finder and optimizer-comparison | Move to `scripts/legacy/30b-lr-2026-08/` | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/lm-probe.sh` | 2026-10-16 (squash) | 1 (`docs/summaries/2026-08-29.md`) | Monitors and chart/report generators of the Aug-2026 30B optcmp / LR campaign (docs/summaries/2026-08-29.md, docs/experiments/optimizer-comparison, lr-finder 30B pages) | Move to `scripts/legacy/30b-lr-2026-08/`; the experiment pages' regenerate commands must follow | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/make_optcmp_report.py` | 2026-10-16 (squash) | 3 (`docs/summaries/2026-08-29.md`) | Monitors and chart/report generators of the Aug-2026 30B optcmp / LR campaign (docs/summaries/2026-08-29.md, docs/experiments/optimizer-comparison, lr-finder 30B pages) | Move to `scripts/legacy/30b-lr-2026-08/`; the experiment pages' regenerate commands must follow | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/oneoff/smoke-30b-compile-lrf.sh` | 2026-12-04 (squash) | 0 | 30B LR-finder / optcmp / z-loss campaign; underscore old flags (`--training.local_batch_size`) without a pin. Results in docs/experiments/lr-finder and optimizer-comparison | Move to `scripts/legacy/30b-lr-2026-08/` | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/optcmp_probe.sh` | 2026-10-16 (squash) | 1 (`docs/summaries/2026-08-29.md`) | Monitors and chart/report generators of the Aug-2026 30B optcmp / LR campaign (docs/summaries/2026-08-29.md, docs/experiments/optimizer-comparison, lr-finder 30B pages) | Move to `scripts/legacy/30b-lr-2026-08/`; the experiment pages' regenerate commands must follow | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/pbs_quota_probe.sh` | 2026-10-16 (squash) | 1 (`docs/summaries/2026-08-29.md`) | Monitors and chart/report generators of the Aug-2026 30B optcmp / LR campaign (docs/summaries/2026-08-29.md, docs/experiments/optimizer-comparison, lr-finder 30B pages) | Move to `scripts/legacy/30b-lr-2026-08/`; the experiment pages' regenerate commands must follow | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/plot_lrfind_30b.py` | 2026-11-18 | 3 (`docs/experiments/lr-finder/agpt/2026-08-23-30b-gbs960-three-optimizers.md`) | Monitors and chart/report generators of the Aug-2026 30B optcmp / LR campaign (docs/summaries/2026-08-29.md, docs/experiments/optimizer-comparison, lr-finder 30B pages) | Move to `scripts/legacy/30b-lr-2026-08/`; the experiment pages' regenerate commands must follow | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/plot_optcmp.py` | 2026-11-18 | 2 (`docs/experiments/optimizer-comparison/README.md`) | Monitors and chart/report generators of the Aug-2026 30B optcmp / LR campaign (docs/summaries/2026-08-29.md, docs/experiments/optimizer-comparison, lr-finder 30B pages) | Move to `scripts/legacy/30b-lr-2026-08/`; the experiment pages' regenerate commands must follow | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/submit_lr_finder_30b_aurora.sh` | 2026-10-16 (squash) | 3 (`agpt/config_registry.py`) | 30B LR-finder / optcmp / z-loss campaign; underscore old flags (`--training.local_batch_size`) without a pin. Results in docs/experiments/lr-finder and optimizer-comparison | Move to `scripts/legacy/30b-lr-2026-08/` | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/submit_lrf_umbrella_30b.sh` | 2026-12-04 (squash) | 0 | 30B LR-finder / optcmp / z-loss campaign; underscore old flags (`--training.local_batch_size`) without a pin. Results in docs/experiments/lr-finder and optimizer-comparison | Move to `scripts/legacy/30b-lr-2026-08/` | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/zsmoke_report.py` | 2026-10-16 (squash) | 0 | 30B LR-finder / optcmp / z-loss campaign; underscore old flags (`--training.local_batch_size`) without a pin. Results in docs/experiments/lr-finder and optimizer-comparison | Move to `scripts/legacy/30b-lr-2026-08/` | B6 30B LR campaign (Aug-Oct 2026) |
| `scripts/agpt-moe-probe.sh` | 2026-10-16 (squash) | 0 | Probes for resolved bugs (MoE TP=2 wo placement, XPU graph + oneCCL); docs/guides/known-bugs links `moe-tp2-probe.sh` | Move to `scripts/legacy/probes-2026-10/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/agpt-vs-moe-tp2.sh` | 2026-10-16 (squash) | 0 | Probes for resolved bugs (MoE TP=2 wo placement, XPU graph + oneCCL); docs/guides/known-bugs links `moe-tp2-probe.sh` | Move to `scripts/legacy/probes-2026-10/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/anneal_ab.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md`) | 2B MDS anneal + data-mix A/B (docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix); old flags, no pin | Move to `scripts/legacy/datamix-2026-07/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/ccl-op-sync-graph.sh` | 2026-10-16 (squash) | 0 | Probes for resolved bugs (MoE TP=2 wo placement, XPU graph + oneCCL); docs/guides/known-bugs links `moe-tp2-probe.sh` | Move to `scripts/legacy/probes-2026-10/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/eval/anneal_ab_verdict.py` | 2026-10-16 (squash) | 1 (`scripts/eval/held_out_math_valloss.py`) | 2B MDS anneal + data-mix A/B (docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix); old flags, no pin | Move to `scripts/legacy/datamix-2026-07/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/mix_ab.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md`) | 2B MDS anneal + data-mix A/B (docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix); old flags, no pin | Move to `scripts/legacy/datamix-2026-07/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/moe-tp2-probe.sh` | 2026-10-16 (squash) | 1 (`docs/guides/known-bugs/moe-tp2-wo-placement.md`) | Probes for resolved bugs (MoE TP=2 wo placement, XPU graph + oneCCL); docs/guides/known-bugs links `moe-tp2-probe.sh` | Move to `scripts/legacy/probes-2026-10/` | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `scripts/submit_moe_smoke.sh` | 2026-10-16 (squash) | 4 (`docs/baselines/README.md`) | MoE smoke on the checkout `.venv` (2.13); HEAD MoE coverage is the `moeep` row of `sync_smoke_alcf.sh` | Move to `scripts/legacy/datamix-2026-07/` (or a `moe-2026-06/` dir) | B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) |
| `rl/scripts/diag/chat_template.sh` | 2026-10-16 (squash) | 0 | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/device.sh` | 2026-10-16 (squash) | 0 | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/device_baseline.sh` | 2026-10-16 (squash) | 0 | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/device_baseline_lustre.sh` | 2026-10-16 (squash) | 0 | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/device_lustre.sh` | 2026-10-16 (squash) | 1 (`rl/scripts/diag/device_baseline_lustre.sh`) | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/device_mismatch.py` | 2026-10-16 (squash) | 2 (`docs/journal.md`) | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/grpo_aurora2b.sh` | 2026-10-16 (squash) | 1 (`rl/scripts/sft/grpo_smoke_sft_vs_baseline.sh`) | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/diag/sft_aurora2b.sh` | 2026-10-16 (squash) | 0 | June 2026 FSDP device-mismatch / first SFT+GRPO smokes (journal 2026-06); bug fixed | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/aurora2b_gsm8k_reason_grpo_fast.sh` | 2026-10-16 (squash) | 0 | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/aurora2b_gsm8k_reason_grpo_smoke.sh` | 2026-10-16 (squash) | 0 | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/aurora2b_gsm8k_reason_grpo_xnode.sh` | 2026-10-16 (squash) | 0 | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/aurora2b_sft_arithmetic_8n.sh` | 2026-10-16 (squash) | 2 (`docs/production/rl/grpo/aurora2b/sft_arithmetic/README.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/aurora2b_sft_arithmetic_vllm_xnode.sh` | 2026-10-16 (squash) | 7 (`docs/production/rl/trl.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/grpo_3n_multinode_validate.sh` | 2026-10-16 (squash) | 2 (`docs/production/rl/2026-07-06_multinode-grpo-root-cause.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/qwen3_vllm_server_smoke.sh` | 2026-10-16 (squash) | 2 (`docs/production/rl/history/2026-06-13-bringup-and-2026-07-01-desync.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo_lora_agpt2b_patches/rl_feed.sh` | 2026-10-16 (squash) | 1 (`rl/scripts/grpo_lora_agpt2b_patches/rl_dash.py`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo_lora_agpt2b_patches/rl_feed3.sh` | 2026-10-16 (squash) | 1 (`docs/production/rl/history/grpo-lora-agpt2b-repro.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo_lora_agpt2b_patches/s4_agpt2b.sh` | 2026-10-16 (squash) | 2 (`docs/production/rl/history/grpo-lora-agpt2b-repro.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo_lora_agpt2b_patches/stage_agpt2b.sh` | 2026-10-16 (squash) | 8* (`docs/production/rl/history/2026-07-19_monarch-single-host-grpo.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo_monarch_torch213_smoke.sh` | 2026-10-16 (squash) | 1 (`docs/production/rl/history/2026-06-14_monarch-torch213-deep-dive.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo_qwen3_smoke.sh` | 2026-10-16 (squash) | 1 (`docs/production/rl/history/upstream-rl-port-status.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/monarch_smoke.py` | 2026-10-16 (squash) | 2 (`docs/journal.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/monarch_smoke.sh` | 2026-10-16 (squash) | 3 (`docs/production/rl/history/upstream-rl-port-status.md`) | Monarch/vLLM/GRPO bring-up and the Jul-2026 GRPO+LoRA repro (docs/production/rl/history/*); superseded by the multihost upstream-RL path | Move to `rl/scripts/legacy/bringup-2026-06/` | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_debug_v2base_fsdp_packing_2n.sh` | 2026-10-16 (squash) | 0 | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_diag_bigmix_2n_len1024.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_diag_bigmix_scale_len1024.sh` | 2026-10-16 (squash) | 1 (`docs/meeting-notes/agpt-sync.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_prebuild_openmath_mix_1n.sh` | 2026-10-16 (squash) | 1 (`rl/scripts/sft/_smoke_gs138650_tulu_math_uc_mix_n2.sh`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_pretokenize_tulu_math_uc_mix_1n.sh` | 2026-10-16 (squash) | 4 (`docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_smoke_agpt2b_v2_256n_tulu_mix_n2.sh` | 2026-10-16 (squash) | 4 (`docs/experiments/agpt/sunspot/2026-07-06-sft-2b-v2-256n-base-prep.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/_smoke_pretokenize_roundtrip_1n.sh` | 2026-10-16 (squash) | 2 (`docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/agpt2b_gs138650_tulu_math_uc_mix_32n_gbs6144.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/agpt2b_metamath_gsm_distill_2n.pbs` | 2026-10-16 (squash) | 1 (`docs/experiments/2026-09-26-agpt2b-stage4-metamath.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/agpt2b_metamath_gsm_pretokenize_1n.pbs` | 2026-10-16 (squash) | 1 (`docs/experiments/2026-09-26-agpt2b-stage4-metamath.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/agpt2b_v2_256n_tulu_mix_32n_gbs6144.sh` | 2026-10-16 (squash) | 1 (`docs/production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/aurora2b_gsm8k_r1cot_sft.sh` | 2026-10-16 (squash) | 1 (`rl/scripts/sft/aurora2b_gsm8k_r1cot_sft_2n.sh`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/aurora2b_metamathqa_32n.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/sunspot/20260608-sft-2b-sophiag-metamathqa-n32.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/aurora2b_tulu_mix_32n_gbs6144.sh` | 2026-10-16 (squash) | 3 (`docs/experiments/agpt/sunspot/2026-07-06-sft-2b-v2-256n-base-prep.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/sft/eval_ifeval_grpo_8672.sh` | 2026-10-16 (squash) | 1 (`rl/scripts/sft/grpo_smoke_8672.sh`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `scripts/_smoke_agpt_2b_hf_n2.sh` | 2026-10-16 (squash) | 0 | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `scripts/eval/polaris_20b_eval_llama2tok_verify.sh` | 2026-10-16 (squash) | 2 (`docs/guides/known-bugs/polaris-20b-tokenizer-mismatch.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `scripts/eval/polaris_20b_eval_sweep.sh` | 2026-10-16 (squash) | 2 (`docs/production/agpt/30b-exp/exp04-fp32-inference-investigation.md`) | Completed SFT campaigns (metamathqa, tulu mix 32N, big-mix page-fault bisect, stage-4 metamath) and one-off verifications; each named in an experiment/production doc | Move to `rl/scripts/legacy/sft-2026-07/` (Polaris eval verifies to `scripts/legacy/polaris-eval-2026-08/`) | B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) |
| `rl/scripts/grpo/agpt2b_mds154391_grpo20_eval_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/grpo/agpt2b_mds154391_stage2_grpo20.pbs` | 2026-11-12 | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/grpo/agpt2b_robust_v3_bounded_grpo.pbs` | 2026-11-12 | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/grpo/agpt2b_sft100_auto_sync.pbs` | 2026-11-12 | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/mds_stage3_alphabet_direct.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/mds_stage3_direct.py` | 2026-10-16 (squash) | 1 (`docs/production/rl/grpo/torch214-reproduction.md`) | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/mds_stage3_multinode_rollout.py` | 2026-10-16 (squash) | 1 (`rl/scripts/mds_stage3_multinode_rollout_2n.pbs`) | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/mds_stage3_multinode_rollout_2n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/qwen_direct_control.py` | 2026-10-16 (squash) | 1 (`docs/production/rl/grpo/torch214-reproduction.md`) | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_general_sanity_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_alphabet_robust_sft100_2n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_alphabet_robust_v3_sft100_2n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_alphabet_sft100_2n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_alphabet_sft100_clean_direct.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_alphabet_sft100_direct.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_b3_smoke_2n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_b3_step20_direct.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_broad_sft900_8n.pbs` | 2026-10-16 (squash) | 1 (`tests/test_grain_checkpoint.py`) | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_broad_sft_smoke_2n.pbs` | 2026-10-16 (squash) | 1 (`tests/test_grain_checkpoint.py`) | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_eval_step_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_pretokenize_tulu_math_uc_mix_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_mds154391_stage2_eval_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_model_interpolate_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_stage2_continue_gsm8k_2n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/agpt2b_stage4_instruction_gate_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/stage3_star_eval_1n.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/stage3_star_generate_canary.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/stage3_star_generate_full.pbs` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/sft/stage3_star_sft_2n.sh` | 2026-12-04 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/stage3_star_generate.py` | 2026-10-16 (squash) | 4 (`rl/datasets_sft.py`) | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |
| `rl/scripts/stage3_star_verify.py` | 2026-10-16 (squash) | 0 | Launchers of the MDS154391 stage-2/3/4 + alphabet-sort lineage described in docs/experiments/2026-09-25-mds154391-stage3-star.md, 2026-09-26-agpt2b-stage4-metamath.md and production/rl/grpo/torch214-reproduction.md (docs name the jobs, mostly not the files) | Move to `rl/scripts/legacy/mds154391-2026-09/` | B9 MDS154391 reproduction lineage (Sep 2026) |

## DELETE-CANDIDATE

Zero inbound references (except where a superseding script is named), no record value beyond git history.

| Path | Last touched | Inbound refs | Reason | Proposed action | Batch |
|---|---|---|---|---|---|
| `scripts/legacy/root-pbs/30b_cont.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/30b_mano64.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_campaign.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_capture16.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_capture32.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_capture_pinned.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_descend.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_dp12.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_dp192.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_dp24.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_dp48.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_dp_bracket.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_fp32acts.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_gas1.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_gas32.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_gas_sweep.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_noaccum_control.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/80b_wall.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/acseeded.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/acsweep214.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/mano_lrsweep.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/mano_smoke.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/mmlu_format_fast.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/mup_30b.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/mup_stage4.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/nanguard.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/ndimsmoke.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/nightlyperf.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/optcmp_umbrella.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/sync83_smoke.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/tpscale214.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/legacy/root-pbs/zloss_smoke.pbs` | 2026-10-29 (squash) | 0 | Already in `legacy/root-pbs/`, zero inbound references; dead flags (`dead-cli-flags-in-repo-root-pbs.md`) | Delete (git history keeps it) | D1 unreferenced archived root PBS |
| `scripts/debug/debug-convert.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/eval-20b-current-tail.pbs` | 2026-10-16 (squash) | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/eval-20b-production-tail.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/eval-interactive.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/eval_cot_sunspot_cpt67k.sh` | 2026-11-15 | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/eval_mmlu_aurora_cpt67k.sh` | 2026-12-04 (2026-11-15) | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-20b-512n-tail-6550-7100.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-256n-modern-tail.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-256n-modern.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-256n-tail-5300-6000.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-4400-newtasks.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-full-part1.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-full-part2.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-modern-tail.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-modern.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-part1-resume.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-part2-resume.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-step2400-resume.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-step4200-4300-resume.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-20b-512n-tail-5500-6100.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-2b-256n-full.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-2b-256n-modern.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-2b-256n-resume.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-2b-512n-full.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-2b-512n-modern.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-backfill-2b-69900-newtasks.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-constlr-pair-21000.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-gsm8k-20b-256n-limit250.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-gsm8k-20b-512n-limit250.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-gsm8k-2b-512n-limit250.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-mds-7771T.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-mds-cooldown.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/eval-mds-stage3-ladder.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/oneoff/ropefix-512-fill-5000-6000.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/eval/polaris_20b_eval_llama2tok_verify2.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; superseded by `eval-20b-v2.sh` / `prod-chain/eval-prod-chain.sh` / `eval_cpt_fwe_mmlu_*.sh` | Delete | D2 unreferenced eval / training one-offs |
| `scripts/oneoff/2b-scaling-failover/n256-failover-verify.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/oneoff/ckpt_emb_probe.py` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/oneoff/daos-discover-smoke.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/oneoff/smoke-t4-converted-seed.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/oneoff/smoke-t4-stage2-256.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; single-use backfill/smoke with a hard-coded step list | Delete | D2 unreferenced eval / training one-offs |
| `scripts/agent-handoff/claude-to-mbph.sh` | 2026-10-16 (squash) | 0 | Zero refs; `plot_2b_100step.py` superseded by `plot_2b_100step_prod.py`; `claude-to-mbph.sh` duplicates `handoff_to_mbph.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/compare_smoke_losses.py` | 2026-10-16 (squash) | 0 | Zero refs; `plot_2b_100step.py` superseded by `plot_2b_100step_prod.py`; `claude-to-mbph.sh` duplicates `handoff_to_mbph.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/healthy_nodes.sh` | 2026-10-16 (squash) | 0 | Header says 'sourced by PBS scripts' but nothing sources it (zero refs); works around one Sunspot node's missing mount | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/monitor_production_jobs.sh` | 2026-10-16 (squash) | 0 | Zero refs; default `PATTERN=agpt-(2b\|20b\|80b)` misses `umbrella-20261130`; shell polling loop that CLAUDE.md rule 11 replaces with the Rich dashboard | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/plot_2b_100step.py` | 2026-11-18 (squash) | 1 (`scripts/plot_2b_100step_prod.py`) | Zero refs; `plot_2b_100step.py` superseded by `plot_2b_100step_prod.py`; `claude-to-mbph.sh` duplicates `handoff_to_mbph.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/preflight_fixed_lr.sh` | 2026-11-15 | 0 | Zero doc refs; single-dispatch local validators / probe for the Nov Sirius runs | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/preflight_perf_probe.sh` | 2026-11-14 | 0 | Zero doc refs; single-dispatch local validators / probe for the Nov Sirius runs | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/smoke_agpt_20b_aurora_venv.sh` | 2026-10-16 (squash) | 0 | May-2026 v2-clone smokes; zero refs; old flags on `.venv`; superseded by `sync_smoke_alcf.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/smoke_agpt_2b_aurora_venv.sh` | 2026-10-16 (squash) | 0 | May-2026 v2-clone smokes; zero refs; old flags on `.venv`; superseded by `sync_smoke_alcf.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/smoke_agpt_v2_4k_aurora.sh` | 2026-11-05 | 0 | Zero refs; HEAD code on a 2025.x frameworks venv; superseded by umbrella `SMOKE=1` for v2 seats (submit/README) | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/submit_perf_probe_sirius.sh` | 2026-11-14 | 1 (`scripts/preflight_perf_probe.sh`) | Zero doc refs; single-dispatch local validators / probe for the Nov Sirius runs | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/train_moe_10b_2b_sdpa_ep_venv.sh` | 2026-10-16 (squash) | 0 | Zero refs; old flags on `.venv`; MoE is launched via `submit/aurora/submit_agpt_*moe*.pbs` and `sync_smoke_alcf.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/train_moe_10b_2b_sdpa_venv.sh` | 2026-10-16 (squash) | 0 | Zero refs; old flags on `.venv`; MoE is launched via `submit/aurora/submit_agpt_*moe*.pbs` and `sync_smoke_alcf.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `scripts/train_moe_7b_venv.sh` | 2026-10-16 (squash) | 0 | Zero refs; old flags on `.venv`; MoE is launched via `submit/aurora/submit_agpt_*moe*.pbs` and `sync_smoke_alcf.sh` | Delete | D3 unreferenced superseded launchers / smokes |
| `rl/scripts/grpo_lora_agpt2b_patches/rl_dash.py` | 2026-11-18 (squash) | 0 | Zero refs; `rl_dash.py` superseded by `rl_dash3.py` | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/grpo_lora_agpt2b_patches/sft_dash.py` | 2026-11-18 (squash) | 0 | Zero refs; `rl_dash.py` superseded by `rl_dash3.py` | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/_smoke_aurora2b_tulu_mix_n2.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/_smoke_gs138650_tulu_math_uc_mix_n2.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/_smoke_pretokenized_train_only_1n.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/aurora2b_metamathqa_32n_resume.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/aurora2b_metamathqa_32n_resume_autoretry.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/aurora2b_mix_32n.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/eval_sweep_fullmix_8n.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |
| `rl/scripts/sft/grpo_smoke_8672.sh` | 2026-10-16 (squash) | 0 | Zero inbound references; resume/smoke variants of SFT campaigns whose main launcher is archived in B8 | Delete | D4 unreferenced RL/SFT one-offs |

## Links that break per batch

Files that mention a basename in the batch, so must be updated in the same commit as the move or delete. `docs/journal.md` mentions are listed separately: the journal is historical and should not be rewritten; a dated mention of a moved script is still accurate as history.

### B1 superseded umbrella / multi-chain launchers (5 files)

Dependency: `submit_agpt_multi_aurora_venv_failover.sh` L195 execs `${child_model}_aurora_venv_failover.sh` from its own directory, so B1 and B2 must move together (or that path must change). Most rows below are comments in other launchers and docs naming the script as history; the ones that read as current instructions are `README.md`, `docs/AURORAGPT_STATE.md`, `scripts/FAILOVER.md` and `docs/production/cpt/README.md`.

Tests (will fail): `tests/test_launcher_contracts.sh` (submit_agpt_20b_512_256_ezpz0292.pbs, submit_agpt_multi_autoretry.sh, submit_agpt_successor_3seat_ezpz0292.pbs)

| Referencing file | Mentions |
|---|---|
| `README.md` | `submit_agpt_multi_autoretry.sh` |
| `docs/AURORAGPT_STATE.md` | `submit_agpt_multi_autoretry.sh` |
| `docs/experiments/agpt/aurora/20260626-512n-sneak-umbrella-walltime.md` | `submit_agpt_multi_aurora_venv_failover.sh` |
| `docs/experiments/agpt/aurora/20260702-multi-autoretry-umbrella-smoke.md` | `smoke_multi_autoretry.sh`, `submit_agpt_multi_aurora_venv_failover.sh`, `submit_agpt_multi_autoretry.sh` |
| `docs/guides/known-bugs/umbrella-bad-alloc-init.md` | `submit_agpt_multi_autoretry.sh` |
| `docs/meeting-notes/agpt-sync.md` | `smoke_multi_autoretry.sh` |
| `docs/production/agpt/30b-exp/exp04-fp32-inference-investigation.md` | `submit_agpt_multi_autoretry.sh` |
| `docs/production/cpt/README.md` | `submit_agpt_multi_autoretry.sh` |
| `docs/production/followup-umbrella-boost-20261020.md` | `submit_agpt_multi_autoretry.sh` |
| `docs/summaries/2026-06-26.md` | `submit_agpt_multi_aurora_venv_failover.sh` |
| `docs/summaries/2026-07-06.md` | `smoke_multi_autoretry.sh` |
| `scripts/FAILOVER.md` | `smoke_multi_autoretry.sh`, `submit_agpt_multi_autoretry.sh` |
| `scripts/legacy/root-pbs/30b_cont.pbs` | `submit_agpt_multi_autoretry.sh` |
| `scripts/legacy/root-pbs/optcmp_umbrella.pbs` | `submit_agpt_multi_autoretry.sh` |
| `scripts/oneoff/smoke-t4-converted-seed.sh` | `submit_agpt_multi_autoretry.sh` |
| `scripts/oneoff/smoke-t4-stage2-256.sh` | `submit_agpt_multi_autoretry.sh` |
| `scripts/submit_lrf_umbrella_30b.sh` | `submit_agpt_multi_autoretry.sh` |
| `submit/aurora/followup-umbrella-boost-20261020.pbs` | `submit_agpt_multi_autoretry.sh` |
| `submit/aurora/seat-autoretry-20261111.pbs` | `submit_agpt_multi_autoretry.sh` |
| `submit/aurora/umbrella-20261116.pbs` | `submit_agpt_multi_autoretry.sh` |
| `submit/aurora/umbrella-20261120.pbs` | `submit_agpt_multi_autoretry.sh` |
| `submit/aurora/umbrella-20261130.pbs` | `submit_agpt_multi_autoretry.sh` |
| `submit/aurora/umbrella-2088n-20261109.pbs` | `submit_agpt_multi_autoretry.sh` |
| `utils/trajectories.py` | `submit_agpt_multi_autoretry.sh` |

Journal (leave): `smoke_multi_autoretry.sh`

### B2 bash-failover single-chain launchers (3 files)

Also named in brace form, which the basename count misses: `AGENTS.md` L194 and `.claude/CLAUDE.md` (same paragraph, `scripts/submit_agpt_{2b,20b,80b}_aurora_venv_failover.sh`), and `scripts/FAILOVER.md` L22. The 22 `scripts/oneoff/{80b-scaling,2b-scaling-failover}/*.sh` wrappers call these by path; they are archived in place, so update their path or accept that they no longer resolve.

| Referencing file | Mentions |
|---|---|
| `docs/AURORAGPT_STATE.md` | `submit_agpt_20b_aurora_venv_failover.sh`, `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/experiments/80b-dp-bracket-12474802.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/experiments/agpt/aurora/20260523-failover-silent-hang-recovery-8505298.md` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `docs/experiments/agpt/sunspot/20260602-smoke-n4-80b-tp2-xccl-workaround.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/guides/bad-node-failover.md` | `submit_agpt_20b_aurora_venv_failover.sh`, `submit_agpt_2b_aurora_venv_failover.sh`, `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/guides/known-bugs/80b-nan-what-we-know.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/guides/training/agpt_80b.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/production/agpt/20b/n256/README.md` | `submit_agpt_20b_aurora_venv_failover.sh` |
| `docs/production/agpt/20b/n512/README.md` | `submit_agpt_20b_aurora_venv_failover.sh` |
| `docs/production/agpt/2b/n256/README.md` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `docs/production/agpt/2b/n512/README.md` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `docs/production/agpt/80b/README.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/production/agpt/80b/n512/README.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `docs/run-ledger/10-infra-readiness.md` | `submit_agpt_20b_aurora_venv_failover.sh` |
| `docs/upstream-issues/checkpoint_async_gloo_on_xpu.md` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/2b-scaling-failover/n256-failover-verify.sh` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `scripts/oneoff/2b-scaling-failover/n512-failover.sh` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n128-det.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n128-smoke.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n128-tp4-fp32-mp.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n16-smoke.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n256-det.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n256-smoke.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-det-tight-clip.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-det.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-fp32-dtype.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-fp32-mixed-precision.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-seed-shift.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-smoke-lr1e-7.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-smoke.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-tight-clip.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-tp4-fp32-mp.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-tp4-lbs1.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n32-tp4-lbs2.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n64-det.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n64-smoke.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/oneoff/80b-scaling/n64-tp4-fp32-mp.sh` | `submit_agpt_80b_aurora_venv_failover.sh` |
| `scripts/run_scaling_study_aurora.sh` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `scripts/submit_agpt_20b_autoretry.sh` | `submit_agpt_20b_aurora_venv_failover.sh` |
| `scripts/submit_agpt_2b_autoretry.sh` | `submit_agpt_2b_aurora_venv_failover.sh` |
| `scripts/submit_agpt_multi_aurora_venv_failover.sh` | `submit_agpt_2b_aurora_venv_failover.sh` |

Journal (leave): `submit_agpt_80b_aurora_venv_failover.sh`

### B3 October 20B restart / boost campaign (7 files)

Tests (will fail): `tests/test_restart_canary_preflight.py` (smoke_20b_fixedpos_restart.pbs)

| Referencing file | Mentions |
|---|---|
| [Claude session log](../records/claude-sessions.md) | `survey_nodes.sh` |

Journal (leave): `survey_nodes.sh`

### B4 2026-04..07 scaling and benchmark studies (12 files)

`submit/{aurora,sunspot}/submit_benchmark_80b.sh` (v1, archived in place) exec `scripts/benchmark_80b.sh`; `blendcorpus/blendcorpus_builder.py` only mentions it in a comment.

| Referencing file | Mentions |
|---|---|
| `blendcorpus/blendcorpus_builder.py` | `benchmark_80b.sh` |
| `docs/TODO.md` | `run_scaling_study.sh`, `run_scaling_study_aurora.sh` |
| [Claude session log](../records/claude-sessions.md) | `plot_2b_100step_prod.py`, `run_benchmarks.sh` |
| `docs/experiments/agpt/sunspot/20260415-benchmark-n2.md` | `run_benchmarks.sh` |
| `docs/experiments/lr-finder/README.md` | `run_lr_finder_sweep.sh` |
| `docs/scaling/README.md` | `run_scaling_study_aurora.sh` |
| `docs/scaling/yeet_env/README.md` | `yeet_env_scaling_test.sh` |
| `docs/scaling/yeet_env/plot_yeet_env_scaling.py` | `yeet_env_scaling_test.sh` |
| `docs/summaries/2026-04-27.md` | `run_benchmarks.sh` |
| `submit/README.md` | `benchmark_80b.sh` |
| `submit/aurora/submit_benchmark_80b.sh` | `benchmark_80b.sh` |
| `submit/sunspot/submit_benchmark_80b.sh` | `benchmark_80b.sh` |

Journal (leave): `plot_2b_100step_prod.py`, `run_scaling_study_aurora.sh`, `yeet_env_scaling_test.sh`

### B5 80B campaign (May-Jul 2026) (6 files)

| Referencing file | Mentions |
|---|---|
| `docs/experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md` | `run_80b_convergence.sh`, `submit_80b_convergence.sh` |
| `docs/experiments/agpt/sunspot/20260602-smoke-n4-80b-tp2-xccl-workaround.md` | `submit_80b_no_compile_t213.sh` |
| `docs/upstream-sync.md` | `smoke_agpt_tp2.sh` |

Journal (leave): `submit_50b_wide_2n_t213.sh`, `submit_80b_bisect.sh`, `submit_80b_no_compile_t213.sh`

### B6 30B LR campaign (Aug-Oct 2026) (12 files)

| Referencing file | Mentions |
|---|---|
| `agpt/config_registry.py` | `submit_lr_finder_30b_aurora.sh` |
| `docs/experiments/lr-finder/agpt/2026-08-23-30b-gbs960-three-optimizers.md` | `plot_lrfind_30b.py` |
| `docs/experiments/lr-finder/agpt/2026-08-30-30b-gbs960-muon.md` | `plot_lrfind_30b.py` |
| `docs/experiments/lr-finder/agpt/data/2026-09-30-30b-sophiag-canary/README.md` | `fixed_lr_30b_sunspot.pbs` |
| `docs/experiments/optimizer-comparison/README.md` | `plot_lrfind_30b.py`, `plot_optcmp.py` |
| `docs/summaries/2026-08-29.md` | `lm-probe.sh`, `make_optcmp_report.py`, `optcmp_probe.sh`, `pbs_quota_probe.sh` |
| `scripts/legacy/root-pbs/optcmp.pbs` | `make_optcmp_report.py` |
| `scripts/submit_fixed_lr_sirius.sh` | `fixed_lr_30b_sunspot.pbs` |
| `scripts/submit_lr_finder_olmo2tok_aurora.sh` | `submit_lr_finder_30b_aurora.sh` |

### B7 2B data-mix / anneal, MoE smoke, resolved-bug probes (Jun-Oct 2026) (8 files)

| Referencing file | Mentions |
|---|---|
| `docs/baselines/README.md` | `submit_moe_smoke.sh` |
| `docs/experiments/agpt/sunspot/20260728-2b-mds-anneal-and-datamix.md` | `anneal_ab.sh`, `mix_ab.sh` |
| `docs/experiments/moe/README.md` | `submit_moe_smoke.sh` |
| `docs/experiments/moe/sunspot/20260602-smoke-n2-xccl-split-workaround.md` | `submit_moe_smoke.sh` |
| `docs/guides/known-bugs/moe-tp2-wo-placement.md` | `moe-tp2-probe.sh` |
| `docs/meeting-notes/agpt-sync.md` | `mix_ab.sh` |
| `scripts/eval/held_out_math_valloss.py` | `anneal_ab_verdict.py` |

Journal (leave): `submit_moe_smoke.sh`

### B8 RL/SFT bring-up and earlier SFT campaigns (Jun-Sep 2026) (41 files)

| Referencing file | Mentions |
|---|---|
| `docs/experiments/2026-09-26-agpt2b-stage4-metamath.md` | `agpt2b_metamath_gsm_distill_2n.pbs`, `agpt2b_metamath_gsm_pretokenize_1n.pbs` |
| `docs/experiments/agpt/sunspot/2026-07-06-sft-2b-v2-256n-base-prep.md` | `_smoke_agpt2b_v2_256n_tulu_mix_n2.sh`, `aurora2b_tulu_mix_32n_gbs6144.sh` |
| `docs/experiments/agpt/sunspot/2026-07-10-sft-2b-gs138650-big-mix-32n.md` | `_diag_bigmix_2n_len1024.sh`, `_pretokenize_tulu_math_uc_mix_1n.sh`, `_smoke_pretokenize_roundtrip_1n.sh`, `agpt2b_gs138650_tulu_math_uc_mix_32n_gbs6144.sh` |
| `docs/experiments/agpt/sunspot/20260608-sft-2b-sophiag-metamathqa-n32.md` | `aurora2b_metamathqa_32n.sh` |
| `docs/guides/known-bugs/polaris-20b-tokenizer-mismatch.md` | `polaris_20b_eval_llama2tok_verify.sh` |
| `docs/meeting-notes/agpt-sync.md` | `_diag_bigmix_2n_len1024.sh`, `_diag_bigmix_scale_len1024.sh` |
| `docs/production/agpt/30b-exp/exp04-fp32-inference-investigation.md` | `polaris_20b_eval_sweep.sh` |
| `docs/production/rl/2026-07-06_multinode-grpo-root-cause.md` | `grpo_3n_multinode_validate.sh` |
| `docs/production/rl/grpo/aurora2b/sft_arithmetic/README.md` | `aurora2b_sft_arithmetic_8n.sh` |
| `docs/production/rl/history/2026-06-13-bringup-and-2026-07-01-desync.md` | `qwen3_vllm_server_smoke.sh` |
| `docs/production/rl/history/2026-06-14_monarch-torch213-deep-dive.md` | `grpo_monarch_torch213_smoke.sh` |
| `docs/production/rl/history/2026-07-19_monarch-single-host-grpo.md` | `stage_agpt2b.sh` |
| `docs/production/rl/history/grpo-lora-agpt2b-repro.md` | `rl_feed3.sh`, `s4_agpt2b.sh`, `stage_agpt2b.sh` |
| `docs/production/rl/history/upstream-rl-port-status.md` | `grpo_qwen3_smoke.sh`, `monarch_smoke.sh` |
| `docs/production/rl/history/vllm-xpu-current-status.md` | `monarch_smoke.sh` |
| `docs/production/rl/trl.md` | `aurora2b_sft_arithmetic_vllm_xnode.sh`, `grpo_3n_multinode_validate.sh`, `qwen3_vllm_server_smoke.sh` |
| `docs/production/sft/agpt/2b-mds/b3-instruct-cot-mix/implementation-plan.md` | `_pretokenize_tulu_math_uc_mix_1n.sh` |
| `docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/README.md` | `aurora2b_tulu_mix_32n_gbs6144.sh` |
| `docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/failover-story.md` | `aurora2b_tulu_mix_32n_gbs6144.sh` |
| `docs/production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md` | `aurora2b_sft_arithmetic_vllm_xnode.sh` |
| `docs/production/sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md` | `agpt2b_v2_256n_tulu_mix_32n_gbs6144.sh` |
| `docs/run-ledger/13-launches-20261118.md` | `_smoke_agpt2b_v2_256n_tulu_mix_n2.sh` |
| `docs/run-ledger/13-sft-mcq-smoke.md` | `_smoke_agpt2b_v2_256n_tulu_mix_n2.sh` |
| `docs/summaries/2026-06-12.md` | `aurora2b_sft_arithmetic_8n.sh` |
| `docs/summaries/2026-07-06.md` | `aurora2b_sft_arithmetic_vllm_xnode.sh` |
| `rl/scripts/grpo/agpt2b_grpo.sh` | `stage_agpt2b.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot.sh` | `stage_agpt2b.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot_gated.sh` | `stage_agpt2b.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot_long.sh` | `stage_agpt2b.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot_zeroshot.sh` | `stage_agpt2b.sh` |
| `rl/scripts/grpo_lora_agpt2b_patches/README.md` | `s4_agpt2b.sh`, `stage_agpt2b.sh` |
| `rl/scripts/grpo_lora_agpt2b_patches/rl_dash.py` | `rl_feed.sh` |
| `rl/scripts/sft/_smoke_gs138650_tulu_math_uc_mix_n2.sh` | `_prebuild_openmath_mix_1n.sh` |
| `rl/scripts/sft/_smoke_pretokenized_train_only_1n.sh` | `_smoke_pretokenize_roundtrip_1n.sh` |
| `rl/scripts/sft/agpt2b_gs138650_tulu_math_uc_mix_8n_gbs6144.sh` | `_pretokenize_tulu_math_uc_mix_1n.sh` |
| `rl/scripts/sft/aurora2b_gsm8k_r1cot_sft_2n.sh` | `aurora2b_gsm8k_r1cot_sft.sh` |
| `rl/scripts/sft/grpo_smoke_8672.sh` | `eval_ifeval_grpo_8672.sh` |
| `rl/scripts/sft/grpo_smoke_sft_vs_baseline.sh` | `grpo_aurora2b.sh` |
| `scripts/eval/polaris_20b_eval_llama2tok_verify2.sh` | `polaris_20b_eval_llama2tok_verify.sh` |
| `scripts/eval/polaris_20b_eval_step.sh` | `polaris_20b_eval_sweep.sh` |
| `scripts/sft_mcq_probe_smoke_2n.sh` | `_smoke_agpt2b_v2_256n_tulu_mix_n2.sh` |

Journal (leave): `aurora2b_sft_arithmetic_vllm_xnode.sh`, `device_mismatch.py`, `monarch_smoke.py`, `monarch_smoke.sh`

### B9 MDS154391 reproduction lineage (Sep 2026) (31 files)

Tests (will fail): `tests/test_grain_checkpoint.py` (agpt2b_mds154391_broad_sft900_8n.pbs, agpt2b_mds154391_broad_sft_smoke_2n.pbs)

| Referencing file | Mentions |
|---|---|
| `docs/production/rl/grpo/torch214-reproduction.md` | `mds_stage3_direct.py`, `qwen_direct_control.py` |
| `rl/datasets_sft.py` | `stage3_star_generate.py` |

### D1 unreferenced archived root PBS (32 files)

No inbound references outside the batch.

### D2 unreferenced eval / training one-offs (40 files)

No inbound references outside the batch.

### D3 unreferenced superseded launchers / smokes (14 files)

| Referencing file | Mentions |
|---|---|
| `scripts/plot_2b_100step_prod.py` | `plot_2b_100step.py` |

### D4 unreferenced RL/SFT one-offs (10 files)

No inbound references outside the batch.

## KEEP-CURRENT

| Path | Last touched | Inbound refs | Reason |
|---|---|---|---|
| `moe_runs/launch_deepseek_v3_moe_ep12.sh` | 2026-10-16 (squash) | 2 (`moe_runs/README.md`) | Collaborator-owned MoE runs; execute from `/flare/AuroraGPT/sww/tt_aurora/torchtitan` (exists on Aurora), not this checkout. Out of scope to retire |
| `moe_runs/submit_deepseek_v3_moe_ep12_128n_6h.pbs` | 2026-12-04 (2026-10-19) | 0 | Collaborator-owned MoE runs; execute from `/flare/AuroraGPT/sww/tt_aurora/torchtitan` (exists on Aurora), not this checkout. Out of scope to retire |
| `rl/scripts/__init__.py` | 2026-10-16 (squash) | 65* (`.claude/rules/design.md`) | Package markers (`python -m torchtitan.experiments.ezpz.rl.scripts...`) |
| `rl/scripts/agpt_direct_control.py` | 2026-10-16 (squash) | 6 (`docs/production/rl/grpo/torch214-reproduction.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/build_rl_grpo_lora_venv.sh` | 2026-10-16 (squash) | 11 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/build_rl_vllm_venv.sh` | 2026-10-16 (squash) | 8 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/build_vllm_xpu_kernels_pvc.pbs` | 2026-12-04 (2026-11-14) | 6 (`README.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/consolidate_sft_ckpt.sh` | 2026-10-16 (squash) | 11 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/diag/__init__.py` | 2026-10-16 (squash) | 65* (`.claude/rules/design.md`) | Package markers (`python -m torchtitan.experiments.ezpz.rl.scripts...`) |
| `rl/scripts/grpo/agpt2b_grpo.sh` | 2026-11-12 | 5 (`docs/production/rl/grpo/beat-v5-sweep.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot.sh` | 2026-11-12 | 1 (`rl/scripts/grpo/submit_agpt2b_grpo_cot_smoke.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot_gated.sh` | 2026-11-12 | 1 (`rl/scripts/grpo/submit_agpt2b_grpo_cot_gated.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot_long.sh` | 2026-11-12 | 1 (`rl/scripts/grpo/submit_agpt2b_grpo_cot_long.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/agpt2b_grpo_cot_zeroshot.sh` | 2026-11-12 | 1 (`rl/scripts/grpo/submit_agpt2b_grpo_cot_zeroshot.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/agpt2b_multihost_torchstore_validate.pbs` | 2026-12-04 (2026-11-12) | 6 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/multihost_actor_preflight.py` | 2026-11-12 | 0 | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/multihost_grpo_e2e.pbs` | 2026-12-04 (2026-11-14) | 11 (`README.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/multihost_train_upstream.py` | 2026-11-13 | 9 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/stage_agpt2b.sh` | 2026-10-16 (squash) | 8* (`docs/production/rl/history/2026-07-19_monarch-single-host-grpo.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/submit_agpt2b_grpo_cot_gated.sh` | 2026-12-04 (squash) | 0 | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/submit_agpt2b_grpo_cot_long.sh` | 2026-12-04 (squash) | 0 | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/submit_agpt2b_grpo_cot_smoke.sh` | 2026-12-04 (squash) | 0 | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/submit_agpt2b_grpo_cot_zeroshot.sh` | 2026-12-04 (squash) | 0 | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/sync_agpt2b_multihost_weight_sync_sunspot.sh` | 2026-11-12 | 1 (`tests/test_launcher_contracts.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/sync_agpt2b_weight_sync_sunspot.sh` | 2026-11-12 | 1 (`tests/test_launcher_contracts.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/torchstore_locality_probe.pbs` | 2026-10-16 (squash) | 2 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo/torchstore_locality_probe.py` | 2026-11-12 | 1 (`rl/scripts/grpo/torchstore_locality_probe.pbs`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo_lora_agpt2b_patches/patch_vllm_xpu_mem.py` | 2026-10-16 (squash) | 3 (`docs/production/rl/history/2026-07-19_monarch-single-host-grpo.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/grpo_lora_agpt2b_patches/rl_dash3.py` | 2026-11-18 (squash) | 5 (`docs/production/loss-dashboard.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/repair_agpt_hf_artifact.py` | 2026-10-16 (squash) | 9 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/score_rollouts.py` | 2026-10-16 (squash) | 4 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/_pretokenize_b3_instruct_cot_mix_1n.sh` | 2026-11-15 | 6 (`docs/production/sft/agpt/2b-mds/b3-instruct-cot-mix/implementation-plan.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/_pretokenize_b4_reweight_mix_1n.sh` | 2026-10-16 (squash) | 3 (`docs/production/sft/agpt/2b-mds/b4-finish-and-reweight/implementation-plan.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/_pretokenize_distill_cot_mix_1n.sh` | 2026-11-14 | 19 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_b2v2_distill_cot_2n.sh` | 2026-11-12 | 19 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_b3_instruct_cot_mix_8n.sh` | 2026-11-15 | 3 (`docs/production/sft/agpt/2b-mds/b3-instruct-cot-mix/implementation-plan.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_b3_instruct_cot_mix_smoke_2n.sh` | 2026-11-15 | 1 (`docs/production/sft/agpt/2b-mds/b3-instruct-cot-mix/implementation-plan.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_b4a_gsm8k_finish_2n.sh` | 2026-10-16 (squash) | 4 (`docs/exploration/SYNTHESIS.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_b4b_reweight_8n.sh` | 2026-10-16 (squash) | 3 (`docs/exploration/thread-b-broad-distill.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_gs138650_tulu_math_uc_mix_8n_gbs6144.sh` | 2026-10-16 (squash) | 6 (`docs/production/sft/agpt/2b-mds/b4-finish-and-reweight/implementation-plan.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_mds154391_hf_to_dcp_1n.pbs` | 2026-12-04 (squash) | 1 (`docs/AURORAGPT_STATE.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/agpt2b_stage4_eval_1n.pbs` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/aurora2b_gsm8k_r1cot_sft_2n.sh` | 2026-12-04 (squash) | 1 (`rl/scripts/sft/agpt2b_b4a_gsm8k_finish_2n.sh`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/build_alphabet_sort_curriculum.py` | 2026-10-16 (squash) | 4 (`docs/production/rl/grpo/torch214-reproduction.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/eval_ifeval_sft_vs_baseline.sh` | 2026-10-16 (squash) | 4 (`docs/experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/eval_sft_vs_baseline_parallel.sh` | 2026-10-16 (squash) | 2 (`docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/README.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `rl/scripts/sft/grpo_smoke_sft_vs_baseline.sh` | 2026-10-16 (squash) | 4 (`docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/evals/README.md`) | RL/SFT stack and the B2/B3/B4 SFT lineage named in STATE s5, POST-TRAINING-2B.md, production/sft and production/rl docs, or the 2026-12-04 deciding-evals doc; some pinned by `tests/test_launcher_contracts.sh` |
| `scripts/agpt_batch_witness.py` | 2026-11-12 | 1 (`scripts/benchmark_agpt_replicated_mds.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/archive_agpt_replicated_run.py` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/audit_agpt_batch_hashes.py` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/bench_xccl_overlap.py` | 2026-11-12 | 2 (`docs/AURORAGPT_STATE.md`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/bench_xccl_overlap_sunspot.sh` | 2026-11-12 | 2 (`scripts/bench_xccl_overlap.py`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/bench_xpu_attention_bwd.py` | 2026-11-12 | 2 (`docs/AURORAGPT_STATE.md`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/bench_xpu_attention_bwd.sh` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_entrypoint.py` | 2026-11-12 | 3 (`scripts/benchmark_agpt_replicated_mds.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_historical_anchor.sh` | 2026-11-12 | 1 (`docs/experiments/agpt/sunspot/2026-11-02-throughput-recovery.md`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_replicated_matrix.sh` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_replicated_mds.sh` | 2026-11-12 | 2 (`scripts/benchmark_agpt_replicated_matrix.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_replicated_pair.sh` | 2026-11-12 | 1 (`scripts/benchmark_agpt_replicated_matrix.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_replicated_tt.sh` | 2026-11-30 | 4 (`scripts/bench_xccl_overlap_sunspot.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_replicated_tt_ablate.sh` | 2026-11-12 | 1 (`scripts/benchmark_agpt_replicated_pair.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_agpt_replicated_tt_aurora.sh` | 2026-11-30 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/benchmark_mds_historical_shape.sh` | 2026-11-12 | 2 (`docs/experiments/agpt/sunspot/2026-11-02-throughput-recovery.md`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/build_olmo_mix_manifest.py` | 2026-11-12 | 3 (`docs/production/2026-11-11-umbrella-2088n.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/check_block_causal_compile.py` | 2026-11-12 | 2 (`scripts/check_block_causal_compile.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/check_block_causal_compile.sh` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/check_doc_links.sh` | 2026-11-12 | 1 (`docs/summaries/2026-08-29.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/check_stale_docs.sh` | 2026-10-16 (squash) | 9 (`docs/AURORAGPT_STATE.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/compare_agpt_tb_runs.py` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/cpt_fineweb_edu_4n.sh` | 2026-12-04 | 25 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/cpt_olmo25_dolmino75_4n.sh` | 2026-12-04 | 6 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/data_resume_sunspot.sh` | 2026-10-29 | 1 (`docs/upstream-sync.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/dcp_dataloader_counter.py` | 2026-10-29 | 2 (`docs/upstream-sync.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/eval/aggregate_eval_matrix.py` | 2026-11-18 | 5 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/agpt_general_sanity.py` | 2026-10-16 (squash) | 2 (`docs/experiments/2026-09-26-agpt2b-stage4-metamath.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/build_math_holdout.py` | 2026-10-16 (squash) | 3 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/consolidate_and_eval_cot.sh` | 2026-12-04 (squash) | 12 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/convert_and_eval.sh` | 2026-12-04 | 22 (`.agents/skills/alcf-job-preflight/SKILL.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval-20b-v2.sh` | 2026-10-16 (squash) | 30 (`.claude/CLAUDE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval-2b-v2.sh` | 2026-10-16 (squash) | 23 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval-setup-venv.sh` | 2026-10-16 (squash) | 1 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_baseline_rescore.sh` | 2026-11-17 | 1 (`docs/run-ledger/02-hf-conversion.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_cot_cpt_fwe_batch.sh` | 2026-11-15 | 2 (`docs/run-ledger/05-infra-rl-storage.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_cot_gsm8k.py` | 2026-11-14 | 40 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_cpt_fwe_mmlu_aurora.sh` | 2026-12-04 | 3 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_cpt_fwe_mmlu_sunspot.sh` | 2026-12-04 (2026-11-18) | 3 (`.claude/CLAUDE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_ifeval_multi_sunspot.sh` | 2026-12-04 | 0 | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/eval_mds_sweep.sh` | 2026-10-16 (squash) | 9 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/export_sft_fsdp_ckpt_hf.sh` | 2026-12-04 | 1 (`docs/experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/fix_ckpt_eos.py` | 2026-10-16 (squash) | 4 (`docs/production/agpt/30b-exp/exp04-fp32-inference-investigation.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/held_out_math_valloss.py` | 2026-10-16 (squash) | 4 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/hf_batch_convert_cpt_fwe.sh` | 2026-12-04 (2026-11-17) | 20 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/hf_ladder_p0p3_generator.sh` | 2026-12-04 (2026-11-18) | 3 (`.agents/skills/alcf-job-preflight/SKILL.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/interpolate_hf_checkpoints.py` | 2026-10-16 (squash) | 3 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/merge_and_eval_cot_lora.sh` | 2026-12-04 (squash) | 3 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/merge_lora_dcp_to_hf.py` | 2026-10-16 (squash) | 5 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/mmlu_letter_baseline.py` | 2026-10-16 (squash) | 10 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/polaris_20b_eval_llama2tok_sweep.sh` | 2026-10-16 (squash) | 3 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/polaris_20b_eval_step.sh` | 2026-10-16 (squash) | 1 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/prod-chain/eval-prod-chain.sh` | 2026-12-04 | 3 (`docs/evals/2026-12-04-20b-mmlu-aurora-oom.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/prod-chain/mmlu5-per-tile.pbs` | 2026-12-04 | 2 (`docs/evals/2026-12-04-20b-mmlu-aurora-oom.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/rope_flavor_for_step.py` | 2026-10-16 (squash) | 17 (`.agents/skills/alcf-job-preflight/SKILL.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/submit_cot_eval.sh` | 2026-11-14 | 26 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/submit_eval.sh` | 2026-10-16 (squash) | 2 (`docs/AURORAGPT_STATE.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/validate_agpt_moe_hf.py` | 2026-10-29 | 1 (`scripts/eval/validate_agpt_moe_hf_1n.pbs`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/eval/validate_agpt_moe_hf_1n.pbs` | 2026-10-29 | 1 (`docs/experiments/moe/aurora/2026-10-06-hf-export-review-fixes.md`) | Eval pipeline named in STATE s6, CLAUDE.md, run-ledger, or the 2026-12-04 deciding-evals / 20B MMLU docs |
| `scripts/failover_lib.sh` | 2026-10-16 (squash) | 35 (`.claude/CLAUDE.md`) | Failover library/scraper; `tests/failover/run_tests.sh` sources `failover_lib.sh`; STATE s4 runbook |
| `scripts/freeze_hf_manifest.py` | 2026-11-19 | 4 (`docs/AURORAGPT_STATE.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/grain_cpt_anneal_smoke_2n.sh` | 2026-11-19 | 6 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/grain_cpt_anneal_smoke_aurora.sh` | 2026-11-19 | 3 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/handoff_to_mbph.sh` | 2026-10-16 (squash) | 2 ([Polaris 20B handoff](../session-state/HANDOFF-20b-polaris-2026-08-26.md)) | Chart/report generators and probes still named by experiment docs; no runtime deps on dead paths |
| `scripts/install_polaris_failover_patterns.sh` | 2026-10-16 (squash) | 5 (`docs/AURORAGPT_STATE.md`) | Failover library/scraper; `tests/failover/run_tests.sh` sources `failover_lib.sh`; STATE s4 runbook |
| `scripts/interactive-launch.sh` | 2026-10-16 (squash) | 5 (`.claude/CLAUDE.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/load_pinned_ezpz_utils.sh` | 2026-11-12 | 23 (`docs/run-ledger/13-aurora-smokes.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/moe_ab_check.sh` | 2026-10-16 (squash) | 3 (`docs/upstream-sync.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/mup_coord_check.py` | 2026-11-17 (squash) | 3 (`docs/experiments/mup/README.md`) | Repointed/maintained 2026-12-04 (max-autotune) or HEAD-flag muP tooling (docs/experiments/mup) |
| `scripts/mup_lr_transfer.py` | 2026-10-16 (squash) | 0 | Repointed/maintained 2026-12-04 (max-autotune) or HEAD-flag muP tooling (docs/experiments/mup) |
| `scripts/plot_lr_trend.py` | 2026-11-18 (squash) | 3 (`docs/journal.md`) | LR-finder tooling around `run_lr_finder.sh` |
| `scripts/precache_hf_dataset.py` | 2026-10-16 (squash) | 9 (`docs/guides/hf-dataset-offline-cache.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/preflight_lrf_gbs.sh` | 2026-11-18 | 3 (`docs/AURORAGPT_STATE.md`) | Nov-2026 OLMo-tokenizer LR ladder (docs/experiments/lr-finder/agpt/10b, STATE s4); HEAD flags |
| `scripts/preflight_lrf_gbs_10b.sh` | 2026-11-18 | 3 (`docs/AURORAGPT_STATE.md`) | Nov-2026 OLMo-tokenizer LR ladder (docs/experiments/lr-finder/agpt/10b, STATE s4); HEAD flags |
| `scripts/preflight_sft_b3.sh` | 2026-12-04 (2026-11-15) | 0 | Post-training launchers named in STATE s5 / production README |
| `scripts/probe_30b_fsdp2_xccl_sunspot.sh` | 2026-10-16 (squash) | 1 (`tests/test_launcher_contracts.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/probe_30b_full_model_sunspot.sh` | 2026-10-16 (squash) | 1 (`tests/test_launcher_contracts.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/probe_block_causal_grads.py` | 2026-11-12 | 4 (`docs/experiments/agpt/sunspot/2026-11-02-throughput-recovery.md`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/probe_fsdp_reduce_precision.py` | 2026-11-12 | 1 (`scripts/benchmark_agpt_replicated_tt.sh`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/probe_native_ddp_accumulation.py` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/rc-matrix.sh` | 2026-10-16 (squash) | 3 (`docs/guides/aurora-quickstart-frameworks-rc.md`) | Polaris v2 / frameworks-2026.1.0 validation scripts referenced from STATE s4 and guides |
| `scripts/refresh_all.sh` | 2026-10-16 (squash) | 25 (`docs/AURORAGPT_STATE.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/rl_grpo_b2_2n.sh` | 2026-12-04 | 12 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/scan_dcp_isfinite.py` | 2026-10-19 | 1 (`docs/production/followup-umbrella-boost-20261020.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/scrape_bad_nodes.py` | 2026-10-16 (squash) | 5 (`docs/AURORAGPT_STATE.md`) | Failover library/scraper; `tests/failover/run_tests.sh` sources `failover_lib.sh`; STATE s4 runbook |
| `scripts/sft_distill_cot_4n.sh` | 2026-11-18 | 23 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/sft_mcq_probe_smoke_2n.sh` | 2026-11-19 | 6 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/submit_agpt_20b_autoretry.sh` | 2026-12-04 | 18 (`docs/AURORAGPT_STATE.md`) | Documented single-chain path (submit/README, FAILOVER.md); HEAD token flags since `dffc44439`; `VENV_DIR` overridable, so a 2.16 venv can be passed |
| `scripts/submit_agpt_80b_autoretry.sh` | 2026-12-04 | 14 (`docs/AURORAGPT_STATE.md`) | Documented single-chain path (submit/README, FAILOVER.md); HEAD token flags since `dffc44439`; `VENV_DIR` overridable, so a 2.16 venv can be passed |
| `scripts/submit_agpt_olmo3_polaris.sh` | 2026-10-31 | 5 (`docs/AURORAGPT_STATE.md`) | Polaris v2 / frameworks-2026.1.0 validation scripts referenced from STATE s4 and guides |
| `scripts/submit_fixed_lr_sirius.sh` | 2026-11-15 | 2 (`docs/experiments/lr-finder/agpt/2026-11-12-olmo3-gbs128-sirius.md`) | Nov-2026 OLMo-tokenizer LR ladder (docs/experiments/lr-finder/agpt/10b, STATE s4); HEAD flags |
| `scripts/submit_lr_finder.sh` | 2026-10-16 (squash) | 1 (`docs/experiments/agpt/sunspot/2026-06-27-80b-lr-finder-production-batch.md`) | LR-finder tooling around `run_lr_finder.sh` |
| `scripts/submit_lr_finder_gbs_ladder_10b_sirius.sh` | 2026-11-17 | 3 (`docs/experiments/lr-finder/agpt/10b/README.md`) | Nov-2026 OLMo-tokenizer LR ladder (docs/experiments/lr-finder/agpt/10b, STATE s4); HEAD flags |
| `scripts/submit_lr_finder_gbs_ladder_sirius.sh` | 2026-11-17 | 3 (`docs/experiments/lr-finder/agpt/10b/README.md`) | Nov-2026 OLMo-tokenizer LR ladder (docs/experiments/lr-finder/agpt/10b, STATE s4); HEAD flags |
| `scripts/submit_lr_finder_sirius.sh` | 2026-11-18 | 7 (`docs/journal.md`) | Nov-2026 OLMo-tokenizer LR ladder (docs/experiments/lr-finder/agpt/10b, STATE s4); HEAD flags |
| `scripts/submit_sft_aurora.sh` | 2026-10-16 (squash) | 2 (`docs/AURORAGPT_STATE.md`) | Post-training launchers named in STATE s5 / production README |
| `scripts/summarize_lr_finder_ladder.py` | 2026-11-18 | 0 | LR-finder tooling around `run_lr_finder.sh` |
| `scripts/summarize_xpu_trace.py` | 2026-11-12 | 1 (`docs/experiments/agpt/sunspot/2026-11-02-throughput-recovery.md`) | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `scripts/sync_dcp_resume_sunspot.sh` | 2026-10-16 (squash) | 2 (`docs/AURORAGPT_STATE.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/sync_smoke.sh` | 2026-10-16 (squash) | 10 (`docs/guides/known-bugs/moe-tp2-wo-placement.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/sync_smoke_alcf.sh` | 2026-11-20 | 10 (`.agents/skills/alcf-job-preflight/SKILL.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/sync_smoke_aurora.sh` | 2026-12-04 | 1 (`docs/AURORAGPT_STATE.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/sync_smoke_polaris.sh` | 2026-12-04 | 1 (`docs/AURORAGPT_STATE.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/sync_smoke_sirius.sh` | 2026-11-15 | 2 (`docs/AURORAGPT_STATE.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/sync_smoke_sunspot.sh` | 2026-12-04 | 5 (`README.md`) | Upstream-sync gates named in docs/upstream-sync.md / STATE s4; wrappers default to the verified `xpu-torch216-sync-5a7a622f16` venv |
| `scripts/test_agpt_compile_max_autotune_2n.sh` | 2026-12-04 | 0 | Repointed/maintained 2026-12-04 (max-autotune) or HEAD-flag muP tooling (docs/experiments/mup) |
| `scripts/train_agpt_20b_venv.sh` | 2026-12-04 | 1 (`docs/journal.md`) | Interactive launchers; moved to HEAD flags in `3305a2014` (2026-12-04) |
| `scripts/train_agpt_2b_venv.sh` | 2026-12-04 | 3 (`docs/experiments/agpt/sunspot/20260425-scaling-2b-venv-torch213.md`) | Interactive launchers; moved to HEAD flags in `3305a2014` (2026-12-04) |
| `scripts/train_agpt_80b_venv.sh` | 2026-12-04 | 1 (`docs/guides/training/agpt_80b.md`) | Interactive launchers; moved to HEAD flags in `3305a2014` (2026-12-04) |
| `scripts/update_all_charts.sh` | 2026-10-16 (squash) | 12 (`docs/AURORAGPT_STATE.md`) | Live tooling (doc/chart refresh, ckpt NaN gate, manifests, pinned ezpz utils) |
| `scripts/val-rc-full.sh` | 2026-10-16 (squash) | 1 (`docs/guides/frameworks-rc-validation.md`) | Polaris v2 / frameworks-2026.1.0 validation scripts referenced from STATE s4 and guides |
| `scripts/watch_agpt_replicated.py` | 2026-11-12 | 0 | TT-vs-MDS throughput-recovery campaign (#74, Nov 2026; STATE s7 open items). `benchmark_agpt_historical_anchor.sh` / `benchmark_mds_historical_shape.sh` deliberately replay old source commits, so their old flags are correct |
| `submit/aurora/freeze_matched_dense_moe_2n_1100.py` | 2026-10-16 (squash) | 3 (`docs/guides/aurora-moe-training.md`) | Dense-vs-MoE comparison (submit/README, docs/guides/aurora-moe-training.md); pinned by `tests/test_launcher_contracts.sh` / `tests/test_freeze_matched_dense_moe.py` |
| `submit/aurora/submit_agpt_dense_moe_256n_50k.pbs` | 2026-12-04 (squash) | 4 (`docs/guides/aurora-moe-training.md`) | Dense-vs-MoE comparison (submit/README, docs/guides/aurora-moe-training.md); pinned by `tests/test_launcher_contracts.sh` / `tests/test_freeze_matched_dense_moe.py` |
| `submit/aurora/submit_agpt_moe_full_sonic_2n_1100.pbs` | 2026-12-04 (squash) | 3 (`submit/README.md`) | Dense-vs-MoE comparison (submit/README, docs/guides/aurora-moe-training.md); pinned by `tests/test_launcher_contracts.sh` / `tests/test_freeze_matched_dense_moe.py` |
| `submit/aurora/umbrella-20261130.pbs` | 2026-12-04 | 26 (`.claude/CLAUDE.md`) | Production (`9155162` queued); legacy flags gated by `CLI_DIALECT` for the `dc6c150`/`151f305` pins |


## FIX status (2026-12-04)

All nine FIX rows have a commit. Nothing was submitted, moved or deleted. Every path below was checked read-only on `aurora-uan-0010` and `sunspot-uan-0002`. Each touched script passes `bash -n`. `shellcheck -S warning` reports no warning class that HEAD~ did not already have; the only new hits were `SC1090` on dynamic `source` lines, now marked `# shellcheck source=/dev/null`.

| # | Script | Change | Commit | Left undone |
|---|---|---|---|---|
| 1 | `scripts/submit_agpt_2b_autoretry.sh` | Ported the 20B `VENV_DIR` block: stale `/tmp` clean, `${VENV_DIR}.tar.gz`, `/tmp/<basename>` activation. Default stays `.venv`, as in the siblings. The submit example passes the Aurora 2.16 venv | `d7e86275a` | No `${VENV_DIR}.tar.gz` exists for the 2.16 venv on Aurora, so yeet uses per-file rsync. The yeeted 2.16 venv gets no UR/SYCL LD-first step, and neither do the 20B/80B siblings. Unverified whether HEAD imports without it under `ezpz_load_modules` |
| 2 | `scripts/run_lr_finder.sh` | Venv default plus comment fix, not a rewrite. On Aurora, with no `LRF_VENV_DIR`/`LRF_VENV_SRC`, it sources `xpu-torch216-sync-5a7a622f16` in place with `LRF_PREPEND_VENV_LIB=1`. `LRF_PREPEND_VENV_LIB` now links only `libur_*`/`libsycl*`/`libumf*`/`libtcm*`, as in `sync_smoke_alcf.sh`, instead of prepending the whole venv `lib/` (which carries `impi-rt`). The preflight expects `spmd-types` 0.3.1 (`requirements.txt`; the Aurora venv has 0.3.1, grain 0.2.18, and the #181519 consumer). Also fixed: an unset `LRF_GBS` was read under `set -u` before its default was set. Comments no longer cite `submit_agpt_2b_aurora_venv.sh`, `--training.global-batch-size` or `next-eval` | `b19bea524` | No Sunspot default: the Sunspot 2.16 venv has no `bin/ezpz` and ships `spmd-types` 0.2.0, which fails the 0.3.1 preflight. `submit_lr_finder.sh` and `submit_lr_finder_30b_aurora.sh` pick up the new Aurora default (the checkout `.venv/bin/activate` is absent on Aurora anyway) |
| 3 | `scripts/submit_lr_finder_olmo2tok_aurora.sh` | `capacity` at 16N instead of `prod` at 64N, keeping GBS 6144 = 192 x LBS 2 x GAS 16. Walltime 24h and `LRF_TIMEOUT` 24000 are 4x the 64N values. `LRF_VENV_DIR` is the Aurora 2.16 venv, replacing the `.venv.next-eval.tar.gz` archive. `LRF_ONEAPI_MODULE` now uses the runner's 2025.3.1 default. `LRF_REJECT_IMPI_RT` defaults to 0 because the venv ships `impi-rt`. The next-eval rationale is gone | `b19bea524` | The 4x walltime/timeout scaling is unverified inference; nothing has run at 16N. `docs/guides/running-with-newer-pytorch.md` L258 still says "scale to 64 nodes" |
| 4 | `scripts/prewarm_blendcorpus_cache.sh` | Added `PREWARM_SRC` (cd + `PYTHONPATH` to the seat's checkout), `CLI_DIALECT` (`tokens` default, `legacy` for `dc6c150`/`151f305`; same switch as `umbrella-20261130.pbs`) and `VENV_DIR`. It now also passes the target LBS/GBS, because the old command passed only `--training.seq-len`, so the warm run's `num_samples` hash did not follow the target GBS | `cad688843` | A pinned seat runs on `frameworks/2026.1.0` plus a Lustre overlay (`FW20_VENV`), which this script's yeet path cannot reproduce, so the venv still has to be one that imports the worktree. GBS must divide the warm job's dp x LBS. TP is not passed (pre-existing) |
| 5 | `scripts/prewarm_blendcorpus_singlerank.sh` | Same `PREWARM_SRC`/`CLI_DIALECT`/`VENV_DIR` change. Chose this over folding the script into `prewarm_blendcorpus_cache.sh` as `PREWARM_NPROC=1`, because folding means deleting a file | `cad688843` | Fold-and-delete awaits the archive/delete batch |
| 6 | `scripts/bitwise_sync_check.sh` | `CLI_DIALECT=auto` picks token flags per phase when that commit's `torchtitan/config/configs.py` has `num_tokens_per_microbatch_per_dp_rank`. `SMOKE_VENV` defaults to the venv `sync_smoke_sunspot.sh` uses, with UR/SYCL LD-first. The launch falls back to `DIST_LAUNCH` when the venv has no `ezpz` entrypoint (the Sunspot 2.16 venv has none). Chose this over folding into `moe_ab_check.sh` | `452acf0e8` | Both phases share one venv, so a pre-merge commit that cannot import under torch 2.16 cannot be compared |
| 7 | `scripts/sft_mcq_probe_smoke_aurora.sh` | L19 now names `/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan/outputs/evals/cpt-fwe/step-136800/hf` (exists, `config.json` present). The DCP on L20 exists with `.metadata`. The header already says the script is Sunspot-only without a staged base and names `sft_mcq_probe_smoke_2n.sh` | `886db29ac` | No Aurora HF + DCP base is staged; `MDS154391_SFT_BASE` stays empty by default |
| 8 | `scripts/eval/eval_cot_sft_probe.sh` | The two absent `agpt2b-sft-checkpoint-{93,900}-hf` examples became the one existing export, `outputs/sft/agpt-2b-gs138650-tulu-math-uc-mix-8n-gbs6144/checkpoint-900-hf` under the Tegu project tree | `886db29ac` | No checkpoint-93 HF export exists under that tree, so that example was dropped |
| 9 | `scripts/eval/eval_cpt_fwe_commonsense_sweep.sh` | The single-step example now points at Tegu `.../outputs/evals/cpt-fwe/step-136800/hf` (exists) and uses `qsub -v CKPT=...`, because a `CKPT=... qsub` prefix is not forwarded to the job. Correction to the row above: `step-136800/hf` is not under `/home/foremans/torchtitan/outputs/evals/cpt-fwe/`, which has HF exports only up to `step-74200`. Tegu has `step-{136800,143400,160000,175000,190734}/hf` | `886db29ac` | The two loop examples still start at 74400; their `[ -d ] || continue` guard skips missing steps |

Docs (`763615012`): `guides/aurora-quickstart-tarball.md` has a queue-history entry for the retirement. `production/rl/README.md`, `trl.md`, `2026-07-06_multinode-grpo-root-cause.md` and the six `history/` banners say `next-eval` is retired and that 2N runs go to `capacity`. In `monarch.md`, only the status row, the 2026-12-04 update's queue words, and the contract's `queue:`/`#PBS -q` lines changed, plus a warning box.

TODO (`docs/production/rl/monarch.md`, "Aurora runtime contract"): the section still prescribes `module load oneapi/release/2026.1.0`, the `.venv.next-eval` archive, and a whole-`lib/` `LD_LIBRARY_PATH` prepend. All three were validated only on the retired `next-eval` TEST image. Making it correct for `capacity` means picking and validating a runtime on the production image (for example `xpu-torch216-sync-5a7a622f16` with UR/SYCL LD-first, as the sync smokes use), then rewriting the block and its preflight. That is a contract rewrite and was out of scope here.

## Deletion status (2026-12-04)

Paths below are relative to `torchtitan/experiments/ezpz/`. Each batch's references were re-checked with `git grep -l -F <basename>` (and the extension-less stem) over the whole repo, excluding this doc, immediately before its commit. After all four commits, no tracked file outside this doc names a deleted basename.

| Batch | Pre-deletion SHA | Commit | Deleted | Skipped |
|---|---|---|---:|---|
| D1 archived root PBS | `08f865307` | `b709702ae` | 32 | none |
| D2 eval / training one-offs | `2cb203b6a` | `f6528da59` | 38 | 2 |
| D3 superseded launchers / smokes | `f6528da59` | `09bb50eac` | 12 | 1 |
| D4 RL / SFT one-offs | `09bb50eac` | `8fb9da837` | 10 | none |

Skipped, still present:

- `scripts/eval/eval-20b-current-tail.pbs` (D2): `tests/test_eval_tail_runtime.sh` L6 pins this path. The audit's ref count did not scan `tests/`.
- `scripts/oneoff/2b-scaling-failover/n256-failover-verify.sh` (D2): another agent had an uncommitted edit to it (repointing the B-batch failover move) at commit time. Still a delete candidate once that edit lands.
- `scripts/plot_2b_100step.py` (D3): the docstring of `scripts/legacy/scaling-2026-04/plot_2b_100step_prod.py` L9 names it ("Companion to plot_2b_100step.py"). Prose mention only; delete it together with that line if wanted.

Notes on references that did not block a delete:

- `scripts/submit_perf_probe_sirius.sh` is read by `scripts/preflight_perf_probe.sh`; both are D3 and were deleted in the same commit.
- `nanguard` and `ndimsmoke` (D1) match as words in `docs/journal.md` L3212/L3220 and in the comment of `ndimsmoke.pbs`; those name PBS jobs, not the script files.
- Several D files appear in the ARCHIVE table's inbound-refs column because they mention an ARCHIVE file. That dependency points the other way and does not block the delete.

Restore one file from its batch's pre-deletion SHA:

```bash
git checkout <pre-sha> -- torchtitan/experiments/ezpz/<path>
# e.g.
git checkout 08f865307 -- torchtitan/experiments/ezpz/scripts/legacy/root-pbs/30b_cont.pbs
```

## B1+B2 status (2026-12-04)

Done in `b654d39b9` (move + reference updates), `9a55aec6f` (the two legacy READMEs) and `cf7697bec` (guide rewrites).

Moved (8 files):

- B1 -> `scripts/legacy/umbrella-2026-08-10/`: `submit_agpt_multi_autoretry.sh`, `smoke_multi_autoretry.sh`, `submit_agpt_multi_aurora_venv_failover.sh`, `submit_agpt_20b_512_256_ezpz0292.pbs`, `submit_agpt_successor_3seat_ezpz0292.pbs`.
- B2 -> `scripts/legacy/failover-bash-2026-06/`: `submit_agpt_{2b,20b,80b}_aurora_venv_failover.sh`.

Path fixes inside the moved files:

- `submit_agpt_multi_aurora_venv_failover.sh` L195 now execs `$workdir/.../scripts/legacy/failover-bash-2026-06/submit_agpt_${child_model}_aurora_venv_failover.sh`.
- B2 scripts source `failover_lib.sh` via `$PBS_O_WORKDIR/torchtitan/experiments/ezpz/scripts/`; it stays there, so no change.
- The two `*_ezpz0292.pbs` keep `SCRIPT=$W/.../scripts/submit_agpt_multi_autoretry.sh`: `$W` is the pinned clone `torchtitan-umbrella-ezpz0292`, and the wrapper checks that script's SHA.
- Usage comments in all 8 files point at the new paths.

References updated: the 22 `scripts/oneoff/{80b-scaling,2b-scaling-failover}/` wrappers; `AGENTS.md` (L109, L194 block, L706 block; `.claude/CLAUDE.md` is a symlink to it); `README.md`; `scripts/FAILOVER.md` (rows removed, archive note added); `docs/AURORAGPT_STATE.md`; `docs/guides/bad-node-failover.md`; `docs/guides/training/agpt_80b.md` (submit section now shows `submit_agpt_80b_autoretry.sh`); the per-chain production READMEs (20B n256/n512, 2B n256/n512, 80B, 80B n512); `docs/production/followup-umbrella-boost-20261020.md`; `docs/upstream-issues/checkpoint_async_gloo_on_xpu.md`; five dated experiment docs (link targets only); `utils/trajectories.py` comment.

`tests/test_launcher_contracts.sh`: the assertions on the three archived umbrella launchers were dropped, not repointed. They pinned the behavior of scripts that are no longer maintained.

Left as is: bare-basename mentions in comments (`submit/aurora/umbrella-*.pbs` "Config names follow ...", `submit_agpt_{2b,20b}_autoretry.sh` headers, `scripts/legacy/root-pbs/*`) and in historical prose (`docs/journal.md` L4392/L6065/L6445, summaries, meeting notes, `docs/production/cpt/README.md`).

Verification:

- `bash -n`: all 8 moved files, the 22 oneoff wrappers, `tests/test_launcher_contracts.sh`: clean.
- `bash tests/test_launcher_contracts.sh`: PASS. `bash tests/failover/run_tests.sh`: 9/9 PASS.
- `scripts/check_doc_links.sh`: exit 1 before and after (1341 dangling both times, all pre-existing or from other batches); no new entries from B1+B2, and every new link to `scripts/legacy/{umbrella-2026-08-10,failover-bash-2026-06}/` resolves.
- `git grep` for `scripts/<old basename>`: only the journal lines and the two pinned `SCRIPT=` lines above remain.

## Archive status (2026-12-04)

Batches B3-B9, moved with `git mv`; nothing deleted. Each new directory has a README naming the campaign, dates, record doc, and that the scripts are historical and not maintained. Path-form references (`scripts/<name>`, `rl/scripts/.../<name>`, markdown link targets) were rewritten in the same commit; bare-basename mentions and `docs/journal.md` were left as written. A script that a KEEP-CURRENT script, a pinned test or live library code names stays where it is.

| Batch | Commit | Destination | Moved | Left in place (why) |
|---|---|---|---:|---|
| B3 | `c317b5e46` | `scripts/legacy/20b-restart-2026-10/` | 7/7 | none |
| B4 | `08f865307` | `scripts/legacy/scaling-2026-04/` | 12/12 | none |
| B5 | `2cb203b6a` | `scripts/legacy/80b-2026-05/` | 6/6 | none |
| B6 | `e291539d1` | `scripts/legacy/30b-lr-2026-08/` | 10/12 | `fixed_lr_30b_sunspot.pbs` (named by KEEP `submit_fixed_lr_sirius.sh`); `submit_lr_finder_30b_aurora.sh` (pinned as a current submitter by `tests/unit_tests/ezpz/test_lr_finder_fail_closed.py`, which the B6 table above misses) |
| B7 | `72732b572` | `scripts/legacy/probes-2026-10/` (4), `scripts/legacy/datamix-2026-07/` (3) | 7/8 | `scripts/eval/anneal_ab_verdict.py` (named by KEEP `scripts/eval/held_out_math_valloss.py`) |
| B8 | `fc23f0dfd` | `rl/scripts/legacy/bringup-2026-06/` (21), `rl/scripts/legacy/sft-2026-07/` (13), `scripts/legacy/polaris-eval-2026-08/` (1) | 35/41 | Named by KEEP scripts: `rl/scripts/diag/grpo_aurora2b.sh` (`grpo_smoke_sft_vs_baseline.sh`), `rl/scripts/grpo_lora_agpt2b_patches/stage_agpt2b.sh` (staging prerequisite of the five `agpt2b_grpo*.sh`), `rl/scripts/sft/_pretokenize_tulu_math_uc_mix_1n.sh` (prerequisite of `agpt2b_gs138650_tulu_math_uc_mix_8n_gbs6144.sh`), `rl/scripts/sft/_smoke_agpt2b_v2_256n_tulu_mix_n2.sh` (`scripts/sft_mcq_probe_smoke_2n.sh`), `rl/scripts/sft/aurora2b_gsm8k_r1cot_sft.sh` (usage line of `aurora2b_gsm8k_r1cot_sft_2n.sh`), `scripts/eval/polaris_20b_eval_sweep.sh` (`polaris_20b_eval_step.sh`) |
| B9 | `4297ab058` | `rl/scripts/legacy/mds154391-2026-09/` | 29/31 | `rl/scripts/stage3_star_generate.py`, `rl/scripts/stage3_star_verify.py`: imported as package modules by `tests/unit_tests/ezpz/test_stage3_star_{generate,verify}.py` (a hyphenated legacy dir is not importable), named by `rl/datasets_sft.py`, and the verifier runs via `python -m` from `stage3_star_sft_2n.sh` |

Total: 106 of 117 files moved, 11 left.

Code changes beyond link targets, needed because the files now sit two directories deeper:
- B4: `plot_2b_100step_prod.py` repo root `..` x4 -> x6; `run_lr_finder_sweep.sh` `REPO_ROOT` likewise; `yeet_env_scaling_test.sh` `.ezpz-utils-cache` lookup; `SCRIPT_DIR` in the three `submit_*scaling*` scripts; `submit/{aurora,sunspot}/submit_benchmark_80b.sh` exec path.
- B6: `plot_lrfind_30b.py`, `plot_optcmp.py` `parents[1]/"utils"` -> `parents[3]`; `gen_optcmp_report_nohdf5.py` exec path.
- B8: `device.sh`, `device_lustre.sh` ran `python -m ...rl.scripts.diag.device_mismatch`; they now run the moved file by path.
- B3/B5/B8/B9: callers of a moved script (`resubmit_rescaled.sh` -> `survey_nodes.sh`, `submit_80b_convergence.sh` -> `run_80b_convergence.sh`, `monarch_smoke.sh`, `mds_stage3_multinode_rollout_2n.pbs`) point at the new paths.

Tests and checks:
- `bash -n` on every moved or edited `.sh`/`.pbs`: clean. `py_compile` on edited `.py`: clean.
- `tests/test_restart_canary_preflight.py` (B3 pin, path updated): 6 passed. `tests/test_grain_checkpoint.py` (B9 pin, path updated): 6 passed. `tests/unit_tests/ezpz/test_stage3_star_{generate,verify}.py`: pass (modules left in place). `tests/unit_tests/ezpz/test_lr_finder_fail_closed.py`: 1 failure, `test_olmo_submitter_preserves_caller_timeout`, which expects `LRF_TIMEOUT` default 6000; FIX #3 (`b19bea524`) set it to 24000. Not caused by the archive.
- `scripts/check_doc_links.sh`: exit 1 before and after, 1341 dangling both times. It does not check script links, so a separate pass over every tracked `.md` resolved relative links to `.sh/.py/.pbs`: the only new dangling entries from B3-B9 are four `docs/journal.md` links into `../scripts/` for B5 (`submit_50b_wide_2n_t213.sh` x2, `submit_80b_bisect.sh`, `submit_80b_no_compile_t213.sh`), left because the journal is not rewritten.
- `git grep` for each moved file's old relative path: only `docs/journal.md` lines remain.
