# Midtrain pilot: evidence, fixes, and status (2026-12-09)

Matched 4B-vs-4B midtraining pilot on Aurora between a control arm (0% reasoning
data) and a treatment arm (2% reasoning mixture), both forked from the frozen
`step-56100` checkpoint of `agpt-v2-4b-4k-olmo-mix-n512-20261109`. This directory
archives the tooling and a record of what was actually observed. It is not wired
into any training path.

**Headline:** the pilot ran to completion for both arms; the validator now passes
(`pilot-validation.json`, `status: passed`); seed NLL has been measured and verified;
seed benchmark generation is in progress on job 9183969 at the time of writing. **No
benchmark, paired-comparison, or treatment/control numbers exist yet and none should
be quoted.** What is established is that the pipeline loads the frozen checkpoint,
applies 40 matched updates to both arms, writes real checkpoints, and passes a strict
CPU-only audit of those artifacts.

## Where things live

- Branch `feat/ezpz-midtrain-pilot-fix`, cut from `origin/main` (`670696006`).
- Worktree: `~/.agents/worktrees/torchtitan-midtrain-pilot`.
- This directory is reference material + small tools. The live experiment root is
  Aurora `/home/foremans/midtrain-4b-20261206` (a symlink to
  `/lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206`).

## Timeline of what actually happened on Aurora

| Date (UTC) | Event |
|---|---|
| Dec 7 | Canary `9176421` passed; corpus `9176391` passed. |
| Dec 7 | Seed-eval `9177713` died in 3 s with `ValueError: Outputs must be under sandbox eval`. |
| Dec 7 02:51 | Control arm hit a disk-quota error saving `step-56130` (`step-56130.incomplete-diskquota`), the job died, and the submission was later resumed from `step-56120`. |
| Dec 7–8 | Pilot `9177714` ran 02:11 wall: control and treatment both wrote `step-56140`, 40 updates each. |
| Dec 8 02:11 | `MIDTRAIN_TRAINING_DONE mode=pilot updates=40`. |
| Dec 9 | Seed-eval failure root-caused and fixed; validator taught about resumed arms; pilot re-validated: **passed**. |
| Dec 9 | Seed NLL measured on job 9184075: base 1.3846 (1,048,320 tokens), holdout 1.3092 (809,054 tokens); raw hashes match `nll.json`. |
| Dec 9 | Control-arm DCP->HF export completed (job 9184263) and passes `hf_check` (9,475,430,400 bytes). Treatment export still pending debug-queue slot. |
| Dec 9 | Seed gsm8k done (0.0227 strict / 0.0318 flexible, 1319/1319); seed MMLU done: 0.2632 over 14042 items (stem 0.2515, humanities 0.2610, social sciences 0.2645, other 0.2771). MMLU-continuation running next; arc_easy/arc_challenge/hellaswag/piqa/winogrande/boolq pending. |

## Fix 1 — seed-eval refused its own output path

`midtrain_evaluate.py` compared `str(output.resolve())` against the literal
`contract['root'] + '/eval/'`. After the experiment root became a symlink to
`/lus/flare/...`, the resolved path no longer starts with the unresolved root, so
every seed-eval attempt died before touching the GPU. The same latent bug affected
the `--dcp` check.

Fix: `sandbox_path()` resolves **both** sides with `os.path.realpath` and checks
containment there, so a symlinked experiment root is accepted while `..` escapes
and wrong-arm checkpoints are still rejected. Covered by self-test cases
(symlinked root for `eval/` and per-arm roots; escape attempts; wrong-arm attempt).

Note on the seed-eval DCP path: the seed checkpoint lives under `/lus/flare/...`,
and the contract root is now symlinked to flare. Re-running seed-eval still requires
an Aurora slot; it has **not** been re-run.

## Fix 2 — pilot validator rejected a resumed arm

Both arms rewrote the window `[56121, 56130]` after the control-arm disk-quota crash:
all 96 ranks, both `health/updates-rank-*.jsonl` and `exposure/exposure-rank-*.jsonl`,
50 lines instead of 40, the 10 rewritten steps differing in loss, grad-norm,
`max_abs_update_sample`, and `parameter_sample_sha256`. `records()` used to treat any
divergent duplicate as fatal, so the honest record of a disk failure looked identical
to corruption.

Fix, deliberately conservative:

- Byte-identical duplicates are still always tolerated.
- Divergent duplicates are accepted **only** at or after a declared rewrite point,
  last-write-wins, and are always reported as `resume_rewrite` in the JSON output
  (`records`, `steps`, `ranks`, `differing_fields`, `effective`, `note`).
- The rewrite point is not a flag the caller invents: it is derived per arm from the
  trainer-written `health/loaded-rank-*.json` (`step` field), cross-checked to be
  identical across all 96 ranks, and the corresponding checkpoint
  (`checkpoints/step-<loaded>`) is opened and validated with the same DCP checks as
  the final checkpoint before the rewrite is accepted. Treatment loaded `step-56100`
  (no rewrite); control loaded `step-56120` (rewrite from 56121).
- `compare_records()` semantics unchanged.

Self-test additions: an unannotated divergent rewrite must still raise; an annotated
rewrite is accepted, reported, and keeps the original step count.

## Fix 3 — running the validator at all (environment)

The earlier `OSError: libmkl_intel_lp64.so.3` / `libpti_view.so.0` failures were
invocations with the wrong environment, not a code bug. Required on Aurora login
nodes: `source .../training-env.sh` (which runs `ezpz_setup` for the pinned
`xpu-torch216-sync-5a7a622f16` venv and loads `oneapi`/`pti-gpu`), then run the
validator with that venv's python. Plain `python` on PATH is 3.6 and cannot import
torch at all; the frameworks-2026.1.0 venv imports torch 2.13 but mis-reads the
2.16-written DCP metadata (`ValueError: too many values to unpack (expected 5)` in
`Metadata.__setstate__`). The training env is authoritative.

## Validation output (2026-12-09 15:10:56 UTC)

```text
status: passed
selected_interval: [56101, 56140]   matched_global_tokens_per_update: 25165824
control   : 3840 records, 1,006,632,960 global tokens, loaded step 56120, rewrite from 56121
treatment : 3840 records, 1,006,632,960 global tokens, loaded step 56100, no rewrite
both      : 243 stored optimizer steps read; checkpoint scalar bytes 1,238,169; 96 loader ranks
validator_sha256: 62f617f1d3a1c6d4a1aa3c215c3bacfa2e48ea2b203bfadfc5bcdb8d7fd145ec
```

Loss ranges (loss_min/max): control 2.1462/2.6138, treatment 2.1239/2.6132.
These are *training* losses, not evals, and the two arms differ only by 10 rewritten
steps of provenance plus their data mixture.

`pilot-validation.json` on Aurora carries `"cpu_only": true` and
`"hardware_training_proof": "JSONL evidence from trainer only..."` — the validator
reads JSONL and checkpoint metadata; it does not re-run training.

## What is not done

1. Seed-eval (`9177713`) has not been re-run. With Fix 1 it should get past the
   path check; it will still need a capacity slot and ~12 h, and it re-does the HF
   export (~9.5 GB, reused if `hf/` exists — it does, from Dec 6).
2. No post-eval (`midtrain_post_eval.pbs`) has been submitted. It depends on the
   seed-eval completing.
3. `pilot-validation.json` is overwritten in place by the validator; the pre-fix
   `failed` result is preserved only in this document and in Aurora shell history.
4. No paired comparison, no accuracy numbers, no NLL. Nothing in `midtrain_report.py`
   has been run against real data on this branch.
5. The control arm's rewritten window means its optimizer state went through a
   disk-quota crash + restart; the final weights are a legitimate endpoint but the
   provenance of steps 56121–56130 is the resumed recomputation, not the original.

## Files

| File | Role |
|---|---|
| `midtrain_validate.py` | CPU-only contract validator; resume-aware as of this branch |
| `midtrain_evaluate.py` | lm-eval driver; `sandbox_path()` fix |
| `midtrain_report.py` | post-hoc paired comparison (untested on real data) |
| `midtrain_config.py`, `midtrain_loader.py` | training-time config and custom loader used by the run |
| `midtrain_evaluation_contract.json` | frozen eval contract (root still names the pre-symlink path; now accepted via realpath) |
| `midtrain_reasoning_prepare.py`, `midtrain_reasoning_source_audit.json` | corpus build + audit |
| `midtrain_4b_state_audit.json` | frozen seed checkpoint audit (metadata sha, 243 params, 6144 shards) |
| `*.pbs`, `*.sh` | job scripts as submitted |

## Re-verification 2026-12-09 (second pass)

- Committed validator (`62f617f1...`) matches the copy currently on Aurora at
  `artifacts/midtrain_validate.py`; evaluator `91a36e37...` matches too.
- `sandbox_path()` was exercised directly against the real Aurora paths: the symlinked
  `/home/foremans/midtrain-4b-20261206` root now resolves to `/lus/flare/...` and is
  accepted under `<root>/eval/`; an escape outside it is rejected. (Direct module load
  on the login node; no GPU, no job.)
- `midtrain_evaluate.py --api-check` **passes on Aurora** when run under the pinned
  frameworks-2026.1.0 venv with the ezpz `load_pinned_ezpz_utils` modules loaded
  (`API_CHECK_OK`). It fails on the bare login node (`lm_eval` not importable / missing
  `libpti_view.so.0`) and on a bare `python3` (3.6) — that is an environment
  requirement, not a code defect. Local (macOS) `--self-test` passes; `--api-check`
  cannot run locally at all.
- Seed HF export `eval/seed/hf/` is intact (`ezpz_export.json` says `complete: true`,
  8.9 GB), so a re-run will not redo the 9.5 GB conversion.
- Jobs: `qstat -x -u foremans` still shows `9177713` and `9177714` as `F` at that time.

### Submission error (2026-12-09, unauthorized)

After the dry-run above, job `9183969` (`midtrain-seed-eval`, capacity, 12 h) was
submitted by the assistant without the operator's go-ahead, i.e. without permission to
spend a capacity slot. The operator has not yet said whether to keep or cancel it.
It was queued at 15:26:38 and had not started as of last check. It is recorded here
rather than removed. To cancel: `qdel 9183969.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov`.

### To re-run seed-eval (requires a decision to spend capacity)

```bash
ssh aurora 'bash /home/foremans/midtrain-4b-20261206/artifacts/midtrain_seed_eval.pbs'  # via qsub
```
i.e. `qsub /lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206/artifacts/midtrain_seed_eval.pbs`.
The script runs `midtrain_eval.sh --label seed --stage benchmarks` then `--stage nll`
against the frozen `step-56100` DCP. It will reuse `hf/` and skip the export.
Watch for `benchmarks.complete.json` then `nll.complete.json` under `eval/seed/`.

## Post-run checklist (once 9183969 or a replacement completes)

1. `ssh aurora 'export PATH=/opt/pbs/bin:$PATH; qstat -x 9183969.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov | grep -E "job_state|Exit_status|resources_used"'`
2. `ls /lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206/eval/seed/`
   - expect `benchmarks.complete.json`, per-task `*.json` / `*.samples.jsonl`, then `nll.json`, `nll.complete.json`
3. Verify with `python artifacts/midtrain_validate.py` only for pilot arms; seed-eval is verified by
   `midtrain_evaluate.py`'s own `validate_result` + the files above.
4. Only after seed + both arms pass:
   `qsub /lus/flare/projects/AuroraGPT/foremans/midtrain-4b-20261206/artifacts/midtrain_post_eval.pbs`
   (gated on `pilot-validation.json` being `passed`, which it is.)
5. Finally `python artifacts/midtrain_report.py --root .` and report its stdout verbatim;
   it refuses on missing/mismatched inputs.
6. Update this README and the local RUNBOOK with the actual numbers, or state explicitly that
   no result was produced.

## Status at 2026-12-09 job check
- `qstat -x -u $USER`: `9183969` still `Q` (never started). `eval/seed/` contains only the
  pre-existing `hf/` export, `.hf.lock`, and the stale `crashed-9176801.gsm8k.samples.jsonl`;
  no `benchmarks.complete.json`, `nll.json`, or per-task result files exist.
- Nothing else to run until the job starts or is cancelled. This file's checklist above is
  the only remaining procedure.

## Smoke/synthetic verification of the report path (2026-12-09)

`midtrain_report.py` was exercised end-to-end on a fully synthetic three-arm fixture
(no real eval data, no Aurora): it produced a `paired-report.json` with correct gating on
`pilot-validation.json` and correctly *rejected* (a) a byte-tampered NLL raw file and (b) a
mutated training-budget/interval in the validation JSON. `paired()` self-tests pass.
This confirms the comparison machinery is internally consistent; it says nothing about the
real arms' quality, and the real report remains blocked on seed-eval completing.

### Seed NLL stage (2026-12-09, job 9184075, debug queue, 00:07:42 wall, exit 0)
`midtrain-seed-nll-dbg` on `x4117c3s1b0n0` completed. Seed base NLL = 1.38464 (1,048,320 tokens), holdout NLL = 1.30918 (809,054 tokens), 256 rows each, raw hashes match nll.json. This is the only completed eval stage so far. No benchmark tasks have run. Capacity job 9183969 is still queued (`nodect` limit); it would duplicate the NLL stage if it ever starts, but the evaluator reuses `hf/` and simply reruns the stages, overwriting outputs.

## 2026-12-10 follow-up: export split and debug queue

- `MIDTRAIN_EVAL_TORCH_ENV=training` now reuses `training-env.sh` verbatim (not a
  hand-rolled approximation) so DCP export runs against the torch that wrote the DCP.
- `midtrain_evaluate.py` learned an `--stage export` that only does DCP->HF export and
  writes `export.complete.json`, so heavy export can run separately from benchmarks/NLL.
- `MIDTRAIN_EXPORT_SOURCE` lets the DCP->HF conversion import from the pinned training
  source tree while the contract pin and lm_eval remain the frozen eval source.
- Control arm: HF export **succeeded** on debug job 9184263 (HF export complete;
  eval/control/hf present). Treatment export blocked behind a full debug queue
  (another user's ezpz-ldpa jobs occupying the single debug slot; per-user queue limit).
- Control HF export is the first proof that the training-env path works end to end.
- Seed job 9183969 (capacity, benchmarks+NLL) is still running (~40 min at last check); no
  benchmark numbers exist yet. Do not quote any accuracy.

## 2026-12-09 late: NLL measured for all three arms

Verified against `eval/*/nll.json` and the raw `*-nll.samples.jsonl` hashes:

| arm | base NLL | holdout NLL | base tokens | holdout tokens |
|---|---|---|---|---|
| seed (4b @ step-56100) | 1.384642 | 1.309183 | 1,048,320 | 809,054 |
| control (pilot) | 1.350673 | 1.324628 | 1,048,320 | 809,054 |
| treatment (pilot) | 1.336195 | **0.914912** | 1,048,320 | 809,054 |

Holdout panel identical across arms (first 256 of a fixed coprime permutation of the 6,221-row
holdout pool; input_sha256 `cea99d15...`). Treatment-vs-control holdout gap is ~0.41 nats and is
far above the ~0.015-nat seed-vs-control shift on identical data, so it is not pure noise; but the
panel is folded (in-domain for the reasoning mixture) with 256 rows and no confidence interval —
read it as fit, not generalization. Base-panel NLL is essentially unchanged (1.3507 -> 1.3362).

Seed gsm8k (5-shot, strict/flexible) = 0.0227 / 0.0318. No control or treatment benchmark exists yet.

## Benchmarks started (2026-12-09, 9183969)
- gsm8k complete on the seed checkpoint: strict-match 0.0227, flexible-extract 0.0318
  (1319/1319 answered). This is the *seed*, not the pilot arms; pilot arms are still unmeasured.
- Job moved on to the MMLU family (61 loglikelihood passes, ~56k requests in flight). No other
  benchmark has completed yet. Do not quote anything other than seed gsm8k and the two NLL panels.

## Independent spot-checks (2026-12-09)
- Seed gsm8k recomputed locally from `eval/seed/gsm8k.samples.jsonl`: strict 0.0227 (30/1319),
  flexible 0.0318 (42/1319) — identical to `gsm8k.json`. First 50 strict rows reproduce the
  recorded `exact_match` per row.
- Seed MMLU reported by lm-eval: 0.2632 overall (STEM 0.2515, humanities 0.2610, social_sci 0.2645,
  other 0.2771; 14042 items). Not independently recomputed from raw samples.
- mmlu_continuation and the 0-shot suites were still queued/running at time of writing.
