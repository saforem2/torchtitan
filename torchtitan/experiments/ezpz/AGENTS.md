# ezpz Experiment Guide

## Golden Rules

0. **Before submitting ANY PBS/Slurm job, load the `alcf-job-preflight`
   skill** (`.agents/skills/alcf-job-preflight/`). It carries the settings a
   hand-written job script omits -- `ZE_FLAT_DEVICE_HIERARCHY=FLAT`,
   `#!/bin/bash --login`, `activation-checkpoint:none` as a SUBCOMMAND, shared
   filesystems vs node-local `/tmp` -- plus the login-node dry-run that catches
   API errors without a queue round-trip. Nine jobs were lost in one session to
   these; eight were the script, not the system.

1. **Never modify code outside `experiments/ezpz/`.** All changes stay here.
   If upstream core doesn't support something, work around it in ezpz.

2. **Every experiment must be tracked.** Any job submitted or run executed
   must have a clear purpose and be documented in an appropriate markdown
   file under `docs/`. Link reports from parent READMEs. End-of-session,
   update `docs/journal.md` with job IDs, terminal evidence, artifacts, and the
   next unresolved gate. The private Agent Vault is the live operations feed;
   it does not replace repository experiment docs or the journal.

3. **Upstream sync protocol:**
   - When pulling changes from upstream `main`, replay any changes to
     `llama3/` onto `ezpz/agpt/` and `deepseek_v3/` onto `ezpz/moe/`.
   - Always update `docs/upstream-sync.md` with what changed and what
     was replayed.
   - Keep `docs/upstream-sync.md` limited to actual upstream integration. PBS
     operations belong in experiment/production docs plus `docs/journal.md`.

4. **Use `backup` instead of `rm`.** The `~/.local/bin/backup` command
   renames with a timestamp instead of deleting.

5. **Never `pip install` torch or its deps.** Can silently replace the
   Intel XPU build with CUDA. Use `--no-deps --no-cache --link-mode=copy`
   for any package that touches torch. Verify with
   `python3 -c "import torch; print(torch.xpu.is_available())"` after.

6. **Never run pre-commit hooks** as a verification step. User handles
   linting separately.

7. **Commit style:** Break changes into logically grouped commits with
   descriptive messages. Never batch unrelated changes.

8. **Never kill running jobs** without explicit user confirmation.

9. **Never discard local changes** — always stash-pull-pop, never
   reset/checkout to throw away work.

10. **Terse responses** — don't summarize what you just did at the end
    of every reply. The user can read the diff.

11. **Operational notification contract:**
    - Write persistent TorchTitan monitor details to the private Agent Vault at
      `https://mbph.tail3e7069.ts.net:10444/n/history/torchtitan/index.md`, under
      the appropriate stable workstream heading. Mirror the consolidated Herdr
      dashboard to `history/torchtitan/dashboard.md` in that vault.
    - Deliver material monitor transitions to iMessage/Photon as one short
      sentence followed by the exact Agent Vault heading URL. Do not send raw
      scheduler dumps, long cron transcripts, or implementation chronology.
    - Deliver monitor execution failures to iMessage/Photon too. Keep unchanged
      healthy polls silent.
    - Use the URL printed by the vault updater instead of constructing it by
      hand. Keep one authoritative notifier per campaign and one consolidated
      Herdr dashboard pane. The consolidated pane must run the repository's
      Rich Python dashboard; never replace it with an ad hoc shell polling loop.

12. **Sunspot filesystem placement:**
    - Run multi-node training from a pinned checkout under
      `/lus/tegu/projects/datascience/foremans/projects/saforem2/`, and keep
      high-volume logs, outputs, and checkpoints on `/lus/tegu`.
    - Do not launch new multi-node training from `$HOME`. Home is acceptable for
      small control files, but it is not the production I/O path.
    - Before submission, record and assert the immutable source SHA and verify
      that `PBS_O_WORKDIR`, output, log, and checkpoint roots resolve to the
      project filesystem.

## Hardware & Platform

- **Machines:** Sunspot (Intel Max 1550 XPU), Aurora (Intel Max 1550 XPU), Polaris (A100)
- **Scheduler:** PBS (`qsub`, `qstat`, `qdel`)
- **XPU limitations:** No flash attention, selective AC may not work. (Was also
  "no Triton backend": stale -- inductor GEMM max-autotune works on XPU,
  `4e95aac30`, and FlexAttention trains MoE since 2026-08-19,
  `docs/guides/known-bugs/moe-flex-attention-blockmask.md`.)
  Always check XPU compatibility before suggesting optimization strategies.
- **torch.optim.Muon** is available since PyTorch 2.9 — prefer it over the custom
  Newton-Schulz implementation. The custom `optimizer/muon.py` is 35% slower.
- **HSDP works and is FASTEST as of 2026-07-27** (torch 2.13.0.dev20260519+xpu).
  The old `aten.normal_.default` init crash (2026-05-04) is FIXED on current
  torch. Measured 2N agpt-2b: HSDP (`dp_shard=NGPU_PER_HOST=12`,
  `dp_replicate=NHOSTS=2`) = 28.06% MFU / 7478 tps, vs pure FSDP
  (`dp_shard=24, dp_replicate=1`) 27.33% / 7284 (+2.7%), vs DDP
  (`dp_replicate=N*12, dp_shard=1`) ~24-26%. Intra-node shard keeps the
  all-gather on the fast fabric. **Prefer HSDP** (`--data-parallel-shard-degree=
  NGPU_PER_HOST --data-parallel-replicate-degree=NHOSTS`); the win compounds at
  20B/80B where DDP won't fit. (Was: "pure FSDP only, HSDP crashes" -- stale.)

## Environment Setup

- **Production (2026-11+):** node-local `module load frameworks/2026.1.0`
  (torch `2.13.0a0`) plus a Lustre uv overlay venv, run in place, nothing
  yeeted: `FW20_VENV` for the 20B/2B seats, `V2_VENV` for 4B/10B
  (`submit/aurora/umbrella-20261130.pbs` L176, L442-481).
- **HEAD `ezpz` (post-sync) needs torch >= 2.16** (journal 2026-11-16); no
  node-local 2.16 runtime exists yet, which is why production seats run pinned
  worktrees.
- **torch 2.13 dev venv (legacy):** `.venv/` in repo root, copied to compute with
  `ezpz yeet-env`; used by the `*_autoretry.sh` scripts and the archived
  `scripts/legacy/failover-bash-2026-06/` wrappers.
- **torch 2.10 conda env (evals, v1):** `source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env`
  Loads `frameworks/2025.3.1` module + user venv overlay. Has lm_eval, vllm, transformers.
- **PBS scripts must NOT use `set -euo pipefail`** — venv activate has unbound vars,
  and `-u` also kills lmod (`ZSH_EVAL_CONTEXT: unbound variable`). Use
  `set -o pipefail` alone.
- **PBS scripts that run lm-eval need ALL FOUR of these**, and missing any one
  fails differently and confusingly. Copy the working recipe from
  `scripts/eval/eval-20b-v2.sh` rather than reassembling it:
  1. `#!/bin/bash --login` — **without `--login` a batch shell has no `module`
     function at all**; the load silently no-ops with `module: command not found`.
  2. `module load oneapi/release/2025.3.1 hdf5 pti-gpu frameworks/2025.3.1` at
     **top level**, not inside a subshell (a subshell load does not persist).
  3. `source venvs/aurora/tt-lm-eval/bin/activate` — the frameworks module alone
     has no `lm_eval`; the venv alone has no MKL
     (`OSError: libmkl_intel_lp64.so.2`).
  4. `set -o pipefail` only, per the rule above.
- **Compute nodes need proxy:** `export http_proxy=http://proxy.alcf.anl.gov:3128`
  (also `https_proxy`, `ftp_proxy`). Required before any `curl`, `pip`, or HF download.
- **Verify a new job's environment with a 10-minute `debug`-queue smoke** before
  spending a real allocation on it. A script that just loads the env and imports
  the libraries costs nothing and catches all four traps above at once.

## Aurora-Specific

### Queue Structure

| Queue | Nodes | Walltime | Notes |
|-------|-------|----------|-------|
| debug | 1–2 | 1h | Fast turnaround |
| debug-scaling | 1–256 | 1h | Best for small-scale tests |
| capacity | 1–16 | 168h | Long-running, good for evals |
| prod → small | 256–1024 | 12h | Production training |

### Job Submission

- **Submit from mbph/mbpr with `ezpz submit`, not `ssh aurora qsub ...`.**
  For an existing PBS script (script mode), from the directory holding a
  local copy of the script:

  ```bash
  uvx --from "git+https://github.com/saforem2/ezpz" ezpz submit <job>.pbs \
    --remote aurora --backend ssh \
    --workdir /lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz
  ```

  Script mode over SSH pipes the LOCAL file to `~/.ezpz-remote-job.sh` on
  the host and runs a bare `qsub` there: `-N/-t/-q/-A` are dropped, and
  there is no `-o` or `-v`. Every qsub option (`select`, walltime, queue,
  account, filesystems, `-o`) must be a `#PBS` directive, and every knob
  needs an in-script default. Pass `--backend ssh`: the default `auto`
  tries IRI first on Aurora, and IRI submits with the CLI's node count
  and walltime instead of the script's directives. Check with `--dry-run`
  first. `ezpz` is not installed on mbph; use `uvx` as above. Watch with
  `ezpz status aurora --backend ssh` (over SSH it lists every user's jobs;
  `--owner` is documented for the IRI list only) and
  `ezpz fetch <jobid> --remote aurora --lines 40`. Reference script:
  `submit/aurora/seat-2b-20261118.pbs` (on the Aurora checkout).
- **Current production path (umbrella):** `submit/aurora/umbrella-*.pbs`, one
  multi-seat PBS job on `frameworks/2026.1.0` overlays with pinned worktrees
  (see "Production Training Status" below).
- **Single-chain native auto-retry:** `scripts/submit_agpt_{2b,20b,80b}_autoretry.sh`.
  As of 2026-12-04 (`dffc44439d`) they pass HEAD's token-unit batch flags and
  `--optim.lr-scheduler.*`, so they need a torch >= 2.16 venv; the Aurora
  `.venv` is 2.13. 2B/20B on HEAD also need
  `EXTRA_ARGS=--parallelism.data-parallel-replicate-degree=3` (padded
  `Shard(0)` OOM, journal 2026-11-16). To run one v2 seat on its own, use the
  umbrella with `-v MULTI_ONLY=3` (4B) or `=4` (10B); see `submit/README.md`.
  The scripts use
  `ezpz launch --auto-retry` (ezpz >= 0.17.1, PR #170) -- ezpz owns the
  split + scrape + swap + retry loop. The scripts yeet the venv to the
  whole (un-split) nodefile themselves (auto-retry does NOT broadcast)
  and compute `--nproc`/GBS from the active count (`NHOSTS_TRAIN*12`).
  Portable: Aurora PBS headers by default (AuroraGPT/prod/home:flare,
  data list `olmo-mix-1124`), Sunspot via qsub overrides
  (`-A datascience -q workq -l filesystems=tegu:home`, data list
  `books`). Contract:
  `NHOSTS_TRAIN` + `select=active+spare`, `--spare-nodes auto`. 2B/20B
  default to `_real` cos_sin RoPE (compile-lowerable) with the validator
  on; the 80B script defaults to the confirmed-stable
  **TP=4/LBS=1/AdamW LR=1e-6** corner (supersedes the legacy TP=2
  default, which NaNs at production GBS) and **warns when
  `dp_degree=NGPUS/TP > 186`** (the grad-path NaN trigger; safe corner
  validated only to ~62N). See `docs/guides/bad-node-failover.md`.
- **Archived (2026-12-04, not maintained):** the bash `failover_lib.sh`
  wrapper scripts
  `scripts/legacy/failover-bash-2026-06/submit_agpt_{2b,20b,80b}_aurora_venv_failover.sh`
  (torch 2.13 `.venv/`, LBS=2, fp32 master, bash preflight + spare-swap
  via `NHOSTS_TRAIN`/`FAILOVER_MAX_RETRIES`/...; superseded by native
  auto-retry 2026-06-24) and the earlier multi-chain umbrellas
  (`submit_agpt_multi_autoretry.sh` and friends) in
  `scripts/legacy/umbrella-2026-08-10/`. Old flags; kept to reproduce
  earlier Aurora runs. `scripts/failover_lib.sh` stays in `scripts/`
  as the fixture-tested failure-taxonomy reference
  (`tests/failover/run_tests.sh`). The non-failover
  `submit_agpt_{2b,20b}_aurora_venv.sh` were REMOVED 2026-06-24 (recover from git history if ever needed).
- **Legacy torch-2.10 v1 scripts** live under `submit/{aurora,sunspot}/*.sh`
  with their own README. They produced every v1 (bf16-tainted)
  trajectory and are kept only for reproducing v1 numbers — nothing
  live calls into that directory anymore.
- **`scripts/train_agpt_{2b,20b,80b}_venv.sh`** are interactive
  launchers (run from a compute node with an existing allocation),
  not PBS submitters.
- **yeet-env tarball mode (`.venv.tar.gz` + `ezpz yeet --src ...`) is
  the default at scale.** Per-file rsync mode is the fallback. Tarball
  broadcast is sub-linear: 8N=70s → 256N=133s → 512N=175s → 1024N=255s
  → 4096N=750s. The old 1-2h "saturate flare for hours" warning was
  from per-file rsync mode and no longer applies — but still don't
  start multiple 512N+ jobs in the same minute.
- Always chain continuations: `qsub -W depend=afterany:<jobid> <script>`

### yeet-env Scaling

Copies `.venv/` (8.6GB) from flare to `/tmp` on every compute node.
**Tarball mode (`.venv.tar.gz` broadcast) is the default at scale**
and is sub-linear:

| Nodes | yeet (s) | Per-node (ms) |
| ----: | -------: | ------------: |
|     8 |     70   |         8,700 |
|    64 |     91   |         1,425 |
|   256 |    133   |           519 |
|   512 |    175   |           341 |
|  1024 |    255   |           249 |
|  4096 |    751   |           183 |

Two regimes: < 128 nodes is dominated by the one-time local extract
(~70-91s flat); ≥ 128 nodes the broadcast tree depth dominates, with
each 2× in nodes adding 1.5-1.8× wall-clock. Even at 4096N the
pre-launch overhead is under 13 minutes.

The "1–2+ hours per-file rsync DO NOT run concurrently" pattern still
applies if you fall back to rsync mode (no `.venv.tar.gz` present),
so always build the tarball first via `ezpz tar-env`. See
[`docs/guides/running-with-newer-pytorch.md`](docs/guides/running-with-newer-pytorch.md).

### Optimizer Constraints at Scale

- **Muon broken at 80B:** bf16 overflow in Newton-Schulz at dim=9216 (NaN
  from step 7 regardless of LR; not relieved by batch size). Do NOT use Muon
  at 80B.
- **SophiaG broken at 80B ONLY at small batch.** It NaN'd at GBS=192, but at
  the production batch GBS=6144 it runs clean with a real LR-finder minimum
  at lr~2.5e-6 (larger batch smooths the Hessian grad*grad estimate below the
  bf16 overflow threshold). It is a viable 80B optimizer at production batch.
- **80B optimizer choice at GBS~6144 (measured 2026-06-27):** prefer **mano**
  (safest: clean broad U-min, suggested LR ~3e-6) or **sophiag** (lowest
  loss but narrower band, suggested LR ~1e-6). **AdamW is the worst of the
  three at this batch.**
- **80B AdamW at production GBS is on a NaN cliff.** At GBS=6144 the usable LR
  ceiling is only ~7e-7; LR=1e-6 sits PAST the last stable point (NaN onset
  1.36e-6), which is why GBS~6000 AdamW runs NaN nondeterministically. The
  old "use LR=1e-6" guidance is unsafe -- if staying on AdamW use ~5e-7, but
  prefer mano/sophiag. The small-batch "AdamW 1.1e-5" finder number does NOT
  transfer (batch-dependent: ~14x lower ceiling at production). See
  [`docs/experiments/lr-finder/agpt/README.md`](docs/experiments/lr-finder/agpt/README.md#2026-06-27----80b-at-the-production-batch-gbs6144-sunspot).
- **torch.compile at 512N (April 2026):** 2B took 12+ h, 80B OOMed on CPU.
  Superseded for 2B/4B/10B/20B: the 512N umbrella seats run compiled (no
  `--compile.no-enable`; the 4B seat's `9146603` retries crashed in
  `torch.compile`). On HEAD `compile=True` compiles the `loss` region only
  (`compile.py`); per-block compile is opt-in via `EZPZ_AGPT_COMPILE_BLOCKS`.
  Keep `--compile.no-enable` for 80B. See `docs/guides/known-issues.md`.
- **torch.compile time:** ~7–15 min at 256N depending on model size.
  4+ hours at TP=4 for 80B.

### Evaluation Pipeline

- **Checkpoint conversion:** `eval/convert_to_hf.py` converts DCP → HF safetensors.
  `--model_flavor` is **required** (`convert_to_hf.py` L288-290) and depends on
  the STEP: `2b`/`20b` (complex) or `2b_real`/`20b_real` (cos_sin). The wrong
  one exports silently corrupt weights. Resolve with
  `scripts/eval/rope_flavor_for_step.py --chain <chain> --step <N>`; registry in
  `docs/guides/known-bugs/rope-flavor-mismatch.md` (20B-512 >= 4401, 20B-256
  >= 3101, 2B-512 >= 30401 are cos_sin; 2B-256 is complex throughout; MDS uses
  `2b-mds`). `eval-{2b,20b}-v2.sh` require an explicit `MODEL_FLAVOR`;
  `convert_and_eval.sh` always passes the complex flavor.
  2B takes ~4 min, 20B takes ~20–30 min.
- **HF config:** Must copy `eval/configs/agpt_{2b,20b}_config.json` + tokenizer
  files from `assets/hf/gemma-7b/` into the HF checkpoint dir.
- **lm-eval:** Use bare `module load frameworks/2025.3.1` (NOT the user venv).
  The user venv has transformers 5.6.2 which breaks lm-eval's HF backend
  with `TypeError: LlamaForCausalLM.__init__() got unexpected kwarg 'dtype'`.
  Must also set `HF_HUB_ENABLE_HF_TRANSFER=0`.
- **Device:** `--device xpu` for lm-eval HF backend. 2B fits on 1 tile.
  20B (~40GB bf16) may need multi-tile. 20B MMLU-5 fits at `batch_size=1` (batch 8 overflows a
  tile on the longest 5-shot contexts); `scripts/eval/prod-chain/eval-prod-chain.sh` sets `MMLU_BATCH=1`
  and `mmlu5-per-tile.pbs` runs one checkpoint per tile (`docs/evals/2026-12-04-20b-mmlu-aurora-oom.md`).
- **Tokenizer:** google/gemma-7b, vocab_size=256128, bos=2, eos=1.

## Key Paths

```
torchtitan/experiments/ezpz/
├── agpt/                    # AuroraGPT model configs and registry
├── competition/             # Loss speedrun competition
├── datasets.py              # Generic HF dataset streaming
├── docs/                    # All documentation
│   ├── journal.md           # Day-by-day development log
│   ├── upstream-sync.md     # Upstream merge tracking
│   ├── competitions/        # Competition leaderboard + tracking
│   ├── configs/             # Model config docs
│   ├── evals/               # lm-eval results per model (v1 vs v2)
│   ├── experiments/         # Per-machine smoke / benchmark / LR-finder reports
│   ├── guides/              # Known issues, pytorch setup, XPU attention,
│   │                        # bf16 norm freeze, TP loss-reporting bug
│   ├── meeting-notes/       # AuroraGPT sync agendas + action items
│   ├── production/          # Live production training tracking (per-model, per-N)
│   ├── scaling/             # Per-model scaling study results
│   ├── summaries/           # Periodic 2-week / monthly retrospectives
│   └── upstream-issues/     # Upstream PR drafts + repro scripts
├── moe/                     # MoE model (DeepSeek-style) + parallelize
├── optimizer/               # Custom optimizers (Mano, SPAM, Muon, SophiaG, ADOPT)
├── rl/                      # GRPO reinforcement learning (task registry)
├── scripts/                 # Training, benchmark, LR-finder scripts
├── submit/aurora/           # umbrella-*.pbs = current production (frameworks/2026.1.0);
│                            # submit_agpt_*.sh = legacy torch 2.10 v1 launchers
├── trainer.py               # FaultTolerantTrainer (overrides Trainer)
├── validator.py             # EzpzValidator (overrides Validator with TP loss fix)
├── blendcorpus/             # Blendcorpus dataloader (with serve_validation flag)
└── train.py                 # Main training entry point
```

## Running Training

```bash
# Interactive (from compute node with allocation)
ezpz launch python3 -m torchtitan.experiments.ezpz.train \
    --module ezpz.agpt --config ezpz_agpt_2b

# PBS submission (from login node)
qsub -l select=2 -N my_job -v CONFIG=speedrun_2b_muon \
    torchtitan/experiments/ezpz/competition/submit_run.sh
```

## Available Optimizers

| CLI name | Container | Implementation |
|----------|-----------|----------------|
| `adamw` | `OptimizersContainer` | `torch.optim.AdamW` |
| `muon` | `MuonOptimizersContainer` | Custom Newton-Schulz (slow) |
| `torchmuon` | `TorchMuonOptimizersContainer` | `torch.optim.Muon` (fast) |
| `mano` | `ManoOptimizersContainer` | Manifold-normalized (arxiv 2601.23000) |
| `spam` | `SPAMOptimizersContainer` | Spike-aware Adam (arxiv 2501.06842) |
| `sophiag` | `SophiaGOptimizersContainer` | Second-order Hessian |
| `adopt` | `ADOPTOptimizersContainer` | Adaptive clipping |

## HF Dataset Streaming

Any HF dataset works as `--dataloader.dataset <path>`:
```bash
--dataloader.dataset HuggingFaceFW/fineweb-edu
--dataloader.dataset stanfordnlp/imdb
```

Auto-registered at runtime via `datasets.py`. No core changes needed.

**Caution:** Submitting many streaming jobs simultaneously hits HF rate limits
(1000 API requests / 5 min). Stagger submissions or cache locally.

## Competitions

**Tracking:** `docs/competitions/`
**W&B:** https://api.wandb.ai/links/aurora_gpt/hda3milo

| Competition | Winner | Loss |
|-------------|--------|------|
| 1000 steps, 2N, GBS=48 | Muon 3.557 / AdamW+QK-Norm 3.569 | 3.557 |
| 10B tokens, 8N, GBS=384 | AdamW 2.711 | 2.711 |
| 1000 steps, 2N, GAS=8, GBS=384 | AdamW+QK-Norm 3.205 | 3.205 |

**Key pattern:** Mano/Muon win short runs, AdamW wins in cosine decay phase.

## Recent Findings (2026-04-29 → 2026-05-04)

> Historical (2026-05). Annotated 2026-12-04: the HSDP init crash is fixed
> and the TP loss bug is fixed upstream; see each bullet.

Big-ticket items from the last week. Each links to the canonical writeup
under `docs/`. Always check the relevant guide before suggesting work
that touches one of these areas.

- **bf16-master RMSNorm-freeze (2026-04-29).** All v1 production runs
  (2B / 20B / 80B) had `training.dtype = bfloat16`, keeping the master
  param copy in bf16. RMSNorm.weight starts at 1.0; the bf16 ULP at 1.0
  is ~7.8e-3 and per-step optimizer updates are ~1.6e-5 — every update
  rounds to zero. **All v1 RMSNorm.weights stayed at 1.0 for the whole
  run.** Fixed by flipping the default to `float32`. v2 production was
  restarted from scratch (path 2). End-to-end smoking gun:
  - **2B**: v2 ARC-Easy hit 0.429 at 100B tokens; v1 hovered at 0.272
    across 450B tokens (+19.8pp ARC-Easy / +15.4pp HellaSwag).
  - **20B**: v2 ARC-Easy `acc` lifts cleanly 0.271 → **0.444** across
    steps 100-800 (10-80B tokens); v1 256N flat at ~0.27 across all of
    0-63B tokens. HellaSwag `acc_norm` 0.254 → 0.284 (+3pp above v1).
  - **Direct weight verification**: v1 ckpts have RMSNorm.weight
    variance ≡ 0 (every value exactly 1.0); v2 step-5000 has
    mean(var)=1.2e-4, std=0.011, range [0.926, 1.102] across 25 norm
    layers. Final-norm channels scaled up uniformly to ~10% above init.
  See [`docs/guides/training-dtype-bf16-norm-freeze.md`](docs/guides/training-dtype-bf16-norm-freeze.md).

- **TP > 1 loss reporting was off by `dp_world_size`** in the window
  2026-04-27 (upstream commit `1786292d`) through 2026-05-18 (upstream
  commit `d64eabcce`, [PR #3159](https://github.com/pytorch/torchtitan/pull/3159)).
  `_dist_reduce` short-circuited DTensor inputs with `full_tensor()`
  and skipped the requested mesh `all_reduce` when the meshes were
  orthogonal. Loss is a Replicated DTensor on the TP mesh; reductions
  are requested across `loss_mesh = batch × cp`. Reported `loss =
  true / dp_world_size` (gradients/optimizer steps unaffected). Fix:
  PR #3159 switched the DTensor branch to `x = x.to_local()` followed
  by the unconditional mesh `all_reduce`. Our local workarounds
  (`loss.full_tensor()` in `trainer.py` + `EzpzValidator(Validator)`
  in `validator.py`) were removed once the upstream fix had been in
  our `ezpz` branch via sync long enough to validate. **No current
  production runs use TP > 1**, so no live dashboard is wrong — but
  historical 80B v1 W&B traces from the affected window show
  `loss / 1536`. See
  [`docs/guides/loss-reporting-tp-dist-reduce.md`](docs/guides/loss-reporting-tp-dist-reduce.md).

- **`compile + AC + TP=2` crashes on torch 2.13 for the entire
  agpt 80B family** with the
  `tensors_saved_with_vc_check`/`tensors_saved_for_backwards_with_vc_check_slice`
  AOT autograd assertion (`DeviceMesh` leaks into saved-for-backward
  tensors). Toy repro using legacy `parallelize_module` does NOT fire
  — needs the new `Module.parallelize` + `LocalMapConfig` path.
  **Bisect on 2026-05-05 with `agpt_{50b_wide, 70b_wide, 80b}` jobs
  12465952 (4N) and 12465962 (2N) showed all three crash on torch 2.13;
  the May 3 "depth-sensitive — works at 48 layers" claim was a
  torch-2.10-only artifact and is wrong.** Bug is **torch-2.13-sensitive**,
  fires on every config we've tried (smallest tested:
  `agpt_50b_wide` ~48B params, 2N, ~30s to crash).
  Workaround: `compile=OFF` for any 80B-family config on torch 2.13.
  Toy repro:
  [`docs/upstream-issues/repro_devicemesh_in_saved_tensors.py`](docs/upstream-issues/repro_devicemesh_in_saved_tensors.py).

- **HSDP (`dp_replicate × dp_shard > 1`) hits an `aten.normal_.default`
  failure during init** (2026-05-04). Param init goes through
  `nn.init.trunc_normal_(param)` → `tensor.normal_(mean, std)` in-place,
  but DTensor sharding-prop has no strategy for in-place `normal_` on
  HSDP-style 2D meshes with mixed Replicate/Shard placements:
  `RuntimeError: aten.normal_.default: in-place operations that require
  placement changes are not supported`. Workaround until the
  materialize-then-init-then-redistribute fix lands: just use pure FSDP
  (`--data-parallel-shard-degree=<world_size>` and
  `--data-parallel-replicate-degree=1`).
  **RESOLVED (2026-07-27):** no longer reproduces; HSDP is the preferred
  layout ("Hardware & Platform"). The v2 umbrella seats run HSDP
  (`--parallelism.data-parallel-shard-degree="$PPN"
  --parallelism.data-parallel-replicate-degree="$nnodes"`,
  `umbrella-20261130.pbs` L622-623).

- **Recurring `signal 9` Aurora NODE_FAIL pattern.** Four production
  jobs (8459818, 8460301, 8460302, 8463659) killed mid-run with
  `shepherd died from signal 9` on four different nodes. step-N
  ckpts saved cleanly so trajectories are resumable. Open question
  whether to file an ALCF support ticket — see
  [`docs/meeting-notes/agpt-sync.md`](docs/meeting-notes/agpt-sync.md).

- **1024N init OOM/SIGSEGV (2026-05-04).** First-ever 1024N attempts
  on the v2 stack (8463182 2B, 8463183 20B) both crashed at startup
  in `set_determinism` distributed-init at 12,288 ranks
  (std::bad_alloc / SIGSEGV respectively). 256N/512N work fine. Bracket
  with 768N / 896N before resubmitting. See
  [`memory/project_1024n_init_crash.md`](.).

- **`EzpzValidator` at 80B TP=4: the "CCL deadlock" was a phantom.** The
  prior "validator deadlocks on a collective at 80B TP=4" framing is not
  backed by any log -- it conflated two unrelated NON-collective failures
  (a validator dataloader cold-cache `mmap`-race CRASH in job 12469584, and a
  training-side `_build_index_mappings` barrier stall in job 12469597) plus a
  genuine `loss_fn` tuple-unpack crash in `validator.py`. All now fixed
  (tuple-unpack; validator inherits the warm `data_cache_path`; prewarm builds
  the validation index). 2B/2N validator smoke is green (12469561); **80B TP=4
  validation CONFIRMED working 2026-06-28 (job 12469784, 4N/dp=12, warm cache):
  `validate()` completed at step 1, finite loss, no mmap/AttributeError/CCL
  hang.** (Confirmed at dp=12; a 62N pass would be belt-and-suspenders for
  production dp=186.) `VALIDATOR_ENABLE=0` remains the escape hatch. Full
  evidence: [`docs/guides/known-bugs/validator-tp4-at-80b.md`](docs/guides/known-bugs/validator-tp4-at-80b.md).

## Common Pitfalls

- **Optimizer name casing:** Config objects use `"AdamW"` (capital), CLI uses
  `"adamw"` (lower). Use container Config classes in programmatic configs.
- **QK-Norm RMSNorm:** Needs `param_init=_NORM_INIT`, and lowercase alias
  (`2b_qknorm`) in `agpt_configs`.
- **Checkpoint conflicts:** Concurrent jobs must use different `checkpoint.folder`.
- **FSDP empty model parts:** Custom optimizer containers must handle model parts
  with zero parameters after sharding.
- **HF rate limits:** 24 ranks × multiple jobs = hundreds of API requests.
  Stagger PBS submissions by 5+ minutes.
- **HSDP works + is fastest as of 2026-07-27** (the 2026-05-04 init crash is
  fixed on current torch). Prefer `dp_shard=NGPU_PER_HOST` +
  `dp_replicate=NHOSTS` (+2.7% MFU vs pure FSDP at 2N). See "Recent Findings".
- **TP > 1 `loss:` in the 2026-04-27..05-18 window** reads `true /
  dp_world_size` (historical 80B v1 traces). Fixed upstream by PR #3159 and the
  local workarounds were removed; current runs report correctly. See "Recent
  Findings" above.
- **`--dataloader.dataset=user/repo` (HF hub path) silently overrides
  `--dataloader.dataset-path`.** A warning is now emitted; if you want
  a local file dataset use `--dataloader.dataset blendcorpus
  --dataloader.dataset-path <txt-file>` instead.

## Production Training Status (Aurora)

Tracking in `docs/production/` (index: `docs/production/README.md`). Status as
of 2026-12-06, from the on-disk audit after umbrella `9155162` (`docs/production/2026-12-06-umbrella-9155162.md`)
and the seat-2 replacement (`docs/production/2026-12-06-seat2-replacement-options.md`).

**Production path:** one multi-seat umbrella PBS job,
`submit/aurora/umbrella-*.pbs` (current: `umbrella-20261206.pbs`, run by `9176336`, with continuation
`umbrella-20261207.pbs` headed by `9176668`; `umbrella-20261130.pbs` with seat 2
replaced by a 4B v2 cooldown fork). Last finished job
`9155162` (2346N, `large`, 24h, Dec 5-6, `-r y -W tolerate_node_failures=all`)
ended at walltime; seats 0, 4 and 5 died mid-run and the 2B fork finished. Relaunch
**`9176336` is queued** (2346N, `large`, `umbrella-20261206.pbs`, submitted from `torchtitan-ezpz/logs` 2026-12-06 18:23 UTC),
with continuation **`9176668`** held on `afterany:9176336` (heads `umbrella-20261207.pbs`, identical except the three 20B seats run the token-count backport; `9176337` replaced at 22:05). `9176081`/`9176087` were deleted before start on 2026-12-06 18:23 UTC. `9146603` (Dec 1-3) also ended at walltime. Before it: `9143762` and `9144388` each died to one node
(PBS `-14`, non-rerunnable; `docs/production/2026-12-01-umbrella-9144388.md`).
The umbrella scripts (`umbrella-20261120.pbs`, `umbrella-20261130.pbs`) and the
replica-aware DCP load (`replica_aware_load.py`, #114) are merged via PR #119
(`0d0ad90f74`) and PR #118 (`924b3b80f7`), landing in `ezpz` with PR #127. Seats run on the node-local
`frameworks/2026.1.0` image (torch `2.13.0a0`) with Lustre uv overlay venvs,
each from a pinned worktree (20B-512 and the 20B `step-3000` fork `dc6c150`;
20B-256 `151f305`; 4B/10B v2 and the 4B cooldown fork `e106d3aac`, the replica-aware load backport;
the cooldown fork runs from its own clone `torchtitan-v2-olmomix-e106d3aac-4bcool`).
`9176668` instead points the three 20B seats at the token-count backport clones
(`torchtitan-20b512-fixedpos-tokmetric-8a03695` and `torchtitan-20b-from3000-fixedpos-tokmetric-8a03695` at
`8a0369541` = `dc6c150` + `5881b61ae`'s token-count metric; `torchtitan-20b256-fixedpos-tokmetric-a930ae5` at
`a930ae5b2` = `151f305` + the same backport), so the 20B seats log
`global_valid_tokens` (PR #130) in the continuation but not in `9176336`. Backport branches
`prod-20b-tokmetric-{dc6c150,151f305}` are pushed to `origin`. Nothing is yeeted. A supervisor relaunches a dead seat
unless `logs/multi-autoretry-<job>/trainer-<idx>.nan-stop` exists. Each seat's
resume position comes from the checkpoint's stored `consumed_samples`; the
`RESUME_SAMPLES_*` constants in the script are fallback-only and stale. Seats run
compiled: the script passes no `--compile.*` flag and the pinned configs default
to `compile=True`. The `scripts/submit_agpt_*_autoretry.sh` single-chain submitters still work but are
not what production runs. Post-sync `ezpz` (`origin/ezpz`) needs torch >= 2.16,
so the pins stay until a node-local 2.16 runtime exists (journal 2026-11-16).

| Chain | Checkpoint dir (under `outputs/checkpoints/`) | Head | State |
|---|---|---|---|
| 20B 512N | `agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000-fixedpos` | `step-12300` | queued (`9176336`); seat died in `9155162` (XPU OOM on restart), logged 12,320, loss 2.411; runs on 256N (GBS 12288), where saves work; the 6144-rank save segfault (#115) is not fixed |
| 20B 256N | `agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos` | `step-25200` | queued (`9176336`); walltime `9155162`, logged 25,300, loss 2.373; empty `step-25300` in `outputs/checkpoints-quarantine-20261206/`; passed the old 22,740 NaN; the NaN `step-22800` from `9092662` stays in `outputs/checkpoints-quarantine-20261130/` |
| 2B 512N const-LR fork | `agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200-REAL-fixedpos` | `step-46429` | **COMPLETE** (`9155162`, 2026-12-05 16:38 UTC, loss 2.682); no longer in the umbrella (seat 2 replaced 2026-12-06). The `9144388` NaN after `step-43300` did not recur: `9146603` resumed from `step-43300` (clean per scan `9144819` and `9145356`) and trained to walltime |
| 4B v2 512N | `agpt-v2-4b-4k-olmo-mix-n512-20261109` | `step-56100` | queued (`9176336` seat 3); walltime `9155162`, logged 56,151, loss 2.468. Empty `step-56152` quarantined to `outputs/checkpoints-quarantine-20261206/` |
| 10B v2 512N | `agpt-v2-10b-4k-olmo-mix-n512-20261111` | `step-32500` | queued (`9176336`); seat died in `9155162` (mass segfault ~03:30 UTC), logged 32,500, loss 2.422 |
| 4B v2 cooldown fork (seat 2) | `agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100` | seed `step-56100` (symlink at job start) | queued (`9176336` seat 2); AdamW 1e-4 -> 0 linear over 56,101-66,100 (`training.steps=66100`, `decay_ratio=0.15128593`), 512N, GBS 6144, saves every 250 with `--checkpoint.no-last-save-model-only`; paired with seat 3 (constant LR, same seed and data). If it reaches `step-66100` in `9176336`, change seat 2 before `9176668` starts |
| 20B fork from `step-3000` | `agpt-20b-sophiag-olmo-mix-1124-n256-gbs12288-from3000-fixedpos` | `step-4300` | queued (`9176336`); supervisor gave up on the seat in `9155162`, then ranks it no longer tracked saved `step-4300` (loss 2.573) |

Operational facts:
- `IDLE_TIMEOUT` (auto-retry no-output watchdog) must exceed the silent DCP load time. 20B-256N loads take ~1700-1900 s; 1800 s killed three 20B seats mid-load in `9144388`. The Aurora scratch copy that queued `9155162` defaults to 3600 (checked 2026-12-04); git now matches it (it was 1800 at `422adebb36`). Set it explicitly and check the last job's `Finished loading the checkpoint in N seconds` before submitting.
- A seat resumes from the newest `step-*` with `.metadata` in its own dir. Still move NaN step dirs out before resubmitting (`9107532` seat 1 loaded a NaN `step-22800`), and quarantine empty ones (walltime cuts a save off).
- 6144-rank checkpoint loads print nothing. With the replica-aware load the 4B 512N load takes 614 s (`9107456`); without it (`9094039`) they exceeded the 3600 s idle watchdog and slowed every other seat to ~4% MFU.
- oneCCL `N pending requests in pool 0` warning dumps keep a seat's log fresh,
  so the idle watchdog never fires on a seat hung in a collective.
- `9155162`: the longest load was 2,427 s (20B-256). All three 20B seats logged one step at ~1000x loss (~2450) after a 22-27 min stall and recovered within ~5 steps; cause open.
- The merged-tree Aurora smoke `9155226` did not prove 4B/10B resume (4B died in torch.compile; 10B `max_abs_diff=0.21546`); Sunspot `12486354` passed all six rows bit-exact (journal 2026-12-03).

Finished or historical (one line each):
- 2B 512N canonical chain: COMPLETE 2026-08-13, step 46,429, 4.674T tokens, loss 2.687.
- 2B 256N async chain: COMPLETE 2026-06-29, step 92,859.
- 20B 512N constant-LR chain NaN'd from 11,101 (`8938159`, 2026-10-18/19); fixedpos fork from `step-10800` (PR #66).
- 1024N (12,288 ranks) init crashed in `set_determinism` (`8463182`, `8463183`, 2026-05-04); 768N 10B diverged at step 1 (`9053470`, 2026-11-11).
- Recurring Aurora `signal 9` NODE_FAIL on long jobs (2026-05); resume from the last checkpoint.
- Status as of 2026-11-30 (umbrella `9144388` running; heads 20B-512 `step-11400`, 20B-256 `step-22800`, 2B `step-43300` NaN-stopped, 4B `step-36000`, 10B `step-15000`, fork `step-3400`): superseded; outcome in `docs/production/2026-12-01-umbrella-9144388.md`.

### v2 — 80B

**RUN ALL 80B EXPERIMENTS AT >=4N.** 80B peaks at **88.94% memory at
4N/TP=2** — it barely fits there, so **2N is below the model's memory
floor**. At 2N you get OOM-class failures (`UR_RESULT_ERROR_OUT_OF_RESOURCES`
before step 1 at TP=2; a `GPU NotPresent/banned` fault at the step-1->2
optimizer-state allocation at TP=4, after peaking 84% at step 1) that are
easily mistaken for sharding/DTensor bugs. **Any 80B conclusion drawn from a
2N run is void — re-run at 4N+ before believing it.** (Learned the expensive
way 2026-08-03: a full implement->review->smoke cycle chased a "qk_norm TP=4
DTensor bug" that was 2N memory pressure; see the 2026-08-03 agpt-sync entry.)

**80B @ 4N/TP=4 is CLEAN and is the roomiest corner** (job 12472452,
2026-08-03, 10/10 steps): loss 12.98 -> 11.30, **memory plateaus at 70.25%**
(step 1 50.68% -> steady 44.95GiB/70.25%), no device/NotPresent/OOM errors.
That is ~19 points more headroom than 4N/TP=2's 88.94%, because TP=4 shards
params over 4 ranks instead of 2. **There is no TP=4 bug** — the earlier
"TP=4 is broken" reading came entirely from 2N runs. Prefer TP=4 at 80B.

**Working path identified 2026-05-05** (job 12466025, 4N smoke, 20
steps, see `logs/agpt-80b-no-compile-t213-12466025/run.log`):

- `agpt_80b @ TP=2, AC=full, compile=OFF, AdamW LR=1e-6, fp32-master`
  on torch 2.13.
- Loss descended cleanly **12.98 → 10.46** (-2.52 nats) over 20 steps.
- MFU steady at **~17.8%** (matches what compile-on used to give v1
  on torch 2.10).
- Memory **88.94%** at peak (4N gives ~7 GiB per-tile headroom).
- Grad-norm bumped to ~34 around steps 15-16 then recovered to ~14
  by step 20 — production should add the 200-step linear warmup the
  2B/20B v2 configs use.

`compile=ON` is currently broken for the 80B family on **both** torch
versions (torch 2.10: step-1 hang regression since Apr 16-23 upstream
changes; torch 2.13: DeviceMesh-in-saved-tensors AOT autograd
assertion). `compile=OFF` is the only viable v2 path until either
upstream bug is fixed.

Not yet restarted as production — needs warmup added + a long-running
script. Job 12466025 was a smoke validation only.

### v1 (bf16-tainted, historical)

All v1 trajectories are kept under each per-trajectory page in
`docs/production/agpt/{2b,20b,80b}/n*/` for v1-vs-v2 comparison
purposes. Don't add tokens to v1 chains — they're frozen reference
points. Confirmed bf16 freeze: every v1 RMSNorm.weight is exactly
1.0 (variance ≡ 0); v2 step-5000 has mean(var)=1.2e-4, std=0.011,
range [0.926, 1.102] across 25 norm layers — i.e. norms are actually
training in v2. See `docs/guides/training-dtype-bf16-norm-freeze.md`.

## Scaling Study Results (Aurora)

### 2B Scaling (torch 2.10, compiled)
| Nodes | TPS/GPU | MFU |
|-------|---------|-----|
| 2 | 5,500 | 22% |
| 4 | 5,380 | 20% |
| 16 | 5,553 | 21% |
| 32 | 4,500 | 18% |
| 128 | 3,950 | 15% |
| 256 | 2,500 | 9.5% |

### 2B Scaling (torch 2.13, compiled, Sunspot)
| Nodes | TPS/GPU | MFU |
|-------|---------|-----|
| 2 | 7,142 | 27.6% |
| 4 | 7,068 | 27.3% |
| 16 | 6,995 | 27.0% |
| 64 | 6,702 | 25.9% |

## Known Bugs / Open Issues

Active issues with workarounds in place. For the full diagnosis +
empirical evidence, follow the doc link.

- **HSDP init crash — FIXED (2026-07-27).** The `aten.normal_.default:
  in-place operations that require placement changes` crash (2026-05-04)
  no longer reproduces on torch 2.13.0.dev20260519+xpu; HSDP trains clean
  and is +2.7% MFU over pure FSDP. Use HSDP (`dp_shard=NGPU_PER_HOST`,
  `dp_replicate=NHOSTS`). See "Recent Findings".

- **`compile + AC + TP=2` AOT autograd crash on the agpt 80B family
  (torch 2.13).** `tensors_saved_with_vc_check` AssertionError —
  `DeviceMesh` leaks into saved-for-backward tensors. Bisect on
  2026-05-05 (jobs 12465952 + 12465962) showed the bug fires on every
  config in the family (smallest tested: `agpt_50b_wide` ~48B params,
  2N, ~30s to crash). The May 3 "depth-sensitive — works at 48 layers"
  claim was a torch-2.10-only artifact. **Bug is torch-version-sensitive:
  fires on torch 2.13, did not fire on torch 2.10.** Workaround:
  `compile=OFF` for 80B-family on torch 2.13, OR stay on torch 2.10
  for these configs. Toy repro:
  [`docs/upstream-issues/repro_devicemesh_in_saved_tensors.py`](docs/upstream-issues/repro_devicemesh_in_saved_tensors.py).

- **80B TP=2 regression on torch 2.10:** Hangs at step 1 since upstream
  changes April 16-23. Works on torch 2.13. See `project_80b_bisect`
  memory.

- ~~**MoE SIGABRT:** MOE models crash after upstream `00b7f569` refactor —
  `edp_mesh=None` when EP disabled.~~ **Resolved:** MoE trains at TP=1/2/4,
  eager and compiled (`8792615`, `6e4e1996f`; `docs/guides/known-issues.md` "MoE + Tensor Parallelism"); EP fixed in #110
  (`b46660d65`); the `moeep` smoke row passes on Sunspot `12486354` and
  Polaris `7911715` (journal 2026-12-03). EP a2a at size is a separate open
  issue (`docs/guides/known-bugs/moe-ep-a2a-degrades-with-size.md`).

- **TorchMuon integration:** `_CompositeOptimizer` wrapper needed for
  `OptimizersContainer`'s one-optimizer-per-model-part constraint.

- **IPEX import steals 60 MiB/rank:** Removing
  `import intel_extension_for_pytorch` fixed the 80B TP=2 OOM
  regression. Don't re-add it.

- **tyro Callable crash:** `trace_post_processor: Function.Config | None`
  in Profiler.Config. Fixed with `tyro.conf.Suppress`. PR
  pytorch/torchtitan#3038.

- **User venv transformers conflict:** The user venv at
  `venvs/aurora/torchtitan-ezpz-aurora_frameworks-2025.3.1/` has
  transformers 5.6.2 which breaks lm-eval's HF backend. Use bare
  `module load frameworks` for evals.

- **Stale checkpoint resume crash:** Trying to resume from a checkpoint
  built with a different parallelism config crashes silently. Fix:
  rename old checkpoint dir to `.bak-YYYYMMDD`.

- **Recurring Aurora `signal 9` NODE_FAIL** on long-walltime jobs (4
  jobs killed across 4 different nodes). Cause unclear; resume from
  most recent ckpt is the operational workaround. Possibly worth an
  ALCF support ticket.

- **1024N init OOM/SIGSEGV** at 12,288 ranks during `set_determinism`
  broadcast. First-ever attempts on v2 stack (8463182 / 8463183) both
  died in 211s. 256N/512N unaffected. See
  [`memory/project_1024n_init_crash.md`](.).

## User Preferences (operational)

These are *preferences* (style/formatting), not rules. Hard rules
moved up to "Golden Rules".

- **Always document experiments** — every run needs a markdown report
  under `docs/experiments/<module>/<machine>/<date>-<purpose>.md`,
  linked from a parent README.
- **Don't modify project-level `.gitignore`.**
- **Don't add `.ezpz-interactive-launch.sh`** to git — use
  `scripts/interactive-launch.sh`.
- **Append-only tables** — production training progress tables should
  append, not replace.
- **Production runs `submit/aurora/umbrella-*.pbs`** (multi-seat, frameworks
  overlays, pinned worktrees). `scripts/submit_agpt_*_autoretry.sh` (native
  `ezpz launch --auto-retry`, torch 2.13 venv, fp32-master) is the single-chain
  path. The bash `*_aurora_venv_failover.sh` wrappers and the earlier
  `submit_agpt_multi_*` umbrellas are archived under `scripts/legacy/`
  (`failover-bash-2026-06/`, `umbrella-2026-08-10/`) for reproducing
  earlier Aurora runs. The non-failover `submit_agpt_{2b,20b}_aurora_venv.sh`
  were removed 2026-06-24 (recover from git history if needed). The
  legacy `submit/{aurora,sunspot}/*.sh` (torch 2.10 conda) are kept only
  for reproducing v1 numbers — see `submit/README.md`.
- **Date filenames as `YYYY-MM-DD`** for any per-day artifacts.
  Per-recurring-meeting docs use a stable filename with `## YYYY-MM-DD`
  sections inside (see `docs/meeting-notes/agpt-sync.md`).
- **Cross-link related docs.** Production READMEs link to eval READMEs
  and vice versa; the bf16-norm-freeze guide links to both training
  overlays and lm-eval figures.
