# Cross-system smoke of `ezpz` after #150 and #147 (2026-12-18)

`ezpz` at `82fc4a417` contains the LR-finder engine port (#150) and the
`AGPT_FINEWEB_EDU_DIR` / `AGPT_FINEWEB_NUM_SHARDS` override (#147). Before this
run, #150's final code had run only on Sunspot, and #147 had never built a
config on any cluster. This run covers all four ALCF systems.

**Result: every check passed on Aurora, Sunspot, Polaris and Sirius.**

## Environment

| System | Job | Queue | Ranks | torch |
|---|---|---|---|---|
| Aurora | `9230617` | `next-eval` | 24 (2N x 12 XPU) | `2.16.0.dev20261015+xpu` |
| Sunspot | `12488706` | `workq` | 24 (2N x 12 XPU) | `2.16.0.dev20261015+xpu` |
| Polaris | `8074242` | `debug` | 8 (2N x 4 A100) | `2.15.0+cu132` |
| Sirius | `34866` | `workq` | 8 (2N x 4 GPU) | `2.15.0+cu132` |

Each system used a fresh clone at `82fc4a417` (clean tree), the venv its
`sync_smoke_<machine>.sh` wrapper names (Sirius: `/home/foremans/torchtitan/.venv`),
seed 42, `--debug.deterministic`, and W&B on.

## What ran

Each job ran `sync_smoke_alcf.sh` three times, then one config-build check:

1. **Standard smoke** (the harness defaults): `agpt_debugmodel`, the same at
   TP=2, `moe_debugmodel`, 6 steps each, plus the exact checkpoint-resume check
   (save at step 3, resume, compare steps 4-6).
2. **LR finder, 12-step sweep** (`agpt_debugmodel`, `init_lr=1e-6`,
   `max_lr=1e-2`, `fraction=1.0`): once with `--checkpoint.no-enable`, once with
   checkpointing every 4 steps.
3. **Mid-sweep resume**: copy the checkpointed run's `step-4` into an empty
   dump folder and run the same sweep there. It loads step 4 and finishes the
   sweep. Its `lr_finder_data.csv` is compared value by value with the
   uninterrupted run's, and so is the checkpointing-off run's.
4. **Fineweb override (#147)**: every config that uses `_use_fineweb_edu` is
   30B, so this builds `agpt_30b_olmo2tok_optcmp_adamw()` in a fresh interpreter
   per case and reads back its parquet file list. A fake directory of 3 empty
   `.parquet` files stands in for the data; Sunspot also uses the real
   fineweb-edu directory.

## Results

| Check | Aurora | Sunspot | Polaris | Sirius |
|---|---|---|---|---|
| Standard smoke (3 configs + resume exactness) | ok | ok | ok | ok |
| Finder checkpoints written | 4, 8, 12 | 4, 8, 12 | 4, 8, 12 | 4, 8, 12 |
| Finder, checkpointing off vs on (12 points) | exact | exact | exact | exact |
| Finder resumed at step 4 vs uninterrupted (12 points) | exact | exact | exact | exact |
| Fineweb: dir + `NUM_SHARDS=2` -> 2 files from that dir | ok | ok | ok | ok |
| Fineweb: `NUM_SHARDS=5` with 3 files -> `ValueError` | ok | ok | ok | ok |
| Fineweb: `NUM_SHARDS=abc` / `0` -> `ValueError` | ok | ok | ok | ok |
| Fineweb: real dir, and unset (default dir, 16 shards) | -- | ok | -- | -- |

"Exact" means a max absolute difference of 0 across every LR and loss value.
Checkpoints at 4, 8 and 12 (not 8, 16, 24) confirm the finder counts each step
once.

The finder's resume path had never run on hardware before this; the unit tests
in `torchtitan/experiments/ezpz/tests/test_lr_finder_resume.py` were its only coverage.

## Not covered

- The finder on a production model or data (debug model, 12 steps). The
  suggested LR from a 12-step debug sweep means nothing.
- Fineweb data actually feeding a training step: the consumers are 30B
  configs, so only the config build ran.
- The two setup steps the finder skips before loading a checkpoint
  (`maybe_install_flat_attention_compat`, `check_and_claim`); resuming from an
  older checkpoint layout is untested.

## Failed first attempts

Both exited 0 without training, so read the summary, not the exit code:

- **Sirius `34865`**: setup failed. `EZPZ_SIRIUS_MODULE_ROOT=/home/foremans/modulefiles`
  (copied from an older smoke script) no longer exists; the utils default
  `/soft/modulefiles` works. Resubmitted as `34866` without the override.
- **Polaris `8074185`**: setup failed. Compute nodes timed out downloading the
  pinned ezpz utils. Cached them from the login node and set the ALCF proxy in
  the job; resubmitted as `8074242`.

## Artifacts

Per system, under `<scratch>/xsys-ezpz-82fc4a417/`: `summary-<job>.txt`,
`xsys.out`, `tree/logs/ezpz-sync-smoke-<machine>-<job>-{std,lrf,lrfresume}/`,
and the finder dump folders `lrf-off/`, `lrf-ref/`, `lrf-resume/`.

| System | Scratch |
|---|---|
| Aurora | `/lus/flare/projects/AuroraGPT/foremans/scratch` |
| Sunspot | `/lus/tegu/projects/datascience/foremans/scratch` |
| Polaris | `/eagle/AuroraGPT/foremans/scratch` |
| Sirius | `/home/foremans/scratch` |

W&B (project `aurora_gpt/torchtitan.ezpz.train`), 8 runs per system:

- Aurora: `wet3xg6f`, `x83k16w0`, `swimq8f7`, `7ygkl66t`, `xoge3gro`, `ao1qznvs`, `37ee3ebd`, `xyp701if`
- Sunspot: `kg2msjxd`, `55ma922y`, `q9cs1jhn`, `rkwc7fvf`, `dbefrtun`, `axyedtu9`, `143q2d78`, `cp2sf3ip`
- Polaris: `05pnqtbn`, `ofyhbej8`, `jj3l0br7`, `qmkuis4v`, `6zfxzqn7`, `r6fh1ivx`, `sgz2sn1l`, `sp32f9nl`
- Sirius: `2e9gf9h2`, `dlydpnnt`, `lui8ufn2`, `8fdvxi69`, `9kj1qy2r`, `af5h8r4c`, `smg3839k`, `kn7qqwgd`
