# 2026-12-19: v2 umbrella successor script and Aurora smoke

Successor to the held 7-seat v2 umbrella `9203245` (`umbrella-20261214-v2.pbs`).
This doc covers the new script, its dry runs, a 2-node smoke that trains on it,
a launch-latency comparison (yeet vs Copper), and the `/lus/flare` quota
against expected checkpoint volume. Production **has** been attempted since this page was written: `9238740` (same script, `RUN_TAG=20261219`, LRs 1e-4/1e-4/1e-4/7e-5/5e-5) ran 2026-12-22 -> 2026-12-23 and hit the 24h walltime; the 4B seat NaN'd from step 6802 (38 consecutive NaN steps, watchdog-stopped at 02:09 UTC 2026-12-23); the 20B seats stopped logging steps at 02:03 / 04:17 local time 2026-12-22 and their logs are oneCCL `PMPI_Wait` stack dumps from then on. It showed quota was already under water. A resubmit, `9295826` (`RUN_TAG=20261231`, 4B LR dropped to 2e-5), was queued 2026-12-31. See [2026-12-31-umbrella-9238740-and-resubmit-9295826.md](./2026-12-31-umbrella-9238740-and-resubmit-9295826.md) (added in the companion postmortem PR) for the post-mortem.

## Outcome

- Successor script:
  `/lus/flare/projects/AuroraGPT/foremans/scratch/umbrella-v2-successor.pbs`
  (sha256 `0c6e1608...cd69`). The 12-14 script is unchanged.
- Smoke `9237853` (debug-scaling, 6 nodes: 4B and 20B seats at 2N + 1 spare
  each, 40 steps, LR 3e-4, warmup 10, checkpoints off) finished rc=0 on both
  seats. **Loss falls on both seats.** 4B: 12.01 -> 6.95. 20B: 12.01 -> 7.85,
  with one transient spike at step 3 (19.85, grad_norm 110) that had recovered
  by step 11. A second smoke, `9238129` (4B + 10B, on the final script),
  also finished rc=0: 4B 12.00 -> 6.96, 10B 11.97 -> 6.90.
- The 12-14 script cannot run as it stands. Its per-seat pins
  (`44f5383`/`aa3cb56`/`234a9e0`/`b9bd33b`/`8531e7a`) no longer match the seat
  clones, which were moved to `873b61ad2` after that qsub. `DRY_RUN=1` on it
  exits 16 at the pin check:
  `FATAL: trainer 0 HEAD 873b61ad2... does not match pinned 44f538361...`.
- Quota (at the time of the 2026-12-19 measurement): AuroraGPT on `/lus/flare`
  had **~4.8 TB left under the soft quota**. One 100-step checkpoint round
  across all seven seats is about **0.79 TB**, so the soft quota ran out within
  hours of `9238740` starting — it did: by 2026-12-31 used was 2.019 PiB vs
  1.953 PiB soft (67 TiB over, grace expired). See [Quota](#quota) and the
  [2026-12-31 postmortem](./2026-12-31-umbrella-9238740-and-resubmit-9295826.md).

## What changed vs `umbrella-20261214-v2.pbs`

| Area | 12-14 script | Successor |
|---|---|---|
| Seat tree | 5 per-seat pins, now stale (clones at `873b61ad2`) | one `V2_PIN`, default `bfc26c82f` (origin/ezpz tip, merge of #153), in **new** clones `torchtitan-v2-<seat>-ezpz1219` (`V2_CLONE_SUFFIX`). The 12-14 clones are untouched. Each clone must contain the pin (`cat-file -e`) and have HEAD equal to it, with no tracked edits (exit 16 otherwise). |
| Runtime | frameworks/2026.1.0 overlay venv, torch 2.13.0a0+gitcf30153, ezpz 0.34.4 | `V2_RUNTIME=torch216` (default): `xpu-torch216-sync-5a7a622f16` (torch 2.16.0.dev20261015+xpu, ezpz 0.34.1), pinned utils `ezpz-utils-20261217-96780300.sh` (sha `0702c990...`), `xpu-ld-first-2.16` libsycl/UR shim first on `LD_LIBRARY_PATH`. `V2_RUNTIME=frameworks` keeps the old path for pre-sync pins. |
| LR | baked per seat (1e-4 / 7e-5 / 5e-5, marked UNCALIBRATED) | **no default**: `LR_V2_2B`, `LR_V2_4B`, `LR_V2_10B`, `LR_V2_20B`. A selected seat whose LR is unset or not a number aborts before launch, in smoke mode too. Only selected seats are checked, so dropping 2B needs no `LR_V2_2B`. |
| Compiler | n/a | the login gcc (spack gcc 14.3.0) goes ahead of `/usr/bin` on PATH. Triton's Intel backend builds a C++17 helper with the first `g++`, and `/usr/bin/g++` has no `<filesystem>` (job 9237989 failed on a cold Triton cache). |
| oneCCL | `setup_frameworks_env` unsets `CCL_OP_SYNC` | `export CCL_OP_SYNC=1` for every seat after env setup (fix for the 2B 4K backward page fault, found by the 2B-crash workstream), echoed to each console log |
| Seat selection | `MULTI_ONLY=0,1,...` | also accepts `:` (`MULTI_ONLY=2:3:4:5:6`), because `qsub -v` splits on commas. The header documents the node math. |
| Smoke | `SMOKE=1` refused the production checkpoint paths and did nothing else, so it could not run | `SMOKE=1` shrinks every selected seat (`SMOKE_NNODES`=2, `SMOKE_GBS`=2*dp, `SMOKE_STEPS`=40, `SMOKE_WARMUP`=10, `SMOKE_SPARES`=0, NaN-stop 5 steps) and writes under `SMOKE_CKPT_ROOT` (scratch). Checkpointing is off unless `SMOKE_CKPT=1`. The outputs/checkpoints refusal is kept. |
| Dry run | needed a real `PBS_NODEFILE` | `DRY_RUN=1` synthesizes a nodefile of the needed size on a login node |
| Checkpoint dirs | `...-20261214-*` | `...-${RUN_TAG}-*`, `RUN_TAG=20261219`. A dir that already has steps is still refused. |
| Unchanged | | 2 spares/seat, `IDLE_TIMEOUT=3600`, `--checkpoint.keep-latest-k=0` (keep all), `CKPT_INTERVAL=100`, warmup 2000, GBS 6144, 4K, manifest `olmo-mix-dp6144.txt`, host preflight, NaN stop, supervisor/relaunch, W&B on |

Node math (`select` = sum over selected seats of active + 2 spares):

| Seats | `MULTI_ONLY` | select |
|---|---|---|
| all seven | `0,1,2,3,4,5,6` (default) | 2048 + 14 = **2062** |
| drop both 2B | `2:3:4:5:6` | 1280 + 10 = **1290** |
| drop 2B@512 only | `0:2:3:4:5:6` | 1536 + 12 = **1548** |

Why `bfc26c82f` and not `873b61ad2`: `873b61ad2` (the 12-14 clones' HEAD) is an
ancestor of `bfc26c82f`. The 64 commits after it change the v2 training path
only through a no-checkpointer guard on the walltime/signal stop paths
(`trainer.py`). The rest is dashboards, LR-finder and FineWeb env overrides.
Both trees need torch >= 2.16 (`torch.distributed.set_timeout`, from upstream
#5674 in the 12-12 sync). The new clones are shared clones of a fresh GitHub
clone, `torchtitan-v2succ-base`. The flare `torchtitan` repo is shallow and
lacks the commit.

## Dry runs (login node)

```
DRY_RUN=1                                   -> FATAL: trainer 0 (2b) has no LR: set LR_V2_2B (no default by design)   rc=2
DRY_RUN=1 LR_V2_{2B,4B,10B,20B}=1e-9         -> need=2062; seats 0-6 OK at HEAD=bfc26c82f; manifest 24576 files (8/rank at 256N, 4/rank at 512N); steps=185719 warmup=2000; "Dry run OK"   rc=0
DRY_RUN=1 MULTI_ONLY=2:3:4:5:6 (no 2B LR)    -> need=1290; "Dry run OK"   rc=0
DRY_RUN=1 LR_V2_4B=abc MULTI_ONLY=2          -> FATAL: LR_V2_4B=abc is not a number   rc=2
DRY_RUN=1 V2_RUNTIME=bogus                   -> FATAL: invalid V2_RUNTIME=bogus
DRY_RUN=1 SMOKE=1 MULTI_ONLY=2,5 ...         -> need=6; dp=24 gbs=48 steps=40 warmup=10; ckpt under scratch   rc=0
umbrella-20261214-v2.pbs, DRY_RUN=1          -> FATAL: trainer 0 HEAD 873b61ad2 does not match pinned 44f538361   rc=16
```

Warmup is not capped in production: warmup 2000 vs `training.steps` = 185,719
(token budget / (6144 x 4096)). In the smoke, warmup 10 vs 40 steps. Neither
smoke log has the "Warmup steps (...) exceed total steps" line, and both print
`optim.lr_scheduler.warmup_steps: 10`.

## Smoke runs

All on `debug-scaling`, 6 nodes, `SMOKE=1 MULTI_ONLY=2:5 LR_V2_4B=3e-4
LR_V2_20B=3e-4 SMOKE_SPARES=1 SMOKE_STEPS=40 SMOKE_WARMUP=10`. dp_shard=12,
dp_replicate=2, GBS 48 x 4096, GAS 2 (the same GAS as production at 256N).
LR 3e-4 with warmup 10 is a sanity value for a 2-node smoke, **not a
production recommendation**.

| Job | Tree / venv / CCL_OP_SYNC | Result |
|---|---|---|
| 9237338 | 873b61ad2 / frameworks 2026.1.0 (torch 2.13) | tyro rejected all `--checkpoint.*` flags after `--checkpoint.no-enable` (that flag sets the checkpointer to None). Fixed: the smoke now passes only `--checkpoint.no-enable`. |
| 9237506 | 873b61ad2 / frameworks 2026.1.0 (torch 2.13) / unset | `AttributeError: module 'torch.distributed' has no attribute 'set_timeout'` on every rank (`set_pg_timeouts`). The post-sync tree cannot run on the 12-14 runtime. |
| 9237680 | 873b61ad2 / torch216 / 1 | `FileNotFoundError: 'mpiexec'`: the bare PATH dropped PALS. Fixed: PATH keeps the login mpiexec dir. |
| 9237756 | 873b61ad2 / torch216 / 1 | `ImportError: libimf.so`: `LD_LIBRARY_PATH` was cleared. Fixed: keep the login `LD_LIBRARY_PATH`, with the shim in front. |
| **9237853** | **bfc26c82f (`-ezpz1219` clones) / torch216 venv, ezpz 0.34.1 / CCL_OP_SYNC=1** | **4B + 20B: rc=0 on both seats; loss falls** |
| **9238129** | same, plus the g++ PATH fix (final script, sha `0c6e1608`) | **4B + 10B: rc=0 on both seats; loss falls** (4B LR 3e-4, 10B LR 1e-4) |

Smoke `9237853`. Per-tile tps: 4B ~2,120 (20% MFU), 20B ~483 (19% MFU). The 20B
runs full activation remat (set by the config, shown in its config dump).
Memory: 4B 29.8 GiB, 20B 38.4 GiB of 64. W&B: 4B
[`no2nit9k`](https://forge.coreweave.com/wandb/aurora_gpt/torchtitan.ezpz.train/runs/no2nit9k),
20B [`nkcbvgbe`](https://forge.coreweave.com/wandb/aurora_gpt/torchtitan.ezpz.train/runs/nkcbvgbe).

| step | 4B loss | 4B grad_norm | 20B loss | 20B grad_norm |
|---:|---:|---:|---:|---:|
| 1 | 12.009 | 1.47 | 12.007 | 2.29 |
| 2 | 11.089 | 2.15 | 10.778 | 9.58 |
| 3 | 11.442 | 24.13 | 19.851 | 109.91 |
| 4 | 11.179 | 26.86 | 14.245 | 36.61 |
| 5 | 10.807 | 21.34 | 14.348 | 40.54 |
| 6 | 10.440 | 6.70 | 13.739 | 43.12 |
| 8 | 9.354 | 4.02 | 11.917 | 31.61 |
| 10 | 8.486 | 3.07 | 10.751 | 26.29 |
| 12 | 8.495 | 11.51 | 9.643 | 4.24 |
| 14 | 16.214 | 3.30 | 9.007 | 10.93 |
| 15 | 8.800 | 2.65 | 8.812 | 9.87 |
| 20 | 7.970 | 5.73 | 8.707 | 4.37 |
| 25 | 7.745 | 1.84 | 8.308 | 3.20 |
| 30 | 7.318 | 1.90 | 7.929 | 2.55 |
| 35 | 7.243 | 1.61 | 7.943 | 2.14 |
| 40 | 6.946 | 1.58 | 7.855 | 1.75 |

Smoke `9238129` (4B LR 3e-4, 10B LR 1e-4; W&B 4B
[`0co0kmgq`](https://forge.coreweave.com/wandb/aurora_gpt/torchtitan.ezpz.train/runs/0co0kmgq),
10B [`tdzdnufj`](https://forge.coreweave.com/wandb/aurora_gpt/torchtitan.ezpz.train/runs/tdzdnufj)).
10B: ~1,100 tps/tile, 21% MFU, 47.5 GiB.

| step | 4B loss | 4B grad_norm | 10B loss | 10B grad_norm |
|---:|---:|---:|---:|---:|
| 1 | 11.995 | 1.47 | 11.973 | 1.82 |
| 2 | 11.094 | 2.09 | 11.424 | 2.22 |
| 3 | 11.461 | 23.15 | 10.507 | 3.58 |
| 5 | 10.828 | 20.80 | 12.295 | 37.94 |
| 10 | 8.882 | 5.85 | 9.373 | 8.26 |
| 20 | 7.798 | 3.08 | 7.789 | 4.89 |
| 30 | 7.347 | 2.20 | 7.241 | 3.99 |
| 40 | 6.961 | 1.42 | 6.903 | 2.11 |

Loss does not rise from step 2 on any seat: step 2 is below step 1 on both.
Both seats show early spikes at LR 3e-4 with GBS 48 (4B grad_norm ~25 at steps
3-5, a one-step loss of 16.2 at step 14; 20B loss 19.85 at step 3). Both recover
inside the run. At this tiny batch these spikes are expected and say nothing
about the GBS-6144 production LR.

## Launch latency: yeet vs Copper (job 9238087)

Script: `/lus/flare/projects/AuroraGPT/foremans/scratch/umbrella-v2-successor-smoke/copper-vs-yeet.pbs`.
debug-scaling, **8 nodes** (96 ranks). 4B v2 config at bfc26c82f, GBS 192,
20 steps, LR 3e-4, warmup 5, checkpoints off. All arms ran in one allocation,
in the order lustre, yeet, copper, yeet, copper. The launcher in every arm is
ezpz **0.43.1**, from a separate overlay venv
`/flare/AuroraGPT/foremans/venvs/xpu-torch216-ezpz0431-overlay`. That venv was
installed with `--no-deps` and adds the torch216 site-packages through a .pth,
so the shared venv is untouched. The ranks run the torch216 interpreter
(ezpz 0.34.1). Yeet source: `xpu-torch216-sync-5a7a622f16.tar.gz` (2.9 GB,
built for this test next to the venv).

| run | arm | prep (yeet broadcast) | launch -> step 1 | total to step 1 | median tps/tile (steps >= 5) | loss 1 -> 20 | rc |
|---|---|---:|---:|---:|---:|---|---|
| 1 | lustre (venv read from /lus) | 0 s | 297 s | 297 s | 2,001 | 11.99 -> 8.21 | 0 |
| 2 | yeet (tar.gz -> /tmp) | 323 s | 68 s | 391 s | 2,018 | 12.01 -> 8.12 | 0 |
| 3 | copper | Copper start failed after 0.4 s | - | - | - | - | 2 |
| 4 | yeet | 321 s | 56 s | 377 s | 2,020 | 12.02 -> 8.19 | 0 |
| 5 | copper | Copper start failed after 0.4 s | - | - | - | - | 2 |

- Yeet makes the launch itself ~4.5x faster (56-68 s vs 297 s to step 1), but
  the broadcast costs ~320 s. The rsync finishes in ~50 s; most of the rest is
  extract and relocate. At 8 nodes, total time to step 1 is about the same or
  slightly worse than reading the venv from /lus. The lustre arm's 297 s
  includes the import storm that grows with rank count. At 256N/3072 ranks the
  balance probably favours yeet, but that was not measured here.
- Steady-state tps is the same across arms (2,001 / 2,018 / 2,020).
- **Copper did not start**, at 0.4 s, in both runs: `launch_copper_aurora.sh`
  failed with `remote mount directory preparation failed` (its clush step).
  The default mount (`/tmp/$USER/copper-<jobid>`) failed the same way in a
  first attempt (job 9237989). The cause was not investigated further. Copper
  timing and tps are **pending**. The logs are `run3-copper.log` and
  `run5-copper.log` under
  `/lus/flare/projects/AuroraGPT/foremans/scratch/umbrella-v2-successor-smoke/copper-vs-yeet-9238087/`.
  Next step: run `launch_copper_aurora.sh` by hand on a 2-node allocation and
  read the clush stderr.
- Harness issues fixed between 9237989 and 9238087 (they affected only the
  comparison script): a yeet arm with the whole venv `lib/` on
  `LD_LIBRARY_PATH` dies in MPI init, because the venv ships
  `libmpi_abi`/`libfabric`. The yeet arm now uses a shim with only the
  libsycl/UR/umf/tcm libs, matching `xpu-ld-first-2.16`. The g++ issue is the
  one fixed in the successor too.
- The successor script was **not** changed to use yeet or Copper. Neither is
  an option in it yet. Copper does not work here, and yeet needs ezpz >= the
  launcher used here plus a tarball workflow. That is the user's call.

## Quota

Measured 2026-12-19 with `lfs quota -p 20149 /lus/flare` (`lfs quota` prints
kbytes): `lfs quota -h` showed 1.949P / 1.953P at the time; re-measured
2026-12-31 the numbers are used 2,219,446,448,768 KB (2.019 PiB) vs soft
2,147,483,648,000 KB (1.953 PiB), hard 2,362,232,012,800 KB (2.148 PiB),
**grace expired, 67 TiB over soft**. Headroom at the time of the 2026-12-19
measurement:

| | KiB (2026-12-19) |
|---|---:|
| used | 2,142,827,164,728 |
| soft quota | 2,147,483,648,000 |
| hard limit | 2,362,232,012,800 |

The 2026-12-19 estimate that the soft quota would be hit "within a few rounds"
was borne out: by 2026-12-31 the project was 67 TiB over soft with grace
expired. No further deletion is authorized; a prune candidate list is being
prepared separately.

Checkpoint size: AdamW DCP is about 12.0 bytes/param, measured from existing v2
checkpoints (4B `step-9900` 56.97 GB, 10B `step-9900` 115.68 GB). Parameter
counts are from the smoke logs (4B 4.738B, 20B 19.399B); the 2B count (~1.39B)
is from its config docstring.

| Seat | per checkpoint | seats | per 100-step round |
|---|---:|---:|---:|
| 2B | ~16.7 GB | 2 | 33 GB |
| 4B | 57.0 GB | 1 | 57 GB |
| 10B | 115.7 GB | 2 | 231 GB |
| 20B | ~233 GB | 2 | 466 GB |
| **total** | | 7 | **~0.79 TB** |
| no 2B | | 5 | ~0.75 TB |

Rate: at the 2-node smoke tps per tile (4B 2,120, 20B 483, assuming linear
scaling to 256N), a 4B@256N step is ~3.9 s and a 20B@256N step is ~17 s. That
is ~220 and ~51 checkpoints/day, or ~12.8 TB/day for the 4B seat and ~11.9
TB/day for each 20B seat. Even the older production 4B rate (781 tps/GPU)
gives ~4.7 TB/day for the 4B seat alone. So with `CKPT_INTERVAL=100` and
keep-all:

- the soft quota was already exceeded (this prediction was borne out: by
  2026-12-31 the project was 67 TiB over soft with grace expired);
- the hard limit (~225 TB) is reached at far lower write volume than the
  12-19 estimate assumed, because the 20261219 run wrote ~0.8 TB per
  100-step round per seat it actually ran.

This needs a decision before qsub: free space, and/or raise `CKPT_INTERVAL`
(500 cuts volume 5x), and/or move old checkpoints off the project.
Keep-latest-k stays 0.

## Before a production qsub

1. **LRs**: set `LR_V2_4B`, `LR_V2_10B`, `LR_V2_20B` (and `LR_V2_2B` if 2B stays)
   from the GBS-6144 finder jobs. There is no default.
2. **2B decision**: keep (select 2062), drop both (`MULTI_ONLY=2:3:4:5:6`,
   select 1290), or drop 2B@512 only (select 1548). This script has
   `CCL_OP_SYNC=1`. No 2B seat was smoked here.
3. **Quota**: free space or raise `CKPT_INTERVAL` (see above).
4. **Scale**: the torch216 runtime is proven here at 2N (seats) and 8N (comparison) only. It is not the
   node-local frameworks image, so torch imports from Lustre at 3072-6144 ranks
   per seat. At 8N, reading the venv from /lus already takes ~5 min to step 1.
   Consider a 32-64N canary first (`IDLE_TIMEOUT=3600` covers it). No 2B seat
   was smoked on the final script.
5. Submit (example, all seats):
   `qsub -l select=2062 -v LR_V2_2B=..,LR_V2_4B=..,LR_V2_10B=..,LR_V2_20B=.. umbrella-v2-successor.pbs`.
   Note the submit path lands in PBS queue `large` even with `-q prod` in the
   script header (as it did for `9238740` and `9295826`, both `queue = large`,
   the latter with `Not Running: Not enough free nodes available`).
   The held `9203245` was left alone. Releasing it would run the stale 12-14
   snapshot, which exits 16 at the pin check.
