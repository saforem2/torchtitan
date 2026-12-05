# Merged-tree resume on Aurora, 4B / 10B v2 (2026-12-04)

## Current verdict (2026-12-04 ~20:05Z)

1. **Not Aurora, not #118, not data, not checkpoint contents.** The 10B
   `RESUME_MISMATCH` reproduces on Sunspot with Aurora's 96-file olmo-mix
   manifest (`12486537`). The 2026-12-03 Aurora/Sunspot split came from the
   manifests: Aurora 96 files, Sunspot 2. Microbatches are bit-identical
   across runs and after resume (`12486548`, SHA-256 per rank per
   microbatch). The params and optimizer state that `r2` loads equal `cont`'s
   in-memory step-5 state bit for bit on all 24 ranks (`12486561`). #118's
   replica-aware load ran (N=873 / 729 on the `dp_replicate=2` rows) and
   resumed bit-exact on both machines.
2. **The first training step after process start is nondeterministic on XPU.**
   Three identical fresh runs differ at step 1 (Sunspot `12.00501` / `12.00499`
   / `12.00501`; Aurora `12.00499` / `12.00498` / `12.00498`). The trajectory is
   unstable (grad_norm 4.5 -> 238), so the difference grows to 0.2-1.1 by
   step 10. A resumed run is a fresh process, and every failing `r2`
   diverged at its first step (step 6).
3. **One device sync before the first step makes fresh starts deterministic.**
   With the sync, every run lands on one trajectory, `12.00498 / 2.3045` ...
   `10.90381 / 23.7980`: hooks in `12486561`, `12486570`, `12486574`, and fix
   `269f12d37` in `12486573` (Sunspot) and `9161703` (Aurora), 4 identical
   fresh runs on each machine. A sync right after `_initialize_model` is
   enough (`12486574`, one pair), so for fresh starts the unsynchronized work
   is inside model build / `fully_shard` / `init_weights`.
4. **Resume is still not exact with the fix.** Aurora `9161703` `r2` differs
   from step 6: `12.41395 / 25.8496` vs `cont` `12.41403 / 25.8498`, giving
   `max_abs_diff=0.24128` by step 10. Sunspot's resume leg was lost to the
   project quota. A sync after the first microbatch fetch did give an exact
   resume in Sunspot `12486570` `s96first`, and so did a sync before every
   step (`12486561`, `12486570`), one run each. The sync point
   `269f12d37` uses (before the loop) is earlier than that, so some device
   work enqueued after the checkpoint load, or on the first-fetch path, is
   still in flight.
5. **A second sync after the first microbatch fetch makes resume exact.**
   Resume-path bisect, Aurora `9162564` (tree `269f12d37`, hook5): every run
   loads the same `9161703` step-5 checkpoint read-only and trains steps 6-10.
   Sync after the first fetch (rows c, d): 4/4 runs bit-identical at step 10
   (`10.903814315795898 / 23.798015594482422`) and equal to the
   uninterrupted `cont` on steps 6-10 at printed precision. Without it (row a)
   or with only a sync after `load_checkpoint` (row b), the two repeats differ
   from `cont` and from each other. The fix is `29fadfb0f` (sync once after
   the first `next()` in `microbatch_generator`, keeping the pre-loop sync).
   The producer is between the pre-loop sync and the end of the first fetch.
6. **`29fadfb0f` verified as committed, at float32.** No hook, Aurora
   `9163078` + `9163398`: 3 resumed runs (same read-only step-5) and 2 fresh
   runs have identical float32 loss and grad_norm (TensorBoard) on steps
   6-10, e.g. step 10 `0x412e7606 / 0x41be6256` (`10.903814315795898 /
   23.798015594482422`). The fresh pair is also identical on steps 1-5. A
   fourth resume run died in inductor compile (`EBADF`, see below) and was
   rerun.

Production impact: the pinned 4B/10B worktrees also take a fresh first step on
every resume, so their resumes are not bit-exact either. The difference
is a few 1e-5 in loss at the first step. That is harmless to convergence at
production scale, but "resume bit-exact" was never true for these configs on
XPU. With `29fadfb0f` the 10B 96-file resume is bit-exact at float32 (items
5-6). Every other gate row passes.

## Starting evidence (read from existing logs, no new jobs)

Smoke `9155226` (Aurora, 2N, tree `b830fc453`, checkout
`torchtitan-smoke-6314d451f`), row `10b` = `agpt_v2_10b_4k_olmo_mix`,
`dp_shard=24`, `dp_replicate=1`, 10 steps, checkpoint at 5,
`SMOKE_RESUME_EXTRA="--checkpoint.last-save-model-only --checkpoint.export-dtype=bfloat16"`,
W&B off. Per-step `loss` / `grad_norm`:

| step | `[1]` (ckpt off) | `cont` (ckpt on) | `r2` (resumed from `cont` step-5) |
|---|---|---|---|
| 1 | 12.00502 / 2.3045 | 12.00496 / 2.3045 | -- |
| 5 | 16.10860 / 66.3462 | 16.11424 / 66.3079 | -- |
| 6 | 12.41753 / 26.0818 | 12.42514 / 26.2093 | 12.42511 / 26.2091 |
| 7 | 18.72654 / 195.8065 | 18.94168 / 223.6903 | 18.94793 / 222.1587 |
| 9 | 11.44777 / 224.5302 | 11.50494 / 39.7318 | 11.54061 / 42.0859 |
| 10 | 11.65785 / 43.8247 | 10.54936 / 65.8350 | 10.33390 / 13.6760 |

- The first post-resume step differs by `3e-5` in loss and `2e-4` in grad_norm.
  The run is violently unstable (grad_norm 4.7 -> 224 within two steps), so a
  `3e-5` seed grows to `0.215` by step 10. The `RESUME_MISMATCH` is a tiny
  first-step difference plus chaotic amplification, not a gross state loss
  (a dropped optimizer or wrong data position would move step 6 by much more).
- `[1]` vs `cont` already differ at step 1 (`12.00502` vs `12.00496`). The same
  happens on Sunspot `12486354` 10b (`11.99998` vs `11.99990`) and on Aurora
  `9155212` 2b (`12.88247` vs `12.88221`), where cont vs r2 is bit-exact. So the
  `[1]`-vs-`cont` gap is systematic (config difference or cold-vs-warm compile
  cache: `[1]` runs first on a cold node-local inductor cache), not an Aurora
  signal by itself.
- On Sunspot the 10b cont vs r2 match exactly (`max_abs_diff=0`). On Aurora the
  `2b_real` (blendcorpus data, FSDP 24) and `cp2`/`tp2` debugmodel rows match
  exactly. The failing Aurora row is the one using the `olmo_mix` Grain +
  HF-streaming loader (`streaming_shuffle_buffer_size=1000`,
  `read_options.num_threads=16`) at 10B size.
- **The Aurora and Sunspot 10B rows did not read the same data layout.** The
  matrix driver (`scratch/prod-smoke-20261203/smoke_matrix.sh`) set
  `AGPT_V2_DATA_MANIFEST` per machine. Aurora used
  `umbrella-smoke-20261116/olmo-mix-dp24.txt` (96 files: 16 algebraic-stack,
  20 arxiv, 60 dclm); Sunspot used `pr90-verify/olmo-mix-sunspot-wiki2.txt`
  (2 wiki files). `_olmo_mix_raw_files` documents the consequence: HF
  `split_dataset_by_node` gives each DP rank whole files only when the file
  count divides the DP world size (96 / 24 = 4 files per rank on Aurora);
  otherwise every rank reads the whole stream and keeps 1/N (Sunspot, 2 files).
  So "passes on Sunspot, fails on Aurora" is also "passes in the keep-1/N mode,
  fails in the file-per-rank mode". That is a machine-independent candidate
  and is now the leading one.
- At 2N the smoke runs `dp_replicate=1`, so the replica-aware load (PR #118)
  drops nothing there; it only matters with `dp_replicate>1`.

## Hypotheses and the cheapest disproof

| | hypothesis | cheapest test that disproves it | status |
|---|---|---|---|
| a | run-to-run nondeterminism, independent of resume | two identical uninterrupted ckpt-on runs (`A`, `B`) in one job; if `A == B == cont` bit-exact through step 10, (a) is dead | **holds** for the 96-file manifest (Sunspot `12486537`: step 1 `12.00501` vs `12.00499`); Aurora `9160755` pending |
| b | compile (loss-region compile, autotune / cold cache, the 4B `EBADF`) | if (a) holds, rerun with compile off; `A` (cold) vs `B` (warm) also separates cold/warm cache | pending |
| c | Grain / HF-streaming data-loader state does not resume exactly in the file-per-rank mode (96-file manifest, 4 files per rank), regardless of machine | if `A == B` but `r2 != cont`, compare data with a batch fingerprint, or resume with the blendcorpus loader on the same 10B model | pending |
| d | optimizer / RNG state not round-tripped | same discriminator as (c); Sunspot passing with the same code argues against it | pending |
| e | replica-aware load vs plain DCP load | rows `10b-r2` / `4b-r2`: `dp_replicate=2` (`dp_shard=12`, the production HSDP shape) | pending |
| c-x | (c), cross-machine form | Sunspot row `10b-dp24`: the same 96 relative paths as Aurora's manifest (all present in Sunspot's HF cache). If Sunspot fails there, Aurora is not special | **Sunspot fails too** (`12486537`); identical runs differ at step 1, so (a) holds with the 96-file data on both machines |

## Setup

Uses the house matrix driver from `scratch/prod-smoke-20261203/`
(`smoke_matrix.sh` + `prod_smoke.sh`, copied unchanged except: `prod_smoke.sh`
exports `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, `CCL_OP_SYNC=1`, `TORCH_DDP_TIMEOUT=300`,
and a `PS_DET=1` row knob that adds two phase-2 runs `A`/`B` identical to the
resume `cont` run, i.e. the run-to-run determinism probe). Copies and matrix
files live in `tt-item2-work/` next to each checkout. Every row: 2N, 24 ranks,
10 steps, seed 42, deterministic, checkpoint at 5, resume compare 6-10,
`PS_TIMEOUT=900`. Submitted through `alcf-job-preflight/submit.sh` (PREFLIGHT
PASS on both machines; login-node config parse OK for `dp_replicate` 1 and 2:
`ReplicaAwareCheckpointManager.Config`, compile `components=['loss']`).

- Checkout: `/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/tt-item2-resume`
  at `48b3a0552b7ab76dbc4a8f0328f40ed32fc546a1` (`ezpz-followups-20261204`,
  includes PR #118).
- Sunspot checkout: `/lus/tegu/projects/datascience/foremans/projects/saforem2/tt-item2-resume`, same SHA.
- Venv: `/flare/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16` (Sunspot: `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16`)
  (torch `2.16.0.dev20261015+xpu`), harness `scripts/sync_smoke_alcf.sh`.
- Tokenizers and the `agpt_2b_real` blendcorpus index copied from `torchtitan-smoke-6314d451f`.

## Jobs

| job | machine / queue | rows (matrix) | purpose | state |
|---|---|---|---|---|
| `9160754` | Aurora `debug` | 2b, tp2, cp2, moeep (`aurora-gate-a.txt`) | #127 gate | queued |
| `9160755` | Aurora `debug-scaling` | 10b (`PS_DET=1`), 4b, 10b-r2, 4b-r2; 96-file manifest (`aurora-gate-b.txt`) | #127 gate + (a) + (e) | queued |
| `12486536` | Sunspot `workq` | 10b, 4b, 10b-r2, 4b-r2 (wiki2 manifest, as `12486354`), 2b, tp2, cp2, moeep (`sunspot-gate.txt`) | #127 gate baseline | submitted |
| `12486537` | Sunspot `workq` | 10b-dp24 (`PS_DET=1`), 4b-dp24; Aurora's 96 files (`sunspot-dp24.txt`) | (c-x) | submitted |
| `9162564` | Aurora `debug` | 10b 96-file, load `9161703` step-5 read-only, rows a/b/c/d x 2 (`rbisect.sh`, hook5) | resume-path bisect | done, 8/8 rc=0 |
| `9163078` | Aurora `debug` | `29fadfb0f`, no hook, TensorBoard on: resume x2 (load step-5 read-only), fresh x2 (`rverify.sh`) | verify the fix | resume-1 `rc=137` (inductor `EBADF`), other 3 ok |
| `9163398` | Aurora `debug` | same, resume x2 (`-v ROWS=r`) | second resume repeat | done, 2/2 ok |

### Login-node data-loader probe (no job), 2026-12-04 ~16:30Z

`tt-item2-work/data_resume_probe.py`, CPU, Aurora login node, tree `48b3a0552b`,
`agpt_v2_10b_4k_olmo_mix` loader built exactly as the trainer builds it
(`dp_world_size=24`, 512-token microbatches), manifest `olmo-mix-dp24.txt`
(96 files, file-per-rank mode). Per rank: take 5 microbatches, save
`state_dict()`, take 5 more (ref); fresh loader + `load_state_dict` takes 5
(resumed); a third fresh loader takes 10 (rerun). SHA-256 of every tensor in
each microbatch:

| rank | resumed == ref | fresh rerun == first run |
|---|---|---|
| 0 | EXACT (5/5) | EXACT (10/10) |
| 7 | EXACT (5/5) | EXACT (10/10) |

So the Grain + HF-streaming loader round-trips its state exactly in the
96-file mode, and is itself deterministic. This weakens (c) at the loader
level. It does not test the DCP save/load path of that state (the trainer
saves it through `GrainStreamingCheckpointManager` / replica-aware load), which
the jobs still cover. (Shutdown printed a harmless `AttributeError: 'NoneType'
object has no attribute 'DatasetIterator'` from Grain's atexit after all
results.)

### Sunspot `12486537` row `10b-dp24`: the failure follows the data layout, not Aurora

Sunspot, tree `48b3a0552b`, `agpt_v2_10b_4k_olmo_mix`, 2N/24 ranks,
`dp_shard=24`, Aurora's 96-file manifest (same relative paths, Sunspot HF
cache). `VERDICT: failed (resume=0/0)`. Per-step `loss / grad_norm`:

| run | step 1 | step 2 | step 5 | step 6 | step 7 | step 10 |
|---|---|---|---|---|---|---|
| `[1]` ckpt off | 12.00500 / 2.3045 | 10.80842 | 16.11694 | 12.43359 | 18.70656 / 178.21 | 10.47252 |
| `A` ckpt on | 12.00501 / 2.3045 | 10.80834 | 16.12379 | 12.42062 | 19.70207 / 117.91 | 10.66525 |
| `B` ckpt on (identical to `A`) | 12.00499 / 2.3045 | 10.80837 | 16.11804 | 12.41751 | 19.73516 / 112.98 | 10.69337 |
| `cont` ckpt on (identical to `A`) | 12.00501 / 2.3045 | 10.80832 | 16.11739 | 12.42412 | 18.88889 / 213.64 | 10.57127 |
| `r2` resumed from `cont` step 5 | -- | -- | -- | 12.42409 | 18.89104 / 209.51 | 10.54058 |

- `A`, `B` and `cont` are the same command and already differ at **step 1**
  (`12.00501` / `12.00499` / `12.00501`), before any optimizer step or any
  checkpoint load. Hypothesis (a) holds: these runs are not run-to-run
  deterministic, and the resume compare only measures that noise amplified by
  the unstable 10-step trajectory (grad_norm 4.5 -> 213).
- The same job on the 2-file wiki manifest (Sunspot `12486536` row `10b`) is
  `VERDICT: ok`, `max_abs_diff=0`, and its step-1 loss `11.99998` equals the
  `[1]` value from `12486354` (2026-12-03). So the nondeterminism appears with
  the 96-file manifest on **both** machines. Aurora is not special: the
  2026-12-03 Aurora/Sunspot split was the manifest split.
- `replica-aware load: 0 tensors replicated over dp_replicate` in `r2`:
  `dp_replicate=1`, so #118 did not filter anything here.
- The CPU loader probe above shows the loader's output is identical across
  processes (rank 0 and 7 hashes reproduced in a second process). So either
  the loader behaves differently on compute nodes / under 24 concurrent
  readers, or the model is nondeterministic only on this data. Next: Sunspot
  `12486548` logs a SHA-256 of every training microbatch per rank
  (`tt-item2-work/hook/sitecustomize.py`, PYTHONPATH-only debug hook), rows
  `h96` (96 files) and `hw2` (wiki2 control), each with `[1]`, `A`, `B`,
  `cont`, `r2`.

### Sunspot `12486548`: data is identical; compute is not

Same 10B config, debug hook `tt-item2-work/hook/sitecustomize.py` (PYTHONPATH
only) logs a SHA-256 of every training microbatch on every rank. Rows `h96`
(96-file manifest) and `hw2` (2-file wiki), each with `[1]`, `A`, `B`, `cont`,
`r2` (`scripts/cmp_hash.py` equivalent: `tt-item2-work/cmp_hash.py`).

| row | microbatch hashes, 24 ranks x 10 mb: `[1]` vs `A` vs `B` vs `cont` | `r2` mb 0-4 vs `cont` mb 5-9 | step-1 loss `[1]` / `A` / `B` / `cont` | resume |
|---|---|---|---|---|
| `h96` | all identical | all identical | 12.00498 / 12.00499 / 12.00499 / 12.00500 | `failed`: step 6 `12.42865` vs `12.42867`, step 10 `10.81446` vs `10.91757` |
| `hw2` | all identical | all identical | 11.99994 / 11.99996 / 11.99999 / 11.99997 | `ok`, `max_abs_diff=0` |

- Hypothesis (c), data, is **dead**: every rank sees bit-identical
  microbatches in every run and after resume, on both manifests.
- Fresh runs differ at step 1 on **both** manifests (wiki too: `11.99994` ..
  `11.99999`; grad_norm step 1 equal to 4 digits, `3.0101`). So fresh-start
  nondeterminism (parameter init or the first forward) is not specific to
  the 96-file data, and it does not break resume by itself: `hw2` `r2`
  reproduces `cont` exactly.
- On the 96-file data, `r2` already differs from `cont` at step 6 (2e-5), with
  identical data and the checkpoint loaded. So either per-step compute is
  nondeterministic on that data, or the checkpoint does not capture state
  exactly for it. Next: Sunspot `12486561` adds bit-sensitive checksums of
  every rank's parameter and optimizer-state shards before each step
  (`hook2`), rows `p96`, `p96nc` (`--compile.no-enable`), `pw2`. `r2` mb 0 vs
  `cont` mb 5 separates checkpoint fidelity from compute; `A` vs `B` mb 0
  tests init.

### Sunspot `12486561`: checkpoint is exact; a device sync before each step makes every run identical

`hook2` adds, before every microbatch, a bit-sensitive checksum (sum of the raw
16/32-bit words, on device, then `.item()`) of each rank's parameter shards and
optimizer-state shards. Rows `p96` (96 files), `p96nc` (96 files,
`--compile.no-enable`), `pw2` (wiki), each with `[1]`, `A`, `B`, `cont`, `r2`.

| row | params / optim checksums, 24 ranks x 10 steps, `[1]` = `A` = `B` = `cont` | `r2` (after load) vs `cont` steps 5-9 | losses, 4 fresh runs | resume |
|---|---|---|---|---|
| `p96` | all equal | all equal (incl. mb 0 = loaded state) | identical to 5 digits all 10 steps (`12.00498` ... `10.90381`) | `ok`, diff 0 |
| `p96nc` | all equal | all equal | identical (`12.00498` ... `10.74015`) | `ok`, diff 0 |
| `pw2` | all equal | all equal | identical (`11.99998` ... `10.48621`) | `ok`, diff 0 |

- **The checkpoint round-trips exactly.** On every rank, the parameter and
  optimizer state that `r2` loads equals `cont`'s in-memory state at step 5
  bit for bit. Hypotheses (d) and (e) are dead for these configs.
- **With this hook, the nondeterminism is gone**, on the 96-file data that
  failed in every earlier job (`9155226`, `9160755`, `12486537`, `12486548`).
  The data hook in `12486548` (which copies each microbatch to host) did not
  remove it. `hook2` differs by forcing a full device sync (`.item()` over
  every parameter and optimizer-state shard) after the optimizer step and
  before the next forward, including before step 1. So the leading hypothesis
  is now an ordering race between device work and the next step: e.g. an
  in-place param update or init write that the FSDP all-gather on another
  stream/queue does not wait for. Its timing depends on how long data loading
  takes, so it shows on the 96-file manifest (4 gz files read per rank) and
  stays mostly hidden on the 2-file one. Compile is not required for the
  determinism (`p96nc` is also exact under the hook); whether compile-off
  without the sync is still nondeterministic is not tested.
- Next: Sunspot `12486570`, `hook3` = bare `torch.accelerator.synchronize()`
  with no checksums: row `s96every` (before every step) and `s96first` (only
  before step 1).

### Sunspot `12486570`: one sync before step 1 is enough

`hook3` = bare `torch.accelerator.synchronize()` in the microbatch generator,
no checksums, no host reads. 96-file manifest.

| row | sync | runs | losses step 1 ... 10 | resume |
|---|---|---|---|---|
| `s96every` | before every step | `[1]`, `A`, `B`, `cont`, `r2` | all identical: `12.00498` ... `10.90381` (grad_norm `2.3045` ... `23.7980`) | `ok`, diff 0 |
| `s96first` | only before step 1 | `[1]`, `cont`, `r2` | all identical, same trajectory as `s96every` and `p96` | `ok`, diff 0 |

Every synchronized run in `12486561` and `12486570` lands on the same
trajectory (`12.00498` ... `10.90381`). So per-step compute is deterministic;
only the first step after process start is not, because device work enqueued
before it (init, or checkpoint load in a resumed run) is still in flight when
step 1 starts. A resumed run is a fresh process, so its first step (step 6) is
the nondeterministic one, which is exactly where every failing `r2` diverged.

Fix: `269f12d37` `fix(ezpz): synchronize the accelerator once before the
first training step` (`trainer.py`, one `torch.accelerator.synchronize()`
before the loop, with a TODO to find the unsynchronized producer). Verification
without any hook, 96-file 10B row with `[1]`, `A`, `B`, `cont`, `r2`:
Sunspot `12486573`, Aurora `9161703` (`tt-item2-resume` moved to `269f12d37`).

### Fix verification, Sunspot `12486573` (tree `269f12d37`, no hook)

`[1]`, `A`, `B`: all three identical for 10 steps, on the synchronized
trajectory (`12.00498 / 2.3045` ... `10.90381 / 23.7980`). Without the fix,
the same three runs differed at step 1 in every earlier job. `cont` died writing
its step-5 checkpoint: `Disk quota exceeded`. My smoke checkpoints (about 126 GB
per 10B save, 5.1 TiB in total) had filled the `datascience` project on `/lus/tegu`.
The coordinator deleted them with user approval; all `*.log` files were kept.
So Sunspot did not verify the resume leg. The bisect job `12486574` died on
the same quota error after its first row (`b-model`: `[1]` and `cont` both
on the synchronized trajectory, `r2` never ran). `hook4` (one
`torch.accelerator.synchronize()` right after `EzpzTrainingEngine._initialize_model`,
no other sync, tree `48b3a0552b`, confirmed on all 24 ranks) was enough to put
both fresh runs on the deterministic trajectory. Unsynchronized fresh runs differed
in every earlier pair. This is one pair, so it brackets rather than proves: for
fresh runs, the unsynchronized producer is inside `_initialize_model` (model
build, parallelize/`fully_shard`, `init_weights`). The checkpoint-load path for
`r2` and the later bracket points (`optim`, `ckpt`, `fwdbwd`, `load`) were not
measured.

Lesson for this harness: a 10B row with `PS_DET=1` writes four full checkpoints
(about 0.5 TB). Future resume tests save exactly one step.

### Fix verification, Aurora `9161703` (tree `269f12d37`, no hook)

| run | step 1 | step 6 | step 10 |
|---|---|---|---|
| `[1]`, `A`, `B`, `cont` | `12.00498 / 2.3045` (all four) | `12.41403 / 25.8498` | `10.90381 / 23.7980` |
| `r2` (loaded `step-5` in 49 s, replica-aware N=0) | -- | `12.41395 / 25.8496` | `10.90339 / 41.2508` |

`max_abs_diff=0.24128`, `VERDICT: failed (resume=0/0)`. Fresh starts are
fixed. Resume is not.

### Resume-path bisect, Aurora `9162564` (tree `269f12d37`, hook5)

`debug`, 2N, 24 ranks. Script `tt-item2-work/rbisect.sh` (copied from
`gate.sh`, wraps `scripts/sync_smoke_alcf.sh`), PREFLIGHT PASS. Every run
loads `tt-item2-resume/logs/ezpz-sync-smoke-aurora-9161703-fix96/resume-cont/checkpoint/step-5`
(written by `269f12d37`) read-only via `--checkpoint.enable
--checkpoint.load-only --checkpoint.initial-load-path=<step-5>
--checkpoint.no-initial-load-model-only` (login-node parse:
`load_only=True`, full state), `SMOKE_RESUME=0`. No checkpoint was written:
each run dir is 2.6 MB. Every run logs `Loading the checkpoint from
.../step-5` and `Training starts at step 6`. `hook5` (`PYTHONPATH`
`sitecustomize.py`): `ITEM2_SYNC_LOAD=1` adds a sync after
`EzpzTrainingEngine.load_checkpoint`, `ITEM2_SYNC_FETCH=1` a sync after the
first microbatch is fetched. Each patch logged its line on all 24 ranks in
the rows that set it and on none elsewhere.

Reference: uninterrupted `9161703` `cont`, steps 6-10, loss / grad_norm.

| row | sync | run | 6 | 7 | 8 | 9 | 10 | step 10 full precision |
|---|---|---|---|---|---|---|---|---|
| ref | -- | `cont` | `12.41403 / 25.8498` | `19.41948 / 125.1824` | `11.95488 / 4.9790` | `11.71483 / 45.0776` | `10.90381 / 23.7980` | (not logged) |
| a | pre-loop only (`9161703` baseline) | 1 | `12.41400 / 25.8502` | `19.41927 / 124.6322` | `11.95703 / 5.5939` | `11.57179 / 44.6377` | `10.94772 / 31.5583` | `10.947721481323242 / 31.558311462402344` |
| a | | 2 | `12.41393 / 25.8501` | `19.42135 / 124.5237` | `11.95471 / 5.6064` | `11.65911 / 43.5493` | `10.91895 / 29.7100` | `10.918952941894531 / 29.710039138793945` |
| b | + after `load_checkpoint` | 1 | `12.41419 / 25.8551` | `19.42052 / 125.5503` | `11.95281 / 5.6935` | `11.62717 / 43.3336` | `10.85525 / 36.6955` | `10.855245590209961 / 36.69553756713867` |
| b | | 2 | `12.41404 / 25.8491` | `19.41769 / 125.1458` | `11.95134 / 9.5525` | `11.52596 / 39.6344` | `10.70992 / 15.4718` | `10.709915161132812 / 15.471789360046387` |
| c | + after first fetch | 1 | `12.41403 / 25.8498` | `19.41948 / 125.1824` | `11.95488 / 4.9790` | `11.71483 / 45.0776` | `10.90381 / 23.7980` | `10.903814315795898 / 23.798015594482422` |
| c | | 2 | same as c1 | | | | | same as c1 |
| d | + both | 1 | same as c1 | | | | | same as c1 |
| d | | 2 | same as c1 | | | | | same as c1 |

Step-10 full precision is `wandb-summary.json` from each run. `9161703`
`cont` wrote no W&B or TensorBoard files, so the comparison against it is at
printed precision (loss 5 dp, grad_norm 4 dp, 5 steps); among rows c/d it is
bit-exact at step 10.

Reading: a sync after `load_checkpoint` changes nothing (b looks like a), so
the work still in flight at step 6 is not left over from the load. A sync
after the first fetch fixes it, so the producer is enqueued between the
pre-loop sync and the end of the first `next()`: dataloader iterator
creation and state restore, the first collate into pinned host buffers
(`components/data/collators.py`, `pin_memory=HAS_PIN_MEMORY`), and the
`train_step` prologue. The first fetch itself is host-side code; why a device
sync there matters is not established (**unverified inference**: a pinned host
allocation or reuse ordering on XPU). Fix committed as `29fadfb0f`.

### Verification of `29fadfb0f`, Aurora `9163078` + `9163398` (no hook)

Checkout `tt-item2-resume` fast-forwarded from `269f12d37` to `29fadfb0f`
(`git merge --ff-only`, clean tree before and after). Script
`tt-item2-work/rverify.sh` (from `rbisect.sh`, `PYTHONPATH` hook removed,
`--metrics.enable-tensorboard` added; login-node parse: `log_freq=1`,
loggers `EzpzWandBLogger`, `TensorBoardLogger`; `first_fetch` present in the
imported `microbatch_generator`). PREFLIGHT PASS for both jobs, SHA asserted
in the script. Resume rows load the same `9161703` step-5 read-only (same flags
as the bisect); fresh rows run with `--checkpoint.no-enable`. No checkpoint
written (0 `step-*` dirs, 2.7 MB per run). No `ITEM2` lines in any log.

Values are float32 from each run's TensorBoard events (`tt-item2-work/tbread.py`),
shown as decimal and as the IEEE-754 bit pattern.

| step | loss | grad_norm | bits | runs that match exactly |
|---|---|---|---|---|
| 6 | `12.414029121398926` | `25.849836349487305` | `41469fdd / 41cecc77` | all 5 |
| 7 | `19.419477462768555` | `125.18242645263672` | `419b5b17 / 42fa5d67` | all 5 |
| 8 | `11.954877853393555` | `4.979033470153809` | `413f472e / 409f543e` | all 5 |
| 9 | `11.714826583862305` | `45.07756423950195` | `413b6fee / 42344f6d` | all 5 |
| 10 | `10.903814315795898` | `23.798015594482422` | `412e7606 / 41be6256` | all 5 |

The 5 runs are `9163078` resume-2, fresh-1 and fresh-2, and `9163398`
resume-1 and resume-2. The fresh pair also matches on steps 1-5 (step 1
`12.004976272583008 / 2.3045239448547363`). Printed to 5 dp, this is the
`9161703` `cont` trajectory, and step 10 equals the bisect's rows c/d
`wandb-summary.json` bit for bit.

`9163078` resume-1 is not a result: it loaded step-5 (53.8 s), then rank 18
and others died compiling the loss region in inductor
(`build_code_hash` -> `open(module)`: `OSError: [Errno 9] Bad file
descriptor`), and the launcher killed the rest (`rc=137`). Same signature as
the 4B compile failure in `9155226`. It ran again as `9163398`.

## PR #127 merge-gate smoke

Tree `48b3a0552b` (= #127 head; contains #118 `924b3b80f7`). 2N, 24 ranks,
10 steps, ckpt at 5, resume compare 6-10. `N` = the `replica-aware load: N
tensors replicated over dp_replicate` line in `resume-r2.log`.

| row | Sunspot `12486536` | Aurora `9160754` / `9160755` | `N` |
|---|---|---|---|
| 2b (`agpt_2b_real`) | ok, diff 0 | ok, diff 0 | 0 |
| tp2 | **not run**: my mid-job edit of `prod_smoke.sh` broke bash parsing (`unexpected EOF`, line 111); harness error, not a test result | **infra**: phase-2 `rc=127`, `start failed on x4113c7s1b0n0: No reply from shepherd after 108s` (PALS launch); its resume leg ran and is bit-exact (diff 0) | -- |
| cp2 | ok, diff 0 | ok, diff 0 | -- |
| moeep | ok, diff 0 | ok, diff 0 | -- |
| 4b, 2-file wiki (Sunspot) | ok, diff 0 | -- | 0 |
| 4b, 96-file (Aurora; Sunspot `12486537` `4b-dp24`) | ok, diff 0 | ok, diff 0 (the 9155226 compile `EBADF` did not recur) | 0 |
| 10b, 2-file wiki (Sunspot) | ok, diff 0 | -- | 0 |
| 10b, 96-file (Aurora; Sunspot `12486537` `10b-dp24`) | **mismatch** (run-to-run noise, see above) | **mismatch**, same signature: `A`/`B`/`cont` step 1 `12.00499`/`12.00498`/`12.00498`, step 10 `11.30823`/`10.17020`/`10.72699`; r2 step 6 = cont step 6 to 5 digits (`12.42950`) | 0 |
| 10b-r2 (`dp_replicate=2`, `dp_shard=12`) | ok, diff 0 (wiki2) | ok, diff 0 (**96-file**) | **873** on both (9.64 GB read on rank 0, broadcast) |
| 4b-r2 (`dp_replicate=2`) | ok, diff 0 (wiki2) | ok, diff 0 (96-file) | **729** on both (4.74 GB) |

Verdict so far: #118's replica-aware path was exercised (N=873 / 729 on the
`dp_replicate=2` rows) and resumes bit-exact on Sunspot. No row fails because
of #118. The only failing rows are the 10B on the 96-file manifest, where
identical uninterrupted runs already differ at step 1 on both machines, i.e.
pre-existing run-to-run nondeterminism, independent of resume and of #118.
Aurora `9160755` finished 10:51 CST, all four rows reported. Note: the Aurora
10b-r2 row uses the same 96-file manifest as the failing 10b row and is
bit-exact (`max_abs_diff=0`). One pass is not proof of determinism, but it is
a lead: the same data with HSDP (12 x 2) instead of FSDP-24 did not drift.
tp2 reruns: Sunspot `12486550` `VERDICT: ok`, `max_abs_diff=0` (step 1
`10.86006`, step 10 `9.02420`, same as Aurora `9155212`). Aurora `9160837` `VERDICT: ok`, `max_abs_diff=0`,
identical losses (the `9160754` rc=127 was the PALS launch).

**Gate verdict for #127 at `48b3a0552b`: pass.** Every row is `VERDICT: ok` with
`max_abs_diff=0` on both machines, except the 10B row on the 96-file manifest,
whose failure is pre-existing run-to-run nondeterminism (identical runs differ
at step 1, data bit-identical), not a #118 regression. #118's replica-aware
load ran (N=873 / 729) on both machines and resumed bit-exact.

## What remains

- Narrow the resume producer inside the first-fetch window (iterator
  creation / state restore, pinned collate, `train_step` prologue) and fix it
  there instead of syncing.
- Bracket the fresh-start producer inside `_initialize_model` (build,
  `fully_shard`, `init_weights`) with more than one pair.
- Aurora cleanup was done with user approval. The one checkpoint kept is the
  `9161703` `resume-cont/checkpoint/step-5` (108G) used by the bisect.

## Journal entry (proposed)

### Item 2: merged-tree 10B resume on Aurora
- Not an Aurora problem and not #118. The 10B `RESUME_MISMATCH` (`9155226`)
  reproduces on Sunspot with the same 96-file olmo-mix manifest (`12486537`).
  The 2026-12-03 split was the manifest, not the machine. Data (per-microbatch
  SHA-256, `12486548`) and checkpoint contents (param and optimizer checksums,
  `12486561`) round-trip exactly.
- Cause, narrowed: the first training step after process start is
  nondeterministic on XPU (identical fresh runs differ at step 1 by ~1e-5;
  the unstable 10-step 10B trajectory amplifies that to 0.2-1.1). Every
  failing resume diverged at its first step.
- `269f12d37` (+ TODO `c12066a6a`): one `torch.accelerator.synchronize()`
  before the loop. Fresh starts are now bit-identical (4 runs each, Sunspot
  `12486573`, Aurora `9161703`). Resume still differs on Aurora `9161703`
  (step 6 `12.41395` vs `12.41403`).
- Resume-path bisect, Aurora `9162564`, 4 rows x 2 repeats, all loading one
  read-only step-5: a sync after the first microbatch fetch gives 4/4 runs
  bit-identical at step 10 and equal to the uninterrupted run on steps 6-10;
  pre-loop sync alone or plus a sync after `load_checkpoint` drift run to run.
  Fix `29fadfb0f` (second sync after the first fetch).
- `29fadfb0f` verified with no hook (Aurora `9163078`, `9163398`): 3 resumed
  and 2 fresh runs have identical float32 loss and grad_norm on steps 6-10
  (TensorBoard). One resume run died in an inductor `EBADF` and was rerun.
- PR #127 gate at `48b3a0552b`: pass. 2b, tp2 (reruns `12486550`, `9160837`),
  cp2, moeep, 4b, 4b-r2, 10b-r2 all `max_abs_diff=0` on Aurora and Sunspot.
  Replica-aware N=873 (10B) / 729 (4B) on `dp_replicate=2`.
- Smoke checkpoints from these jobs filled the Sunspot `datascience` quota
  (5.1 TiB, deleted with approval; logs kept). A 10B row with `PS_DET=1` writes
  about 0.5 TB. Save one checkpoint per resume test.
