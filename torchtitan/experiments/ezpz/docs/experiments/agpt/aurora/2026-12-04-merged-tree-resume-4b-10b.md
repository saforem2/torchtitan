# Merged-tree resume on Aurora, 4B / 10B v2 (2026-12-04)

Question: why does the merged tree not resume bit-exactly on Aurora for the v2
4B/10B configs, when the same rows pass on Sunspot and Polaris?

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
| a | Aurora run-to-run nondeterminism, independent of resume | two identical uninterrupted ckpt-on runs (`A`, `B`) in one job; if `A == B == cont` bit-exact through step 10, (a) is dead | pending job 1 |
| b | compile (loss-region compile, autotune / cold cache, the 4B `EBADF`) | if (a) holds, rerun with compile off; `A` (cold) vs `B` (warm) also separates cold/warm cache | pending |
| c | Grain / HF-streaming data-loader state does not resume exactly in the file-per-rank mode (96-file manifest, 4 files per rank), regardless of machine | if `A == B` but `r2 != cont`, compare data with a batch fingerprint, or resume with the blendcorpus loader on the same 10B model | pending |
| d | optimizer / RNG state not round-tripped | same discriminator as (c); Sunspot passing with the same code argues against it | pending |
| e | replica-aware load vs plain DCP load | rows `10b-r2` / `4b-r2`: `dp_replicate=2` (`dp_shard=12`, the production HSDP shape) | pending |
| c-x | (c), cross-machine form | Sunspot row `10b-dp24`: the same 96 relative paths as Aurora's manifest (all present in Sunspot's HF cache). If Sunspot fails there, (c) holds and Aurora is not special | pending |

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

## PR #127 merge-gate smoke

Tree `48b3a0552b` (= #127 head; contains #118 `924b3b80f7`). Pending.
