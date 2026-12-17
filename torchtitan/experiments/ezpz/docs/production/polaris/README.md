# Production Training Runs -- Polaris (A100)

> **2026-12-17 checkpoint check:** the 20B Dolma 128N checkpoint tree has
> metadata through `step-6800`. The `7753580` console and the W&B series
> both reach step 6,859. The final console training loss was `2.05058`.
> Eval job `7910536` for `step-6800` ended with PBS exit 143 after 52 s and left empty HF and result directories.

> **Living document** -- updated as jobs complete and new runs are submitted.
>
> Last updated: 2026-12-17 (checkpoint dir and `qstat` re-read on Polaris)
> -- the 20B chain is idle at step 6800 (Oct 18) and no `foremans` jobs are
> queued or running on Polaris. Both Oct 31 re-armed legs stopped before
> training: `7803246` (Nov 1, `No module named 'torch_remat'`) and `7803247`
> (Nov 2, unknown Lmod module, exit 2), each with
> `FAILOVER STOP: stuck_pre_training`. The step-6800 eval `7910536` (Dec 5)
> exited 143 after 52 s in the DCP->HF convert; nothing was written.
>
> Previously: 2026-12-04 -- glance table and leg table made consistent; 2026-10-31 -- chain advanced to step 6800; queue re-armed 2-deep (7803246 Q / 7803247 H)

Polaris (NVIDIA A100-SXM4-40GB) production trajectories. Distinct from the
Aurora/Sunspot (Intel XPU) chains tracked in the
[parent production README](../README.md): different hardware, different
dataset (`dolma`), different job-ID range (`72xxxxx`), and a
Polaris-specific checkpoint mode (`async`; see Known Issues).

All runs use `scripts/submit_agpt_{2b,20b}_autoretry.sh` (native
`ezpz launch --auto-retry`), the `dolma` data list, and the SophiaG
optimizer at LR=2.28e-5. The script auto-detects `machine: polaris`.

**Jump to:** [Status at a glance](#status-at-a-glance) ·
[2B chain](#2b-agpt-2b-sophiag-dolma) ·
[20B chain](#20b-agpt-20b-sophiag-dolma-n128-gbs1024) ·
[Known issues](#known-issues-polaris-specific)

## Status at a glance

Tokens = `GBS x seq_len(8192) x step`. `dolma` corpus; no fixed token
target is assigned to these Polaris chains yet, so tokens are reported
absolute (not % of a budget).

| Trajectory | State | Persisted step | Live step | Loss | Tokens | Notes |
|------------|-------|---------------:|----------:|-----:|-------:|-------|
| **2B n128** (`gbs512`) | idle (last leg done) | **5,300** | 5,383 | **2.36** | ~22.6B | 53 ckpts; last leg 7228272 ran full 12h |
| **20B n128** (`gbs1024`) | **idle** since Oct 18 (both Oct 31 re-arms stopped before training, see note) | **6,800** | 6,859 | **2.05** (train, last logged) | 57.0B | 23 legs trained -> step-6800; +1200 steps since Aug docs went stale (legs 5601-6800). Last leg 7753580 self-aborted at 6859 via grad_norm guard (28.9x) -- last checkpoint 6800 intact. Re-arms `7803246` / `7803247` stopped before training (Nov 1-2); nothing queued |

Smaller/earlier 2B node-count variants also exist on disk (comparison
runs, not the canonical chain): n64 -> step ~1,970 / loss 2.57;
n32 -> step ~543 / loss 4.03.

---

## 2B (`agpt-2b-sophiag-dolma`)

Canonical chain: **n128, GBS=512**. Also ran n32 / n64 as scaling
comparators (same optimizer/dataset).

| Field | Value |
|-------|-------|
| Submit script | `scripts/submit_agpt_2b_autoretry.sh` |
| Optimizer / LR | SophiaG / 2.28e-5 |
| GBS | 512 (NHOSTS_TRAIN=128, LBS=1, GAS=1) |
| Seq len | 8192 |
| Checkpoint mode | `async` (script default for 2b) |
| Checkpoint interval | 100 |
| Checkpoint dir | `outputs/checkpoints/agpt-2b-sophiag-dolma-n128-gbs512` |

**Progress (n128 canonical):** step **~5,383**, loss **2.36**
(from 12.9 at init) -- deep into convergence. **53 checkpoints**
persisted (step-100 ... step-5300), latest ckpt step-5300
(2026-07-05). ~**22.6B tokens** consumed. grad_norm settled to ~0.16.
Throughput ~1,080 TPS/GPU, ~3.9% MFU (compile config as submitted).

The final full-walltime leg was **7228272** (large, 130 nodes, ran the
complete 12:00:45 window, step -> 5,383, saving 53 ckpts cleanly). No
current continuation is queued for the 2B chain (production focus moved
to bringing up 20B).

### Scaling comparators (not the canonical chain)

| Variant | Nodes | Step reached | Loss |
|---------|------:|-------------:|-----:|
| n64 | 64 | ~1,970 | 2.57 |
| n32 | 32 | ~543 | 4.03 |

---

## 20B (`agpt-20b-sophiag-dolma-n128-gbs1024`)

New chain brought up 2026-07-06/07. This is the current production focus.

| Field | Value |
|-------|-------|
| Submit script | `scripts/submit_agpt_20b_autoretry.sh` |
| Optimizer / LR | SophiaG / 2.28e-5 |
| GBS | **1024** (NHOSTS_TRAIN=128, **LBS=1, GAS=2**) |
| Seq len | 8192 |
| Activation checkpoint | full (20b config default) |
| Checkpoint mode | **`async`** (REQUIRED override on Polaris -- see Known Issues) |
| Checkpoint interval | 100 |
| Checkpoint dir | `outputs/checkpoints/agpt-20b-sophiag-dolma-n128-gbs1024` (234 GB per ckpt, **~16 TB** total across 70 dirs, 68 complete) |

### Bring-up (2026-07-06)

Validated via a smoke campaign before the first prod submit (per
smoke-before-prod practice). Three real issues surfaced and were fixed:

1. **OOM at low node count.** 20B OOMs at 2N (model shard 13.1 GiB/rank
   @ 8 GPUs) but fits at scale (3.05 GiB @ 40 GPUs, ~0.24 GiB @ 512).
   Pure-FSDP shard scales with GPU count -> smoke at >=10N, not 2N.
2. **bit.ly 429 broke env bootstrap.** The submit script's fallback
   `curl https://bit.ly/ezpz-utils` was rate-limited (HTTP 429),
   leaving every ezpz function undefined -> cascade to `libcudart.so.12`
   + venv failure. Fixed by pre-creating `.ezpz-utils-cache/ezpz-utils.sh`
   in the repo root (script prefers the local cache over curl).
3. **Sync checkpoint deadlock at 512 ranks** (see Known Issues) -- the
   first prod attempt (7237697) hung in the step-100 checkpoint save.
   Fixed with `CHECKPOINT_ASYNC_MODE=async`.

Batch config: **LBS=1, GAS=2** on Polaris (LBS=2 OOMs A100-40GB). GAS=2
keeps the canonical per-GPU effective batch (matching Aurora's LBS=2)
so the SophiaG LR=2.28e-5 stays valid; GBS = 512 x 1 x 2 = 1024.

### Charts

Loss / throughput / MFU across all legs, stitched from the per-leg W&B
runs (each `ezpz launch` leg is a separate run; resume points are merged
latest-wins into one continuous curve).

Rendered 2026-12-17 from W&B through step 6,859 (all 22 registered runs).
`update_all_charts.sh` runs both Polaris plotters, so a refresh picks
these up; it needs W&B credentials, not Polaris.

![20B Polaris production training](figures/production_20b_polaris_128n.svg)

![20B Polaris diagnostics](figures/diagnostics_20b_polaris_128n.svg)

Regenerate (any checkout with W&B credentials; the plotter reads W&B,
not `/eagle`):

```bash
python3 torchtitan/experiments/ezpz/utils/plot_polaris_20b.py
```

Append each new leg's W&B run-id to the `20b_polaris_128` entry's
`wandb_run_ids` in [`trajectories.py`](../../../utils/trajectories.py)
(which [`plot_polaris_20b.py`](../../../utils/plot_polaris_20b.py) reads
as `RUN_IDS`) as legs start, then rerun (add an `olog_fallbacks` entry
too if a leg's `scan_history` returns empty). W&B runs (oldest first): `jgjd0qbf`
(leg1), `h8uzg2om` (leg2), `u81yhgtb` (leg3), `j56diiz9` (leg4),
`nm41nsbj` (leg5), `nvmf9hnj` (leg6), `j0jnww7s` (leg7), `8snyuaxk`
(leg8), `rnf9tfhw` (leg9), `wac80rns` (leg10), `a1xhz7lz` (leg11),
`3czoa3j1` (leg12), `whaml9cf` (leg13), `simu81ix` (leg14), `4nbdynj0`
(leg15), `k944ah6j` (leg16), `rlxko4n7` (leg17), `5u38mvef` (leg18),
`shcl72f6` (leg19, 5601-5978), `thmd4sge` (leg20, 5901-6263),
`ilgn2l02` (leg21, 6201-6580), `rq0kbuej` (leg22, 6501-6859, grad_norm
abort). Also `mgabak1q` (job 7237697, steps 1-100) which predates leg1
and is not registered. Project `aurora_gpt/torchtitan.ezpz.train`.

> Order is semantic: the last-listed run wins a contested step. Append
> oldest-first and run `utils/audit_run_order.py --chain 20b_polaris_128`
> (2026-12-17: 22 runs, 0 inversions).

### Trajectory

| Leg | Job | Outcome | Steps | Loss |
|-----|-----|---------|------:|-----:|
| smokes | 7237663/68/80/90 | config validated | -- | -- |
| leg 1 (bad) | 7237697 | **killed** -- sync-ckpt deadlock @ step 100 | 0->~100 | (hung) |
| **leg 1** | 7237948 | ran full 12h, clean | 0 -> **400** | 12.95 -> **3.38** |
| **leg 2** | 7237949 | ran full 12h (resumed step-300) | 301 -> **705** | 4.14 -> **2.72** |
| **leg 3** | 7243413 | ran full 12h (resumed step-700) | 701 -> **1,100** | 2.71 -> **2.39** |
| **leg 4** | 7247525 | ran full 12h (resumed step-1000) | 1001 -> **1,400** | 2.43 -> **2.31** |
| **leg 5** | 7252666 | **NVLink fault** @ step 1,449 (rank426, node ECC-failed) | 1301 -> 1,449 | 2.26 -> 2.20 |
| **leg 6** | 7260480 | ran full 12h (restart, resumed step-1400) | 1401 -> **1,804** | 2.13 -> 2.25 |
| **leg 7** | 7260483 | ran full 12h (resumed step-1700) | 1701 -> **2,096** | 2.08 -> 2.24 |
| **leg 8** | 7262999 | ran full 12h (resumed step-2000) | 2001 -> **2,405** | -> ~2.2 |
| **leg 9** | 7263000 | **stuck-resume** (init hang, 0 steps 2nd attempt); chain went dry | 2401 -> 2,500 | 2.05 -> 1.82 |
| **leg 10** | 7270694 | ran full 12h (resumed step-2400) | 2401 -> **2,806** | 2.05 -> 2.26 |
| **leg 11** | 7270700 | ran full 12h | 2801 -> **3,205** | 1.97 -> 2.29 |
| **leg 12** | 7270701 | ran full 12h | 3201 -> **3,597** | 1.91 -> 2.01 |
| **leg 13** | 7270702 | ran full 12h | 3501 -> **3,900** | 1.94 -> 2.07 |
| **leg 14** | 7434961 | full 12h (exit -29) | 3801 -> **4,201** | 1.70 -> 2.30 |
| **leg 15** | 7434962 | full 12h (exit -29) | 4101 -> **4,505** | 1.55 -> 2.29 |
| **leg 16** | 7434963 | full 12h (exit -29) | 4501 -> **4,904** | 1.83 -> 2.29 |
| **leg 17** | 7434964 | full 12h (exit -29) | 4901 -> **5,300** | 1.76 -> 1.98 |
| **leg 18** | 7458291 | full 12h (exit -29) | 5201 -> **5,606** | 1.75 -> 2.32 |
| (no leg) | 7560196 | `Exit_status=124` 3h03m -- FQDN failover bug, zero steps | -- | -- |
| (no leg) | 7560197 | `Exit_status=124` 4h04m -- blind rotation, zero steps | -- | -- |
| (no leg) | 7567541 | `Exit_status=124` 4h04m -- `stuck_pre_training`, zero steps | -- | -- |
| **leg 19** | 7567542 | full ~12h, clean | 5601 -> **5,979** | 1.70 -> 1.86 |
| **leg 20** | 7575650 | full ~12h, clean (`step-6265` left without `.metadata`) | 5901 -> **6,264** | 1.63 -> 1.93 |
| **leg 21** | 7753579 | full ~12h, clean (`step-6582` left without `.metadata`) | 6201 -> **6,581** | 1.31 -> 1.99 |
| **leg 22** | 7753580 | **grad_norm abort** at 6859 (28.9x, threshold 20x) -- last ckpt 6800 intact | 6501 -> **6,859** | 1.19 -> 2.05 |
| (no leg) | 7803246 | Nov 1: `No module named 'torch_remat'`, `FAILOVER STOP: stuck_pre_training`, zero steps (was queued since 2026-10-31 16:12) | -- | -- |
| (no leg) | 7803247 | Nov 2: unknown Lmod module, exit 2, `FAILOVER STOP: stuck_pre_training`, zero steps | -- | -- |


**Legs that started but logged zero steps** (allocation burned, no
progress): 7323581/82/83/84 (`No module named
torchtitan.experiments.ezpz.train` from `/tmp/.venv`; their logs say
`FAILOVER STOP: walltime`, which is a **misleading label**),
7405953/54/55/56 and 7458292 and 7484829/30/31/32 (`ezpz: command not
found` -- the last cluster drained the whole queued chain in 3 minutes
on 2026-08-19), 7550301 (CUDA device busy, 1h burned, the job that
motivated the Polaris failover-pattern fix below), and the three most
recent legs 7560196 (3h03m), 7560197 (4h04m) and 7567541 (4h04m), all
`Exit_status=124` -- see the failover section below. Those three are why
the chain was stalled at step-5600 from 2026-08-16 to 2026-08-31, then resumed Aug 31-Oct 18 to step-6800.

**Never started, burned nothing:** 7550302/03, 7554100/01/02 (one
deletion batch, `mtime` 2026-08-24 13:47:21) and 7559749/50 (submitted
against the wrong clone, deleted while queued).

**Persisted checkpoints (re-read 2026-12-17):** **70 dirs**: step-100 ..
**step-6800** at interval 100, all **68 carrying `.metadata`** (each 234 GB / 512
shards), plus `step-6265` and `step-6582`, 4K aborted fragments with no `.metadata`, correctly ignored by DCP). A checkpoint is only complete when it has a **`.metadata`**
file (DCP writes it LAST, after all 512 shards); **512 `.distcp` shards
alone do NOT mean complete.** Boundary dirs from walltime-kills landing
between the shard flush and the `.metadata` write would be metadata-less
and DCP correctly skips them, resuming from the last checkpoint WITH
`.metadata` (up to ~`CKPT_INTERVAL`=100 steps rework). No corruption;
safe fallback. (An earlier revision named step-400/1100/1400 as
metadata-less; **all three carry `.metadata` today** and every
interval-100 dir through step-6800 is complete (68/68). Whether that described a real transient later repaired
is unknown -- it is false as a present-tense claim.) When auditing which ckpt a leg resumes from, check
`ls step-N/.metadata`, not the shard count.

**Failure notes (legs 5, 9):** leg 5 died to a genuine NVLink hardware
fault (rank426 on `x3205c0s37b0n0`, which ALCF then took offline for
"2763 uncorrected ECC errors -- Replace"); leg 9 died to a stuck resume
(bad-node init hang, `stuck_pre_training` guard bailed after 0-step
retries). Both left step-2400 (leg 9) / step-1400 (leg 5) intact. The
chain went dry twice because it was only 1-2 deep at the time. The
7270694+3 restart ran **4-deep**; the Oct 31 re-arm was **2-deep**
(7803246 Q + 7803247 H), and both stopped before training (see the header);
nothing is queued as of 2026-12-17.

**Current state (last disk/queue check 2026-12-17):** step **6,800** persisted (`.metadata` mtime Oct 18 12:41 UTC, 159MB `.metadata`, 513 files), last logged
step **6,859** (59 steps past last save, lost on resume -- last leg self-aborted at 6859 when grad_norm 5.4992 hit 28.9x the trailing median, then `FAILOVER STOP: success (attempt 1)`; not walltime).
At step 6800 the **train** loss is **0.883** (grad_norm 0.33) and the
**validation** loss is **3.485**; the last logged train loss is 2.05
(step 6859). Tokens **57.0B** = `1024 x 8192 x 6800` (57,042,534,400). (Superseded 2026-12-04: the Oct 31 re-arm **7803246** (Q) + **7803247** (H) both stopped before training, Nov 1-2; nothing is queued. A re-arm first needs an env with the `torch_remat` module.)



> Read the **validation** number, not the last train loss. Each leg
> restarts the BlendCorpus shuffle rather than restoring the loader
> cursor, so the first steps after a resume replay easy data and the
> train loss saws: it prints ~1.7-2.0 early in a leg and ~2.3 by the
> end. That sawtooth is an artifact of the replay, not a regression.
> (Leading hypothesis, not isolated by experiment -- consistent with
> BlendCorpus persisting no cursor.)
>
> Observed trend, cause not established: validation loss sat at ~2.26-2.28
> over steps 1800-2800, then rose to 2.53 (step 3500), 2.90 (5000), 3.07
> (5700), 3.30 (6300) and 3.49 (6800) while the train loss kept falling.

**Milestone:** past the mature 2B chain's token count (57.0B vs ~22.6B).
An earlier revision also claimed a comparable loss; that does not hold
for validation loss, which has risen since ~step 2800 (above). An even
earlier revision claimed this milestone at step 2,400, where tokens were
**20.1B < 22.6B**.

### Charts and registry

The chain is registered in `utils/trajectories.py` (`20b_polaris_128`) and
both Polaris plotters run from `scripts/update_all_charts.sh`. Both read
W&B, so they render off-cluster. `prod_dash.py` still hardcodes
`PD_SSH=aurora`, so Polaris is not on the dashboard. Check the rendered
step in the chart title after a refresh rather than trusting the exit
code.

### Failover: bad-node attribution (Polaris)

> Polaris failover was **blind** until 2026-08-23: no bad-node scraper
> patterns were registered for the machine, so `launch_autoretry` could
> never name a culprit and always rotated an arbitrary (usually healthy)
> node, leaving the sick one in the allocation. Job 7550301 burned ~1h of
> 130 nodes to exactly this. Fixed by a Polaris pattern module plus
> `EZPZ_MPI_LABEL=1` (PALS `--label`), which is what makes a rank's CUDA
> traceback attributable at all. Full writeup:
> [`known-bugs/polaris-failover-blind-rotation.md`](../../guides/known-bugs/polaris-failover-blind-rotation.md).
>
> **After any venv rebuild**, re-run
> `scripts/install_polaris_failover_patterns.sh` *before* `ezpz tar-env`
> -- ezpz is installed from a pinned commit, so the fix would otherwise
> silently vanish and revert failover to blind.
>
> **A second, independent failover bug bit on 2026-08-27** (job 7560196,
> **3h03m** of 130 nodes, `Exit_status=124`). The patterns were installed
> and correct but **unreachable**: `_detect_machine()` resolves the
> registry key from `ezpz.get_machine()`, which on a login node returns
> the FQDN `polaris-login-04.hsn...` while the keys are bare
> (`polaris`). The import raised, the scraper fell back to the generic
> "possible application crash on rank 0" noise, and wrote the **innocent
> rank-0 node** into `bad_nodes.txt` while both real culprits stayed in
> the allocation. Fixed in the same installer script. Writeup:
> [`known-bugs/polaris-failover-detect-machine-fqdn.md`](../../guides/known-bugs/polaris-failover-detect-machine-fqdn.md).
>
> Two things that make this easy to ship as a no-op, both hit for real:
>
> 1. **The Lustre `.venv` is not what runs.** Jobs broadcast
>    `.venv.tar.gz` to `/tmp/.venv`. Patching site-packages alone ships
>    nothing to the compute nodes.
> 2. **`ezpz tar-env` silently skips an existing tarball** -- it logs
>    `already exists, skipping creation` and **exits 0**. Move the stale
>    tarball aside first (dated `mv`, or `backup`; never `rm`), then
>    verify the artifact rather than the exit code:
>
> ```bash
> tar -xzOf .venv.tar.gz --wildcards '*/ezpz/failover/scrape.py' \
>   | grep -c 'normalize FQDN'     # 1 = fix present
> ```
>
> A `0` while `tar` is still writing is expected (sequential archive);
> only trust the check once `tar` has exited.
>
> Gate before launching: the auto-detect path, with no explicit argument,
> must resolve to `polaris`.
>
> ```bash
> python3 -c 'from ezpz.failover.scrape import _detect_machine; print(_detect_machine())'
> ```
>
> **Neither fix has yet bought a training step.** Two more legs died
> after the FQDN fix landed: **7560197** (4h04m, `Exit_status=124`) to
> the `rc=124` watchdog path that classifies blind *before* consulting
> the scraper, and **7567541** (4h04m, `Exit_status=124`, 2026-08-28) to
> a `stuck_pre_training` verdict caused by one unmatched error string
> (`invalid device ordinal`), with 3 of 4 spares still in hand. Both are
> fixed (the watchdog path in the installer script, the pattern in
> [`failover_patterns/polaris.py`](../../../failover_patterns/polaris.py)
> at commit `c147e897b`) but **neither fix has run a leg to completion**
> -- the next jobs to prove them were 7567542 onward; legs 19-22 (5601-6859) confirmed the fixes work. Remaining risk is
> written up in
> [`known-bugs/polaris-failover-detect-machine-fqdn.md`](../../guides/known-bugs/polaris-failover-detect-machine-fqdn.md).
>
> The underlying hardware problem is unresolved: three nodes carry a GPU
> stuck by another user's leftover processes while PBS still advertises
> `ngpus = 4`, so rotation cannot win. Drain ticket **filed 2026-08-30**,
> awaiting ALCF:
> [`ops/alcf-ticket-zombie-gpu-nodes-20260827.md`](../../ops/alcf-ticket-zombie-gpu-nodes-20260827.md).

### Evaluation (lm-eval, Llama2 tokenizer)

> **Important:** this chain trained on **Llama2-tokenized** dolma
> (`/eagle/datasets/dolma/data_v1.7_Llama2Tokenizer`), but the model
> config declares vocab 256128 (gemma). It must be evaluated with the
> **Llama2** tokenizer (`bos=1`/`eos=2`), not gemma -- evaluating with
> gemma produces fluent-subword salad and chance scores on every task.
> Full diagnosis:
> [`known-bugs/polaris-20b-tokenizer-mismatch.md`](../../guides/known-bugs/polaris-20b-tokenizer-mismatch.md).
> The earlier `results/` (gemma) dirs are all at chance and should be
> ignored; the corrected results live in `results-llama2tok/`.

Zero-shot lm-eval (vLLM backend, TP=4, `gpu_memory_utilization=0.80` for
the 256128-vocab logits) across the sampled checkpoint sweep
(job 7274538). Metric is `acc` for arc_easy/boolq/piqa/winogrande,
`acc_norm` for hellaswag/arc_challenge/openbookqa.

| Step | Tokens | arc_easy<br>(acc) | arc_challenge<br>(acc_norm) | piqa<br>(acc) | hellaswag<br>(acc_norm) | boolq<br>(acc) | openbookqa<br>(acc_norm) | winogrande<br>(acc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.8B | 0.264 | 0.269 | 0.523 | 0.255 | 0.378 | 0.240 | 0.499 |
| 500 | 4.2B | 0.314 | 0.221 | 0.560 | 0.270 | 0.551 | 0.230 | 0.505 |
| 1,000 | 8.4B | 0.397 | 0.235 | 0.597 | 0.294 | 0.536 | 0.264 | 0.507 |
| 1,500 | 12.6B | 0.418 | 0.243 | 0.604 | 0.312 | 0.446 | 0.270 | 0.500 |
| 2,000 | 16.8B | 0.412 | 0.242 | 0.622 | 0.318 | 0.481 | 0.278 | 0.519 |
| 2,400 | 20.1B | **0.487** | 0.248 | **0.665** | **0.397** | **0.564** | 0.288 | 0.515 |

![20B Polaris eval trajectory](figures/evals_20b_polaris_128n_llama2tok.png)

> **The evals stop at step-2,400; the chain is at step-6,800.** The
> step-6800 eval `7910536` (2026-12-05) exited 143 after 52 s during the
> DCP->HF convert; `step-6800/hf` and `results-llama2tok` are empty. Only
> step-100/500/1000/1500/2000/2400 exist under
> `outputs/evals/agpt-20b-dolma-n128`, so the table above is 4,400
> steps behind. Note also that `plot_polaris_20b_evals.py:174` defaults
> `--steps` to that literal list rather than globbing `step-*`, so a
> fresh sweep will not reach the chart without editing the default.

The four strong signals (arc_easy, piqa, hellaswag, boolq) rise cleanly
from chance at step-100 (0.84B tokens, barely trained) to well above
chance by step-2400 -- a healthy learning curve that independently
confirms both the model and the tokenizer fix. arc_challenge / openbookqa / winogrande
stay near chance at this token count (expected; matches the Aurora 20B
early trajectory).

Regenerate the chart + table (from the Polaris repo):

```bash
python3 torchtitan/experiments/ezpz/utils/plot_polaris_20b_evals.py
```

Rerun the sweep after new checkpoints land (reuses existing HF exports,
overrides tokenizer to Llama2, `gmu=0.80`):

```bash
qsub torchtitan/experiments/ezpz/scripts/eval/polaris_20b_eval_llama2tok_sweep.sh
```

---

## Known issues (Polaris-specific)

### Checkpoint async-mode is REQUIRED on Polaris (CUDA)

`submit_agpt_20b_autoretry.sh` defaults `checkpoint.async-mode` to
`disabled`. On Polaris (512 ranks) the **synchronous DCP save
deadlocks**: the step-100 save hung with GPUs at 0%, ranks spinning in a
collective, zero files written, no resumable checkpoint (job 7237697,
killed after ~3.4h). The 2b Polaris script already defaults to `async`,
which is why the 2b chain checkpoints fine.

**Fix:** pass `-v CHECKPOINT_ASYNC_MODE=async` on every Polaris 20B
submit. With async, the step-100 save staged in 0.55s and flushed 234 GB
in the background without blocking training.

**Do NOT change the script's `disabled` default.** The canonical
production scripts target Aurora/Sunspot (Intel XPU), where async
checkpointing is broken -- `disabled` is the correct XPU default. `async`
is a Polaris/CUDA-only per-invocation override.

### Walltime-kill leaves the final checkpoint incomplete

Each 12h leg is killed mid-step at the wall (`Exit_status = -29`). If the
kill lands during an async save, the checkpoint dir is left incomplete and
the next leg resumes from the previous complete one -- costing up to
`CKPT_INTERVAL` (=100) steps of rework per handoff. Tolerable and
self-recovering; reducible by lowering `CKPT_INTERVAL` if rework becomes
costly.

**Completeness test: `.metadata`, NOT shard count.** DCP writes the 512
`__N_0.distcp` shards first and the `.metadata` file LAST. A dir with all
512 shards but no `.metadata` is INCOMPLETE -- DCP skips it and falls back
to the previous checkpoint. When auditing which checkpoint a leg will
resume from, check for `.metadata`
(`ls <ckpt>/step-N/.metadata`), do not just count `.distcp` files. Empty
or metadata-less boundary dirs were reported at step-400, step-1100,
step-1400 -- **all three carry `.metadata` today** and every interval-100
dir through step-6800 is complete (68/68, 2026-12-17), so treat that list
as historical, not current.

### Chain continuation

Each leg is chained with `qsub -W depend=afterany:<prev>`. Keep one
`+1` continuation held behind the newest job so training never runs dry
at a walltime handoff. Depth as of 2026-12-17: **0** (the 2026-10-31 pair `7803246` + `7803247` stopped before training). Re-arm to 2-deep once the env is fixed, and re-arm whenever it drops to 1.
