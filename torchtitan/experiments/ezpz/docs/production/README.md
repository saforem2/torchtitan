# Production Training Runs — Aurora

Aurora checkpoint and queue snapshot as of **2026-12-17**. For historical
Polaris training, see the [Polaris production page](polaris/README.md).

[Active runs](#active-runs) · [Status at a glance](#status-at-a-glance) ·
[Training charts](#all-production-trajectories--overlay-vs-tokens) ·
[Umbrella chronology](#umbrella-chronology-nov-dec-2026) ·
[Known issues](#known-issues)

**AGPT model generations.** **v1** denotes the previous 2B and 20B configs.
**v2** denotes the OLMo-3 tokenizer and 4,096-token configs. The 4B and 10B
v2 chains have production results. The 2B and 20B v2 configs are pending.
Historical records and run identifiers may use the earlier naming convention.

## Active Runs

> **Aurora PBS, 2026-12-19 15:36 UTC.** Continuation `9203243` was queued
> and fresh-init v2 umbrella `9203245` was held. These were the only
> `foremans` jobs listed.

Checkpoint metadata checked on 2026-12-19 confirms the 20B heads at
`step-13300` (512N lineage), `step-26800` (256N), and `step-5100` (from3000).
The 4B v2 and 10B v2 heads remain `step-83400` and `step-32400`. The 2B v1
256N and 512N stage-1 heads are `step-92859` and `step-46429`. Their stage-2
heads are `step-47492` and `step-23746`.

The 4B cooldown fork saved `step-66100` in the Dec 17 audit. The 20B-256
`step-26900` and 4B `step-83500` directories lacked `.metadata` in that audit.
See the [eval artifact table](../evals/README.md#aurora-eval-artifacts-checked-2026-12-17)
for evaluated checkpoints.

**Other clusters, 2026-12-19 15:39 UTC.** Polaris listed no `foremans`
jobs and retained 20B `step-6800` with checkpoint metadata. Sirius listed
the benchmark job `34887`. Sunspot listed LR-finder sweeps and benchmark
jobs. See the [Polaris track](./polaris/README.md) for its training and
validation history.

Final training metric lines from the Aurora `9176668` trainer consoles
(`logs/logs/multi-autoretry-9176668/`):

| Chain | Seat | Last console step | Train loss | Checkpoint head |
|---|---:|---:|---:|---:|
| 20B-512 fixedpos | 0 | 13,316 | 2.39315 | 13,300 |
| 20B-256 fixedpos | 1 | 26,900 | 2.36338 | 26,800 |
| 4B v2 | 3 | 83,500 | 2.42437 | 83,400 |
| 10B v2 | 4 | 32,533 | NaN | 32,400 |
| 20B from3000 | 5, attempt 2 | 5,196 | 2.50713 | 5,100 |

## Status at a glance

### Pre-training

<details>
<summary>Show pre-training checkpoint and trajectory table</summary>

One row per trajectory. **Persisted step** is the newest checkpoint dir with
`.metadata` on Aurora (audited 2026-12-03, [^head]; the 20B, 4B and 10B rows
re-read from disk 2026-12-17); **logged tip** and **Loss** are the last row of
the 2026-12-03 metrics re-export ([metrics/](metrics/README.md)), except where
a row says W&B (read 2026-12-17). `% target` = persisted step x GBS x seq len
over the 4.674T olmo-mix budget (stage-2: over its 2.39T budget,
[dispatch log](dispatch-log.md) 2026-08-16). The store's last `4b_v2_512` row
(step 43,522) is a W&B row with loss `0.000276` and `n_tokens_seen`
178,266,112 (~7 steps' worth, so a per-attempt counter from a relaunch, not the
chain total); it is an artifact. The 4B row now reads W&B instead.

| Trajectory | State | Persisted step | Logged tip | Loss | % target | Notes |
|------------|-------|---------------:|-----------:|-----:|---------:|-------|
| [**2B 256N**](agpt/2b/n256/README.md) async | **COMPLETE** ✅ | **92,859** | 92,859 | 2.652 | **100.0%** | Finished 2026-06-29 (umbrella 8558531). Chain done; stage-2 continues below. |
| [2B 512N](agpt/2b/n512/README.md) sync | **COMPLETE** | 46,429 | 46,429 | **2.687** | **100.0%** | Finished 2026-08-13 19:11 UTC (umbrella 8744247 t0). Full 4.674T budget. |
| [20B 256N](agpt/20b/n256/README.md) | **idle** (umbrella `9176668` walltime, 2026-12-14) | **26,800** | 26,899 | 2.364 (W&B, step 26,899) | 28.9% (1.349T) | GBS 6144 x 8192. |
| [20B 512N](agpt/20b/n512/README.md) | **idle** (umbrella `9176668` walltime, 2026-12-14) | **13,300** | 13,347 | 2.387 (W&B, step 13,314) | 28.6% (1.339T) | `fixedpos` fork, GBS 12288 x 8192, run on 256N since `9107532`. The 6144-rank save segfault (#115) is avoided by the 256N move, not by the fork ([guide](../guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md)). |
| [2B 512N `-REAL-fixedpos` fork](agpt/2b/n512/README.md) | **COMPLETE** (`9155162`, 2026-12-05 16:38 UTC) | **46,429** | 46,429 | 2.682 | n/a (fork; 4.674T at head) | Branched from step-39,900 after the `-REAL` NaN. |
| [2B 512N `from9200` fork](agpt/2b/n512/README.md) | **idle** | **38,300** | 38,363 | 2.693 | n/a (fork) | Constant-LR branch at LR 2.28e-5. |
| [agpt 4B, OLMo-3, 4K](agpt/4b/README.md) | **idle** (umbrella `9176668` walltime, 2026-12-14) | **83,400** | 83,500 | 2.422 (W&B, step 83,400) | 44.9% (2.099T) | GBS 6144 x 4096. `step-83500` is an empty cut-off save. Earlier empty `step-56152` quarantined (`checkpoints-quarantine-20261206`). |
| [agpt 4B cooldown fork](2026-12-06-seat2-replacement-options.md) | **reached target** (disk `step-66100`, 2026-12-10) | **66,100** | -- | -- | target `step-66100` (1.663T) | `agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100`; AdamW 1e-4 -> 0 linear over 56,101-66,100, 512N, GBS 6144, saves every 250. Paired with seat 3 (constant LR, same seed and data). |
| [agpt 10B, OLMo-3, 4K](agpt/10b/README.md) | **idle**; rolled back to `step-32400` | **32,400** | 32,555 | 2.436 (W&B, step 32,400) | 17.4% (0.815T) | GBS 6144 x 4096. Relaunch `sd109633` (Dec 13) logged NaN at every step 32,501-32,534; `step-32500`/`step-32534` set aside as `*.pre-rollback-20261214`. |
| [**80B**](agpt/80b/README.md) | **blocked** (high-dp NaN) | — | — | nan | — | 🔴 NaN at dp >~186, optimizer-independent, **not** an overflow; root cause unknown ([what we know](../guides/known-bugs/80b-nan-what-we-know.md)) |
| [2B 512N stage-2 dolmino](agpt/2b/n512/README.md) | **complete** (2026-09-30 audit) | **23,746** | 22,384 | 2.481 (step 22,384) | 100.0% of 2.39T (2.390T) | Seeded from 2B-512 `step-46429`. Tail eval `8880872` exit 0 ([journal](../journal.md) 2026-09-30). The store stops at 22,384; it lacks the last leg. |
| [2B 256N stage-2 dolmino](agpt/2b/n256/README.md) | **complete** per [journal](../journal.md) 2026-09-30; last leg umbrella `8870515` (09-29); disk now holds `step-47492` (metadata present, 2026-10-10), no doc records the leg that wrote it | **47,492** (December 17 metadata check) | 28,032 | 2.448 (step 41,385, [n256](agpt/2b/n256/README.md)) | n/a (2.079T at GBS 6144 x 8192; no budget recorded) | Seeded from 2B-256 `step-92859`. Head disk-verified 2026-09-29/30 ([dispatch log](dispatch-log.md) `8870515`); Eval `9224163` at step 47,492 exited 0. [Verified scores](../evals/aurora-rope-stage2-backfill.csv). The store stops at 28,032; it lacks the `8870515` leg. |

</details>

### Post-training stages (CPT / SFT / RL)

<details>
<summary>Show CPT, SFT, and RL results and historical notes</summary>

Continued-pretraining, supervised fine-tuning, and RL-GRPO runs that build ON
a pre-trained base. No `% target` (they don't consume the 4.67T budget); each
has its own token/step goal in the linked page.

> **Two 2B post-training lineages (2026-12-04).** **A** = MDS `global_step138650`, TRL SFT, Jun-Nov 2026 (B-series). **B** = MDS `global_step154391`, native Grain SFT, Sep 2026. On one GSM8K harness (2026-12-04), alpha65 scores 385/1,319 and B2 238/1,319 (`12486539` / `12486538`, p = 3e-17). Deliverables (lineage B): math **`agpt2b-stage4-metamath-alpha65`**; general instruct **stage-1 step 600** (IFEval 0.268 with the AGPT template, tied with `checkpoint-900` at 0.274, p = 0.85, `12486545`), with `checkpoint-900` as the fallback. Source: [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md#outcome). Side-by-side table: [POST-TRAINING-2B.md "Two post-training lineages"](POST-TRAINING-2B.md#two-post-training-lineages-read-first-2026-12-04).

| Stage | Model | Data / recipe | Status | Progress | Notes |
|-------|-------|---------------|--------|----------|-------|
| CPT | 2b-256n (plateaued) | [olmo x dolmino sweep](cpt/README.md) | **pilot complete** | step 5,960, loss **2.49** | Lower loss came with worse benchmarks (HellaSwag -7.4pp, ARC-Easy -10.4pp; eval `8647850`) |
| CPT | 2b-mds (`gs138650/step-0`) | 40% open-web-math / 60% FineWeb-Edu, `cpt_fineweb_edu_4n.sh` (`agpt_2b_mds_mix_owm_edu_6040`, Grain, `PPN=8 GBS=64 seq=8192`) | **complete** | step **190,734** / 190,734 (100B), final save `12485861` 2026-12-01 08:25 UTC | Locked MMLU vs parent: letters +1.74 pts, per-token answer text +0.16 pts (CI spans 0); five-task panel no gain ([2026-11-30 doc](../experiments/agpt/sunspot/2026-11-30-agpt-2b-mcq-sft.md#cpt-final-step-190734)). Mix departs from the July owm75/edu25 pick ([kind-shift note](sft/fineweb-edu-60-40-kind-shift.md)) |
| SFT (A) | [2b-mds](sft/agpt/2b-mds/tulu_math_uc_mix/README.md) | tulu_math_uc_mix (metamathqa-swap, ~4.5B tok) | **complete** | 729 steps, loss **0.77** | `checkpoint-729-hf`; input to sum_digits GRPO. IFEval 0.1645 -> 0.2440 |
| SFT (A) | [2b-mds](sft/agpt/2b-mds/tulu_math_uc_mix_full/README.md) | tulu_math_uc_mix_full (full OpenMathInstruct-2, ~54B tok) | **complete**; ckpt-900 picked (8672 forgot) | IFEval 0.253 at ckpt-900 (July); 0.2551 raw / 0.2736 AGPT template on 2026-12-04 (`12486545`) | General-instruct **fallback** (ties step 600, p = 0.85). `checkpoint-900-hf` exists (re-exported 2026-11-04, weights SHA `001cccc6...`, reproduced by `12486542`; [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)) |
| SFT (A) | 2b-mds **B2** | ckpt-900 -> `gsm8k-r1cot` 93 steps | **complete** | GSM8K-CoT **0.205** (200 items, July harness), format 0.985; full set **238/1,319 = 18.04%** on the lineage-B harness (`12486538`) | Best lineage-A math model; not a deliverable (alpha65 385/1,319, p = 3e-17; [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)). A 0.165 re-score has no job ID ([POST-TRAINING-2B.md](POST-TRAINING-2B.md) 2026-11-12 note) |
| SFT (A) | 2b-mds B2v2 | [ckpt-900 -> gsm8k-r1cot 3/6ep](sft/README.md) | **complete, worse** | 0.09 / 0.105 vs B2 0.205 | Train `12482423`/`12482485`, eval `12482572`/`73`; more narrow epochs hurt |
| SFT (A) | 2b-mds distill mix | 50% OpenThoughts-114k-decontam + 50% **OpenR1-Math-220k**-decontam (`rl/datasets_sft.py` L1262-1294), `_pretokenize_distill_cot_mix_1n.sh` | **pretokenized, never trained** (`12483443`) | 91,481 rows -> 36,934 packed @8192 (3.4G) | Earlier docs said "+ gsm8k-r1cot": wrong. Default base `checkpoint-900-hf` exists (re-exported 2026-11-04) |
| SFT (B) | MDS `154391` broad stage-1 | tulu/OpenMath/UltraChat 65/15/20, Grain, 900 steps (`12478590`) | **complete** | step 600 picked: GSM8K 52/200 (no envelope); IFEval 0.2311 raw / **0.2680** AGPT template (`12486545`) | **2B general-instruct deliverable** (2026-12-04, [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)); [journal 2026-09-24](../journal.md) |
| SFT (B) | stage-2 (B2 recipe) | step 600 -> `gsm8k-r1cot` 93 steps (`12478614`) | **complete** | 43/200 (21.5%), format 98.5%; full 269/1,319 | Reproduces B2 within 2 items on the same 200 problems ([stage-4 doc](../experiments/2026-09-26-agpt2b-stage4-metamath.md#starting-point)) |
| SFT (B) | stage-3 STaR | 4,294 self-sampled traces, 100 steps (`12478715`) | **rejected** | 37/200 vs 43/200 | [stage-3 doc](../experiments/2026-09-25-mds154391-stage3-star.md) |
| SFT (B) | **`agpt2b-stage4-metamath-alpha65`** | MetaMath GSM distill (`12478743`) + interpolation alpha 0.65 with stage-1 step 600 | **accepted** | GSM8K **385/1,319 = 29.19%** (reproduced exactly by `12486539`); broad sanity 8/8 bounded; IFEval 0.198 raw / 0.203 AGPT template (`12486545`) | **2B math deliverable** (2026-12-04, [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)); [stage-4 doc](../experiments/2026-09-26-agpt2b-stage4-metamath.md) |
| SFT | [2b-v2-256n](sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) | tulu_math_uc_mix | **blocked** | -- | v2-base oneCCL scale crash at 32N (`12470254/258/262`); never retried at 8N |
| RL (A) | B2 ckpt-93 | `rl_grpo_b2_2n.sh`: GRPO, `gs=8 lr=5e-6`, 100 steps, Monarch + TorchStore + XPU vLLM | **failed at preflight** (`12483252`) | Sunspot stdout reports missing `checkpoint-93-hf` | Earlier gated GRPO on B2: 0.205 -> 0.215 (noise) |
| RL | Monarch two-host stack | [monarch.md](rl/monarch.md) | **Sunspot validated**; **Aurora two-host smoke passed** | Sunspot `12478711`/`12479177`; Aurora `9089138`, `9092336` (3 steps, exit 0) | Aurora formal `prod` gate still open: explicit Gloo, rollout artifacts, queue not recorded ([monarch.md](rl/monarch.md) 2026-12-04 note) |
| RL (A) | 2b-mds-sft-729 | [sum_digits arithmetic (GRPO)](rl/grpo/aurora2b/sft_arithmetic/README.md) | **complete** | 1000 steps, acc **0.76** (last-10 raw mean) | The "~0.4 -> ~0.9" in the run README is the EWMA curve, same run (W&B `7ktk55uz`) |
> Full SFT index: [production/sft/README.md](sft/README.md) · GRPO index:
> [production/rl/grpo/README.md](rl/grpo/README.md) · CPT: [production/cpt/README.md](cpt/README.md).

[^head]: Chain positions audited on disk 2026-12-03 (checkpoint dirs and
    `.metadata` on Aurora): 20B-256 `step-24300`, 20B-512 `step-12000`,
    2B-512-REAL-fixedpos `step-45900`, fork `from9200` is at `step-38300` on
    disk but its logged tip is 38,363, 4B `step-43500` (`step-43522` empty,
    quarantined), 10B `step-27100` (`step-27173` empty, quarantined). The
    stage-2 heads were not re-audited 2026-12-03; they are the 2026-09-29/30
    disk audit (512N `step-23746`, 256N `step-41300`; a 2026-12-06 look at the 256N dir shows `step-47492` with metadata and full shards, written 2026-10-10, with no doc naming the leg that produced it -- the 256N stage-2 head is at least 47,492), [2B page](agpt/2b/README.md),
    [dispatch log](dispatch-log.md) `8870515`) and nothing has run on them
    since. The metrics store's stage-2 tips (22,384 / 28,032) predate those
    legs. The
    metrics store was re-exported 2026-12-03 14:51 UTC (16 chains, 331,509
    rows). Earlier exports: 2026-08-17 (store stopped at 10,380/9,694),
    2026-11-17 04:11 UTC (14 chains).
    The [dispatch log](dispatch-log.md) records higher *logged* steps for the
    20B chains (`8764675`: 20B-512 to 10,699, 20B-256 to 11,800) -- logged is
    not persisted, checkpoints save on an interval, and the log's own reading
    rules say to take the resumable head from disk. Losses are the tips of the
    committed [metrics store](metrics/README.md) (as exported 2026-12-03), whose
    tips for the live chains are 24,393 / 12,075 / 38,363 / 45,953.
    Seat-to-chain attribution for `8773440` is by node count plus the seat's
    reported loss: its two 2B-512 seats logged 0 and 504 steps, and the 504
    seat's 2.74535 matches the constlr tip. Its 2B-256 seat (+782 steps,
    2.56449 -> 2.54807) is **not** attributed to a row here -- the canonical
    2B-256 chain finished at 4.674T and loss 2.652, so that seat is something
    else. Per-seat detail: [dispatch log](dispatch-log.md).

<details>
<summary><strong>Queue starvation</strong> -- the recurring blocker; now <code>8784460</code> at 101h+ eligible (details)</summary>

> **Current instance (2026-08-30).** `8784460`, the 2,098-node umbrella that
> owns every chain above, has been `Q` since 2026-08-26 13:22 UTC with 101h+
> eligible time and `score_boost = 0`. Ruled out locally: reservations total
> 134 nodes, `AuroraGPT` has +1.27M node-hours, `large` allows `max_queued=10`
> against our 2, 2,098 is inside the queue's 2000-10624 range, `Hold_Types=n`,
> and the `depend` is our own chain successor. A *larger* job (`8791192`,
> 2,304 nodes, another project) with the same zero boost and 22 minutes
> eligible started ahead of it on 08-29. Ticket drafted, **not sent**:
> [`ops/alcf-ticket-8784460-not-scheduling-20260830.md`](../ops/alcf-ticket-8784460-not-scheduling-20260830.md).
>
> **Earlier instance (June 2026).** Both 512N chains sat ~20 days in `small`
> on pure node contention, not a hold or bad request -- and re-submitting
> would have *reset* their accrued priority. That lesson applies again here:
> re-`qsub` is what cost this pair its score boost.
> Full diagnosis + data: [queue-wait-analysis.md](queue-wait-analysis.md).

</details>

<details>
<summary><strong>80B: the 2026-07-06 SophiaG-NaN analysis</strong> — SUPERSEDED by the dp-wall finding (kept for the LR-finder data)</summary>

> [!WARNING]
> This block predates the current reading. The 80B blocker is now understood as
> an **optimizer-independent NaN at `dp > ~186`**, not a SophiaG Hessian bug and
> **not an overflow**; its root cause is unknown
> ([80b-nan-what-we-know.md](../guides/known-bugs/80b-nan-what-we-know.md)) --
> see the `80B` row in the glance table. (Corrected 2026-12-04: this note used
> to call it a "grad-path overflow".) The "TEAM DECISION OPEN:
> SophiaG vs mano" below is therefore answered differently than it poses: the
> choice of optimizer is not what unblocks 80B. The LR-finder numbers and the
> job history remain accurate.

> The 512N head (8574385) finally placed and ran a full 12h window (2026-07-03),
> but **diverged to NaN at step 14** (SophiaG LR=1e-6, warmup=4650, constant):
> grad_norm -> inf while loss was flat (LR ~3e-9 mid-warmup), then NaN for the
> rest of 12h (~6,100 node-h wasted). A **long warmup (already 4650) and
> grad-clip (already max_norm=1.0) do NOT fix it** -- the overflow is inside
> SophiaG's Hessian term at dim=9216, not the update magnitude. This matches the
> [80B convergence run](../experiments/agpt/sunspot/2026-06-30-80b-convergence-gbs6144.md)
> (all 3 optimizers NaN at constant finder LRs). **Next: mano @ LR=1e-6** (below
> its step-5-death 3e-6), being **probed at 32N/GBS=6144 first** (job 8647404)
> before any 512N relaunch. Full analysis:
> [20260703-80b-512n-sophiag-nan.md](../experiments/agpt/aurora/20260703-80b-512n-sophiag-nan.md).
> (Earlier: the 2048N bracket SIGSEGV'd in set_determinism at 24,864 ranks --
> the init-crash ceiling; 1024N untested.) The old AdamW step-2 NaN was a
> production-batch LR problem (LR-finder: AdamW NaN-cliff at GBS=6144; mano ~3e-6
> / sophiag ~1e-6 clean). TEAM DECISION OPEN: SophiaG vs mano. Full plan +
> launch log:
> [20260628-80b-sophiag-constant-lr-512-1024-2048.md](../experiments/agpt/aurora/20260628-80b-sophiag-constant-lr-512-1024-2048.md);
> LR-finder: [lr-finder/agpt/80b](../experiments/lr-finder/agpt/80b/README.md).

</details>

</details>

## All production trajectories — overlay vs tokens

All canonical chains overlaid on shared axes (Loss / TPS-per-GPU / MFU)
against tokens consumed (loss y-axis cropped to the post-warmup band).
Direct cross-GBS comparison. The combined and per-model overlays were rebuilt
on 2026-12-17 from W&B and the MDS training CSV. The separate
[offline metrics export](metrics/README.md) is dated 2026-12-03.
The W&B stage-2 2B traces end at steps 22,384 (512N) and 28,032 (256N),
before the checkpoint heads. Fresh W&B renders matched the committed dashboard endpoints
for 20B-256 (26,899), 20B-512 (13,347), 4B (83,500), and 10B (32,500).
The [checkpoint and console table](#active-runs) records the on-disk heads
and observed trainer-console endpoints.

![All-production training overlay](figures/all_production_training.svg)

Companion eval-side chart (HellaSwag / ARC / Winogrande vs tokens):
[`../evals/figures/all_production_evals.svg`](../evals/figures/all_production_evals.svg).
Per-model overlays: [2B](agpt/2b/README.md) · [20B](agpt/20b/README.md).
Reproduce: `python3 -m torchtitan.experiments.ezpz.utils.plot_production_combined`.

<details>
<summary>Sources, refresh commands, and post-training notes</summary>

> **Living document** — updated as jobs complete and new runs are submitted.
> Run `scripts/refresh_all.sh` to regenerate the tables/charts below from
> disk + W&B.
>
> Last updated: 2026-12-17 (refresh_all from Aurora disk + W&B: 20B-512 `step-13300`, 20B-256 `step-26800`, 4B `step-83400`, 10B rolled back to `step-32400` after NaN relaunch, 4B cooldown fork at its `step-66100` target; umbrella `9176668` ended at walltime 2026-12-14; earlier: 2026-12-06 token-count backport clones on Aurora; continuation `9176668` on `umbrella-20261207.pbs`; PR #130; quota 2119403388101 / 2147483648000; seat 2 -> 4B cooldown fork, umbrella `9176336`; umbrella `9155162` outcome; earlier: 2026-12-04 consistency pass: umbrella chronology, stage-2 heads, 80B wording, Known Issues #3). Heads/losses below are from the 2026-12-03 metrics re-export plus on-disk checkpoint inspection that day; the `2026-11-19` per-chain job table further down is kept as history.

> **The per-step metrics behind these tables and charts are stored locally:**
> [**production/metrics/**](metrics/README.md). Committed summaries (all
> `.o`-recovered rows plus a ~2,000-point backbone per chain) read offline with
> no W&B credentials; the full-fidelity store lives on flare outside git.
> Regenerated 2026-12-03 (`exported_at` 2026-12-03T14:51Z): 16 chains, 16,857
rows for 20B-256 (tip 24,393), 11,410 for 20B-512 (tip 12,075). Regenerate with
`utils/export_ground_truth.py` **on Aurora** -- the `.o`-log fallbacks exist
only there.

> **Post-training (SFT + RL) for the 2B model has its own status page:**
> [**POST-TRAINING-2B.md**](POST-TRAINING-2B.md). This page covers
> *pre-training* trajectories. Headline from that page: accuracy lives in SFT
> **structure** (two-stage 0.205 GSM8K-CoT vs 0.02-0.065 for every single-stage
> rebuild); GRPO perfects format but moved accuracy only 0.205 -> 0.215 (noise).

</details>

<details>
<summary>December 3–12 status notes and smoke results</summary>

> [!IMPORTANT]
> **Historical status (2026-12-12, verified on Aurora that day):** umbrella `9176336` (`umbrella-20261206.pbs`, 2346N, `large`) ran 2026-12-10 00:30 -> 2026-12-11 00:30 UTC and hit walltime (`Exit_status=-29`, `resources_used.walltime=24:00:27`; started 2026-12-10 00:30, ctime 2026-12-06 18:23, `qstat -f`). Seats: 20B-512 `step-12900`, 20B-256 `step-25800`, 4B cooldown fork `step-66100` (**complete**, `Training completed` rc 0 at 2026-12-10 14:02 UTC), 4B `step-70000` (`step-70100` empty, no `.metadata`), 10B `step-32500`, from3000 fork `step-4700` (all `.metadata` present, checked on disk 2026-12-12). Seat 4 (10B) logged one NaN `grad_norm` at 2026-12-10 01:47:36 UTC step 32554 (`grad_absmax_local=0`, `n_layers_nonfinite=291`; optimizer step skipped); the seat kept stepping to 32555 at 2026-12-10 19:47:39 UTC (loss 0.00034) and the log shows an XCCL/`libccl` stall with pending-request backtraces afterwards; no further steps logged and no new checkpoint after `step-32500`. Seats 1 and 5 restarted on the idle watchdog (seat 1: three retries, `rc=124`; seat 5: two retries, `rc=124`) and kept training; seat 0 ran a single attempt to walltime. `9176668` (`umbrella-20261207.pbs`, 20B seats on the token-count backport clones) is still `Q` on `large` (`Not Running: Not enough free nodes available`, qstat estimate read 2026-12-12 was 22:21 UTC, a point-in-time estimate, not a commitment). Write-up: [2026-12-12-umbrella-9176336.md](2026-12-12-umbrella-9176336.md).
>
> **Historical status (2026-12-06):** umbrella `9155162` ran 2026-12-05 12:10 -> 12-06 12:13 UTC to walltime. Heads: 20B-512 `step-12300`, 20B-256 `step-25200`, 2B fork `step-46429` (**complete**, exited 0), 4B `step-56100`, 10B `step-32500`, 20B fork `step-4300`. Seats 0, 4 and 5 died mid-run; all three 20B seats logged one ~1000x loss step and recovered ([spike analysis](2026-12-06-20b-loss-spikes.md): two allocation-wide stalls at 02:10 and 07:46 UTC, ~1000x grad_norm with normal max loss, so most likely a bad token-count all-reduce; not data or restart). Empty `step-25300` (20B-256) and `step-56152` (4B) moved to `outputs/checkpoints-quarantine-20261206/`. Relaunch `9176081`/`9176087` was replaced at 18:23 UTC by **`9176336`** (`Q`, `large`) and continuation **`9176337`** (`H`, `afterany:9176336`), running `umbrella-20261206.pbs` (not merged; on `ezpz-followups-20261204`). At 22:0x UTC the continuation was replaced again: **`9176668`** (`H`, `afterany:9176336`, umbrella-20261207.pbs) runs the three 20B seats on the token-count backport clones (`8a0369541` on seats 0/5, `a930ae5b2` on seat 1) so the 20B loss-spike all-reduce diagnostic reaches production without waiting for a full re-pin; `9176337` was `qdel`'ed. `9176336` is untouched and still runs `umbrella-20261206.pbs`, so the first 24 h after start still has the uninstrumented 20B seats. seat 2 now runs a 4B v2 WSD cooldown fork from `step-56100` (AdamW 1e-4 -> 0 over 10,000 steps, to `step-66100`) into `agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100` ([seat 2 replacement](2026-12-06-seat2-replacement-options.md)). Write-up: [2026-12-06-umbrella-9155162.md](2026-12-06-umbrella-9155162.md).
> 20B forks (`from3000`, 20B-512 `fixedpos`, 20B-256 `fixedpos`) against parents and siblings at matched tokens: [2026-12-06-20b-forks-status.md](2026-12-06-20b-forks-status.md). 20B-512 `fixedpos` beats its parent (validator loss 2.4651 vs 2.5029 at 10,900) but trails 20B-256 by 0.023-0.030. `from3000` is level with its parent at step 4,000. Its step-3001 loss of 6.03 was a complex -> cos_sin RoPE switch, the same event as the parent's step-4,410 spike it was forked to avoid.
> Seat 2 replacement: done 2026-12-06 ([2026-12-06-seat2-replacement-options.md](2026-12-06-seat2-replacement-options.md)): seat 2 is the 4B v2 WSD cooldown fork. AuroraGPT `/lus/flare` quota now `2119403388101 / 2147483648000` (~1.93P of 2.00P soft, ~98.7% full; free ~32.7T; [journal](../journal.md) 2026-12-06).

> [!IMPORTANT]
> **2026-12-03 status, verified against logs and `qstat` that day:**
> - `ezpz` merged upstream sync PRs #125 (`71be5f9f4`) and #126 (`39474cff7`) on 2026-12-03.
> - Umbrella `9146603` (2346N, `large`, 24h) finished at walltime. Latest valid steps: 20B-512 `12000`, 20B-256 `24300`, 2B `45900`, 20B step-3000 fork `4000`, 4B `43500`, 10B `27100`. Losses were in the 2.38-2.68 band. The 4B seat died repeatedly on CXI/`cxi0` I/O errors (`OFI poll failed` / rank aborts), not a training divergence; its last valid checkpoint is `step-43500`.
> - Two cut-off checkpoint dirs were quarantined, not resumed: 4B `step-43522` and 10B `step-27173` (both empty, no `.metadata`).
> - Umbrella relaunch `9155162` (2346N, `large`) was queued behind the `large` queue; resume position is taken from each checkpoint's stored `consumed_samples`, not the stale `RESUME_SAMPLES_*` constants.
> - Code the production seats depend on lands in `ezpz` with PR #127: the umbrella scripts `submit/aurora/umbrella-20261120.pbs` / `umbrella-20261130.pbs` (PR #119, merge `0d0ad90f74`) and the replica-aware DCP load `replica_aware_load.py` (PR #118, merge `924b3b80f7`; #114). The 4B/10B seats run that load as the backport pin `e106d3aac` ([dcp-load-stall guide](../guides/known-bugs/dcp-load-stall-6144-ranks.md)).
> - Smoke at the merged tree `b830fc453`/`09c1caea0`: **Sunspot** 2N matrix `12486354` all six rows `VERDICT: ok`, `max_abs_diff=0`, resume bit-exact; 8N 20B `12486357` also `VERDICT: ok` (exit 0). **Polaris** `7911685` (2B, `debug` queue) `VERDICT: ok`, resume bit-exact. Polaris CP2 `7911714` and MoE-EP `7911715` finished 2026-12-04 with `VERDICT: ok`, resume bit-exact (`max_abs_diff=0`). **Aurora** `9155212`: 2B ok, TP2/MoE-EP exited `rc=137` after training completed (resume comparison still bit-exact). **Aurora** `9155226`: 4B resume leg crashed in torch.compile (`OSError: [Errno 9] Bad file descriptor`, rank killed), 10B resume is **not bit-exact** (`max_abs_diff=0.21546`, `RESUME_MISMATCH`) though losses are close (`10.33390` vs `10.54936`); CP2 ok. Treat the 4B/10B rows as unproven on Aurora, not as passing. Polaris TP2 `7911713` (`debug-scaling`) finished `VERDICT: ok` (`max_abs_diff=0`); Polaris 4B `7911951` and the 10B row remain queued/blocked (`preemptable` capacity; `debug-scaling` admits one queued job per user) ([journal](../journal.md) 2026-12-03). Sirius remained unreachable from Aurora, Sunspot, and mbph. (Update 2026-12-17: `7911951` ran and finished Exit 0 on Dec 6 with `VERDICT: ok`, `RESUME_OK 7/7`, `max_abs_diff=0`; Sirius is reachable again.)
> - The metrics store was re-exported 2026-12-03T14:51Z (`manifest.json` `exported_at`): 16 chains, 331,509 rows. The tables and rosters below were re-derived from that export and Aurora checkpoint heads on 2026-12-03. The charts were regenerated the same day by `refresh_all.sh` on Aurora (2026-12-03 ~15:11 UTC): all `production_*`, `tokens_vs_time_*`, `training_diagnostics_*` and `all_production_training.*` figures now reflect the re-exported store. Four plotters had no local source and were left at their committed figures: SFT/MDS loss curves, 20B eval overview, and GRPO ceiling (they need cluster-side data).

</details>

## Umbrella `9146603` (2026-12-01 -> 2026-12-03, 2346N, 24h, walltime)

<details>
<summary>Show seat outcomes, checkpoint heads, and reload details</summary>

Six seats, all `-r y` with tolerate_node_failures=all. Every trainer was resumed from the
last checkpoint dir containing `.metadata`, never from a partially-written one
(`step-43522` / `step-27173`, which lacked `.metadata`, were quarantined at
`outputs/checkpoints-quarantine-20261203/`).

| Seat | Chain | End state | Head (`.metadata` on disk) | Loss at head |
|---|---|---|---|---|
| 0 | 20B `n512-gbs12288-constlr-from9000-fixedpos` | walltime | `step-12000` | 2.418 (step 12,075) |
| 1 | 20B `n256-gbs6144-fixedpos` | walltime | `step-24300` | 2.388 (step 24,393) |
| 2 | 2B `REAL-fixedpos` | walltime | `step-45900` | 2.683 (step 45,953) |
| 3 | 4B v2 512N | seat died (CXI/OFI `cxi0` I/O errors, rank 6132 aborted; retries 2-4 crashed in `torch.compile`/DCP load) | `step-43500` | 2.496 (step 43,500, per W&B; `step-43522` is an empty quarantined dir) |
| 4 | 10B v2 512N | walltime | `step-27100` | 2.455 (step 27,173) |
| 5 | 20B `from3000` fork | walltime | `step-4000` | not recorded |

Resume points (heads left by [`9144388`](2026-12-01-umbrella-9144388.md#state-at-the-end)):
20B-512 `step-11600`, 20B-256 `step-23200`, 2B `step-43300`, 4B `step-41100`,
10B `step-18200`, fork `step-3600`. Script `submit/aurora/umbrella-20261130.pbs`;
pins `dc6c150` (seats 0, 5), `151f305` (1, 2), `e106d3aac` (3, 4).
Seat 5 head from [journal](../journal.md) 2026-12-03; its loss is not in the
metrics store.

The 4B seat's deaths were node/interconnect failures, not numerics. Its first
attempt trained 41,101 -> 43,522 (saved `step-43500`); the 3 relaunches never
got past startup. The 2B/4B/10B losses above are the last W&B-logged steps, not
necessarily the checkpoint head.

Relaunch as umbrella `9155162` (2346N, `large`) was submitted 2026-12-03T05:25Z
and was queued behind the `large` queue on 2026-12-03 at ~14:00 UTC.
It later ran to walltime on Dec 6. Resume order per seat is from each dir's `.metadata`, not the
stale `RESUME_SAMPLES_*` constants in the pbs script.

</details>

## Umbrella chronology (Nov-Dec 2026)

<details>
<summary>Show the Nov–Dec dispatch table</summary>

All 2346N on `large` (`9144388` on `prod`), 24h requested, six seats from
`9107532` on. Heads are the newest `step-*` with `.metadata` at the end of
each job.

| Job | Dates (UTC) | Script | End | 20B-512 | 20B-256 | 2B `-REAL-fixedpos` | 4B v2 | 10B v2 | 20B fork | Write-up |
|---|---|---|---|---|---|---|---|---|---|---|
| `9094039` | 11-16 18:12 -> 11-17 18:15 | `umbrella-20261116.pbs` | walltime (`-29`) | `step-10800` (512N; save segfault) | `step-22700` | `step-42200` | `step-20700` | `step-4900` (stopped) | -- | [9094039](2026-11-16-umbrella-9094039.md) |
| per-chain `9091877`/`88`, `9092662`, `9093715`, `9101108` | 11-18/19 | per-chain | see table below | `step-10800` | `step-22800` (NaN, later quarantined) | `step-42800` (`9101108`; inferred: `9107532` resumed from it) | `step-20700` | `step-4900` | -- | below |
| `9107532` | 11-22 -> 11-23 15:13 | `umbrella-20261120.pbs` | walltime | `step-11400` (256N) | `step-22800` NaN seat stopped | `step-43000` (NaN at 43071, stopped) | `step-34500` | `step-14100` | `step-3400` | [9107532](2026-11-22-umbrella-9107532.md) |
| `9143762` | 11-30 14:14 -> 16:58 | `umbrella-20261130.pbs` | `-14` (node down), 2h42m | `step-11400` | `step-22800` (finite) | `step-43300` | `step-35600` | `step-14800` | `step-3400` | [9143762](2026-11-30-umbrella-9143762.md) |
| `9144388` | 11-30 19:52 -> 12-01 05:06 | same | `-14` (node power), 9h12m | `step-11600` | `step-23200` | `step-43300` (NaN-stopped) | `step-41100` | `step-18200` | `step-3600` | [9144388](2026-12-01-umbrella-9144388.md) |
| `9146603` | 12-01 -> 12-03 | same, `-r y -W tolerate_node_failures=all` | walltime | `step-12000` | `step-24300` | `step-45900` | `step-43500` (CXI errors) | `step-27100` | `step-4000` | section above; [journal](../journal.md) 2026-12-03 |
| `9155162` | 12-05 12:10 -> 12-06 12:13 | same, `-r y -W tolerate_node_failures=all` | walltime (`-29`); seats 0, 4, 5 died mid-run | `step-12300` | `step-25200` | `step-46429` (**complete**) | `step-56100` | `step-32500` | `step-4300` | [9155162](2026-12-06-umbrella-9155162.md) |
| `9176081` | queued 12-06 16:19, deleted 18:23 | same | `qdel` before start (replaced by `9176336`) | -- | -- | -- | -- | -- | -- | [9155162](2026-12-06-umbrella-9155162.md#relaunch) |
| `9176087` | held on `9176081`, deleted 18:23 | same | `qdel` before start (replaced by `9176337`) | -- | -- | -- | -- | -- | -- | same |
| `9176336` | 12-10 00:30 -> 12-11 00:30 | `umbrella-20261206.pbs`, same arguments | walltime (`-29`, `24:00:27`) | `step-12900` | `step-25800` | n/a (seat 2 = 4B cooldown fork `step-66100`, **complete** rc 0 2026-12-10 14:02) | `step-70000` | `step-32500` | `step-4700` | [9176336](2026-12-12-umbrella-9176336.md) |
| `9176337` | held, `afterany:9176336` | deleted 2026-12-06 ~22:05 | `qdel` before start (replaced by `9176668`) | -- | -- | -- | -- | -- | -- | same |
| `9176668` | queued 12-06; ended at walltime 2026-12-14 | `umbrella-20261207.pbs` | walltime; 20B seats on token-count backport (`8a0369541` seats 0/5, `a930ae5b2` seat 1) | `step-13300` | `step-26800` | n/a (fork complete in `9155162`) | `step-83400` | `step-32400` (rolled back; relaunch logged NaN 32,501-32,534) | `step-5100` | [2026-12-06-umbrella-9155162.md](2026-12-06-umbrella-9155162.md), [token-count backport](../journal.md) 2026-12-06; heads from the 2026-12-17 disk read above |

Per-chain job results: table below. Seat details and pins: each write-up.
The 20B-512 seat runs on 256N from `9107532` on; that, not the `fixedpos` fork,
is what lets it save ([save-segfault guide](../guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md)).

</details>

## Prior — per-chain jobs after umbrella `9094039` (2026-11-19)

<details>
<summary>Show per-chain jobs and reload diagnostics</summary>

Umbrella `9094039` hit its 24h walltime on 2026-11-17 18:15 UTC. The per-chain
512N/256N continuations started 2026-11-18 20:10-20:37 UTC; three ran to the
12h walltime, the 10B ended after 3h32m, and the 2B was still queued (as of 2026-11-19). They moved
the chains very little:

| Chain | Job | Exit | Head (`.metadata`) | What happened |
|---|---|---|---|---|
| 20B 256N | `9092662` | walltime (`-29`) | `step-22800` | trained; attempt 1 stopped by the idle watchdog after step 22723 (`rc=124`); attempt 2 reached 22863 and saved `step-22800` |
| 20B 512N | `9093715` | walltime (`-29`) | `step-10800` | 5 attempts, each `signal 11` in `dcp_save` writing `step-10810` |
| 4B v2 512N | `9091877` | walltime (`-29`) | `step-20700` | 10 attempts, no training step logged: all stalled loading `step-20700`; 6 hit the idle watchdog (`rc=124`, ~5000 s), 3 ended `rc=143` (~2600 s), the 10th was cut by walltime |
| 10B v2 512N | `9091888` | `-14` after 3h32m | `step-4900` | 5 attempts, no training step: hung loading `step-4900` (`rc=124`/`127`/`143`) |
| 2B 512N fork | `9101108` | queued (as of 11-19) | `step-42200` | `-REAL-fixedpos` chain; validator off. Later ran: resumed `step-42200`, trained to ~42.8k ([journal](../journal.md) 2026-11-19); `9107532` resumed this chain from `step-42800` |

The 4B and 10B reload stall now reproduces with the chain running alone, so
it is not only contention between concurrent 6144-rank loads. Logs:
`torchtitan-ezpz/logs/multi-autoretry-<job>/`.

### Umbrella `9094039` (2026-11-16, 2346N, 24h)

Started 2026-11-16 18:12 UTC with five seats. As of 2026-11-17 03:40 UTC:
20B-256 at `step-22000`, 2B const-LR fork at `step-40700`, 4B at `step-11700`.
The 20B-512 trains but its `step-10900` save segfaults ~40 min in every time
(head stays `step-10800`); it is left looping. The 10B was stopped after three
checkpoint reloads hit the 60-min idle watchdog. See the
[umbrella write-up](2026-11-16-umbrella-9094039.md).

> [!IMPORTANT]
> **Historical dispatch snapshot — 2026-09-21.** Umbrella `8828612` used its full 12-hour
> allocation on 2,098 nodes and finished at walltime (`Exit_status=-29`) on
> 2026-09-20. Its verified 20B-256 seat advanced from step 15,201 through
> 16,035. Continuation `8834528` is queued for the next allocation; it has not
> started and has no trainer logs yet.
>
> Latest verified dispatch evidence: `8828612` ran from 2026-09-19 22:48 UTC
> for 12:00:23. The scheduler's finished state records termination, while the
> trainer log independently establishes the 20B-256 progress above.
>
> **What happened to the 08-26 stall.** The `8784460` scheduling problem this
> callout used to describe resolved itself: a later submission (`8828611`)
> scheduled normally once the machine drained. The chain did sit idle a long
> time -- no checkpoint advanced between 2026-09-13 and 2026-09-17, 93 hours,
> because a 2,098-node request cannot place on a full machine (9,976 nodes
> job-exclusive at the low point). That is capacity, not a queue defect, and
> the drafted ALCF ticket was never sent.
>
> The tables below describe each chain's last *persisted* state and are
> **behind the live numbers above**. A "Trend" cell describing an advance
> refers to the job that made it.

</details>

## Previous — 2026-11-11 per-seat jobs

<details>
<summary>Show the Nov. 11 seat table</summary>

They ran 2026-11-14..15 after the outage: `9076330` (20B-512) died four times
in the `step-10900` save; `9076346` (20B-256) went 21101 -> 21750 (`step-21700`); `9076358`
(4B) went 2601 -> 8989 (`step-8900`); `9076371` (10B, 512N) went 1 -> 5000
(`step-4900`). See [journal 2026-11-15](../journal.md).

2088N umbrella `9053470` ran 4h26m, then PBS killed it when one 10B node hit a
GPU fatal error. Saved: 20B-256 `step-21100`, 4B `step-2600`; 20B-512 still at
`step-10800`; 10B at 768N never trained (step-1 loss 17788+). Resubmitted as
one PBS job per seat: `9076330` (20B-512), `9076346` (20B-256), `9076358` (4B),
`9076371` (10B, now 512N). See the
[umbrella post-mortem and resubmission](2026-11-11-umbrella-2088n.md).

Before that, umbrella `8938159` (Oct 18-19) took the 20B-256 to `step-20900` and
sent the 20B-512 NaN from step 11,101. Both 20B chains now resume from
`-fixedpos` forks that restore the BlendCorpus data position (PR #66,
[resume-position analysis](../guides/blendcorpus-resume-position.md)); the
20B-512's head moved back to `step-10800` as a result. Per-chain detail:
[20B 512N](agpt/20b/n512/README.md), [20B 256N](agpt/20b/n256/README.md).

</details>

## Restart gate — 2026-10-29

<details>
<summary>Show the Oct. 29 restart-gate record</summary>

Monday umbrella `8951415` failed before training. The corrected two-seat 20B
restart is blocked by terminal canary failures: **8984401** exposed the reduced
smoke horizon; **8984481** segfaulted at native XPU communicator initialization
before testing the corrected horizon. A narrow communication control is next. Canonical checkpoint heads remain 11100 (larger-batch lineage)
and 20900 (smaller batch); the planned larger-batch seed is the previously
selected rollback 10800. Superseded: umbrella `9053470` (2026-11-09), the
per-seat jobs (2026-11-14) and umbrella `9094039` (2026-11-16) ran after it. See the [verified incident, frozen inputs and acceptance gates](2026-10-29-20b-restart.md).

</details>

## Archived queue and checkpoint snapshots

### Historical Aurora queue snapshots

<details>
<summary>Show earlier queue, eval, and failover notes</summary>

> **2026-12-12.** Umbrella `9176336` (`umbrella-20261206.pbs`, not merged; on `ezpz-followups-20261204`) ran 2026-12-10 00:30 -> 2026-12-11 00:30 UTC to walltime (`Exit_status=-29`); the 4B cooldown fork finished at `step-66100` (rc 0), seats 1 and 5 restarted on the idle watchdog and kept going (seat 0 ran a single attempt), seat 4 (10B) stopped logging after one skipped NaN-grad step at 32,554. `9176668` (`umbrella-20261207.pbs`) is `Q` on `large` (`Not Running: Not enough free nodes available`, qstat estimate read 2026-12-12 was 22:21 UTC, not a commitment); it runs the three 20B seats on the token-count backport clones (`8a0369541` seats 0/5, `a930ae5b2` seat 1) and resumes the rest from their last persisted `step-*` dirs via `consumed_samples`; seat 2 is the 4B v2 cooldown fork from `step-56100`, now finished, so `9176668` will find `step-66100` on disk ([seat 2 replacement](2026-12-06-seat2-replacement-options.md)). `9176337` was `qdel`'ed 2026-12-06 ~22:05 and replaced by `9176668`. Write-up: [2026-12-12-umbrella-9176336.md](2026-12-12-umbrella-9176336.md).

> **2026-12-06 ~18:30 UTC.** Umbrella `9155162` (2346N) hit its 24h walltime on 2026-12-06 12:13 UTC ([write-up](2026-12-06-umbrella-9155162.md)). Umbrella `9176336` (`umbrella-20261206.pbs` (not merged; on `ezpz-followups-20261204`)) is queued on `large`; continuation `9176337` is held on `afterany:9176336`. They replaced `9176081`/`9176087`, deleted at 18:23 UTC. `9176337` was `qdel`'ed at ~22:05 and replaced by `9176668` on `umbrella-20261207.pbs`; seats resume from their last persisted `step-*` dirs via `consumed_samples`; seat 2 is now the 4B v2 cooldown fork from `step-56100` ([seat 2 replacement](2026-12-06-seat2-replacement-options.md)).
>
> Aurora eval jobs on `capacity` (not training), per [journal](../journal.md) 2026-12-03: `9156526` (2b), `9156527` (4b), `9156528` (10b), `9156529` (20b-512) done; `9156530` (20b-256) and `9157499` (20b `step-3000` fork) running as of 2026-12-04. 20B MMLU-5 OOMs (`UR_RESULT_ERROR_OUT_OF_RESOURCES`) on every step.
>
> Polaris (`preemptable`): `7911714` (CP2, XPU 2-node) and `7911715` (MoE-EP) ran and finished `VERDICT: ok` (resume bit-exact, `max_abs_diff=0`) on 2026-12-04; logs at `/eagle/AuroraGPT/foremans/scratch/prod-smoke-20261203/s02-cp2.out` and `s02-moeep.out`. `7911951` (4B smoke) finished Exit 0 on 2026-12-06 with `VERDICT: ok`, `RESUME_OK 7/7`, `max_abs_diff=0`. Evals `7910536` (20B `step-6800`, Dec 5) and `7910537` (2B, Dec 6) both exited 143, after 52 s and 31 s; `7910536` died in the DCP->HF convert and left `step-6800/hf` empty. Polaris 2B (`7911685`) and TP2 (`7911713`) smokes finished OK earlier. As of 2026-12-17 no `foremans` jobs are queued on Polaris.
>
> Sirius is reachable again (2026-12-17). No `foremans` jobs are queued there; the 10B 8N hedge has no complete checkpoint ([10B README](agpt/10b/README.md)).

> **Failover wrapper production-validated 2026-05-23**: [`8505298`](agpt/2b/n256/README.md) (2B 8N smoke) caught a real silent hang at step 37, watchdog tripped, blind-swapped the bad node, attempt-2 recovered cleanly + persisted DCP checkpoints. **First end-to-end real-world validation of the swap-and-retry path on a true silent-hang failure.** See [incident report](../experiments/agpt/aurora/20260523-failover-silent-hang-recovery-8505298.md).

</details>

### Canonical chains (2026-12-03 snapshot)

<details>
<summary>Show the December 3 chain table</summary>

| Model | Nodes | Persisted step | Loss | Tokens | Latest job | Status |
|-------|------:|---------------:|-----:|-------:|-----------|--------|
| 2B  | 512 | **46,429** (FINAL) | **2.687** | **4.67T** (100.0%) | — chain complete | ✅ **COMPLETE 2026-08-13.** Post-training and stage-2 seed from step-46429. |
| 20B | 512 (on 256N since `9107532`) | **12,000** (logged 12,075) | **2.418** | **1.208T** (25.8%) | `9146603` t0; `9155162` queued | ⏸️ walltime; `step-12000` on disk. |
| 80B | 512 | — (NaN'd) | nan | — | [`8574385`](agpt/80b/README.md) F | **SophiaG production config NaN'd 2026-07-03.** 512N head diverged at step-14; not a SophiaG bug. |

</details>

### 256N / forks

<details>
<summary>Show earlier 256N and fork checkpoints</summary>

| Model | Nodes | Persisted step | Loss | Tokens | Latest job | Status |
|-------|------:|---------------:|-----:|-------:|-----------|--------|
| 2B  | 256 | **92,859** (persisted) | **2.652** | **4.674T** (**100.0%**) | [`8558531`](agpt/2b/n256/README.md) (cont12) | **COMPLETE.** |
| 20B | 256 | **25,800** (logged 25,882) | 2.377 | **1.299T** (27.8%) | `9176336` t1 | ⏸️ walltime 2026-12-10. |
| 20B | 3000-fork (256N, GBS 12288) | `step-4700` | not recorded | 0.473T at head | `9176336` t5; `9176668` queued | Seat added in `9107532`, forked from 20B-512 `step-3000` ([write-up](2026-11-22-umbrella-9107532.md#seat-5-20b-fork-from-step-3000)). |
| 2B stage-2 | 256 | **41,300** (store tip 28,032) | 2.448 (step 41,385) | 2.079T | umbrella `8870515` (09-29) | Complete per journal 2026-09-30. |
| 2B stage-2 | 512 | **23,746** (store tip 22,384) | 2.481 (step 22,384) | 2.390T (100.0% of 2.39T) | per [2B page](agpt/2b/README.md), audited 2026-09-30 | Complete per journal 2026-09-30. |
| 2B constlr | 512 | **38,300** / **46,400** (logged 38,363 / 46,429) | 2.693 / 2.682 | 3.855T / 4.674T | `from9200`: idle; `-REAL`: **complete** (`9155162` t2, 2026-12-05 16:38 UTC) | Fork complete; `from9200` idle. |

</details>

### v2 (OLMo-mix-1124, 4K seq, OLMo-3 tokenizer)

<details>
<summary>Show earlier 4B and 10B checkpoints</summary>

| Model | Nodes | Persisted step | Loss | Tokens | Latest job | Status |
|-------|------:|---------------:|-----:|-------:|-----------|--------|
| 4B | 512 | **70,000** | 2.464 (step 70,100 logged) | 1.762T (37.7%) | `9176336` t3 | ⏸️ walltime 2026-12-10; `step-70100` empty (no `.metadata`); resume from `step-70000`. |
| 10B | 512 | **32,500** (logged 32,555) | 2.422 | 0.818T (17.5%) | `9176336` t4 | ⏸️ seat wedged 2026-12-10 ~19:47 UTC after one NaN-grad skip at 32,554; `step-32500` is head. Empty `step-27173` quarantined (older). |

</details>

### Every dispatch (individual + umbrella)

[**dispatch-log.md**](dispatch-log.md) -- one table per umbrella showing what
each of the five trainer slots actually did, plus the individual chain jobs and
the eval jobs. The per-chain READMEs below only record jobs that advanced THEIR
chain, so umbrella slots that failed were invisible everywhere until now; the
umbrella's own `failed: N/5` banner is exit-code-based and calls a trainer that
ran for hours "failed" if it was later SIGTERM'd.

### Other jobs

<details>
<summary>Six one-off / crashed jobs from 2026-05 (1024N init crashes, gloo timeouts, the sqrt2-LR fork)</summary>

| Job ID | Date | Model | Nodes | Walltime | Status |
|--------|------|-------|------:|---------:|--------|
| [`8463182`](agpt/2b/n1024/README.md#log-8463182) | 2026-05-04 | 2B | 1024 | 12h | **Crashed @ startup (211s, std::bad_alloc)** |
| [`8463183`](agpt/20b/n1024/README.md#log-8463183) | 2026-05-04 | 20B | 1024 | 12h | **Crashed @ startup (211s, SIGSEGV)** |
| [`8463659`](agpt/20b/n256/README.md#log-8463659) | 2026-05-04 | 20B | 256 | 12h | **NODE_FAIL** after step 364 (loss 4.61); step-300 ckpt saved |
| [`8466848`](agpt/20b/n512/README.md#log-8466848) | 2026-05-07 | 20B | 512 | — | **Crashed @ startup** (`set_determinism` `std::bad_alloc`); didn't reproduce on 8479579 retry |
| [`8467141`](../evals/agpt/2b/README.md#log-8467141)/[`8467142`](../evals/agpt/2b/README.md#log-8467142) | 2026-05-07/11 | 2B | 512 | 12h | √2-LR fork — chain1 ran 4h, chain2 ran 1h53m; both done. Tests `LR=3.22e-5` at GBS=12,288 (separate ckpt dir `gbs12288-lr3.22e-5`) |
| [`8470102`](agpt/20b/n256/README.md#log-8470102)/[`8470103`](agpt/20b/n256/README.md#log-8470103) | 2026-05-08 | 20B | 256 | — | Both **crashed** with gloo TCP timeouts at ~3h elapsed |

</details>

### Dense (agpt) — bf16-tainted (superseded, kept for record)

See per-model READMEs (`agpt/2b/`, `agpt/20b/`, `agpt/80b/`).

### MoE

| Run | Model | Nodes | Status |
|-----|-------|------:|--------|
| [10B_2B EP=12](moe/10b_2b_sdpa_ep/) | 10B_2B_sdpa | TBD | Planned |

### 20B 512N history (May/June 2026)

<details>
<summary>How this chain got unstuck after being frozen at step-4400 for a month</summary>

Frozen at step-4400 since 05-29. Its last advance was as trainer-1 in umbrella
`8568429`, which died at init on bad node `x4410`; the legacy `failover_lib.sh`
blind-swapped the wrong nodes (the scraper cannot parse a hostname out of
`signal 11`) and exhausted its retries.

Relaunched via `submit_agpt_20b_autoretry.sh` from the pinned
`runs/agpt-20b-v2` clone, with ezpz upgraded 0.16 -> 0.21.3 for `--auto-retry`.
Resume from step-4400 was confirmed by 2N smoke `8638756`
(`Training starts at step 4401`).

`step-4500` is an empty/aborted save and is NOT resumable; step-4400 was the
last valid checkpoint. Legacy sync jobs `8521632` / `8534295` were qdel'd to
avoid a checkpoint-dir collision. Head `8638793` + continuation `8638795`
(`afterany`).

</details>

### 20B 256N history (June 2026)

<details>
<summary>Clone relocation and the step-1,100 -> 3,100 leg</summary>

Carried step-1,100 -> 3,100 via the relocated `agpt-20b-n256/` clone chain
(`8558548` + cont1 `8558549`). Relocated 2026-06-12; `spmd_types` fixed
2026-06-16.

</details>

## Known Issues

1. **bf16-master RMSNorm freeze (RESOLVED 2026-04-30):** Default
   `training.dtype` flipped from `bfloat16` to `float32` after we
   discovered RMSNorm.weight was frozen at 1.0 by sub-ULP updates at
   bf16. v2 runs fix this; checkpoints from before the fix are
   tainted. See [bf16-norm-freeze guide](../guides/training-dtype-bf16-norm-freeze.md).
2. **NODE_FAIL at end-of-walltime is common** — both 2B v1 runs hit
   NODE_FAIL after 6 hours of clean training, with TPS dragging from
   ~5K → ~30 in the final few hundred steps before kill. Single bad
   node taking down the whole job. Mitigation: keep_latest_k=0 (keep
   all ckpts) so `step-N00` snapshots survive the failure.
3. **torch.compile OOM at 512N (historical, torch 2.10 / April 2026)** — 2B
   OOMed on GPU, 80B on CPU, so the advice was `--compile.no-enable` for 512+
   node jobs. **Superseded 2026-12-04 for the current seats:** production runs
   compiled at 512N. `submit/aurora/umbrella-20261130.pbs` passes no
   `--compile.*` flag to any seat (`launch_v2_trainer`, `launch_trainer`), and
   at the pins the configs keep `agpt()`'s `compile: bool = True` default:
   `agpt_v2_{4b,10b}_4k_olmo_mix` at `e106d3aac`, `agpt_20b_real` at `dc6c150`
   (`git show <pin>:torchtitan/experiments/ezpz/agpt/config_registry.py`).
   The `151f305` pin (20B-256, 2B) is not in the local object store and was not
   checked. The 80B family still needs `compile=OFF` on torch 2.13 for a
   different reason (TP AOT-autograd assertion, see the 80B page).
4. **Muon is broken at 80B** — bf16 overflow in Newton-Schulz at dim=9216
   (NaN from step 7 at any LR). SophiaG is NOT broken at 80B in general: it
   NaN'd at GBS=192 but runs clean at the production GBS=6144, where larger
   batch smooths the Hessian estimate below the overflow threshold.
   **Do NOT "use AdamW only at 80B"** -- that earlier guidance is reversed.
   At GBS~6144 the measured ranking is mano (safest, broad U-min, ~3e-6) or
   sophiag (lowest loss, narrower band, ~1e-6); **AdamW is the worst of the
   three**. See
   [lr-finder/agpt](../experiments/lr-finder/agpt/80b/README.md#2026-06-27----80b-at-the-production-batch-gbs6144-sunspot).
5. **80B AdamW sits on a NaN cliff at production batch** — at GBS=6144 the
   usable LR ceiling is only ~7e-7 and NaN onset is 1.36e-6, so the once-
   recommended **LR=1e-6 is PAST the last stable point**. If staying on AdamW
   use ~5e-7; prefer mano/sophiag. The small-batch "AdamW 1.1e-5" finder number
   does not transfer -- the ceiling is ~14x lower at production batch.
6. **yeet-env saturates flare at 512N (RESOLVED via tarball mode)** —
   the per-file rsync mode used to take hours and saturate Lustre. The
   tarball mode (`ezpz yeet-env --src .venv.tar.gz`, default in v2
   submit scripts) does the same broadcast in 70-420 seconds at
   8-2048N. See [yeet_env scaling](../scaling/yeet_env/README.md).
7. **Async checkpoint save is being killed mid-write by bad-node
   crashes** (discovered 2026-05-22 during eval refresh). Every recent
   20B run *logs* progress past the latest persisted ckpt (e.g. 8481645
   logged step 1000 but step-900 ckpt dir is empty; 8481646 logged
   step 500 but no ckpt past step-300 has finalized in 3 weeks). The
   `--checkpoint.async-mode=async` flag lets training continue while
   the save streams to flare in the background; if the bad-node crash
   fires during that window, the partially-written `step-N00/` dir
   stays in place but lacks `.metadata` and `__*_0.distcp` shards,
   making it unloadable. **Mitigation:** consider switching to
   `--checkpoint.async-mode=sync` for at least one save per chain
   continuation, OR detect and `mv` the orphaned ckpt dir before next
   training start (the resume code falls back to the previous step).

## Overview

Full-scale production training of AuroraGPT models on the
[olmo-mix-1124](https://huggingface.co/datasets/allenai/olmo-mix-1124) dataset
(4.67T tokens) across Aurora compute nodes.

**Restarted on 2026-04-30 with fp32 master weights** after discovering the bf16-master
RMSNorm-freeze bug. All current production runs use `dtype=float32`
master weights, plain CrossEntropyLoss, LBS=2 with the torch 2.13 venv
(yeet-env tarball mode). See
[`docs/guides/training-dtype-bf16-norm-freeze.md`](../guides/training-dtype-bf16-norm-freeze.md)
for the diagnosis.

## Scaling Performance

- [`scaling-performance.md`](scaling-performance.md) — detailed
  experiment log from Apr 18-21 (compile scaling, 80B at 4-512N,
  interactive workflow validation).
- [`docs/scaling/`](../scaling/README.md) — per-model weak-scaling
  tables (2B / 20B / MoE, 1-512N).
- [`docs/scaling/yeet_env/`](../scaling/yeet_env/README.md) —
  yeet-env tarball broadcast scaling (8N to 4096N) on Aurora.
