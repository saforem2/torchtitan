# Seat 2 replacement options for the 2346N umbrella (2026-12-06)

> [!IMPORTANT]
> **Executed 2026-12-06 18:23 UTC** (option A): umbrella `9176336` (`Q`) and continuation `9176337`
> (`H`, `afterany:9176336`) run `umbrella-20261206.pbs` (not merged; on `ezpz-followups-20261204`);
> `9176081` and `9176087` were deleted after both were queued. See [section 5](#5-what-was-done-2026-12-06).
> **Outcome (2026-12-12):** `9176336` ran 2026-12-10 00:30 -> 2026-12-11 00:30 UTC to walltime (`Exit_status=-29`). Seat 2 finished the cooldown: `step-66100`, `Training completed`, rc 0 at 2026-12-10 14:02 UTC (attempt 2 of 2; attempt 1 died on a bad node `x4001c1s6b0n0`, rc 137, swapped, retried). The held continuation `9176337` was `qdel`'ed at ~22:05 the same day and replaced by `9176668` (`umbrella-20261207.pbs`), which is still `Q` on `large` as of 2026-12-12.
> Sections 1-4 are the plan as written at 17:27 UTC, from read-only `ls`, `du`, `qstat` and `myquota` on
> `aurora-uan-0012`.

Seat 2 (the 2B `-REAL-fixedpos` const-LR fork) finished in `9155162`: `step-46429`, loss 2.682, rc 0. In the queued
relaunch `9176081`, and in its held continuation `9176087`, that seat loads `step-46429` and exits, so 522 nodes sit
idle for 24 h per job: 12,528 node-hours each.

**Recommendation: run a 4B agpt-v2 WSD cooldown fork in seat 2.** Seed it from 4B `step-56100` and decay AdamW
linearly from 1e-4 to 0 over 10,000 steps (56,101 -> 66,100, 252B tokens) at 512N / GBS 6144. Seat 3 continues the
constant-LR 4B chain from the same `step-56100`. Both runs read the same manifest from the same Grain position,
so the loss gap between them at equal steps comes only from the LR schedule. The script diff is at the end.

## 1. How a seat is defined

Line numbers below are for the Aurora scratch copy that queued `9176081`:
`/lus/flare/projects/AuroraGPT/foremans/scratch/umbrella-20261130/umbrella-20261130.pbs`
(sha256 `951a7de2...987884f`, mtime 2026-12-01 06:55). It differs from git
`submit/aurora/umbrella-20261130.pbs` only in comments: git has four more comment blocks (the `CLI_DIALECT`
note, the stale-`RESUME_SAMPLES` note, the `IDLE_TIMEOUT` history, the 185,719-step arithmetic). No executable line
differs.

A seat is one row of `TRAINERS` (L205-L212), indexed 0-5 by position:

```
model|nnodes|port|workdir|ckpt|dfl_name|lr|init_load|decay|minlr|tokens|spares|resume_samples|gbs
```

The rest of a seat is spread out like this:

| What | Seat 2 now | Scratch line |
|---|---|---|
| Fork dir, worktree, pin | `CKPT_2B_SRC`, `CKPT_2B_NEW`, `WORKDIR_2B`, `EXPECTED_HEAD_2B` (`151f305`) | L125-L128 |
| Stream fallback | `RESUME_SAMPLES_2B=100442112` (stale; the stored `consumed_samples` wins) | L113 |
| Size | `NNODES_2B=512`, `GBS_2B=12288`, `SPARES_2B=10` | L153, L165 |
| LR / schedule | global `LR=2.28e-5`, `DECAY_RATIO=0.0`, `MIN_LR_FACTOR=1.0`, `TRAIN_TOKENS` | L141-L144 |
| Row | `"2b|...|olmo-mix-1124|${LR}|${INITIAL_LOAD_2B-...step-39900}|..."` | L208 |
| Code path | `is_v2_seat` returns true only for 3, 4. Any other seat goes through `launch_trainer` (blendcorpus, SophiaG, `agpt_${model}_real`, FW20 venv); 3 and 4 go through `launch_v2_trainer` (Grain, AdamW, `agpt_v2_${model}_4k_olmo_mix`, v2 venv) | L216, L603, L807 |
| Source-dir guard | `SOURCES+=("$CKPT_2B_SRC")` | L264 |
| Validation | v2 branch requires an empty `init_load` | L306-L308 |
| v2 runtime / probe | only when seat 3 or 4 is selected; v2 probe files `for idx in 3 4` | L349, L506 |
| Data cache (2B only) | `DATA_CACHE_2B` default | L673 |
| Checkpoint cadence | global `CKPT_INTERVAL=100` | L158, L644, L730 |

Seeding is generic. For any row with a non-empty `init_load`, the script symlinks that `step-N` into the fork dir
when the dir has no `step-*` yet, and the trainer then resumes from it with full state. Each seat needs its own
worktree (the `SEEN_WORKDIR` guard) whose HEAD equals its pin, with no tracked edits.

### What can change on the already-queued jobs

PBS froze the script at `qsub`. Only the environment can still change, through `qalter -v`, and that replaces the
whole `Variable_List`: it must re-list `PBS_O_WORKDIR` and every other existing variable. On seat 2 the environment
reaches `WORKDIR_2B`, `CKPT_2B_NEW`, `EXPECTED_HEAD_2B`, `INITIAL_LOAD_2B`, `NNODES_2B`, `GBS_2B`, `SPARES_2B`,
`RESUME_SAMPLES_2B`, `DATA_CACHE_2B` and `MULTI_ONLY`. The model (`2b`), the config (`agpt_2b_real`), the blendcorpus
data, the SophiaG LR and the decay are frozen. `TRAIN_TOKENS` is shared with seats 0, 1 and 5. So `qalter` can only
point seat 2 at another 2B blendcorpus chain at constant 2.28e-5, and no such chain is worth running (section 2).
`MULTI_ONLY=0,1,3,4,5` drops the seat but keeps the 522 nodes in `select`. Running anything else in seat 2 means a
new script and a resubmit.

Queue state at 17:27 UTC: `9176081` `Q` on `large` (`Not enough free nodes available`, `eligible_time` 01:08:26,
qtime 16:19 UTC). `9176087` `H` on `afterany:9176081`. Replacing `9176081` now costs about 1 h of eligible time.

## 2. Candidates

| # | Chain | Start | Config / LR | Worktree / venv (on Aurora?) | What it produces | Main risk | Verdict |
|---|---|---|---|---|---|---|---|
| A | **4B v2 WSD cooldown fork** | 4B `step-56100` (`.metadata` 17 MB, 6144 files, 54 GB) | `agpt_v2_4b_4k_olmo_mix`, AdamW 1e-4 -> 0 linear over 10,000 steps, 512N, GBS 6144 | new worktree `torchtitan-v2-olmomix-e106d3aac-4bcool` at `e106d3aac` (**missing**; siblings `-e106d3aac` and `-e106d3aac-10b` exist with the OLMo tokenizer); venv `torchtitan-v2-frameworks-2026.1.0-zstd` (**exists**) | annealed 4B base at 1.663T tokens; the first measurement of what a decay buys on the v2 chains, paired against seat 3 on identical data | second concurrent 6144-rank 4B load; quota (section 4) | **recommended** |
| B | 4B v2 LR probe fork | 4B `step-56100` | same, AdamW **2e-4** constant for ~10,000 steps | same as A | tests whether 1e-4 is below the best LR at this point; both v2 LRs are labelled UNVERIFIED in the script | doubling AdamW LR mid-run can spike; no deliverable checkpoint | second choice; reuses A's diff with different row values |
| C | 2B `-REAL-fixedpos` cooldown or extension | 2B fork `step-46429` | `agpt_2b_real`, SophiaG 2.28e-5 -> 0, or past 4.67T | existing worktree `torchtitan-2b512-fixedpos-20261116` (`151f305`) and FW20 venv | a 2B TorchTitan base with a short decay | low value: the decaying canonical chain ended at 2.687 vs the const fork's 2.682; three MDS cooldowns gave no capability jump (journal, job `8747311`); the 2B deliverables use the MDS base and are released | no |
| D | 20B-256 on the 512N seat | 20B-256 `step-25200` | `agpt_20b_real`, SophiaG 2.28e-5, 512N | existing (`151f305`, FW20 venv) | ~2x 20B-256 throughput | 20B at 512N is 6144 ranks, and every 20B save there segfaults in the DCP plan scatter (#115, open, not re-tested). Seat 0 (the 20B-512 chain) already runs on 256N for this reason. Also changes the chain's LBS or GBS | blocked by #115 |

Also ruled out:

- **80B.** Blocked: high-dp NaN with no root cause (clean only up to dp ~186 / ~62N at TP=4), the only clean
  configuration at production dp costs 3.4x throughput, there is no checkpoint worth continuing, and 80B is not in
  any umbrella or in the config migration matrix (`AURORAGPT_STATE.md` 1.3.3).
- **2B stage-2 dolmino.** Both chains are complete (512N at 23,746, 256N at 41,300; journal) and evaluated. The narrow
  mixes cost broad benchmarks (`AURORAGPT_STATE.md` 3.1.1).
- **A v2 data-mix arm.** No `agpt_v2_*` config reads anything but the raw olmo-mix manifest, and a fork cannot switch
  manifests: Grain resumes a per-rank position that only makes sense for the file list it was saved with. It needs
  config work and a smoke first.
- **10B second arm or more nodes.** A chain cannot span seats, and 10B at 768N diverged at step 1 with a oneCCL
  scale-out failure (`9053470`).
- **Grain CPT anneal (`agpt_2b_grain_cpt_anneal`).** Built for 4N on MDS `global_step138650`; never launched past the
  2N smokes; not a 512N job.

### A in detail

- **Seed and pairing.** `step-56100` is the 4B head and the step seat 3 resumes from in `9176081`. Both seats load
  the same full state (model, AdamW, scheduler `last_epoch`, Grain per-rank position) at dp 6144 with the same
  `olmo-mix-dp6144.txt` manifest, so steps 56,101-66,100 see the same batches in both. The training-loss gap at
  equal steps is the effect of the schedule. Bit-identical data across the two is an **unverified inference**: the
  Sunspot smoke `12486771` shows bit-exact resume on the merged tree, not on the `e106d3aac` pin at 512N.
- **Schedule.** The `e106d3aac` scheduler (`torchtitan/components/optim/lr_scheduler.py`) saves only `last_epoch`
  and rebuilds the lambda from the current config on load, so a fork can change `training.steps` and
  `decay_ratio`. With `training.steps=66100`, `warmup_steps=2000` and `decay_ratio=0.15128593`, `decay_steps` rounds
  to 10,000 and `stable_steps` is 54,101. The LR is 1e-4 through step 56,101 and falls linearly to ~1e-8 at 66,100.
- **Length.** 10,000 steps is 15% of 66,100, inside the usual 10-20% cooldown fraction. The 4B seat ran 12,651
  steps in `9155162` (~540 steps/h after a 1,798 s load), so 10,000 steps take ~18.5 h, which leaves room for one
  restart inside one 24 h job.
- **Output.** A full-state `step-66100` (with `--checkpoint.no-last-save-model-only`), at 1.663T tokens (35.6% of
  4.67T), plus seat 3's constant-LR checkpoint at the same step for the comparison. Run the eval ladder
  (HellaSwag, ARC-E/C, PIQA, and MMLU with the letter-prior gate) on both.
- **Why it matters.** The v2 chains are constant-LR with no decay configured for a 4.67T budget, and when or whether
  to decay is an open question (`AURORAGPT_STATE.md` 2.12 #2). The 2B evidence against decay is for SophiaG and the
  blendcorpus stack; v2 runs AdamW, where a WSD cooldown is the standard finish. One paired run at 1.4T gives the
  size of the effect before 3.2T more tokens go into the 4B (and 3.8T into the 10B) on the current schedule. It
  also yields an annealed 4B base that post-training could use, where today the only post-training bases are 2B.
- **Memory and scale.** Same config, node count, GBS and venv as seat 3, which ran 12,600 steps at 512N in
  `9155162` and saves at 6144 ranks (4B saves are not affected by #115). Compile is on, as on seat 3. Seat 3's
  `9146603` retries crashed in `torch.compile`; seat 3 then ran clean in `9155162`.
- **Risks.**
  - Two 6144-rank 4B loads at once, plus three 20B loads and one 10B load. 4B loads took 1,798 s in `9155162` with
    the replica-aware load. Contention could push past `IDLE_TIMEOUT=3600`; not measured.
  - After `step-66100` the seat exits rc 0 and idles for the rest of that job. If the cooldown runs in `9176081`,
    seat 2 in `9176087` loads `step-66100` and exits too, so seat 2 needs another change before `9176087` starts.
    Next candidates: B, or a 10B cooldown once A shows what it buys.
  - The `--checkpoint.no-last-save-model-only` flag exists at the pin (`last_save_model_only: bool = True` in
    `checkpointer/base.py`), and the 20B seats pass the same flag on their pins. Its acceptance by the
    `e106d3aac` CLI is an **unverified inference** until the login-node parse check below passes.

## 3. Recommendation and diff

Choose **A**. It is the only candidate that uses the 522 nodes at their full size, produces a checkpoint, and
answers an open production decision. It also runs on a config, scale, venv and pin that already ran in the same
umbrella this week. B is the fallback if the decay question is already settled. C and D are not worth the seat
(C) or cannot save (D).

### Steps (as planned; executed with the changes in section 5)

1. Create the worktree: `git -C <torchtitan-ezpz> worktree add .../torchtitan-v2-olmomix-e106d3aac-4bcool
   e106d3aac1056134357be9c0dd8b932d3f49865a`, then copy `assets/hf/OLMo-2-1124-7B/` from
   `torchtitan-v2-olmomix-e106d3aac` (untracked asset, required by the v2 validation).
2. Copy the scratch script to `scratch/umbrella-20261206/umbrella-20261206.pbs` and apply the diff below. Keep the
   original: `9176081` and `9176087` reference it.
3. On the login node: `DRY_RUN=1` with a fake 2346-line nodefile (as `dryrun.log` did), then the alcf preflight
   parse check of the seat 2 trainer command in the new worktree, with `PREFLIGHT_SOURCE_SHA=e106d3aac...`.
4. Replace the held `9176087` first. Submit the new script with `-W depend=afterany:9176081` and the same other
   arguments, confirm it is `H`, then `qdel 9176087`. Never leave two `afterany` successors on one job.
5. Decide on `9176081`. Replacing it now (submit new, confirm `Q`, then `qdel 9176081`) costs ~1 h of eligible time
   and saves 12,528 idle node-hours. It also makes the pairing exact, because seat 3 then starts from `step-56100`
   in the same job. If `9176081` stays, the cooldown runs in the continuation and seat 3 will already be past
   66,100. The pairing still holds, since both runs start from `step-56100`.

### Diff against the submitted scratch copy

Checked locally: `bash -n` passes, and `shellcheck -S warning` reports 38 findings, the same count as the original.
`round(66100 * 0.15128593) = 10000`; `1663460966400 / (6144 * 4096) = 66100`.

```diff
--- a/umbrella-20261130.pbs (scratch, sha256 951a7de2...)
+++ b/umbrella-20261206.pbs (proposed)
@@ -7,7 +7,7 @@
 #PBS -j oe
 # select= overridden via qsub -l select=N (walltime via -l walltime=HH:MM:SS)
 #   default: select=2346 = 260 (20B from 10800, 256N) + 260 (20B 256N)
-#   + 522 (2B 512N) + 522 (4B 512N) + 522 (10B 512N)
+#   + 522 (4B cooldown fork 512N) + 522 (4B 512N) + 522 (10B 512N)
 #   + 260 (20B from 3000, 256N). Boost eligible (>2048N).
 #   MULTI_ONLY=0,1,2,3,4,5 (default).
 #
@@ -32,7 +32,14 @@
 #   - Seats 3/4 (4B/10B) default to the replica-aware DCP load backport
 #     e106d3aac (#114); 6ad208b reloads read every shard once per replica.
 #
-# Seat 2 is the 2B const-LR REAL fork (constlr-from9200-REAL), not the main 2B
+# Seat 2 (changed 2026-12-06): the 2B const-LR fork finished at step-46429 in
+# 9155162, so seat 2 now runs a 4B v2 WSD cooldown fork. It seeds from the 4B
+# chain's step-56100, decays the LR linearly from 1e-4 to 0 over 10,000 steps
+# (56,101 -> 66,100) on the same manifest and Grain stream position, and
+# writes to its own dir. Seat 3 continues the constant-LR 4B chain from the
+# same step-56100, so the two see the same data and differ only in LR.
+# History of the old seat 2 follows.
+# Seat 2 was the 2B const-LR REAL fork (constlr-from9200-REAL), not the main 2B
 # chain, which finished its 4.67T budget at step 46429 on 2026-08-13. It
 # resumes from step-39900: the fork first went NaN at step 39943, and job
 # 8855988 then wrote NaN checkpoints step-42500..44600. It runs from its own
@@ -119,13 +126,11 @@
 CKPT_20B256_NEW="${CKPT_20B256_NEW:-outputs/checkpoints/agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144-fixedpos}"
 CKPT_20B3K_SRC="outputs/checkpoints/agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-independent-from3000"
 CKPT_20B3K_NEW="${CKPT_20B3K_NEW:-outputs/checkpoints/agpt-20b-sophiag-olmo-mix-1124-n256-gbs12288-from3000-fixedpos}"
-# 2B const-LR REAL fork, resumed from step-39900 (last finite) into a new
-# position-fixed fork dir (same pattern as the 20B -fixedpos forks). The SRC
-# path is a symlink into /flare/AuroraGPT/foremans/runs/agpt-2b-constlr-from9200.
-CKPT_2B_SRC="outputs/checkpoints/agpt-2b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9200-REAL"
-CKPT_2B_NEW="${CKPT_2B_NEW:-${CKPT_2B_SRC}-fixedpos}"
-WORKDIR_2B="${WORKDIR_2B-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-2b512-fixedpos-20261116}"
-EXPECTED_HEAD_2B="${EXPECTED_HEAD_2B-151f305cc2378c74694147437be60babf9a32cc3}"
+# Seat 2: 4B v2 cooldown fork (see header). Seeded by symlink from
+# INITIAL_LOAD_2B like the 20B forks; its own worktree at the v2 pin.
+CKPT_2B_NEW="${CKPT_2B_NEW:-outputs/checkpoints/agpt-v2-4b-4k-olmo-mix-n512-20261109-cooldown-from56100}"
+WORKDIR_2B="${WORKDIR_2B-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-v2-olmomix-e106d3aac-4bcool}"
+EXPECTED_HEAD_2B="${EXPECTED_HEAD_2B-e106d3aac1056134357be9c0dd8b932d3f49865a}"

 # ---- Common env ----
 export ZE_FLAT_DEVICE_HIERARCHY=FLAT CCL_PROCESS_LAUNCHER=pmix CCL_OP_SYNC=1
@@ -150,12 +155,15 @@
 NNODES_20B512="${NNODES_20B512:-256}"; GBS_20B512="${GBS_20B512:-12288}"
 NNODES_20B3K="${NNODES_20B3K:-256}";   GBS_20B3K="${GBS_20B3K:-12288}"
 NNODES_20B256="${NNODES_20B256:-256}"; GBS_20B256="${GBS_20B256:-6144}"
-NNODES_2B="${NNODES_2B:-512}";         GBS_2B="${GBS_2B:-12288}"
+NNODES_2B="${NNODES_2B:-512}";         GBS_2B="${GBS_2B:-6144}"
 NNODES_V2_4B="${NNODES_V2_4B:-512}";   GBS_V2_4B="${GBS_V2_4B:-6144}"
 NNODES_V2_10B="${NNODES_V2_10B:-512}"; GBS_V2_10B="${GBS_V2_10B:-6144}"
 # 20B DCP loads print nothing for ~1700-1900 s (9143762: 1686 s, 1772 s); 1800 s killed them in 9144388.
 IDLE_TIMEOUT="${IDLE_TIMEOUT:-3600}"
 CKPT_INTERVAL="${CKPT_INTERVAL:-100}"
+# Seat 2 saves less often: a full 4B checkpoint is 54 GB and AuroraGPT on
+# /lus/flare is over its soft quota (2026-12-06). 250 steps is ~28 min.
+CKPT_INTERVAL_2B="${CKPT_INTERVAL_2B:-250}"

 # Spare nodes per seat, sized roughly by active node count (42 total for the
 # default 2346N layout). A SPARES=N override (tests) applies N to every seat.
@@ -196,6 +204,13 @@
 # LR (decay-ratio 0) it only sets --training.steps, which this 24h allocation
 # cannot reach (4B: 185,710 steps; 10B: 123,806 steps).
 TRAIN_TOKENS_V2="${TRAIN_TOKENS_V2:-4673780159710}"
+# Seat 2 cooldown: training.steps = 66,100 = 56,100 + 10,000, so
+# tokens = 66100 * 6144 * 4096. decay_ratio = 10000 / 66100; the scheduler
+# rounds 66100 * 0.15128593 to 10,000 decay steps, starting after step 56,100.
+COOLDOWN_STEPS_2B=10000
+INITIAL_LOAD_2B="${INITIAL_LOAD_2B-${REPO}/${CKPT_V2_4B}/step-56100}"
+TRAIN_TOKENS_2B="${TRAIN_TOKENS_2B:-1663460966400}"
+DECAY_RATIO_2B="${DECAY_RATIO_2B:-0.15128593}"

 # ---- Trainer table (REAL config names via CONFIG_SUFFIX pattern) ----
 # Config names follow submit_agpt_multi_autoretry.sh: agpt_${MODEL}${CONFIG_SUFFIX}
@@ -205,7 +220,7 @@
 TRAINERS=(
   "20b|${NNODES_20B512}|29500|${WORKDIR_20B512:-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-20b512-fixedpos-20261029}|${REPO}/${CKPT_20B512_NEW}|olmo-mix-1124|${LR}|${INITIAL_LOAD_20B512-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz/outputs/checkpoints/agpt-20b-sophiag-olmo-mix-1124-n512-gbs12288-constlr-from9000/step-10800}|${DECAY_RATIO}|${MIN_LR_FACTOR}|${TRAIN_TOKENS}|${SPARES_20B512}|${RESUME_SAMPLES_20B512}|${GBS_20B512}"
   "20b|${NNODES_20B256}|29600|${WORKDIR_20B256:-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-20b256-fixedpos-20261029}|${REPO}/${CKPT_20B256_NEW}|olmo-mix-1124|${LR}|${INITIAL_LOAD_20B256-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz/outputs/checkpoints/agpt-20b-sophiag-olmo-mix-1124-n256-gbs6144/step-20900}|${DECAY_RATIO}|${MIN_LR_FACTOR}|${TRAIN_TOKENS}|${SPARES_20B256}|${RESUME_SAMPLES_20B256}|${GBS_20B256}"
-  "2b|${NNODES_2B}|29700|${WORKDIR_2B}|${REPO}/${CKPT_2B_NEW}|olmo-mix-1124|${LR}|${INITIAL_LOAD_2B-${REPO}/${CKPT_2B_SRC}/step-39900}|${DECAY_RATIO}|${MIN_LR_FACTOR}|${TRAIN_TOKENS}|${SPARES_2B}|${RESUME_SAMPLES_2B:-0}|${GBS_2B}"
+  "4b|${NNODES_2B}|29700|${WORKDIR_2B}|${REPO}/${CKPT_2B_NEW}|${MANIFEST_V2_4B}|${LR_V2_4B}|${INITIAL_LOAD_2B}|${DECAY_RATIO_2B}|0.0|${TRAIN_TOKENS_2B}|${SPARES_2B}|0|${GBS_2B}"
   "4b|${NNODES_V2_4B}|29800|${WORKDIR_V2_4B}|${REPO}/${CKPT_V2_4B}|${MANIFEST_V2_4B}|${LR_V2_4B}||0.0|1.0|${TRAIN_TOKENS_V2}|${SPARES_V2_4B}|0|${GBS_V2_4B}"
   "10b|${NNODES_V2_10B}|29900|${WORKDIR_V2_10B}|${REPO}/${CKPT_V2_10B}|${MANIFEST_V2_10B}|${LR_V2_10B}||0.0|1.0|${TRAIN_TOKENS_V2}|${SPARES_V2_10B}|0|${GBS_V2_10B}"
   "20b|${NNODES_20B3K}|30000|${WORKDIR_20B3K:-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-20b-from3000-fixedpos-20261120}|${REPO}/${CKPT_20B3K_NEW}|olmo-mix-1124|${LR}|${INITIAL_LOAD_20B3K-/lus/flare/projects/AuroraGPT/foremans/projects/saforem2/torchtitan-ezpz/${CKPT_20B3K_SRC}/step-3000}|${DECAY_RATIO}|${MIN_LR_FACTOR}|${TRAIN_TOKENS}|${SPARES_20B3K}|${RESUME_SAMPLES_20B3K}|${GBS_20B3K}"
@@ -213,7 +228,7 @@
 # Seats 3/4 reuse the row format: dfl_name holds the raw olmo-mix manifest,
 # init_load is empty (fresh runs), resume_samples is unused (Grain resumes
 # its own stream position from the checkpoint).
-is_v2_seat() { case "$1" in 3|4) return 0 ;; *) return 1 ;; esac; }
+is_v2_seat() { case "$1" in 2|3|4) return 0 ;; *) return 1 ;; esac; }

 # Select by stable table index; reject unknown/duplicate/empty selections.
 MULTI_ONLY="${MULTI_ONLY:-0,1,2,3,4,5}"
@@ -261,7 +276,6 @@
 SOURCES=()
 [[ -n "${TRAINERS[0]:-}" ]] && SOURCES+=("$CKPT_20B512_SRC")
 [[ -n "${TRAINERS[1]:-}" ]] && SOURCES+=("$CKPT_20B256_SRC")
-[[ -n "${TRAINERS[2]:-}" ]] && SOURCES+=("$CKPT_2B_SRC")
 [[ -n "${TRAINERS[5]:-}" ]] && SOURCES+=("$CKPT_20B3K_SRC")
 for SRC in "${SOURCES[@]}"; do
   if [[ ! -d "$SRC" ]]; then
@@ -305,7 +319,15 @@
   fi
   if is_v2_seat "$idx"; then
     # Fresh v2 run: no seed, raw-text manifest sized to whole files per rank.
-    [[ -z "$initial" ]] || { echo "FATAL: v2 seat $idx expects no initial load: $initial"; exit 2; }
+    if [[ "$idx" == 2 ]]; then
+      # The cooldown fork must start from an explicit 4B DCP step.
+      [[ "$initial" == /* && -f "$initial/.metadata" ]] || {
+        echo "FATAL: v2 seat 2 needs an explicit DCP step (.metadata): $initial"; exit 2;
+      }
+      (( COOLDOWN_STEPS_2B > 0 )) || { echo "FATAL: invalid COOLDOWN_STEPS_2B"; exit 2; }
+    else
+      [[ -z "$initial" ]] || { echo "FATAL: v2 seat $idx expects no initial load: $initial"; exit 2; }
+    fi
     [[ -f "$_wd/assets/hf/OLMo-2-1124-7B/tokenizer.json" ]] || {
       echo "FATAL: v2 seat $idx tokenizer missing under $_wd/assets/hf/OLMo-2-1124-7B"; exit 2;
     }
@@ -346,7 +368,7 @@
 done

 # v2 runtime: pinned utils + Lustre-resident frameworks venv overlay.
-if [[ -n "${TRAINERS[3]:-}${TRAINERS[4]:-}" ]]; then
+if [[ -n "${TRAINERS[2]:-}${TRAINERS[3]:-}${TRAINERS[4]:-}" ]]; then
   [[ -f "$V2_UTILS" ]] || { echo "FATAL: v2 utils missing: $V2_UTILS"; exit 1; }
   v2_utils_sum=$(sha256sum "$V2_UTILS") || exit 1
   [[ "${v2_utils_sum%% *}" == "$V2_UTILS_SHA" ]] || { echo "FATAL: v2 utils SHA mismatch: $v2_utils_sum"; exit 16; }
@@ -503,7 +525,7 @@
 # v2 seats read their manifest, the Lustre venv and the pinned utils on
 # every host; probe those too.
 RESTART_PROBE_FILES=""
-for idx in 3 4; do
+for idx in 2 3 4; do
   [[ -n "${TRAINERS[$idx]:-}" ]] || continue
   IFS='|' read -r _m _n _port _wd _ckpt _dfl _rest <<< "${TRAINERS[$idx]}"
   RESTART_PROBE_FILES+="|$_dfl|$_wd/assets/hf/OLMo-2-1124-7B/tokenizer.json"
@@ -606,6 +628,8 @@
   local slice="${T_SLICE[$idx]}"
   local nproc=$(( nnodes * PPN ))
   local training_steps=$(( train_tokens / (gbs * V2_SEQ_LEN) ))
+  local ckpt_interval="$CKPT_INTERVAL"
+  [[ "$idx" == 2 ]] && ckpt_interval="$CKPT_INTERVAL_2B"
   local console="$MULTI_LOG_DIR/trainer-${idx}-v2-${model}-n${nnodes}-attempt-${attempt}.console.log"

   (
@@ -641,8 +665,9 @@
       --optim.lr-scheduler.min-lr-factor="$min_lr_factor" \
       --checkpoint.enable \
       --checkpoint.folder="$ckpt" \
-      --checkpoint.interval="$CKPT_INTERVAL" \
+      --checkpoint.interval="$ckpt_interval" \
       --checkpoint.keep-latest-k=0 \
+      --checkpoint.no-last-save-model-only \
       --checkpoint.async-mode=disabled \
       --validator.no-enable
   ) > "$console" 2>&1 &
```

## 4. Found while checking: AuroraGPT is near its `/lus/flare` soft quota

`myquota` on 2026-12-06 17:27 UTC: AuroraGPT on `/lus/flare` uses **1.961P against a 1.953P soft quota** (hard
2.148P), grace `6d4h24m`. By 18:10 UTC the reading was 1.927P of 1.953P soft (26T under; hard 2.148P). By late evening
(`myquota`, 2026-12-06) the project reports **`2119403388101` of `2147483648000`** bytes used (~1.93P of 2.00P soft, ~98.7%
full, ~32.7T free). When the soft quota is enforced, checkpoint saves fail for every seat, whichever seat 2 runs.
Every seat runs `--checkpoint.keep-latest-k=0`, so nothing is ever deleted.
The 4B dir alone holds 562 `step-*` dirs at 54 GB each (~30 TB), and seat 3 adds ~126 per 24 h job (~6.8 TB) at
`CKPT_INTERVAL=100`. The diff above keeps seat 2 at 250 steps (~41 checkpoints, ~2.2 TB). The project total covers
every AuroraGPT user, not only these chains. Freeing space is an irreversible deletion outside scratch, so it needs
an explicit decision (archive or thin old `step-*` dirs); it is not part of this plan.

## 5. What was done (2026-12-06)

All on `aurora-uan-0012`.

1. **Quota.** `myquota` at 18:10 UTC: AuroraGPT on `/lus/flare` **1.927P against the 1.953P soft quota**
   (hard 2.148P), 26T under. The 17:27 reading was 1.961P; a later reading the same day reported
   `2119403388101 / 2147483648000` bytes (~1.93P of 2.00P soft, ~98.7% full, ~32.7T free). Seat 2 at `CKPT_INTERVAL_2B=250` adds ~41 x 54 GB
   (~2.2 TB) over the full cooldown; seats 3 and 4 still add ~6.8 TB each per 24 h job at interval 100.
2. **Worktree.** The v2 "worktrees" are not `git worktree`s: each is a clone of
   `projects/saforem2/ralo4b-fix-e106d3aac` with `objects/info/alternates` pointing at
   `torchtitan-ezpz/.git/objects`, detached at `e106d3aac`. The new one was made the same way:
   `git clone --reference torchtitan-ezpz ralo4b-fix-e106d3aac torchtitan-v2-olmomix-e106d3aac-4bcool`
   (HEAD `e106d3aac1056134357be9c0dd8b932d3f49865a`, same alternates line as the siblings), then
   `assets/hf/OLMo-2-1124-7B/` copied from `torchtitan-v2-olmomix-e106d3aac` (sha256 of all three files
   matches). `git status --short` is empty; `assets/hf/` is ignored.
3. **Script.** The diff in section 3 applied cleanly to the scratch `umbrella-20261130.pbs` (sha256
   `951a7de2...987884f`, unchanged) and the result was byte-identical to the agent-written copy. The only
   change on top: `#PBS -N umbrella-20261206`, so `qstat` tells the two scripts apart. The quarantine of seat 1's
   `step-25300` and the 4B `step-56152` needed no script change: every seat resumes from the newest `step-*` in its
   own dir, and no row names those steps. On-disk heads at submission: 20B-512 `step-12300`, 20B-256 `step-25200`,
   4B `step-56100` (`.metadata` 17,165,337 B), 10B `step-32500`, 20B fork `step-4300`, all with `.metadata`.
   The cooldown dir did not exist (the script seeds it with a `step-56100` symlink at job start).
   Scratch: `scratch/umbrella-20261206/umbrella-20261206.pbs`, sha256 `77f01a18...26aa6c8`; committed byte-identical
   as `submit/aurora/umbrella-20261206.pbs` (not merged; on `ezpz-followups-20261204`).
4. **Validation.**
   - `bash -n` passes. `shellcheck` (mbph, `/opt/homebrew/bin/shellcheck`): 28 findings, 12 at warning or
     above, all SC2034. The finding set is identical to the 20261130 script's.
   - `DRY_RUN=1` with the 2346-line fake nodefile: rc 0, `v2 seat 2 OK: HEAD=e106d3aac... manifest=24576 files
     (4/rank) dp=6144 gbs=6144`, slices disjoint (`scratch/umbrella-20261206/dryrun.log`).
   - Login-node parse check (`scratch/umbrella-20261206/parse_check_seat2.py`, log next to it): seat 2's exact
     argv through the pinned `train.py` parse path in the new worktree, v2 venv on `frameworks/2026.1.0`.
     `PARSE_OK`; `training.steps=66100`; AdamW lr 1e-4; checkpoint `interval=250`, `keep_latest_k=0`,
     **`last_save_model_only=False`** (the flag is accepted); scheduler `warmup=2000`, `decay_ratio=0.15128593`,
     `decay_type=linear`, `min_lr_factor=0.0`, `total_steps=None`. LR from the built lambda: 1e-4 at 56,100,
     9.999e-5 at 56,101, 5e-5 at 61,100, 1e-8 at 66,099, 0 at 66,100.
   - `alcf-job-preflight/preflight.sh` per seat with `PREFLIGHT_SOURCE_SHA` = each pin, the job script as the
     fourth argument, `frameworks/2026.1.0` loaded (`scratch/umbrella-20261206/preflight/preflight-all.log`). The
     BADs are the known benign ones from the `9176081` relaunch: seats 0, 1, 5 untracked `logs/` (seat 0 also
     `hostfile`); seats 2, 3, 4 `blendcorpus` not importable in the v2 venv (Grain seats). Seat 2's new worktree
     passes the clean-source check. Tokenizer, torch, mpi4py, ezpz, `DataParallelMeshDims`, data list, `--login`,
     no `set -u` pass for all six. (Without `module load frameworks/2026.1.0` the overlay venvs report torch
     missing; that is the check's environment, not the venv.)
5. **Submission**, from `torchtitan-ezpz/logs`, with `9176081`'s arguments:
   `qsub -l select=2346 -r y -W tolerate_node_failures=all -o .../torchtitan-ezpz/logs/ .../scratch/umbrella-20261206/umbrella-20261206.pbs`
   gave **`9176336`** (`Q`, `large`, qtime 18:23:28 UTC); the same plus `-W depend=afterany:9176336` gave
   **`9176337`** (`H`, superseded by `9176668` at ~22:05 the same day; `9176337` was `qdel`'ed). With both queued, `qdel 9176087` and `qdel 9176081` returned 0; both are `F`.
   `9176060` (MMLU) and `9176241` (eval) were not touched.

Seat 2 in `9176337`: if `9176336` finishes the cooldown (`step-66100`), the seat loads it and exits rc 0 and its
522 nodes idle. Change seat 2 again before `9176337` starts if that happens (section 2, risks).

## Sources

- `.claude/CLAUDE.md` "Production Training Status", "v2 -- 80B", "Optimizer Constraints at Scale".
- `docs/AURORAGPT_STATE.md` 0.1, 1.3.1, 1.3.3, 2.2.4, 2.10, 2.12, 3.1.
- `docs/production/2026-12-06-umbrella-9155162.md`; `docs/journal.md` 2026-12-06 and the MDS cooldown entry (job `8747311`).
- `docs/guides/known-bugs/dcp-save-scatter-segfault-6144-ranks.md` (#115).
- `e106d3aac:torchtitan/components/optim/lr_scheduler.py`, `e106d3aac:torchtitan/components/checkpointer/base.py`.
