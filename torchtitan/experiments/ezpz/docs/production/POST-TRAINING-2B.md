# AuroraGPT-2B post-training: complete status

**Last updated: 2026-12-04** (lineage decision from the [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md); CPT/SFT/RL entries below last re-checked 2026-11-17). Every number is quoted from a run doc — links go to the source. Most recent first.

## Two post-training lineages (read first, 2026-12-04)

The 2B has two independent post-training lineages. Until 2026-12-04 this page covered only lineage A.

| | **A: gs138650 / B-series** | **B: MDS154391** |
|---|---|---|
| Dates | 2026-06 .. 2026-11 | 2026-09-23 .. 09-26 |
| Base | MDS stage-3 `global_step138650` | MDS final `stage3-mix/global_step154391` ([torch214-reproduction.md](rl/grpo/torch214-reproduction.md#executive-conclusion)) |
| SFT stack | TRL `SFTTrainer` + HF `datasets` (`rl/train_sft.py`) | native TorchTitan Grain SFT ([journal 2026-09-24](../journal.md)) |
| Stage-1 (broad) | `tulu_math_uc_mix_full` `checkpoint-900` (picked from an 8,672-step cosine run) | broad Grain SFT, 900 steps, step 600 picked (`12478590`) |
| Stage-2 (GSM8K CoT) | B2 = `outputs/sft/agpt2b-gsm8k-r1cot-2n/checkpoint-93-hf` ([`scripts/rl_grpo_b2_2n.sh`](../../scripts/rl_grpo_b2_2n.sh) L12) | `gsm8k-r1cot` 93 steps from step 600 (`12478614`) |
| Further stages | none (GRPO on B2: 0.205 -> 0.215, noise) | stage-3 STaR rejected; stage-4 MetaMath distill (`12478743`) + weight interpolation, alpha 0.65 accepted |
| Best math model | **B2** | **`agpt2b-stage4-metamath-alpha65`** |
| GSM8K harness | `scripts/eval/eval_cot_gsm8k.py` as of `a7174c4338` (2026-07): tokenizer chat template, stop string `</answer>`, first 200 test items | same script after `b6ff27f5f3` (2026-09-24): explicit AGPT prompt serialization, stop IDs `[1, 107]`, fp32 vLLM; first 200 and full 1,319 |
| Best math score | **0.205** (41/200), format 0.985 | **385/1,319 = 29.19%**, 1,295 strict-format ([stage-4 doc](../experiments/2026-09-26-agpt2b-stage4-metamath.md#capability-retention-interpolation)) |
| B2-equivalent under this harness | **B2 itself: 238/1,319 (18.04%)**, 46/200 (`12486538`, 2026-12-04, [deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)) | stage-2 ckpt 93: **43/200 (21.5%)**, 269/1,319 (20.39%) |
| IFEval prompt-strict, raw / AGPT template (2026-12-04, one job `12486545`) | `checkpoint-900` **0.255** / **0.274**; B2 0.137 / 0.159 | step 600 0.231 / **0.268**; alpha65 0.198 / 0.203 |
| Artifact on disk | B2 `checkpoint-93-hf` (SHA `6a93c1a3...`). `checkpoint-900-hf` **exists** (written 2026-11-04, SHA `001cccc6...`, the repaired re-export); a fresh export of `checkpoint-900/` reproduces that SHA byte for byte (`12486542`, `reproductions/deciding-evals-20261204/ckpt900-export-v2/repaired`) | `/lus/tegu/projects/datascience/foremans/reproductions/agpt2b-mds154391-broad-grain-sft900/stage4/accepted/agpt2b-stage4-metamath-alpha65`, weight SHA-256 `1e647d86...`; step 600 at `.../agpt2b-mds154391-broad-grain-sft900/evals/step-600/hf` |
| Docs | this page, [POST-TRAINING-PLAN.md](POST-TRAINING-PLAN.md), [exploration/](../exploration/SYNTHESIS.md), [run-ledger/](../run-ledger/00-index.md) | [journal 2026-09-24](../journal.md), [stage-3](../experiments/2026-09-25-mds154391-stage3-star.md), [stage-4](../experiments/2026-09-26-agpt2b-stage4-metamath.md), [torch214-reproduction.md](rl/grpo/torch214-reproduction.md) |

**One harness, 2026-12-04 ([deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md)).** B2 scored **238/1,319 (18.04%)** on the lineage-B GSM8K harness (stage-4 script at `65b7e175e5`, stop IDs `[1, 107]`, fp32 vLLM). alpha65 re-scored in the same campaign reproduced **385/1,319** exactly, with 1,305/1,319 generations byte-identical to Sep. Paired: 229 items only alpha65 solves vs 82 only B2 solves, exact McNemar p = 3e-17, **+11.15 pp**. B2's 41/200 and 46/200 on the first 200 items overstate it; the full set is harder. IFEval used July's lm-eval arguments on lm-eval `0.4.12` (HF backend, 0-shot, 541 prompts, `dtype=float32`); its controls reproduce July (base 0.170 vs 0.179, `checkpoint-900` 0.255 vs 0.253).

**Recommended deliverables (2026-12-04, decided):**

Packaged release dirs (paths, SHA-256s, model cards, load snippet; step 600 GSM8K 317/1,319): [2b-posttrain-release-20261204.md](2b-posttrain-release-20261204.md).

| Purpose | Use | Why | Confidence |
|---|---|---|---|
| GSM8K / math reasoning | **`agpt2b-stage4-metamath-alpha65`** (lineage B) | 385/1,319 vs B2's 238/1,319 on one harness, p = 3e-17 | High |
| General instruct | **lineage-B stage-1 step 600** (`.../evals/step-600/hf`; serve with the AGPT template, e.g. metadata view `reproductions/deciding-evals-20261204/views/step600-chat`) | IFEval 0.268 with the template, tied with `checkpoint-900`'s 0.274 (56 vs 53 discordant, p = 0.85). Keeps both deliverables on one base (`global_step154391`) and one SFT stack | Medium: a tie, picked on lineage consistency |
| General instruct, fallback | `checkpoint-900` repaired export (SHA `001cccc6...`) | Equivalent on IFEval; under the AGPT template it gives short, correct, `<end_of_turn>`-terminated answers. torch214-reproduction.md's "malformed" verdict covers the alphabet-sort task only | -- |
| Arithmetic RL | `sft_arithmetic` 8N final | Unchanged; only lineage A ran it | -- |

No single model wins both. Math specialization costs IFEval in both lineages: alpha65 is 6.5 pp below its anchor step 600 (p = 0.002), and B2 is 11.5 pp below `checkpoint-900`. If only one artifact can ship, ship alpha65 and state that cost. Retire B2 and the stage-7 reanchor (`agpt2b-stage7-reanchor900-alpha65`: equal to alpha65 on IFEval, 14 vs 14 discordant, and on GSM8K, 386 vs 385) from "best model" lists.

> **2026-12-04 (CPT, from the 2026-11-30 experiment doc):** CPT-FineWeb-Edu **finished at `step-190734`** (100%); `12485861` saved the final checkpoint 2026-12-01 08:25 UTC. On the locked 14,042-item MMLU it gained +1.74 pts on letters (paired 95% CI +0.77..+2.71) and +0.16 pts on per-token answer text (CI -0.35..+0.67) vs the MDS parent; the 64-item five-task panel showed no gain (GSM8K 3/64 vs 5/64, ARC-Easy 36/64 vs 40/64). Source: [`2026-11-30-agpt-2b-mcq-sft.md` "CPT final step 190734"](../experiments/agpt/sunspot/2026-11-30-agpt-2b-mcq-sft.md#cpt-final-step-190734). The `12485861 queued` line below is superseded.

> **2026-11-30 19:45 UTC (CPT only, read from Sunspot):** CPT-FineWeb-Edu 4N sat idle at **`step-166400` (87.2% of 190,734)** from 2026-11-20 10:12 until today: nothing was queued behind the last leg. Resubmitted as `12485852` (4N, 12h, `~/torchtitan` at `65bae8189f`); it started 18:55 UTC, resumed from `step-166400` and had saved through **`step-171000` (89.7%)** by 21:28 UTC. At ~2k steps/h the remaining ~19.7k steps need one more 12h leg after this one; `12485861` is queued behind it. The SFT/RL/eval lines below were not re-checked; the MCQ results are in [`2026-11-30-agpt-2b-mcq-sft.md`](../experiments/agpt/sunspot/2026-11-30-agpt-2b-mcq-sft.md).
>
> **2026-11-17 03:45 UTC (CPT only, read from Sunspot):** CPT-FineWeb-Edu 4N frontier **`step-143200` (75.1% of 190,734)** in `~/torchtitan/outputs/outputs/checkpoints/agpt-2b-cpt-fineweb-edu-n4-gbs64`. `12483856` ended at its 12h walltime (`Exit_status=-29`); continuation `12484193` (`cpt-fwe-4n`, 4N) started 03:39 UTC. The SFT/RL/eval lines below were not re-checked.

> **One-line status (2026-11-15):** CPT-FineWeb-Edu 4N at **111.2k/190.7k (58.3% budget, `12483856 R` MFU 15.8% tps 4625 healthy, step-111200 `23G` frontier, 556 ckpt dirs)** — `12h` walltime (`99e918b342`) healthy, resumed from `step-100000` at `01:31 UTC`, `+11.2k` steps in `06:04` (`~1.9k steps/hr`). HF converts at `74000/74200` `3.7G` verified; Sunspot `~/torchtitan/outputs/hf*` empty — next convert at 112k gate. Raw CPT CoT `0/200` pre-SFT expected; B2 `0.205` remains best CoT.

---
## 2026-11-15 — CPT 111.2k/190.7k (58.3%) chain healthy, frontier advanced

**CPT-FineWeb-Edu 4N** (`agpt_2b_mds_mix_owm_edu_6040` `60/40 FineWeb-Edu`, `PPN=8 GBS=64 seq=8192`, `100B=190734` steps): `12483856 R` `step-111200` `23G` `32/32` shards `556` ckpt dirs, **`58.3%` of `100B` budget**, `MFU 15.8%` `tps 4625` `tflops 47.03` healthy. Resumed `01:31 UTC` from `step-100000` (`checkpointer.folder ./outputs/outputs/checkpoints/agpt-2b-cpt-fineweb-edu-n4-gbs64 at step 100000 (fault-tolerance restart)` — `outputs/checkpoints` symlink fix active). Walltime `12:00:00` (`stime 07:29:06`, `06:04` elapsed, `~05:56` remaining), `4N` `x1921c1s[0,2,3,4]b0n0` `datascience/workq`. Validation loss `12.53` at `111200` (flat `12.53-12.60` since `110700`).

**Next chain action:** `qsub -l select=4 -l walltime=12:00:00 -v NHOSTS_TRAIN=4 torchtitan/experiments/ezpz/scripts/cpt_fineweb_edu_4n.sh` at `~13:29 UTC` expiry — resumes from `step-~122k` (`CKPT_DIR` auto-resume, `CKPT_INTERVAL=200`). No watcher requeue; manual hop required. `sync/walltime` verified: `cpt_fineweb_edu_4n.sh#PBS -l walltime=12:00:00`, `VENV xpu-torch216-sync-5a7a622f16` with `LD-first` (`grain 0.2.18 ok`), `MDS_ANNEAL_BASE /lus/tegu/.../agpt-2b-mds-gs138650/step-0` `.metadata` exists, `fineweb-edu-100BT/sample/100BT` `140 parquet` `16 shards`.

**Sync note:** Sunspot `~/torchtitan HEAD 2872f71e (ezpz-grain-sft-cot)` = `origin/ezpz 0c47bbf43a (PR #88 merged)` on this lane — `0c47bbf43a` is a docs/ci merge (`lychee` re-trigger + `eval_cot_gsm8k.py` unused import drop), no CPT code delta; `HEAD..origin/ezpz` is 5 docs-only commits. Local `/Users/sam/projects/.../torchtitan HEAD 2872f71e` matches Sunspot. `POST-TRAINING-PLAN.md` is an **untracked local file** (`git status untracked`) — exists on disk but never committed to `origin/ezpz`; authoritative plan lives in `POST-TRAINING-2B.md` phases + `cpt/README.md`.

> **Superseded 2026-12-04:** `POST-TRAINING-PLAN.md` was committed on 2026-11-18 in `5c4fcf4237` ("Grain-native CPT anneal curriculum + CoT/SFT run ledger (phase 12)", `git show --stat 5c4fcf4237`). The "untracked" note above was true only on 2026-11-15.


## 2026-11-14 — CPT 75k + SFT labels + CoT baseline (in-flight)

**CPT-FineWeb-Edu 4N** (`agpt_2b_mds_mix_owm_edu_6040` `60/40 FineWeb-Edu`, `PPN=8 GBS=64 seq=8192`, `100B=190734` steps): `12483799 R` `step-75000` `~22.4G` `375` ckpt dirs, `~39.4%` of `100B` budget, `MFU ~18%` `~2k steps/hr` healthy. Chain was `600s`-poll auto-requeue on `2h` walltime (`12483735→12483799` verified); this hop still `02:00` (`E ~19:13`), next hop already `12h` (`99e918b342` synced) = `~24k steps/hop` vs `4k` churn. `HFs 74000/74200` `3.7G` `9/9` files verified (patched `config/tokenizer` omission).

**SFT labels bottleneck** — `12483770` froze `22m` building `labels` on `2.7M×8192` `add_column` `22B` Python loop (`Modify 16:36:00` frozen, `E 143`). Fixed `d351f8c204`/`36cfd634a5`/`746d98ded9`: `np.where`-batched via `add_column` not `datasets.map Manager` (`EOFError` on `PVC/FLAT`). `SFT 1N` on fresh `74000 HF` (`12483807` `ezpz launch --nproc 12 --nproc_per_node 12` after `mpiexec` `xcclCommInitRank 11` + `ImageMagick Wand 0.7.2` failures from `~/.local/bin/ezpz` not pinned `xpu-torch216`).

**CoT baseline** — raw `CPT` `73k/74k` both `0/200` `0.0 fmt` degenerate loops (`n_unclosed=200`) — expected `pre-SFT` (`CPT` never trains `\boxed{}`), not a regression. `cpt34k-gsm8k-3ep` `0.025 acc / 0.505 fmt` vs `cpt34k-distill-broad-4n` `0.000` shows format-vs-reasoning gap. Meaningful `CoT` gates on `SFT final/` (`submit_cot_eval.sh`).

**Eval infra** — `MMLU vLLM` `level_zero 40` `63G OOM` (`compute_topk_scores`) unfixable on `Sunspot XPU` — `Aurora`-only, documented. `CoT GSM8K` `vLLM fp32` works (`73k/74k` `200/200` processed).

## 2026-11-12 — CPT 34.3k/190k healthy + pretok landed (broad SFT parked to 50k)

CPT-FW-Edu 4N (`agpt_2b_mds_mix_owm_edu_6040` 60/40 FW-Edu, `PPN=8 GBS=64 seq=8192`, 100B=190734 steps) now `12483437 R 00:34` `step 34298 loss 1.93 MFU 17.1%` `tps 4,571` — **17.8% of 100B budget**, healthy (MFU recovered 13.4%->17.1% across chain `12483388 step 26742` -> `12483416 32800->33303` -> `12483437`). Chaining every `02:00` via `afterany 12483446 H` to 50k then general SFT; latest on disk `step-34200`. Eval at `step-17000` was `0.000` GSM8K-CoT by design (pure CPT, no `chat_template`) vs B2 `0.205` which required stage-1 SFT first — not a regression. Narrow SFT-on-CPT (`agpt2b_b2v2_distill_cot_2n.sh` on CPT-17000 HF, LR 2e-5 3ep GBS 384) scored **0.015** vs B2 `0.165` — format collapse on FW-Edu-shifted manifold, hparams not CPT evidence.

> **Note 2026-12-04 (B2 0.165 vs 0.205):** no doc gives a job ID, JSONL path or date for the `0.165` re-score. Its only description, "preserved `ep3-ckpt93-b2`" ([POST-TRAINING-PLAN.md](POST-TRAINING-PLAN.md)), does not match B2's path `outputs/sft/agpt2b-gsm8k-r1cot-2n/checkpoint-93-hf` ([`scripts/rl_grpo_b2_2n.sh`](../../scripts/rl_grpo_b2_2n.sh) L12); it is closer to the B2v2 default `outputs/sft/agpt2b-b2v2-distill-cot-2n-ep3`, which `ecb15198bd` (2026-11-11) changed so the CPT lane would stop writing into it. Keep **0.205** as B2's score of record. The 0.04 gap is ~1 SE of a difference at n=200; lineage B's same-recipe stage-2 scored 43/200 = 0.215 ([journal 2026-09-24](../journal.md)). **Unresolved:** to settle, re-score `agpt2b-gsm8k-r1cot-2n/checkpoint-93-hf` with the current `eval_cot_gsm8k.py` and record the job ID (deciding experiment 1 above).

Pretok **landed**: `_pretokenize_distill_cot_mix_1n.sh` job `12483443` `Exit` (NPROC=1, `rl-monarch-torch214-locality-20261001`, bypass `ezpz_setup_job` MPI wrapping, `LOG_DIR=logs/pretokenize-distill-cot-mix-<id>`) — `91,481 rows -> 36,934 packed seqs @8192` (3.4G, `dataset_info.json` + 8x `data-*.arrow`), mix-cache **hit** `cba5c64` in 5.8s (6 prior jobs e.g. `12483441` segfaulted at NPROC=1 via `3553055 Segmentation fault` until VENV-path fix). Broad SFT via `sft_distill_cot_4n.sh --pretokenized_dataset /tegu/datasets/agpt2b-distill-cot-mix-len8192` now **ready but parked** to CPT 50k per `POST-TRAINING-PLAN.md` phase ordering — no training until 50k checkpoint converts to HF.

> **Note 2026-12-04 (mix composition):** the artifact from `12483443` is **OpenThoughts-114k-decontam + OpenR1-Math-220k-decontam, 50/50**, not OpenThoughts + `gsm8k-r1cot`. Code: `rl/datasets_sft.py` `_build_distill_cot_mix` (L1262-1294, `component_names=["OpenThoughts-114k-decontam", "OpenR1-Math-220k-decontam"]`), unchanged since `ba55af0187` (2026-10-16), i.e. before this pretok ran; the pretok launcher `rl/scripts/sft/_pretokenize_distill_cot_mix_1n.sh` L19-25 says the same. Every "OpenThoughts + gsm8k-r1cot" statement on this page is wrong. The 91,481 row count is not reconciled with the 114k + 220k sources (decontam and `DISTILL_MAX_THINK_CHARS=16000` drop rows); **unresolved** until the SYNTHESIS A0 artifact audit (`load_from_disk` + per-source counts) is run.

---

## Deliverables — use these

> **Superseded 2026-12-04:** this table predates the lineage comparison. Use the "Recommended deliverables" table in [Two post-training lineages](#two-post-training-lineages-read-first-2026-12-04). B2 stays the best *lineage-A* math model and is not a deliverable. `checkpoint-900-hf` exists (re-exported 2026-11-04, weights SHA `001cccc6...`) and is the general-instruct fallback behind step 600 ([deciding evals](../experiments/agpt/sunspot/2026-12-04-2b-posttrain-deciding-evals.md#outcome)). The arithmetic "~0.9" is a curve reading; see the note under the RL table below.

| Purpose | Checkpoint | Why |
|---|---|---|
| **CoT / math reasoning** | **B2 = `checkpoint-93`** | 0.205 GSM8K-CoT, format 0.985. Best of everything tried; drift-proof under GRPO |
| **General instruct** | **`checkpoint-900-hf`** | IFEval prompt-strict 0.253 and base-LM intact. Also B2's stage-1 model |
| **Arithmetic (RL)** | `sft_arithmetic` 8N final | accuracy_reward ~0.4 → ~0.9 over 1000 GRPO steps |

> [!WARNING]
> **Do NOT use `checkpoint-8672`.** It is the final checkpoint of the full-mix run and catastrophically forgot: hellaswag 0.593 → **0.273**, arc_easy 0.694 → **0.298** — at or near random chance. Use `checkpoint-900` from the same run. The recipe page's header once called 8672 "the deliverable" — fixed 2026-08-16; its own body was always right.
Base for everything below is the MDS stage-3 checkpoint `global_step138650` (not a distinct artifact — the 2B MDS is one continuous 140k-step run whose "stages" are data-mix transitions) unless noted.

---

## 2026-11-11 — Sunspot CPT-FineWeb-Edu 4N + pretok + GRPO launched — _provisional, jobs live_

CPT-FineWeb-Edu 4N (`agpt_2b_mds_mix_owm_edu_6040` 60/40 FineWeb-Edu, `PPN=8 GBS=64 seq=8192`, 100B=190734 steps) chain `12483048 0→4091 → 12483075 4091→7869 → 12483245 7800→10143+ R` (walltime 02:00 chained, ckpt every 200, base `gs138650/step-0`, VENV `xpu-torch216-sync-5a7a622f16`) — new low **loss 1.856 at 10108** MBH, MFU 18.16%, `~5.3%` of budget. Pretok `12483253 R -- 1N` (`_pretokenize_distill_cot_mix_1n.sh` 50/50 OpenThoughts+gsm8k-r1cot → `/tegu/.../len8192 num_proc=4`, gate `dataset_info.json`+`[decontam]`) unblocks stage-2 SFT `sft_distill_cot_4n.sh`. GRPO `12483252 R -- 3(2+1) 06:00` on B2 `checkpoint-93-hf 0.205` (`gs=8 lr=5e-6 100 steps`) — Monarch TorchStore+XPU [monarch.md](rl/monarch.md). SFT narrow `12483074 10/10 11.02→10.72 completed`. _Provisional_: `R` numbers not exit-verified; finalize on `12483245/252/253` exit with pretok `dataset_info.json`+decontam + GSM8K-CoT delta vs `B2=0.205`. Journal: [journal](../../docs/journal.md).

> **Note 2026-12-04:** "50/50 OpenThoughts+gsm8k-r1cot" above is wrong; the pretok built OpenThoughts + OpenR1-Math-220k (see the 2026-11-12 note). Sunspot stdout `~/torchtitan/rl-grpo-b2-2n.o12483252` records a preflight failure. The launcher could not find the B2 `checkpoint-93-hf` model files.

---

## 2026-11-05 — 16N Sunspot fanout wired (CPT now executing, see 2026-11-11 above)

`685ce083b` fans Sunspot to 16N: `scripts/cpt_fineweb_edu_4n.sh`, `cpt_olmo25_dolmino75_4n.sh`, `sft_distill_cot_4n.sh`, `rl_grpo_b2_2n.sh`, plus `sft_distill_cot_pretok_8n.sh` / `_pretokenize_distill_cot_mix_1n.sh`. CPT already streams correctly — Grain (`olmo-mix-1124` / FineWeb-Edu via `torchtitan/datasets`) streams + tokenizes on the fly with no pre-tokenize step and is verified for pre-training/CPT at 2N/8N. **SFT does not use Grain.** SFT goes through TRL `SFTTrainer` / HF `datasets` (`torchtitan/experiments/ezpz/rl/datasets_sft.py` → `train_sft.py`), which re-tokenizes the whole mix at job start and builds HF arrow caches per rank — that path hit both the multi-rank HF cache coherency race and the `~8.5h` re-tokenize walltime at 93M rows (killed `12470281`), so the distill mix was shelved 2026-11-04. The fanout fixes only the SFT data path: `train_sft.py --pretokenize_to` runs once, then training loads `input_ids` via `load_from_disk --pretokenized_dataset` (`skip_prepare_dataset` when `input_ids` present) from shared `/tegu/datasets/agpt2b-distill-cot-mix-len8192` — no HF streaming cache on compute, `HF_DATASETS_OFFLINE=1`.

Wiring repairs `40b29ca`/`d551d04`/`927dd1e`/`d49706b`/`d962fd6`/`39e65d9`/`4867112` fixed VENV (`xpu-torch216` for CPT vs LD-first for RL consolidate), HF consolidate, and `--optim.` tyro namespace. Pre-tok `NPROC 32→16→8→4` (`15f3e19`/`3665e3a`/`11df0ee3a`) fixed `SIGBUS`/`SIGSEGV` on `distill pack`. Scripts present on HEAD; gate is verified `dataset_info.json` + `[decontam]` counts before training jobs start. Monarch XPU gate unchanged — see [monarch.md](rl/monarch.md) (`12479177` 40/40 auto→Gloo Exit 0). Full wiring in [journal 2026-11-05](../../docs/journal.md).


<a id="b2v2----stronger-stage-2-sft-on-ckpt-900-2026-11-04"></a>

## 2026-11-04 — B2v2: more stage-2 epochs on the same narrow data hurts

**Question:** B2 got 0.205 with 3 epochs on 7.4k gsm8k-r1cot examples (93 steps). Can more epochs on the same narrow data lift the ~0.2 ceiling?

**Answer: no — it went backwards.** Training looked healthy; eval halved. Same failure mode as every single-stage rebuild.

| Checkpoint | CoT acc | Format | Gen len | Unclosed | vs B2 0.205 |
|---|---:|---:|---:|---:|---|
| B2 = `checkpoint-93` | **0.205** | 0.985 | 282 | ~0 | — |
| B2v2 ep3 final (6 steps) | **0.09** | 0.86 | 416 | 22 | **-0.115** |
| B2v2 ep6 final (12 steps) | **0.105** | 0.91 | 378 | 15 | **-0.10** |

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "GSM8K-CoT accuracy, B2 vs B2v2"
    x-axis ["B2 checkpoint-93", "B2v2 ep3 final (6 steps)", "B2v2 ep6 final (12 steps)"]
    y-axis "CoT acc (fraction)" 0 --> 1
    bar [0.205, 0.09, 0.105]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "GSM8K-CoT format rate, B2 vs B2v2"
    x-axis ["B2 checkpoint-93", "B2v2 ep3 final (6 steps)", "B2v2 ep6 final (12 steps)"]
    y-axis "Format (fraction)" 0 --> 1
    bar [0.985, 0.86, 0.91]
```

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "Mean generation length, B2 vs B2v2"
    x-axis ["B2 checkpoint-93", "B2v2 ep3 final (6 steps)", "B2v2 ep6 final (12 steps)"]
    y-axis "Gen len (tokens)" 0 --> 500
    bar [282, 416, 378]
```

Eval: 200-problem GSM8K-CoT, `temperature 0.0 max_tokens 768`, `frameworks/2026.1.0 vLLM 0.26 XPU fp32` on Sunspot `workq`. Jobs **12482572** (`x1922c4s2b0n0 00:01:38`) and **12482573** (`x1922c4s5b0n0 00:01:39`), both `Exit_status=0`. Artifacts live under `/lus/tegu/projects/datascience/foremans/projects/saforem2/torchtitan`. The original logs `submit_cot_eval.sh.o12482572` and `submit_cot_eval.sh.o12482573` both record `COT-EVAL EXIT rc=0`. The per-item JSONL files `outputs/evals/cot/gsm8k-cot-b2v2-ep{3,6}-final.jsonl` contain 18/200 and 21/200 correct, with 172/200 and 182/200 passing the format check. Also see [journal](../../docs/journal.md) for the eval LD fix chain.

**Run:** 2N Sunspot, `torchtitan/experiments/ezpz/rl/scripts/sft/agpt2b_b2v2_distill_cot_2n.sh`, base `outputs/sft/agpt-2b-gs138650-tulu-math-uc-mix-8n-gbs6144/checkpoint-900-hf`, TRL `SFTTrainer` FSDP `full_shard`, LR 2e-5 cosine, batch 2 / GAS 8 / seq 2048 (GBS 384), 3→6 epochs (6→12 steps), `dataset_num_proc=8`, bf16, `save_strategy=epoch`. W&B **`xakno7kg`** (ep3) / **`ur6pqqhp`** (ep6), checkpoints at 2/4/6+final and 2/4/6/8/10/12+final. Loss 0.8069, acc 0.8198 — descends cleanly.

**Original intent was the broad distill mix:** `distill_cot_mix` = 50% OpenThoughts-114k-decontam + 50% gsm8k-r1cot (frontier CoT, GSM8K-test-decontaminated, same `<think>/<answer>\boxed{}` envelope, mix-spec tunable). **Shelved 2026-11-04 on the TRL SFT path** — OpenThoughts streaming + multi-rank HF arrow-cache coherency fails at 2N (rank 0 writes new cache, others look for old shards) plus 429 storms. Fell back to `gsm8k-r1cot` alone for this test (Grain for CPT is not affected). Pre-tokenize to re-enable — see 16N fanout above.

> **Note 2026-12-04:** the registered `distill_cot_mix` is 50% OpenThoughts-114k-decontam + 50% **OpenR1-Math-220k**-decontam (`rl/datasets_sft.py` L1262-1294), not `gsm8k-r1cot`. See the 2026-11-12 note.

**Env fixes (5 commits 2026-11-04, `git log -- rl/scripts/sft/agpt2b_b2v2*`):** venv (`ezpz_get_job_env` clobbered `VIRTUAL_ENV` to stale `xpu-torch214` without `trl`; fixed to `rl-monarch-torch214-locality-20261001`, verified `import trl`), LD (`${VENV}/lib` UR/SYCL must win over system oneAPI 2026.0), `dataset_num_proc` 32→8 (16 OOMs in `map`), HF cache race, staged `~/stage/utils.sh` (no outbound net on compute).

**Takeaway:** do not extend narrow stage-2 further. Same verdict as B3/B4 below.


---

## 2026-08 — B3/B4: every single-stage rebuild failed

After B2's two-stage result, we tried to do it in one shot. All collapsed — varying mix weights, length filtering, and sequence length did not help.

| Run | What varied | Outcome |
|---|---|---|
| **B3** — [instruct+CoT mix](sft/agpt/2b-mds/b3-instruct-cot-mix/design.md) | tulu + OpenR1 0.25 in one SFT, seq 8192 | **0.05** — long-CoT dilution |
| **B4a** — [finish-and-reweight](sft/agpt/2b-mds/b4-finish-and-reweight/README.md) | bolt B2's finishing stage onto B3 base | **0.02**, format 0.26, 133/200 unclosed |
| **B4b** — [finish-and-reweight](sft/agpt/2b-mds/b4-finish-and-reweight/README.md) | reweight gsm8k-r1cot→0.40 + length-filter, seq 4096 | **0.065** — fixed the symptom, not the accuracy |

```mermaid
---
config:
  fontFamily: "Iosevka25, Iosevka, monospace"
  xyChart:
    width: 900
    height: 260
  themeVariables:
    xyChart:
      backgroundColor: transparent
      titleColor: "#838383"
      xAxisTitleColor: "#838383"
      xAxisLabelColor: "#838383"
      xAxisTickColor: "#838383"
      xAxisLineColor: "#838383"
      yAxisLabelColor: "#838383"
      yAxisTitleColor: "#838383"
      yAxisTickColor: "#838383"
      yAxisLineColor: "#838383"
      plotColorPalette: "#2196F3"
---
xychart-beta horizontal
    title "GSM8K-CoT accuracy, single-stage rebuilds B3/B4"
    x-axis ["B3 instruct+CoT mix", "B4a finish-and-reweight", "B4b reweight+length-filter"]
    y-axis "CoT acc (fraction)" 0 --> 1
    bar [0.05, 0.02, 0.065]
```

B4b is the sharpest datapoint: it restored format (0.86) and verbosity (gen_len 611, 27 unclosed) to healthy levels and still only moved 0.05→0.065. Run-on style was a symptom, not the cause. B4a is explicitly refuted — a short finishing stage cannot un-teach a verbose base. B2v2 above is the same story with more epochs instead of a new base: training metrics healthy, eval halved.

---

## 2026-07 — B2: two-stage SFT is how 0.205 happened

The only recipe that worked. General math first, then narrow GSM8K CoT — not both at once.

- **Stage 1:** `global_step138650` → `tulu_math_uc_mix_full` (full OpenMathInstruct-2, 53.3M seqs, 1 epoch, seq 1024, 8N) → `checkpoint-900`. This is the general-instruct deliverable: IFEval prompt-strict **0.253**, base-LM intact. The final ckpt `8672` forgot (see warning above) — long cosine kept LR >1e-5 for ~4000 steps on narrow math.
- **Stage 2:** `checkpoint-900` → `gsm8k-r1cot` (7.4k ex, 93 steps, 3 epochs, LR 2e-5 cosine) → `checkpoint-93` = **B2: 0.205 CoT, format 0.985, gen_len 282**. Every single-stage variant on the same base landed 0.02–0.065 — a 3–10x gap.

B2 is also drift-proof under GRPO (format held 1.000 for 100 steps) — see RL below.

> **Note 2026-12-04 (what each stage contributes):** stage-1 was scored. `checkpoint-900-hf` got **0.15** accuracy with format **0.00** on the July harness ([rl/plans/cot.md](rl/plans/cot.md#results-so-far-2026-07-20)); a 16-step stage-2 then got 0.16 / 0.955, and B2's 93 steps 0.205 / 0.985. Lineage B measured the same split: broad stage-1 step 600 = 52/200 (26.0%) with 0% envelope, stage-2 = 43/200 (21.5%) strict with 98.5% format ([journal 2026-09-24](../journal.md)). Both lineages agree that **stage-2 installs the envelope and adds little or no accuracy**; most of the accuracy is already in stage-1. Neither shows stage-2 *lowering* accuracy: lineage B's 26.0% is scored without the envelope and 21.5% with it, so the two numbers use different extraction. **Unresolved:** to settle whether stage-2 costs accuracy, score stage-1 step 600 and stage-2 ckpt 93 with one extractor (the envelope-free one) on the full 1,319. The "stage-2 on GSM8K data" step does not raise the ceiling; new data (MetaMath, +8.8 pp) did ([stage-4 doc](../experiments/2026-09-26-agpt2b-stage4-metamath.md)).

---

## 2026-06 to 2026-07 — Stage-1 SFT: how we got the base for B2

| Run | What varied | Outcome |
|---|---|---|
| [metamathqa-729](sft/agpt/2b-mds/tulu_math_uc_mix/README.md) | tulu 0.65 / metamathqa 0.15 / ultrachat 0.20, seq 1024, 3 ep | **Complete.** IFEval 0.1645→**0.2440** (+8pp, ~4–5σ); base-LM unchanged; GRPO smoke 0.117→**0.922** |
| [full big-mix](sft/agpt/2b-mds/tulu_math_uc_mix_full/README.md) | full OpenMathInstruct-2, 53.3M seqs, 1 ep (~54B tok) | **ckpt-900 is the deliverable** (IFEval 0.253, intact). **ckpt-8672 catastrophically forgot** |
| [v2-256n](sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md) | same recipe, v2 production base (`step92859`, 4.674T) | **Not delivered** — blocked on 32N oneCCL scale crash (2N smoke green 2.08→1.7, 32N deterministic GPU fault, jobs 12470254/258/262) |

**Lesson from ckpt-8672:** LR 2e-5 stayed above 1e-5 through step ~4350 (cosine only bites in the second half), so ~4000 steps on a narrow math distribution destroyed general capability. The 729-step run survived *because* it stopped early — that stop was load-bearing, not designed. **Rule: cap full-mix SFT at O(1000) steps or drop LR substantially.**

> **Note 2026-12-04 (IFEval baseline 0.1645 vs 0.179):** both are `global_step138650`, from two separate lm-eval runs: 0.1645 from allocation `12468471` (2026-06-10, lm-eval 0.4.10 + transformers 4.50.1; [ifeval.md](sft/agpt/2b-mds/tulu_math_uc_mix/evals/ifeval.md)) and 0.179 from `outputs/evals/aurora2b-ifeval-20260717-*` (2026-07-17; [full-mix evals](sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/README.md#ifeval-instruction-following----the-actual-sft-target)). Instruction-level scores agree (0.289 / 0.2890); prompt-level differs by 0.0145, below the +/-0.016 stderr. Treat the baseline as ~0.16-0.18; the +7-8 pp SFT gains hold against either. **Unresolved** which is exact: the July run's backend versions are not recorded. To settle, re-run base and `checkpoint-729-hf` back-to-back in one job.

---

## 2026-06 to 2026-09 — RL / GRPO: format, not accuracy

Two working XPU stacks. TRL+vLLM-server is validated to 3N/24 ranks; **Monarch+TorchStore+vLLM (2-tile) is what every agpt-2b LoRA and the whole CoT campaign actually ran on.** Both are real — different workloads. Operator guide: [monarch.md](rl/monarch.md) (current) and [trl.md](rl/trl.md) (legacy, deprecated for new runs).

| Run | Task | Outcome |
|---|---|---|
| [sft_arithmetic 8N](rl/grpo/aurora2b/sft_arithmetic/README.md), 1000 steps | sum_digits | **accuracy_reward ~0.4 → ~0.9** — a genuinely solved task |
| SFT-vs-baseline smoke | sum_digits | SFT-729 last-10 **0.922** vs baseline **0.117** (7.9×) |
| v4 / v5 / v6 difficulty study | alphabet_sort | lever is **task difficulty, not LR** |
| [beat-v5 sweep](rl/grpo/beat-v5-sweep.md) (lr / rank / batch) | alphabet_sort | all three plateau at **0.24–0.25** mean |
| [ceiling-attack](rl/grpo/ceiling-attack.md) | alphabet_sort | componentized reward → **0.667 cross-scored, +168%** |
| [CoT stage 2](rl/plans/cot.md), weak base | GSM8K CoT | **reward-hacking**: reward 0.118→0.217 while accuracy 0.16→**0.105** |
| [gated GRPO on B2](rl/plans/cot.md), 100 steps | GSM8K CoT | format held **1.000**; accuracy **0.205→0.215 (noise)** |

> **Note 2026-12-04 (sum_digits 0.76 vs ~0.9):** two statistics of the same run (W&B `7ktk55uz`). "~0.4 -> ~0.9" is read off the EWMA-smoothed (alpha 0.03) accuracy curve in the [run README](rl/grpo/aurora2b/sft_arithmetic/README.md#what-to-look-for); "acc 0.76" is the raw last-10-step mean in the [GRPO index](rl/grpo/README.md#index) "Reward (last 10 mean)" column (reward 1.26). Quote **0.76 (last-10 raw mean)** as the final number. **Unresolved:** the exact EWMA endpoint; to settle, recompute both from `outputs/grpo/aurora2b-sft-arithmetic-8n/checkpoint-1000/trainer_state.json`.

**Three findings worth carrying:**

1. **The plateau was the reward function, not capacity.** Four runs varying LR, rank, batch all plateau at 0.24–0.25. Componentizing the reward (format/completeness/order) reached 0.667 on the same metric, re-scored offline with v5's own char-ratio reward. **Rule: always re-score a shaped reward on the shared original metric.**

2. **Reward-hacking is real and was caught.** Reward rose while eval accuracy fell and format bled 0.955→0.635. Root cause: down-weighting format 0.2→0.05 ("it's saturated") removed a guardrail the *SFT*, not the reward, had been holding up.

3. **The hack was downstream of a weak cold-start, not GRPO.** Gating the reward drove it to 0.000, revealing **95% of rollouts had no `<think>` block and 20% echoed the exemplar's `\boxed{5}`**. On strong B2 the identical setup is drift-proof.

**What RL bought, and did not:**

- **Bought:** a working in-tree XPU GRPO capability (zero core edits); one solved task; format perfection with no drift; +168% shaping result; **RL-as-an-SFT-probe** — convergence speed cleanly separates checkpoints.
- **Did not buy:** any GSM8K-CoT accuracy gain. At ~20% solve rate with `group_size=4`, most groups are all-wrong, so the advantage is zero. No LoRA adapter has been promoted to a production checkpoint.

> [!NOTE]
> **XPU landmine before any RL run:** `generator.model_dtype=float32` — bf16 through vLLM makes agpt-2b emit gibberish (vocab 256000 + ffn 11008 accumulate enough bf16 error to flip greedy argmax, compounding over decode; ~30% slower but correct). Also: attention `flex` with `max_autotune=False`, reward `similarity_power=1`, `--no-drop-zero-std-reward-groups` (without it, cold-start groups are all dropped and no train step fires).

**Validated infra:** Sunspot two-host `12479177` (40/40 rollouts v0–3, 4 pushes/pulls, 3 finite updates, DCP checkpoints, Exit 0) — see [monarch.md](rl/monarch.md) and [journal 2026-09-30](../../docs/journal.md). TRL was last validated 2026-07-06 (`trl.md`) — not running now.

---

## Findings worth carrying

- **Structure beats mix.** B4b restored format/verbosity and still only moved 0.05→0.065. Style was a symptom. B4a: a short finishing stage cannot un-teach a verbose base. B2v2: more epochs on the same narrow data also hurt.
- **More SFT tokens on narrow data actively hurts.** The full-mix 4000-step run and B2v2's extra epochs both degraded despite healthy training metrics. Early stopping was load-bearing.
- **~0.2 is near this base's GSM8K-CoT ceiling.** Two-stage SFT at 0.205; GRPO on B2 at 0.205→0.215 (noise); every alternative at 0.02–0.105. The next lever is a stronger cold-start or a larger/math-pretrained base — not recipe tuning.

> **Superseded 2026-12-04 (both bullets above):** "~0.2 is near this base's ceiling" is refuted for MDS 2B by lineage B: MetaMath GSM distillation + interpolation took a B2-equivalent from 20.39% to 29.19% on the full test set ([stage-4 doc](../experiments/2026-09-26-agpt2b-stage4-metamath.md)), on base `154391` rather than `138650`. "Structure beats mix" holds only in its narrow form: single-stage mixes B3/B4 failed. It does not mean stage-2 creates accuracy; stage-2 mostly installs the envelope (see the B2 note above). The lever that worked was new math data on top of a broad stage-1.

---

## Next steps — what to do, and what not to

1. **Run the pre-tokenized distill mix.** This is the only open path that adds *new* CoT data under the proven two-stage structure: `OpenThoughts-114k-decontam × gsm8k-r1cot` via the 16N fanout (`scripts/sft_distill_cot_4n.sh` + `_pretokenize_distill_cot_mix_1n.sh`, `685ce083b`). Gate: verified `/tegu/datasets/agpt2b-distill-cot-mix-len8192` (`dataset_info.json` + `[decontam]` counts) on Sunspot; then train — do not invent a new single-stage mix.
2. **If continuing RL on B2, raise LR and group size.** Format now holds 1.000 under GRPO, so it is safe to increase LR to 5e-6–1e-5 and `group_size` to 8–16 for denser gradients. Separate open item: re-run ckpt-900 GRPO with more walltime — it previously hit 6h at ~step 20 and never converged.
3. **Do NOT attempt further single-stage SFT rebuilds.** Refuted across B3/B4a/B4b and now B2v2 (more narrow epochs also hurt). Either extend *within* B2's two-stage recipe with new broad data (item 1), or move to a larger / math-pretrained base — both are larger lifts, scope separately.
> **Note 2026-12-04:** item 1's mix is OpenThoughts x **OpenR1-Math-220k**, not `gsm8k-r1cot` (`rl/datasets_sft.py` L1262-1294). Its default base `checkpoint-900-hf` exists (re-exported 2026-11-04; [sft/README.md](sft/README.md)). The deciding experiments ran on 2026-12-04 and picked lineage B; read [Two post-training lineages](#two-post-training-lineages-read-first-2026-12-04) before items 1-3.

4. **Known blocker — v2-256n 32N oneCCL scale fault.** Same recipe on the completed 4.674T base is blocked at 32N (2N smoke green, 32N deterministic GPU fault, jobs 12470254/258/262). Comparison to gs138650 SFT stays open but unblockable until the fault is fixed; see [v2-256n README](sft/agpt/2b-v2-256n/tulu_math_uc_mix/README.md).

---

## Appendix — known doc inconsistencies (all resolved 2026-08-16)

Recorded 2026-08-13 so readers aren't misled. Kept (struck) for audit trail — two were not errors at all.

- ~~`tulu_math_uc_mix_full/README.md` calls `checkpoint-8672` "the deliverable" in its header and "NOT 8672" in its body.~~ **RESOLVED** — header now says NOT the deliverable (hellaswag 0.593→0.273); body was right.
- ~~The [SFT index](sft/README.md) does not list B3/B4 and points at forgotten 8672.~~ **RESOLVED** — warning block now records the 8672 fix and explains why B3/B4 live here, not in that table (different row shape — ablations, not base→recipe pairs).
- ~~v2-256n "blocked" in SFT index and "in progress" in its README, same day.~~ **RESOLVED by checking disk** — `outputs/sft/agpt-2b-v2-256n-tulu-mix-32n-gbs6144/` has zero `checkpoint-*` dirs, so "checkpoint-100 saved" did not survive. README now reads NOT DELIVERED.
- ~~`rl/trl.md` still says the Monarch path is "blocked" (2026-07-06)~~ **RESOLVED** — corrected at [`rl/trl.md`](rl/trl.md#what-this-does-not-solve); Monarch verified working 2026-07-19.
- ~~"B1" is never defined~~ **RESOLVED: there is no B1, and that is correct.** The B-series labels CoT experiments; B2 (two-stage) was the first. Single-stage runs above predate the naming — referred to by recipe, not B-number. Not renumbered to avoid breaking cross-references.
- ~~400-step `cot-long` **never evaluated**; "likely drifting" is an inference.~~ **RESOLVED — measured, and the inference was wrong.** LoRA checkpoints gone, but `rollout_samples.jsonl` survived (6,337 scored rollouts, `AnswerCorrectReward` per sample). Accuracy 0.069→~0.17 over ~120 steps then flat to 400 (held-out 0/20→5/20); format 0.88–0.99. No drift — apparent collapse was `ThinkFormatReward` reading only `content` while vLLM split `<think>` into `reasoning_content`. Full table in [`rl/plans/cot.md`](rl/plans/cot.md); scorer at [`rl/scripts/score_rollouts.py`](../../rl/scripts/score_rollouts.py).
