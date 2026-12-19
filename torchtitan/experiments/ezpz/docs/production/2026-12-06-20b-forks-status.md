# 20B fork chains -- status after umbrella `9155162` (2026-12-06)

> [!IMPORTANT]
> As of 2026-12-06, three active 20B chains were forks: the `from3000` fork, the 20B-512 `fixedpos`
> fork from `step-10800`, and the 20B-256 `fixedpos` fork from `step-20900`.
> All three trained in `9176336` (2026-12-10 00:30 -> 2026-12-11 00:30 UTC, walltime):
> 20B-512 `step-12300` -> `step-12900`, 20B-256 `step-25200` -> `step-25800`,
> `from3000` `step-4300` -> `step-4700` (heads on disk, verified 2026-12-12).
> `9176336` ran the uninstrumented pins; the continuation `9176668` (still `Q`
> on `large` as of 2026-12-12) runs the three 20B seats on the token-count
> backport clones (20B-512 and `from3000`: `8a0369541`; 20B-256: `a930ae5b2`).
>
> - **20B-512 `fixedpos`**: better than its parent. Validator loss at step 10,900 is
>   2.4651, against 2.5029 for the parent. It trained through the old NaN at 11,101.
>   It still trails 20B-256 by 0.023-0.030 at matched tokens.
> - **20B-256 `fixedpos`**: continues its parent with no break, and passed the
>   22,740 NaN. It is the best 20B chain at every matched token count.
> - **`from3000`**: about level with its parent at the same step. On 0-shot evals
>   it trails by 0.010-0.016 at step 3,200 and is level by step 4,000. It has not
>   yet reached the steps where the parent went wrong. Its step-3001 loss of 6.03
>   is the RoPE switch, which the fork repeated instead of avoiding (below).

![20B forks: validator loss vs tokens, and the from3000 fork against its parent](figures/20b-forks-20261206.svg)

This figure is a 2026-12-06 snapshot. See the [production index](README.md#active-runs) for later checkpoint heads.

Left: validator loss for every 20B chain against tokens. Right: the `from3000` fork
against its parent from 0.25 to 0.60T, with train loss (solid) and validator loss
(dashed). Data: [`figures/20b-forks-20261206-data.csv`](figures/20b-forks-20261206-data.csv).
Script: [`figures/plot_20b_forks_20261206.py`](figures/plot_20b_forks_20261206.py).

## Lineage

```
20B-512 base  n512-gbs12288  (steps 1 -> 10,600, LR silently decaying from ~9,087)
 |-- step-3000  -> n256-gbs12288-from3000-fixedpos         (2026-11-20, head step-4300)
 '-- step-9000  -> n512-gbs12288-constlr-from9000          (2026-08-19, LR decay fix; NaN from 11,101)
                    '-- step-10800 -> ...-constlr-from9000-fixedpos  (2026-10-20, PR #66; head step-12300)

20B-256 base  n256-gbs6144   (steps 1 -> 20,900)
 '-- step-20900 -> n256-gbs6144-fixedpos                    (2026-10-20, PR #66; head step-25200)
```

All directories are under `outputs/checkpoints/` in the production clone. Disk check:
2026-12-06. There are no other 20B fork chains. `runs/agpt-20b-n256/.../n256-gbs6144-constlr`
(steps 50-400) is a short test, not a chain.

Tokens = step x GBS x 8,192. GBS is 12,288 for 20B-512 and `from3000`, and 6,144 for
20B-256. So 20B-256 step 2N matches the tokens of 20B-512 step N.

## Summary

| Chain | Forked from, and why | Head (`9155162`) | Vs parent at matched tokens | Verdict |
|---|---|---|---|---|
| `n256-gbs12288-from3000-fixedpos` | 20B-512 base `step-3000`. To start before the data-position replay damage (89% of 20B-512 tokens were replays) and before the first loss spike at step 4,410 | `step-4300`, loss 2.573. Validator loss at 4,200: 2.5709 | Train loss is +0.036 to +0.043 above the parent at the same step (the parent's rows are replays, so they read low). HellaSwag 0.618 vs 0.614 at step 4,000 | **Same.** Too early to judge the purpose. The 4,410 spike it was meant to avoid was the RoPE switch, and the fork repeated it at 3,001 |
| `n512-...-constlr-from9000-fixedpos` | `constlr-from9000` `step-10800`. That chain went NaN from 11,101 (`8938159`), which was attributed to data replay. PR #66 restores the data position | `step-12300`, loss 2.413. Validator loss at 12,200: 2.4188 | Validator loss at 10,900: **2.4651 vs 2.5029**. Trained through 11,101 with no NaN | **Better** than its parent. Worse than 20B-256 by 0.023-0.030 at matched tokens |
| `n256-gbs6144-fixedpos` | 20B-256 base `step-20900`, the same replay fix | `step-25200`, loss 2.373. Validator loss 2.3877 | Same loss in the overlap (2.4456 vs 2.4458) | **Same as its parent, and the best 20B chain.** Passed the 22,740 NaN |

## `from3000` fork

**Why.** Journal 2026-11-20 ("Why `step-3000`"): the 20B-512 chain resumed 73 times,
and each resume restarted the data stream at sample 0, so ~89% of its tokens are
replays. "The first loss spike is at step 4410 and the oscillation starts near step
6000." `step-3000` predates most of the replay ([AURORAGPT_STATE.md](../AURORAGPT_STATE.md)
1.5.2). Seat 5 since `9107532`, pinned to `dc6c150`, with `RESUME_SAMPLES_20B3K=10653696`
(867 x 12,288).

**The step-4,410 spike was the RoPE switch, and the fork repeated it.** From W&B run
argv (`scripts/eval/rope_flavor_for_step.py`):

- Every 20B-512 run up to `0pmsn01c` (steps 3,801-4,418) ran `--config=agpt_20b`
  (complex RoPE). Every run from `tu1iseu1` (4,401) on ran `agpt_20b_real` (cos_sin).
  `step-3000` is a complex checkpoint.
- Every fork run (`s6l23kl5` ... `a1ifpc46`) ran `agpt_20b_real`. The umbrella
  hardcodes `config_suffix="_real"` for every seat
  (`submit/aurora/umbrella-20261130.pbs` L700).
- The parent's first cos_sin step logged loss 6.0298, grad_norm 19.95
  ([rope-flavor-mismatch.md](../guides/known-bugs/rope-flavor-mismatch.md) L87).
  The 50-step bin at 4,410 shows 3.16. The fork's step 3,001 logged 6.02834, grad
  norm 19.5. That is the same signature, and it answers the "Not explained yet" in
  journal 2026-11-20.

So the fork did not avoid the spike; it moved it 1,400 steps earlier. It recovered
the same way the parent did. Its checkpoints from `step-3100` on are cos_sin.
Switching back would spike again. Evals of the fork already convert with `20b_real`
(`ev-20b3k.o9157499`), so they are scored correctly. The fork still avoids the
replay: it reads samples from 10,653,696 on.

**Train loss, same step.** Each value is the median over the trailing 100 steps.
The parent's values come from the committed metrics summary (stride 10).

| Step | Tokens | Fork | 20B-512 parent | Delta |
|---:|---:|---:|---:|---:|
| 3,500 | 0.352T | 2.646 | 2.602 | +0.043 |
| 4,000 | 0.403T | 2.588 | 2.552 | +0.036 |
| 4,300 | 0.433T | 2.565 | 2.523 | +0.041 |

The parent re-read early samples on every leg, so its train loss reads low. It had
no in-process validator before step 4,500.

**Validator loss.** The fork ran from 2.7255 at step 3,100 to 2.5709 at step 4,200,
falling steadily. Against 20B-256 at matched tokens:

- Fork step 3,400 vs 20B-256 step 6,800: 2.6576 vs 2.5508.
- Fork step 4,000 vs 20B-256 step 8,000: 2.5871 vs 2.6070.
- Fork step 4,200 vs 20B-256 step 8,400: 2.5709 vs 2.6215.

The 20B-256 values swing between 2.54 and 2.62 with each replayed resume.

The two chains can also be compared at the same distance past their RoPE switches,
900 steps. The fork at 3,900 reads 2.5973. The parent at 5,300 reads 2.5413, but by
then it had trained 1,400 more steps (0.14T more tokens).

**Evals, same step** (0-shot, acc_norm; parent evals are pre-switch, so complex
export is correct):

| Step | HellaSwag fork / parent | ARC-Easy fork / parent | Fork ARC-C 25-shot | Fork MMLU-5 |
|---:|---|---|---:|---:|
| 3,200 | 0.563 / 0.573 | 0.604 / 0.620 | 0.355 | 0.246 |
| 3,400 | 0.578 / 0.593 | 0.630 / 0.635 | 0.373 | 0.273 |
| 3,600 | 0.594 / 0.601 | 0.620 / 0.628 | 0.375 | 0.267 |
| 3,800 | 0.606 / 0.611 | 0.640 / 0.650 | 0.393 | 0.268 |
| 4,000 | 0.618 / 0.614 | 0.655 / 0.652 | 0.404 | 0.270 |

ARC-C is left out of the parent column because its results file stores ARC-C under a bare
`arc_challenge` key whose shot count varies by step (0.32-0.38 most steps, 0.414 at
4,000). MMLU-5 letter format sits inside the always-"D" band (0.2689) for every 20B
checkpoint ([20B eval README](../evals/agpt/20b/README.md)). It carries no signal here.

**Progress.** 1,300 saved steps across five umbrellas: 400, 0, 200, 400 and 300
(`9107532` to `9155162`). That is ~260 steps per umbrella. Reaching step 6,000, where the parent's oscillation started,
takes 1,700 more steps, about six umbrellas at that rate. That is the first point
where the fork can show whether removing the replay changed anything.

**`9155162`.** The supervisor gave up on the seat at 02:49 UTC. A process it no longer
tracked (pid 2426233) loaded `step-4200` and trained 4,201 -> 4,300. Step 4,201
reproduced loss 2.56539 on all three attempts. It saved `step-4300` at 09:26 UTC
(rank-0 JSON log `torchtitan-20b-from3000-fixedpos-20261120/.../2026-12-05-062014-rank0.jsonl`;
times in that log are CST).

## 20B-512 `constlr-from9000-fixedpos` (the PR #66 fork from `step-10800`)

**Why.** `constlr-from9000` itself forked from base `step-9000` on 2026-08-19. The
umbrella had omitted `decay_ratio`, so the chain had been decaying since ~9,087
(state doc 1.5.4). That chain went NaN on every step from 11,101 to 11,148 in
`8938159`. Its checkpoints all stored `consumed_samples=0`, and the NaN is attributed
to the resulting replay (journal L1160; state doc 1.5.2). PR #66 (`a0a4ed9b3c`)
forked from `step-10800` with `RESUME_SAMPLES=15482880`. Saves at 6,144 ranks then
segfaulted (#115). Moving the seat to 256N at GBS 12,288 in `9107532` is what made
saves work. The fork itself did not fix that (state doc 1.5.3).

**Vs parent, same steps.**

- Validator loss at step 10,900: fork 2.4651, parent 2.5029 (-0.038).
- Before the fork, the parent's validator loss swung between 2.47 and 2.55 with each
  resume (9,000-10,800).
- The fork's validator loss falls almost every interval, from 2.4651 at 10,900 to
  2.4188 at 12,200. The one rise is at 12,000 (2.4295).
- Train loss at 10,851-10,900 reads 2.463 for the fork and 2.317 for the parent. The
  parent's figure is lower because it is replayed data, not because it is better.
- The fork trained 10,801 -> 12,320 through the old NaN step (11,101) without a
  non-finite loss.

**Evals.**

| Step | Chain | HellaSwag | ARC-Easy (acc_norm) | ARC-C 25-shot |
|---:|---|---:|---:|---:|
| 10,900 | parent | 0.680 | 0.665 | 0.433 |
| 11,100 | parent (`8880564`) | 0.6875 | 0.6814 | 0.4437 |
| 11,000 | fork | 0.684 | 0.681 | 0.431 |
| 11,200 | fork | 0.694 | 0.700 | 0.442 |
| 12,000 | fork | 0.690 | 0.710 | 0.462 |

**Vs 20B-256 (sibling) at matched tokens.**

| 20B-512 step | 20B-256 step | Tokens | Validator 512 / 256 | Train 512 / 256 | HellaSwag 512 / 256 | ARC-C 25 512 / 256 |
|---:|---:|---:|---|---|---|---|
| 11,000 | 22,000 | 1.107T | -- | -- | 0.684 / 0.694 | 0.431 / 0.474 |
| 11,400 | 22,800 | 1.148T | 2.4389 / 2.4157 | 2.436 / 2.408 | 0.693 / 0.703 | 0.444 / 0.481 |
| 12,000 | 24,000 | 1.208T | 2.4295 / 2.4000 | 2.420 / 2.391 | 0.690 / 0.714 | 0.462 / 0.495 |
| 12,200 | 24,400 | 1.228T | 2.4188 / 2.3942 | -- | -- | -- |

The 20B-256 chain is ahead by 0.023-0.030 nats and by 0.01-0.04 on evals. These data
cannot separate the two candidate causes: GBS 12,288 against 6,144, or the 20B-512
chain's heavier replay history.

**`9155162`.** Seat 0 trained 12,001 -> 12,320. It died after four inner retries and
an XPU OOM on restart. Head `step-12300` (2.413).

## 20B-256 `gbs6144-fixedpos` (fork from `step-20900`)

**Why.** This is the same PR #66 replay fix, forked from the last checkpoint of the
base chain's `8938159` leg, with `RESUME_SAMPLES=10002432` (journal L1160).

**Vs parent.** In the overlap (20,901-20,987, 40-step medians), the parent `gvzni7as`
reads 2.4458 and the fork `gg6841jm` reads 2.4456. Validator loss continues without a
step, from 2.4559 at the parent's 20,900 to 2.4527 at the fork's 21,000. It reaches
2.3877 at 25,200. The chain NaN'd at 22,741 in `9092662`. It resumed from `step-22700`
and has run 2,500 steps past that point without a recurrence.

**Evals.** From 21,200 to 24,300:

- HellaSwag: 0.688 -> 0.713.
- ARC-Easy acc_norm: 0.706 -> 0.719 (0.732 at 24,000).
- ARC-C 25-shot: 0.462 -> 0.491.
- MMLU-5: 0.262-0.276, inside the letter-prior band.

**`9155162`.** Seat 1 ran to walltime, 24,301 -> 25,300. Head `step-25200`. The empty
`step-25300` was quarantined.

## 2026-12-05/06 one-step spikes

Each of the three forks logged one ~1000x step and recovered within ~5 steps. Cause:
[2026-12-06-20b-loss-spikes.md](2026-12-06-20b-loss-spikes.md).

| Chain | Seat | Step | Loss | grad_norm |
|---|---:|---:|---:|---:|
| 20B-512 `fixedpos` | 0 | 12,245 | 2442.25 | 318.7 |
| `from3000` | 5 | 4,284 | 2554.91 | 169.8 |
| 20B-256 `fixedpos` | 1 | 25,091 | 2462.07 | 186.9 |

The 20B-256 validator loss read 2.4018 at 25,100, right after the spike, and 2.3877
at 25,200.

## Sources

- Fork train and validator losses: the seat console logs of `9107532`, `9143762` and
  `9144388` (`torchtitan-ezpz/logs/multi-autoretry-<job>/`), of `9146603`
  (`scratch/umbrella-20261130/logs/`), and of `9155162` (`torchtitan-ezpz/logs/logs/`).
  Fork steps 4,201-4,300 come from the rank-0 JSON log above. All read-only.
- Parent train loss: [`metrics/20b_v2_512.csv`](metrics/20b_v2_512.csv) and
  [`metrics/20b_v2_256.csv`](metrics/20b_v2_256.csv) (export 2026-12-03). The
  `constlr-from9000` steps 10,501-10,904 come from W&B `fpw58jgz`; the 20B-256
  overlap comes from `gvzni7as` and `gg6841jm`.
- Validator loss before December: W&B `validation_metrics/loss` for the runs in
  `utils/trajectories.py`. Runs before `tu1iseu1` (20B-512) and `6yr6ivh4` (20B-256)
  have no validator.
- Evals: `outputs/evals/{agpt-20b-v2-512n,agpt-20b-v2-512n-constlr,20b-512-fixedpos,20b-256-fixedpos,20b-3000-fork}/step-*/results/results.json`.
- RoPE flavor per run: `scripts/eval/rope_flavor_for_step.py --chain 20b_v2_512` and
  `--chain 20b_v2_256_gbs12288_from3000`, run 2026-12-06.

Caveat: the validator comparisons assume every seat that uses the `agpt_20b_real` config
reads the same held-out set across the pinned worktrees. That was not checked file
by file.
