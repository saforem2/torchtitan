# agpt v2 step-2 "divergence": smoke LR schedule, not a bug (2026-12-19)

**Conclusion.** The step-2 loss jump in the v2 smokes (Aurora `9221263`,
Sunspot `12488572`, and the earlier 2B smokes `12487815` / `12487691`) comes
from the LR schedule the smoke harness ran. It does not come from the
`agpt_v2_*_4k_olmo_mix` configs. Those smokes trained at the registry default
LR, `8e-4`, with no effective warmup. Every arm below that keeps a real warmup
trains: loss falls from 12.0 to 6.6-6.8 in 60 steps at all four sizes. No
code change.

## Why the smokes saw no warmup

`sync_smoke_alcf.sh` passes no optimizer or scheduler flags, so the v2 configs
run with what `_base_config` sets: `default_adamw(lr=8e-4)`, `warmup_steps=200`,
`decay_ratio=0.8`. The production placeholder LRs (`1e-4` / `1e-4` / `7e-5` /
`5e-5`, warmup 2000, constant) exist only in the submit scripts, never in the
registry.

The upstream scheduler (`torchtitan/components/optim/lr_scheduler.py:161`)
clamps `warmup_steps` to `total_steps`, and `total_steps` defaults to
`training.steps`. With `--training.steps=3` the 12488572 logs say:

```
Warmup steps (200) exceed total steps (3). Adjusting warmup steps to 3.
Warmup (3) + decay (2) steps exceed total steps (3). Adjusting decay steps to 0.
```

So the three updates ran at `2.67e-4`, `5.33e-4`, `8e-4`. That is 5x the 20B
placeholder on update 1, with no ramp. AdamW's first update moves every element
by about `lr`, all with the same sign, so the size of the output change scales
with `lr * dim`. Where the loss blew up lines up with that product (loss at step
k reflects update k-1):

| Size | dim | `lr1*dim` | step-2 loss | `lr2*dim` | step-3 loss |
|---|---:|---:|---|---:|---|
| 2B | 2048 | 0.55 | 10.80 (fell) | 1.09 | 14.42 (rose) |
| 4B | 3072 | 0.82 | 10.86 (fell) | 1.64 | 11.92 (rose) |
| 10B | 4096 | 1.09 | 13.54 (rose) | 2.18 | 14.21 |
| 20B | 5120 | 1.37 | 15.88 (rose) | 2.73 | 22.83 |

Every update with `lr*dim` of about 1.1 or more made the loss worse; every update below 1 lowered it.

The same caveat applies to any short run: `--optim.lr-scheduler.warmup-steps=2000`
with `--training.steps=60` is a 60-step warmup unless `--optim.lr-scheduler.total-steps`
is also set. Job `12489118` arms 2 and 7 hit this (log line `Adjusting warmup
steps to 60`). Job `12489134` repeats them with `total-steps=1000000`.

## Runs

Sunspot, 2 nodes, 24 ranks, FSDP 24, tree `bfc26c82f` (`origin/ezpz`), venv
`xpu-torch216-sync-5a7a622f16`, seq 512, 24 x 512 = 12,288 tokens/step, seed 42,
`--debug.deterministic`, compile on, checkpointing off, W&B on
(`aurora_gpt/torchtitan.ezpz.train`). Data: raw olmo-mix-1124,
`olmo-mix-sunspot-dp24.txt`. Same geometry as 12488572, so step 1 matches it.

Clone: `/lus/tegu/projects/datascience/foremans/scratch/v2-step2-div-20261219`
(PBS files `v2div.pbs`, `v2div_b.pbs`; logs under `logs/`). Harness invocation:

```bash
export SMOKE_STEPS=60 SMOKE_RESUME=0 SMOKE_WANDB=1
export SMOKE_CONFIGS="ezpz.agpt:agpt_v2_20b_4k_olmo_mix:--training.max-context-length=512 --training.num-tokens-per-microbatch-per-dp-rank=512 --optimizer adamw --optimizer.lr=5e-5 --optim.lr-scheduler.warmup-steps=2000 --optim.lr-scheduler.total-steps=1000000 --optim.lr-scheduler.decay-ratio=0.0 --optim.lr-scheduler.min-lr-factor=1.0
..."
bash torchtitan/experiments/ezpz/scripts/sync_smoke_alcf.sh
```

Both jobs: `VERDICT: ok`, every arm rc=0 and logged its last step.

### Loss / grad_norm per step

Cells are `loss / grad_norm`. "Warmup (eff.)" is the warmup actually used after
the clamp.

| Job | W&B | Size | Peak LR | Warmup (eff.) | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 40 | 60 | max gn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---:|
| 12489118 | `eyt2qsm0` | 20B | 8e-4 | 3 (repro, 3 steps) | 12.01/2.8 | **15.88/99.5** | **22.78/140.7** | | | | | | | 140.7 |
| 12489118 | `ca7murpk` | 20B | 8e-4 | 20 | 12.01/2.8 | 10.42/6.4 | **17.48/93.2** | **37.67/120.7** | 10.71/4.8 | 9.18/10.0 | 8.56/3.9 | 8.38/2.8 | 8.49/1.9 | 161.2 |
| 12489118 | `5lk8qnua` | 20B | 5e-5 | 20 | 12.01/2.8 | 11.83/2.8 | 11.52/3.0 | 10.32/13.7 | 9.58/6.3 | 8.02/6.3 | 7.06/5.0 | 6.69/2.6 | 6.61/2.3 | 35.3 |
| 12489118 | `do7wmuwt` | 20B | 5e-5 | 60 | 12.01/2.8 | 11.95/2.8 | 11.83/2.8 | 11.37/3.3 | 10.20/15.8 | 8.75/5.5 | 7.56/4.5 | 7.07/3.7 | 6.79/3.2 | 20.4 |
| 12489134 | `fgwcp5tx` | 20B | 5e-5 | 2000 (production) | 12.01/2.8 | 12.01/2.8 | 11.98/2.7 | 11.96/2.9 | 11.93/3.0 | 11.70/2.9 | 11.13/4.2 | 10.49/4.4 | 9.35/4.5 | 8.5 |
| 12489134 | `jouxn6z1` | 20B | 8e-4 | 2000 | 12.01/2.8 | 11.98/2.8 | 11.91/2.7 | 11.69/3.0 | 10.71/4.3 | 9.24/6.1 | 8.15/5.0 | 7.62/4.0 | 7.04/2.7 | 18.7 |
| 12489118 | `y41wp8m0` | 10B | 7e-5 | 20 | 12.01/2.3 | 11.88/2.3 | 11.62/2.4 | 10.42/3.9 | 9.70/9.7 | 8.04/5.1 | 7.07/5.2 | 6.75/2.1 | 6.60/2.8 | 37.2 |
| 12489118 | `a6m7lm5d` | 4B | 1e-4 | 20 | 12.00/1.9 | 11.87/1.9 | 11.67/1.9 | 10.69/3.2 | 9.49/5.4 | 8.08/6.1 | 6.96/4.8 | 6.71/1.8 | 6.56/1.7 | 12.9 |
| 12489118 | `3jo9ogts` | 4B | 1e-4 | 60 | 12.00/1.9 | 11.95/1.9 | 11.88/1.8 | 11.62/2.1 | 10.24/8.0 | 8.93/2.6 | 7.70/2.8 | 7.07/2.7 | 6.72/1.8 | 9.5 |
| 12489134 | `wh6sltl1` | 4B | 1e-4 | 2000 (production) | 12.00/1.9 | 11.99/1.9 | 11.98/1.8 | 12.00/1.9 | 11.95/2.0 | 11.80/1.9 | 11.45/2.5 | 11.02/2.9 | 9.75/3.5 | 4.4 |
| 12489118 | `5s3z7f4g` | 2B | 1e-4 | 20 | 12.04/1.2 | 11.99/1.2 | 11.90/1.2 | 11.58/1.3 | 10.38/2.1 | 8.67/5.0 | 7.32/1.9 | 6.88/1.2 | 6.73/1.2 | 7.9 |

What the table shows:

- **Repro.** Arm 1 is 12488572's 20B row run again on the newer tree:
  12.00848 -> 15.87900 -> 22.78484 (12488572: 12.00857 -> 15.87649 -> 22.82527).
- **The production schedule does not spike.** At warmup 2000 the step-1 LR is
  `2.5e-8` (20B), so nothing happens at step 2. Loss falls steadily to 9.35
  (20B) and 9.75 (4B) by step 60, where the LR has only reached 3% of peak.
- **The placeholder peak LRs are stable here.** A 20-step ramp to the full
  placeholder LR trains 2B/4B/10B/20B to 6.56-6.73 by step 60. Each run has a
  grad_norm bump of 13-37 between steps 5 and 18, while the LR reaches peak, and loss keeps falling through it.
- **Warmup decides whether 8e-4 survives the first steps.** 20B at `8e-4`: with
  a 3-step ramp it blows up and stays up. With a 20-step ramp it spikes to 37.7
  at step 5, recovers, and ends at 8.49, behind the `5e-5` run's 6.61. With a 2000-step ramp it trains cleanly.
- **Production agrees.** The same `agpt_v2_4b_4k_olmo_mix` config at AdamW `1e-4`,
  warmup 2000, trained on Aurora 512N from 12.002 to 2.42 (step 83,400). The 10B
  at `7e-5` reached 2.44 (step 32,400). See [4B](../../../production/agpt/4b/README.md)
  and [10B](../../../production/agpt/10b/README.md).

Ruled out along the way:
- **Init.** Step-1 loss is 12.00-12.04 in every run, the same as production step 1
  (12.002). It sits slightly above ln(100352) = 11.52 at every size, so init is not the cause.
- **Vocab.** `model.vocab_size = loss.global_vocab_size = 100352` in all logs.
- **Data.** The same loader takes loss to 6.6 in 60 steps.
- **Optimizer settings.** AdamW betas (0.9, 0.95), eps 1e-8, wd 0.1, fused,
  fp32 master weights. These match the production runs that trained.

## LR recommendation

These runs do not calibrate an LR. They are 60 steps at 12,288 tokens/step,
about 2000x smaller than the production GBS. They show two things:

1. The placeholders (`1e-4` / `1e-4` / `7e-5` / `5e-5`) are stable at their
   peak after a ramp, at all four sizes.
2. `8e-4` is too high for the 20B without a long warmup.

Take the per-size LR from the GBS-matched finder sweeps
([2026-12-v2-olmo2-gbs-sweep](../../lr-finder/agpt/2026-12-v2-olmo2-gbs-sweep.md)), not from this page.

## Smoke hygiene

A smoke of the v2 configs that should show loss falling needs an explicit LR
and a warmup that survives the clamp. Either:

- pass the production LR and `--optim.lr-scheduler.total-steps=<large>`
  (the production schedule; loss falls slowly over the first 60 steps), or
- pass the production LR with `--optim.lr-scheduler.warmup-steps=20`
  (loss reaches ~6.6 by step 60).

A bare `--config agpt_v2_*` with a short `--training.steps` runs the registry
default `8e-4` with the warmup clamped to the step count. That is the schedule
that diverged.

## Open

- The 10B production chain logged NaN at every step 32,501-32,534 on its Dec 13
  relaunch. That happened on resume, not at step 2, and these runs do not explain it.
- The registry default LR for the v2 configs is still `8e-4`. Moving the
  placeholder LRs into the registry would make bare smokes stable, but the
  calibrated LRs are pending, so I left it.
