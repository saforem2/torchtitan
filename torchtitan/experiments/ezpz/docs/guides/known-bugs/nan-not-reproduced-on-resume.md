# NaNs that do not come back on resume (20B-256 at 22740, 2B fork at 43071)

> **Status (2026-11-30): open.** Two production chains went NaN, then trained
> past the same steps without NaN when resumed from the same checkpoint with the
> same data order. Root cause unknown. Evidence and the tests that would separate
> the hypotheses are below.

## What happened

| Chain | NaN run | Resumed from | NaN at | Rerun | Rerun at the same step |
|---|---|---|---|---|---|
| 20B 256N (`...n256-gbs6144-fixedpos`) | per-chain `9092662` (2026-11-19) | `step-22700` | grad norm 22740, loss 22741 | umbrella `9143762` seat 1 | finite: loss `2.41444`, grad norm `0.1919` at 22740 |
| 2B 512N fork (`...constlr-from9200-REAL-fixedpos`) | umbrella `9107532` seat 2 (2026-11-22) | `step-42800` | 43071 | umbrella `9143762` seat 2 (from `step-43000`) | finite through 43228+ |

Both NaN runs kept stepping and saving. `9092662` saved `step-22800` from NaN
weights, and the next umbrella loaded it (see
[`production/2026-11-22-umbrella-9107532.md`](../../production/2026-11-22-umbrella-9107532.md)).

## Same data, same start, not the same numerics

The runs start identically. Every run resumed from `step-22700` logs the same
first step:

| Step | `9143762` | `9092662` a3 | `9092662` a4 |
|---|---|---|---|
| 22701 | `2.40919` / `0.1824` | `2.40919` / `0.1824` | `2.40919` / `0.1824` |
| 22702 | `2.40864` / `0.1801` | `2.40864` / `0.1801` | `2.40864` / `0.1802` |
| 22703 | `2.41048` / `0.1919` | `2.41049` / `0.1920` | `2.41049` / `0.1921` |
| 22720 | `2.41018` / `0.2100` | `2.41018` / `0.2135` | `2.41014` / `0.2069` |
| 22739 | `2.40430` / `0.1881` | `2.40387` / `0.2095` | -- |
| 22740 | `2.41444` / `0.1919` | `2.41462` / **nan** | -- |
| 22741 | `2.40446` / `0.2566` | **nan** / **nan** | -- |

(loss / grad norm.) Step 22701 matches to every printed digit, so the checkpoint
and the first batch are the same. From step 22702 the grad norms differ in the
fourth digit, and by 22740 the losses differ in the fourth. Two attempts of
`9092662` itself drift apart the same way. These runs set
`debug.deterministic=false` and `seed=null`, and oneCCL reductions on XPU are not
order-deterministic, so run-to-run drift is expected. It is the same drift the
10B smokes show on XPU (`upstream-sync.md`).

So "same data" holds, but "same computation" does not: two resumes from one
checkpoint are different trajectories after one step.

## The two NaNs look different

**20B, `9092662`:** no warning before the NaN. Losses and grad norms are normal
through 22739. At 22740 the loss is still finite (`2.41462`) and the grad norm is
NaN, so the forward pass was finite and a non-finite value appeared in the
gradients or in the grad-norm reduction. The logged grad norm is the pre-clip
total. Clipping runs with `error_if_nonfinite=False` and `max_norm=1.0`, so it
does not raise; it scales every gradient by `max_norm / (total_norm + eps)`,
which is NaN here, making every gradient NaN. The SophiaG step then made every
weight NaN, and the loss is NaN from 22741. (An `inf` total norm behaves
differently: the scale is 0 and only the overflowing tensor goes NaN. See
[clipping-hides-and-then-reveals-the-overflow.md](clipping-hides-and-then-reveals-the-overflow.md).)

**2B, `9107532`:** 239 normal steps (42801 to 43039), then isolated impossible values
on otherwise normal steps, then NaN:

| Step | Loss | Grad norm |
|---|---|---|
| 43040 | `1.66e25` | `0.3947` |
| 43045 | `7.48e15` | `0.4037` |
| 43063 | `2.69055` | `10579.7` |
| 43064 | `2.69765` | `5773.8` |
| 43066 | `1.24e16` | `0.5091` |
| 43067 | `2.69605` | `69.0` |
| 43071 | nan | nan (every later step) |

A model diverging does not swing between `1.7e25` and `2.69` on consecutive steps
with a normal grad norm. The reported loss is a reduction over ranks, so a single
rank (or a single reduction) producing garbage would look like this. That points
to intermittent corruption on one device or link, not to the optimizer or the
data. **Unverified inference:** per-rank values were not logged.

## Hypotheses

| | Hypothesis | Fits | Doesn't fit |
|---|---|---|---|
| H1 | Numerical edge: the chain sits near an overflow point, and run-to-run drift decides whether a step crosses it | 20B: one clean step, then NaN; the rerun passed with slightly different numbers | the 2B garbage-then-recover pattern |
| H2 | Faulty hardware: one device or link intermittently returns corrupt values (silent data corruption) | the 2B pattern; NaN in one job and not another; the two NaN jobs share no nodes (2B list checked; 20B list may be a later attempt's) | nothing yet; untested |
| H3 | Software bug that is order- or timing-dependent (oneCCL, DCP load, SophiaG Hessian update) | both, weakly | no specific evidence |

H1 and H2 can both be true: the 20B and 2B events may have different causes.

## Tests that would separate them

1. **Replay, same nodes vs different nodes (H1 vs H2).** In one allocation, resume
   20B-256 from `step-22700` three or more times on the same node set and on a
   disjoint set, through step 22760. NaN on a fixed node set only points to H2;
   NaN at a similar rate everywhere points to H1.
2. **Per-rank values (H2).** Log per-rank loss and local grad norm (or its
   min/max across ranks) at each step. A corrupt rank shows up directly, and its
   host can then be stress-tested and reported to ALCF.
3. **Node health (H2).** Ask ALCF support for hardware and RAS events on the 522
   `9107532` seat-2 nodes (`logs/multi-autoretry-9107532/trainer-2.hostfile`)
   between 2026-11-22 16:00 and 17:00 UTC. The 20B node list is not reliable:
   `failover-9092662/active.hostfile` was rewritten at 2026-11-19 11:25 UTC, after
   the NaN at 06:29 UTC.
4. **Deterministic replay (H1).** One run with `debug.deterministic=true` from
   `step-22700`, twice, to confirm two runs then match bit for bit, and whether
   22740 is finite.

## Gaps this exposed (not fixed)

- **A non-finite grad norm is applied.** The step at 22740 used NaN gradients.
  Skipping the optimizer step (and logging it) when the total grad norm is
  non-finite would have left the weights intact.
- **NaN checkpoints are saved.** `step-22800` was written 59 steps after the NaN.
  A save should refuse when the last loss or grad norm is non-finite.
- **`NAN_STOP_STEPS` only sees NaN.** The 2B run's `1.7e25` losses are finite, so
  the stopper started counting at 43071. A loss far above the running mean, or a
  grad-norm spike of 10^4, is an earlier signal.
