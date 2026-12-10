# 20B loss spikes ~1000x for one step after an allocation-wide oneCCL stall

**Status (2026-12-06):** seen in umbrella `9155162` only. The cause is open. The working hypothesis
is that the per-step token-count all-reduce returns a wrong value, which is **unverified**. The
token-count metric is in [PR #130](https://github.com/saforem2/torchtitan/pull/130) (open, not merged) and backported to the pinned seats as
`8a0369541` (20B-512, `from3000` fork) and `a930ae5b2` (20B-256); both backports passed their smokes
(`9176480`, `9176483`, `9176647`) and are staged for the production continuation `9176668`. No checkpoint is affected.

Full evidence, with timestamps, log lines and W&B runs:
[production/2026-12-06-20b-loss-spikes.md](../../production/2026-12-06-20b-loss-spikes.md).

## What we see

Twice on 2026-12-06 (02:09 and 07:46 UTC) the whole 2346-node allocation stalled for 22-27 min:

- All three 20B seats stopped within 16 s of each other, on separate 256-node slices.
- The 4B and 10B seats slowed from 3-5 s per step to 65-276 s.
- The stalled 20B seats printed ~3,060 oneCCL `N pending requests in pool 0` dumps each, one per rank,
  every one waiting in `PMPI_Wait`.
- In each stall one 20B seat lost its launcher (PALS `ping RPC timeout`, rc 127).

When the stall cleared, each surviving 20B seat logged **one** step at ~1000x the loss, then recovered:

| Step | loss | grad_norm | global_max_loss |
|---|---:|---:|---:|
| 12,244 | 2.41 | 0.27 | 2.95 |
| **12,245** | **2442.25** | **318.7** | **2.92** |
| 12,246 | 2.42 | 0.49 | 2.87 |

The same signature showed up at 20B-256 steps 24,935 and 25,091 and at fork step 4,284. Loss was back
to baseline within ~5 steps.

## Why the token count is the suspect

Each step, every rank computes

```
loss = local_sum_of_token_losses / global_valid_tokens
global_valid_tokens = all_reduce_sum(local_valid_tokens)   # first collective of the step
```

and backward is scaled by the same divisor. `global_max_loss` is
`max(local_sum / local_tokens)`, so the global token count cancels out of it.

- If the forward pass or the data were bad, `global_max_loss` would jump too. It stayed at 2.9-4.3.
- If only the logging all-reduce were bad, `grad_norm` would be normal. It was ~1000x.
- A `global_valid_tokens` ~1000x too small explains all three numbers at once:
  ```
  normal: 240M / 100M  = 2.4
  spike:  240M / ~100K = 2400
  ```
- `max_norm=1.0` clipping capped the update at ~4x a normal one, not 1000x. That matches the fast
  recovery and the small bump two steps later.

Ruled out:

- **Data:** seat 0 had trained step 12,245 at loss 2.411 before a retry, and the replayed neighbours
  matched to 1e-3.
- **Restart:** seat 1 never restarted and spiked twice. The other spikes came 45 and 84 steps after a
  load.
- **LR:** constant 2.28e-05.
- **Checkpoint save or validator:** neither falls on a spike step.
- **One bad node:** the stalls were simultaneous across disjoint slices.

Not explained:

- The 4B/10B seats also all-reduce a token count and never spiked. They also never printed host-MPI
  pending dumps, so they may take a different oneCCL path.
- Seven other all-rank stalls in the same job had normal loss. Spikes came only in the two stalls where
  a 20B seat lost its launcher.

## Why it matters

If confirmed, a oneCCL/MPI collective returned a silently wrong value after a fabric event. Clipping
limited the damage here. A collective that can return garbage without an error could corrupt other
reductions too. That would be an AuroraBugTracking issue, like #203 and #204.

## History

- First seen in `9155162` (Dec 5-6).
- None in `9146603`, `9144388`, `9143762` or `9107532`. `9146603` ran the same pinned code and script.
- All-rank stalls went from 0-1 per job to ~10 in `9155162`.

## Next steps

1. Log `global_valid_tokens` and its ratio to the expected value as a training metric. Done: in
   [PR #130](https://github.com/saforem2/torchtitan/pull/130) (open; head `a0838a524` on `ezpz-token-count-metric-pr`; backported onto the pinned seats as
   `8a0369541` (`prod-20b-tokmetric-dc6c150`) and `a930ae5b2` (`prod-20b-tokmetric-151f305`).
   Smokes passed (`9176480`, `9176483`, `9176647`). `9176336` still runs the uninstrumented pins;
   the held continuation `9176668` runs the backport clones. The DP min/max of the divisor is
   opt-in via `EZPZ_LOG_TOKEN_COUNTS=1` (default off): enabling it adds a 3-element fp32 max-reduce
   over the DP mesh inside the step loop, which hangs the first step on Aurora/Sunspot under oneCCL
   after the 2026-12 firmware. The default path logs the divisor and keeps the pre-PR collective,
   which is what the backports and smokes exercised. Do not set the flag for a production rerun
   without an XPU fix or CUDA hardware.
2. Ask ALCF for Slingshot and flare event logs for 2026-12-06 02:09-02:37 and 07:46-08:13 UTC, and for
   nodes `x4302c7s4b0n0` and `x4407c0s0b0n0`.
3. Watch umbrella runs for an all-rank pending-dump stall plus a rc 127 seat death, and check the step
   after.
