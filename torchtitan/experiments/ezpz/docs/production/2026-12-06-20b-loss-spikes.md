# 20B one-step ~1000x loss spikes in umbrella `9155162` (2026-12-06)

> [!IMPORTANT]
> **There were two events, not three.** Each one is a system-wide stall that started within 16 s on
> every 20B seat (W1 02:09:49 UTC, W2 07:46:24 UTC, Dec 6). During each stall one 20B seat lost its
> launcher (PALS `ping RPC timeout`, rc 127). The other two 20B seats each logged one step at ~1000x
> loss when the stall ended. Seat 1 spiked in **both** windows (steps 24,935 and 25,091), and it never
> restarted during the job.
> At each spike step `grad_norm` was ~1000x too, but `global_max_loss` was normal. That points at the
> per-step token-count all-reduce (`global_valid_tokens`) coming back too small, not at the data, the
> forward pass, the optimizer state or a restart. That last step is an **unverified inference**.

Read-only investigation. Nothing was submitted, killed, moved or modified on Aurora. Sources:

- Seat console logs: `torchtitan-ezpz/logs/logs/multi-autoretry-9155162/trainer-<idx>-*.console.log`
  (timestamps are CST and converted to UTC here, +6 h).
- Seat 5 rank-0 JSON log: `torchtitan-20b-from3000-fixedpos-20261120/logs/torchtitan.experiments.ezpz.train/2026-12-05-062014-rank0.jsonl` (CST).
- Umbrella log: `torchtitan-ezpz/logs/9155162.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov.OU` (CST).
- W&B `aurora_gpt/torchtitan.ezpz.train` runs `3d4cfv21` (seat 0, inner attempt 2) and `j72jui8u` (seat 1).
- Code: `dc6c150` / `151f305`, `torchtitan/experiments/ezpz/trainer.py` `train_step` (L534-645).

Background: [umbrella 9155162 write-up](2026-12-06-umbrella-9155162.md).

## 1. Timing

All times UTC, 2026-12-06. "Last step" is the last step logged before the stall.

| Window | Seat | Last step (time) | Next step (time) | Stall | Loss at next step | Log |
|---|---|---|---|---:|---:|---|
| W1 | 5, 20B fork | 4,245 (02:09:49) | none: launcher exit rc 127 at 02:27:20 | -- | -- | `trainer-5-...-attempt-1.console.log:86034` |
| W1 | 1, 20B-256 | 24,934 (02:10:05) | **24,935** (02:32:16) | 22.2 min | **2300.69** | `trainer-1-...-attempt-1.console.log:49572`, `:86389` |
| W1 | 0, 20B-512 | 12,244 (02:09:50) | **12,245** (02:36:47) | 27.0 min | **2442.25** | `trainer-0-...-attempt-1.console.log:65007`, `:101740` |
| W2 | 0, 20B-512 | 12,320 (07:46:28) | none: `ping RPC timeout from x4407c0s0b0n0 after 120s`, rc 127 at 08:00:14 | -- | -- | `trainer-0-...-attempt-1.console.log:394030` |
| W2 | 5, 20B fork (orphaned ranks) | 4,283 (07:46:24) | **4,284** (08:08:52) | 22.5 min | **2554.91** | `2026-12-05-062014-rank0.jsonl:744-745` |
| W2 | 1, 20B-256 | 25,090 (07:46:33) | **25,091** (08:12:59) | 26.4 min | **2462.07** | `trainer-1-...-attempt-1.console.log:173071`, `:209900` |

The stalls start within 16 s of each other on separate 256-node slices. They end within ~5 min of each
other, and the 4B and 10B seats on their own 512-node slices slow down in the same windows:

| Window | 4B seat (normal step ~3 s) | 10B seat (normal step ~5 s) |
|---|---|---|
| W1 | steps take 77-249 s from 02:13 to 02:34:50 | steps take 65-210 s from 02:15 to 02:34:51 |
| W2 | steps take 68-276 s from 07:51 to 08:12:12 | (seat dead since 03:37) |

So the cause is shared across the allocation, either the fabric or the filesystem. A per-seat cause is ruled out.

The 4B seat recorded 4 more slow windows (03:13-03:19, 05:18-05:28, 06:02-06:03, and 23:47 on Dec 5).
Seats 0 and 1 stalled 15-25 min with all ranks blocked in the same windows (seat 0 steps 12,254,
12,290, 12,298; seat 1 steps 24,952, 24,987, 25,002). The loss was normal in all of them.
The 03:02-03:25 window includes the 10B seat losing node `x4116c1s3b0n0` (`ping failed ... after 97s`,
`trainer-4-...-attempt-1.console.log:~107600`, 03:21 UTC).
**Spikes happened only in the two windows where a 20B seat lost its launcher.**

## 2. What the logs show during each stall

- **oneCCL pending-request dumps, from all ranks.** Seat 0's W1 stall (lines 65008-101739) is
  3,061 `N pending requests in pool 0` dumps plus their backtraces and nothing else. That is ~1 per rank
  of 3,072. Every backtrace ends in `libccl.so.1 -> libmpi.so.12(PMPI_Wait)`. Seat 1 printed 3,068
  (W1) and 3,069 (W2). A checkpoint save prints 255 (one per node). So in a stall every rank is waiting
  in a host-side MPI wait under oneCCL. The 4B/10B seats print none.
- **Seat restarts.** In W1, seat 5's launcher exited rc 127 at 02:27:20, and its inner retries then
  failed (`stuck_pre_training`, supervisor gave up 02:49). In W2, seat 0 logged
  `ping RPC timeout from x4407c0s0b0n0` and exited rc 127 at 08:00:14. Its retries hit
  `Couldn't forward RPC launch ... Resource temporarily unavailable`, then XPU OOM. In both cases the
  node PALS named was a spare that auto-retry had rotated in earlier (`x4302c7s4b0n0` for seat 5 at
  23:04 Dec 5; `x4407c0s0b0n0` for seat 0 at 06:30). The spikes came 5-12 min after the other seat's
  launcher died, as the stall cleared.
- **Lustre / checkpoint saves.** No 20B save overlaps either window. Seat 1 saved 00:55-01:13,
  04:49-05:07 and 08:27-08:44. Seat 0 saved 06:13-06:30. The 4B seat saves every ~10 min, so one
  always sits near a window, which tells us nothing either way.
- **Validator.** `--validator.freq=100` runs at steps ending in 00. None of the spike steps
  (12,245; 24,935; 25,091; 4,284) is one.
- **Node failures named by PBS.** None. The umbrella `.OU` records only seat exits (seat 5 rc 127 at
  02:43, seat 0 rc 127 at 09:19) and walltime.

## 3. Restart and grad state

**Not first-step-after-restart.**

| Seat | Last restart before the spike | Steps between |
|---|---|---:|
| 1 | none: one process for the whole job (load finished 13:06 Dec 5) | -- |
| 0 | inner attempt 2 loaded `step-12200` at 23:35:59 Dec 5 | 45 |
| 5 | orphaned process `2426233` loaded `step-4200`, trained from 03:20 | 84 |

Seat 0 had trained step 12,245 at loss 2.41061 in attempt 1 (`:36919`, 21:20 Dec 5). The replayed step
gave 2442.25. The replayed steps 12,240-12,244 agree with the first run to within 1e-3, so the data matched.

W&B around each spike (seat 0 `3d4cfv21`, seat 1 `j72jui8u`). `lr` is the constant 2.28e-05 on every
step shown. No loss-scale metric exists: runs are fp32-master with no grad scaler, and the logged keys are
`grad_norm`, `global_avg_loss`, `global_max_loss`, `lr`, `n_tokens_seen`.

| Step | avg loss | **max loss** | grad_norm |
|---|---:|---:|---:|
| 12,244 | 2.4125 | 2.945 | 0.267 |
| **12,245** | **2442.25** | **2.924** | **318.7** |
| 12,246 / 12,247 / 12,248 | 2.4177 / 2.4458 / 2.4201 | 2.87 / 3.34 / 3.00 | 0.486 / 0.801 / 0.266 |
| 24,934 | 2.3788 | 3.624 | 0.195 |
| **24,935** | **2300.69** | **4.246** | **212.6** |
| 24,936 / 24,937 / 24,938 | 2.3892 / 2.4124 / 2.3944 | 4.12 / 4.08 / 3.41 | 0.419 / 0.749 / 0.331 |
| 25,090 | 2.3790 | 3.035 | 0.161 |
| **25,091** | **2462.07** | **3.844** | **186.9** |
| 25,092 / 25,093 / 25,094 | 2.3883 / 2.4141 / 2.3923 | 3.81 / 3.73 / 4.02 | 0.341 / 0.620 / 0.405 |

Seat 5 (JSON log, no W&B id found): 4,283 loss 2.5618 gn 0.177; **4,284 loss 2554.91 gn 169.8**;
then 2.5717 / 2.6332 / 2.6078 / 2.5833 with gn 0.309 / 0.606 / 0.374 / 0.209.

The pattern is the same every time. Avg loss is ~1000x (967-1034x the neighbours) and grad_norm is ~1000x
(~950-1150x), but max loss is normal. Two steps later there is a smaller bump (+0.03 loss, gn ~0.6-0.8),
and the loss is back to baseline within ~5 steps. `n_tokens_seen` advances by the normal amount at the
spike step.

Why that points at `global_valid_tokens` (`trainer.py` L545-558, L622 at `dc6c150`):

- Each rank's loss is `local_sum / global_valid_tokens`, and backward is scaled by the same divisor.
  `global_valid_tokens` is `dist_sum(local_valid_tokens, batch_mesh)`, the first collective of every
  step.
- `global_max_loss = max(loss * global_valid_tokens / local_valid_tokens) = max(local_sum / local_tokens)`.
  The divisor cancels. So a normal max loss means every rank's forward was fine.
- One divisor ~1000x too small on most ranks reproduces all three numbers: avg loss x1000, grad_norm
  x1000, max loss unchanged. A corrupt forward pass or bad weights would have raised the max loss. A
  corrupt logging all-reduce would have left grad_norm alone.
- `max_norm=1.0` clips the 200-300 grad norm back to 1, so the update is ~4x a normal one, not 1000x.
  That matches the small bump two steps later and the quick recovery. The heads saved afterwards
  (`step-12300` 2.413, `step-25200` 2.373, `step-4300` 2.573) sit at the pre-spike loss.

The ratio is not a clean rank fraction (seat 0 is 1013x against the first-run loss of the same step), so
the bad divisor probably differs across ranks. This is inference from the formulas and the logged
metrics. `global_valid_tokens` itself is not logged anywhere.

## 4. Earlier umbrellas

Every `trainer-*.console.log` was scanned for logged loss > 100 or NaN.

| Umbrella | 20B seats | 2B / 4B / 10B seats |
|---|---|---|
| `9146603` (logs in `scratch/umbrella-20261130/logs/`) | none; max 2.444 / 2.405 / 2.630 | none |
| `9144388` | none | 2B: NaN from step 43,301 (loaded the NaN checkpoint; known) |
| `9143762` | none | none |
| `9107532` | none | 2B: loss 1.66e25 at 43,040 with **normal** grad_norm 0.395, then NaN from 43,071 (the known 2B NaN; different signature) |
| `9155162` | **4 spikes** (above) | none; 4B max 2.509, 10B max 2.467 |

So this pattern first appears in `9155162`. The same pinned code (`dc6c150`, `151f305`) and the same
umbrella script ran `9146603` without it. All-rank pending-dump stalls were also rare before: one in
`9107532` (seat 0 step 11,419, 2,251 dumps, loss normal), none in `9146603`, ~10 in `9155162`.

## 5. Hypothesis

**Leading (high confidence, ~90%):** an allocation-wide fabric or filesystem event, not the data, a
restart, the LR or the optimizer.

- Falsified alternatives: data (seat 0 replay of 12,245 was normal the first time); restart or resumed
  state (seat 1 never restarted and spiked twice; the other spikes were 45 and 84 steps after a resume);
  LR (constant 2.28e-05); validator or checkpoint save (none at the spike steps); a per-seat node
  problem (stall starts within 16 s across three disjoint slices, and 4B/10B slow down in the same
  windows).

**Mechanism (moderate confidence, ~60%, unverified inference):** during the event, the per-step
`global_valid_tokens` all-reduce (int64 scalar, oneCCL over host MPI) returned a value ~1000x too small
on most ranks of the surviving 20B seats. The spikes occurred only in the two windows where another 20B
seat lost a node to a PALS RPC timeout. Against: the 4B/10B v2 seats also all-reduce a token count
(`dist_sum_tensor`, `e106d3aac` `trainer.py` L885) and never spiked. They also never showed host-MPI
pending dumps, so they may take a different oneCCL path. Also unexplained: why 7 other all-rank
stalls had normal loss.

**Cheapest next tests:**

1. Log `global_valid_tokens` next to the loss in the pinned 20B worktrees. It is already on device, and
   the metrics step already syncs for `grad_norm.item()`. Then compare it to the constant expected value
   (packed data, no `IGNORE_INDEX`). That confirms or kills the mechanism the next time a window hits. A
   guard that skips `optimizers.step()` on a mismatch would also stop the ~4x update. This is a code
   change to pinned worktrees, so it needs Sam's go-ahead and a Sunspot smoke first.
2. Ask ALCF for Slingshot and `flare` event logs for 2026-12-06 02:09-02:37 and 07:46-08:13 UTC, and
   for `x4302c7s4b0n0` and `x4407c0s0b0n0`.
3. Free: in `9176336` (and in its held continuation `9176668`, which runs the 20B seats on the
   token-count backport), watch for the same signature (an all-rank pending-dump stall plus a rc 127 seat
   death) and check the step after. The backport logs `global_valid_tokens` (with a `min/expected`
   ratio) on every step, which is exactly the missing measurement for the mechanism above.

No action is needed on the checkpoints. Every head saved after a spike is at the pre-spike loss.

## Appendix: analyzer output (2026-12-06)

Loss-spike scan with the committed analyzer `torchtitan/experiments/ezpz/scripts/analysis/analyze_20b_spikes.py`
(`05e635866`, branch `ezpz-followups-20261204`; working-tree copy unmodified). The logs were copied
read-only from the Aurora Lustre login node (`aurora-uan-0012`) from
`torchtitan-ezpz/logs/logs/multi-autoretry-9155162/` to a scratch dir on the analysis host
(`/tmp/spike_check/`, not committed): `trainer-0-20b-n256-attempt-{1,2,3,4}.console.log`,
`trainer-1-20b-n256-attempt-1.console.log`, `trainer-5-20b-n256-attempt-{1,2,3}.console.log`.
No compute node was touched; no files were modified on Aurora. Other seats (2/3/4) and everything
outside `multi-autoretry-9155162/` were not copied.

Commands used:

```
python3 torchtitan/experiments/ezpz/scripts/analysis/analyze_20b_spikes.py --help
python3 torchtitan/experiments/ezpz/scripts/analysis/analyze_20b_spikes.py --threshold 20 \
    trainer-0-20b-n256-attempt-{1,2,3,4}.console.log \
    trainer-1-20b-n256-attempt-1.console.log \
    trainer-5-20b-n256-attempt-{1,2,3}.console.log
python3 torchtitan/experiments/ezpz/scripts/analysis/analyze_20b_spikes.py --json --threshold 20 ... (same file list)
```

`--threshold 20` flags steps whose loss exceeds 20x the neighbouring-step median. Analyzer output,
verbatim:

```
== trainer-0-20b-n256-attempt-1.console.log: 320 steps, 1 spike candidate(s)
  step 12245: loss=2442.25000 grad_norm=318.6702 vs neighbours 2.41678  (no token-count metric logged)
== trainer-0-20b-n256-attempt-2.console.log: 0 steps, 0 spike candidate(s)
== trainer-0-20b-n256-attempt-3.console.log: 0 steps, 0 spike candidate(s)
== trainer-0-20b-n256-attempt-4.console.log: 0 steps, 0 spike candidate(s)
== trainer-1-20b-n256-attempt-1.console.log: 1000 steps, 2 spike candidate(s)
  step 24935: loss=2300.69263 grad_norm=212.6152 vs neighbours 2.38535  (no token-count metric logged)
  step 25091: loss=2462.07397 grad_norm=186.8681 vs neighbours 2.38649  (no token-count metric logged)
== trainer-5-20b-n256-attempt-1.console.log: 268 steps, 0 spike candidate(s)
== trainer-5-20b-n256-attempt-2.console.log: 0 steps, 0 spike candidate(s)
== trainer-5-20b-n256-attempt-3.console.log: 0 steps, 0 spike candidate(s)
```

JSON (`--json`, three records total):

```
{"file": "trainer-0-20b-n256-attempt-1.console.log", "step": 12245, "loss": 2442.25, "grad_norm": 318.6702, "neighbour_median_loss": 2.41678, "global_valid_tokens": null, "global_valid_tokens_min": null, "global_valid_tokens_max": null, "global_valid_tokens_min_ratio": null}
{"file": "trainer-1-20b-n256-attempt-1.console.log", "step": 24935, "loss": 2300.69263, "grad_norm": 212.6152, "neighbour_median_loss": 2.38535, "global_valid_tokens": null, "global_valid_tokens_min": null, "global_valid_tokens_max": null, "global_valid_tokens_min_ratio": null}
{"file": "trainer-1-20b-n256-attempt-1.console.log", "step": 25091, "loss": 2462.07397, "grad_norm": 186.8681, "neighbour_median_loss": 2.3864850000000004, "global_valid_tokens": null, "global_valid_tokens_min": null, "global_valid_tokens_max": null, "global_valid_tokens_min_ratio": null}
```

Reading of the output:

- The analyzer recovers exactly the three spikes that landed in these console logs: seat 0 step 12,245
  (12,245) and seat 1 steps 24,935 and 25,091. Neighbour-median losses (2.417 / 2.385 / 2.386) match the
  pre-spike neighbourhood quoted above.
- **Seat 5 gap (confirmed, not found by the analyzer):** no occurrence of step 4,284 exists in any of the
  eight files. `trainer-5-20b-n256-attempt-1.console.log` contains 268 unique step keys spanning 4,001-4,268;
  its final pass ends at step 4,245 (loss 2.56241, grad_norm 0.1591, 02:09:49 UTC) when the launcher died.
  The W2 spike at step 4,284 lives in the orphaned process's rank-0 JSON log
  (`torchtitan-20b-from3000-fixedpos-20261120/logs/torchtitan.experiments.ezpz.train/2026-12-05-062014-rank0.jsonl`),
  which is not one of these seat console logs and was not analyzed here. Seat 5 attempts 2 and 3 contain
  zero step lines (both died at startup, exits 127 and 143).
- Seat 0 attempts 2, 3 and 4 also contain zero step lines (exits 143, 127 and 127); all three spikes the
  analyzer found are in attempt-1 logs.
- `grep -c global_valid_tokens` is 0 in all eight files. Every spike record above reports "no
  token-count metric logged" and `global_valid_tokens: null`. **This measures loss spikes only.** The
  token-count metric (`global_valid_tokens`) is what the backport adds, and none of these logs contain it,
  so this scan cannot confirm or refute the token-divisor mechanism from section 5; it only locates the
  loss events.
- Unique step coverage: seat 0 attempt 1 = 320 steps (12,001-12,320); seat 1 attempt 1 = 1,000 steps
  (24,301-25,300); seat 5 attempt 1 = 268 steps (4,001-4,268).
- The analyzer is a detector, not a proof of cause. The seat-0 and seat-1 spikes it reports are the
  same events documented in sections 1-3; no new spike candidates appeared.
