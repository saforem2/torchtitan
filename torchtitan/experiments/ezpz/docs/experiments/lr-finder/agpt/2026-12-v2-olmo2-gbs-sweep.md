# LR finder: agpt_v2 (OLMo-2) sweep

AdamW LR sweeps for the `agpt_v2_*_4k_olmo_mix` configs (4K context, OLMo-2
tokenizer, `default_adamw`; activation remat left at each config's default), run
on Sunspot. 100 points per curve; sweep window differs by run (all runs at
GBS 192, plus the original 10B/20B GBS 768 runs: 1e-8..1e-2; all other
runs at GBS >= 768: 1e-8..1e-1). See the
`learning_rate` column in each CSV; do not read one window off another row.
Raw CSVs are checked in under [`data/2026-12-v2-olmo2-gbs-sweep/`](data/2026-12-v2-olmo2-gbs-sweep/);
one file per `(model, global_batch_size)` cell. One curve per file, 100 points
each.

![agpt_v2 loss vs LR](figures/lr_finder_v2_olmo2_gbs_sweep.png)

One panel per model size, all four GBS values per panel (plus the 20B GBS 192
repeat).

## Smoothed-minimum results

`analyze_lr_curve` (`smooth_frac=0.05`, `flat_margin=0.05` nats), i.e. the same
criterion the finder itself reports. `band` is the contiguous run of grid
points whose smoothed loss stays within 0.05 nats of the minimum.

| model | GBS | LR at min | flat band (+0.05) | min (smoothed) | job |
|---|---:|---:|---|---:|---|
| 2B | 192 | 4.98e-3 | 3.27e-3 .. 8.70e-3 | 9.71 | 12487954 |
| 2B | 768 | 8.70e-3 | 5.34e-3 .. 1.42e-2 | 9.25 | 12487969 |
| 2B | 1536 | 7.39e-3 | 4.53e-3 .. 1.20e-2 | 9.24 | 12487970 |
| 2B | 6144 | 5.34e-3 | 3.85e-3 .. 8.70e-3 | 9.53 | 12487971 |
| 4B | 192 | 3.76e-3 | 1.87e-3 .. 5.72e-3 | 9.56 | 12487955 |
| 10B | 192 | 1.42e-3 | 9.33e-4 .. 2.15e-3 | 9.44 | 12488381 |
| 20B | 192 | 7.06e-4 | 5.34e-4 .. 9.33e-4 | 9.60 | 12488382 |
| 10B | 768 | 1.42e-3 | 9.33e-4 .. 2.15e-3 | 9.46 | 12488664 |
| 20B | 768 | 1.63e-3 | 9.33e-4 .. 2.48e-3 | 9.47 | 12488665 |
| 4B | 768 | 2.78e-3 | 2.01e-3 .. 3.85e-3 | 9.09 | 12489106 |
| 4B | 1536 | 2.36e-3 | 1.71e-3 .. 3.85e-3 | 9.23 | 12489107 |
| 4B | 6144 | 2.78e-3 | 1.71e-3 .. 4.54e-3 | 9.22 | 12489108 |
| 10B | 1536 | 1.45e-3 | 1.05e-3 .. 2.36e-3 | 9.45 | 12489104 |
| 10B | 6144 | 1.71e-3 | 1.05e-3 .. 2.36e-3 | 9.18 | 12489338 |
| 20B | 1536 | 8.90e-4 | 5.46e-4 .. 1.45e-3 | 9.01 | 12489102 |
| 20B | 6144 | 1.71e-3 | 1.23e-3 .. 2.36e-3 | 8.95 | 12489339 |
| 20B | 192 (repeat) | 1.23e-3 | 7.06e-4 .. 1.87e-3 | 9.41 | 12489101 |

Job IDs are the `job_id` field recorded in each CSV by the finder itself;
no separate bookkeeping was needed to reconstruct them.

## What the curves show

- The 2B curves all show a clean descent-to-minimum-then-rise, with the minimum
  landing between ~5e-3 and ~9e-3 across GBS 192..6144. The flat bands differ
  by GBS; the range inside the band at **every** GBS tested is their
  intersection, **5.34e-3 .. 8.70e-3** (lower edge set by GBS 768, upper by
  GBS 192 and 6144). The 2B optimum moves little over this range, and there is
  no sign of the GBS=6144 run being squeezed into an unstable region.
- 4B shifts the minimum down to ~3.8e-3 and narrows the band to ~[1.9e-3, 5.7e-3].
- 10B and 20B at GBS 192 continue the shift: ~1.4e-3 and ~7.1e-4. Both bottom
  out inside the swept range (1e-8 .. 1e-2) and rise toward the right edge, so
  these are interior estimates, not edge artifacts.
- At GBS 768, 10B is unchanged (1.42e-3, same band) but 20B moves up ~2.3x to
  1.63e-3, and its band (9.33e-4 .. 2.48e-3) does not overlap its GBS 192 band
  (5.34e-4 .. 9.33e-4, touching only at the shared grid point). The GBS 192
  curve does not bottom out smoothly: its raw loss jumps +0.17 nats between
  9.33e-4 and 1.07e-3 (9.56 -> 9.73) and stays up, so its minimum marks that
  break.
- **The 20B GBS 192 repeat (job 12489101) does not reproduce that jump.** The
  repeat descends smoothly through 1.07e-3 (raw loss 9.41, vs 9.73 in the
  original) and bottoms out at 1.23e-3 (smoothed min 9.41), with a band of
  7.06e-4 .. 1.87e-3 that *contains* the original band. The original's sharp
  break is therefore a single-run artifact, not a property of the GBS 192
  batch. Taken together, the 20B GBS ladder (192: 7.1e-4 / 1.23e-3 on the two
  runs; 768: 1.63e-3; 1536: 8.9e-4; 6144: 1.71e-3) is flat within noise -- no
  GBS trend can be claimed from these data, and no GBS-dependent LR correction
  is warranted for 20B.
- The new cells fill in 4B and the two larger sizes at 1536/6144:
  - 4B: 768 / 1536 / 6144 give 2.78e-3 / 2.36e-3 / 2.78e-3 -- flat, bands
    overlapping with the GBS 192 band (1.87e-3 .. 5.72e-3). 4B shows no
    meaningful GBS dependence; the LR in-band at all four batch sizes is
    [2.01e-3, 3.85e-3].
  - 10B: 1536 / 6144 give 1.45e-3 / 1.71e-3, effectively identical to the
    192/768 values (1.42e-3 both). 10B shows no GBS dependence across
    192..6144; the LR in-band at all four batch sizes is [1.05e-3, 2.15e-3].
  - 20B: 1536 / 6144 give 8.90e-4 / 1.71e-3; both bands overlap the 768 and
    repeat-192 bands. No GBS dependence is measurable, but note the four-way
    intersection is narrow (repeat included: [1.23e-3, 1.45e-3]) and empty if
    the original GBS 192 curve is used instead of the repeat.
- The 10B and 20B GBS 6144 cells were re-run: the first attempts (12489105 /
  12489103) exited at ~5.5h without writing a CSV; the reruns 12489338 (10B,
  08:07:15) and 12489339 (20B, 07:53:02) completed and produced the CSVs
  above.
- All curves descend then rise again (the expected finder shape). The loss
  starts rising steeply past ~1e-2; treat the right edge of every curve as the
  blow-up region, not signal.

## Pending

- **2B above GBS 6144** (e.g. 12288) is untested; ruled out of scope by the
  owner after the gap-fill sweep was approved (2B is flat across 192..6144).
- Nothing else in the sweep grid is outstanding. The 20B GBS 192 repeat and
  the 1536/6144 cells for 4B/10B/20B are recorded above.
- GBS trend conclusion: none of 4B, 10B, 20B shows a GBS-dependent optimum
  across 192..6144. No LR is in-band at every GBS for 20B: the four-way
  intersection is empty with the original 20B GBS 192 run (band ends
  9.33e-4), and only 1.23e-3 .. 1.45e-3 with the repeat. For a single setting
  that is in-band at every measured GBS use the intersections:
  2B [5.34e-3, 8.70e-3], 4B [2.01e-3, 3.85e-3], 10B [1.05e-3, 2.15e-3],
  20B (repeat) [1.23e-3, 1.45e-3]. Do not quote a wider "defensible anywhere"
  range from the union of the per-GBS bands.

## Caveats

- These are **sweep endpoints**, not converged training losses. The numbers
  diagnose a good starting LR; they are not evidence that any of these LRs
  produces a good long run.
- All sweeps are AdamW. No mano / sophiag / muon arm exists for the v2 configs.
- `min_loss` values are EMA-smoothed (`smooth_frac=0.05`, bias-corrected), so
  they differ slightly from the raw per-step loss in the CSV.

## CSV layout

`data/2026-12-v2-olmo2-gbs-sweep/{2b,4b,10b,20b}_gbs{192,768,1536,6144}.csv`
plus `20b_gbs192_repeat_12489101.csv` (the independent repeat of the 20B GBS
192 cell, job 12489101). Every cell in the 4x4 grid is present. Columns:
`learning_rate, loss, timestamp, job_id, hostname, world_size, global_batch_size, seq_len`.

## Related

- LR-finder methodology: [`../README.md`](../README.md)
- v2 OLMo-2 evals: [`../evals/2026-12-17-v2-sunspot-sweep.md`](../../../evals/2026-12-17-v2-sunspot-sweep.md)
- Aurora 10B/20B LR findings (GBS 192) referenced by the v2 production configs
