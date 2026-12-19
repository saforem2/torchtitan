# LR finder: agpt_v2 (OLMo-2) sweep

AdamW LR sweeps for the `agpt_v2_*_4k_olmo_mix` configs (4K context, OLMo-2
tokenizer, `default_adamw`; activation remat left at each config's default), run
on Sunspot. 100 points per curve; sweep window differs by run (2B GBS 192 /
4B / 10B / 20B: 1e-8..1e-2; 2B GBS 768/1536/6144: 1e-8..1e-1). See the
`learning_rate` column in each CSV; do not read one window off another row.
Raw CSVs are checked in under [`data/2026-12-v2-olmo2-gbs-sweep/`](data/2026-12-v2-olmo2-gbs-sweep/);
one file per `(model, global_batch_size)` cell. One curve per file, 100 points
each.

![agpt_v2 loss vs LR](figures/lr_finder_v2_olmo2_gbs_sweep.png)

Left: 2B at GBS 192 / 768 / 1536 / 6144. Right: 4B / 10B / 20B at GBS 192,
plus 10B / 20B at GBS 768.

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
  break. The GBS 768 curve has no such jump and keeps falling to 1.63e-3. This
  is the only GBS dependence in the sweep, and it rests on one pair of runs;
  repeat it before setting a 20B production LR from it.
- All curves descend then rise again (the expected finder shape). The loss
  starts rising steeply past ~1e-2; treat the right edge of every curve as the
  blow-up region, not signal.

## Pending

- **4B at GBS 768/1536/6144** and **10B/20B at GBS 1536/6144** were never
  run. 4B has only GBS 192, and 10B/20B only two points (192, 768), so a
  GBS trend for 4B+ is not established. Any production LR decision for those
  sizes should wait for those sweeps (and a repeat of 20B at GBS 192, whose
  curve breaks at 1.07e-3), not extrapolate from what is here.
- **2B above GBS 6144** (e.g. 12288) is untested.

## Caveats

- These are **sweep endpoints**, not converged training losses. The numbers
  diagnose a good starting LR; they are not evidence that any of these LRs
  produces a good long run.
- All sweeps are AdamW. No mano / sophiag / muon arm exists for the v2 configs.
- `min_loss` values are EMA-smoothed (`smooth_frac=0.05`, bias-corrected), so
  they differ slightly from the raw per-step loss in the CSV.

## CSV layout

`data/2026-12-v2-olmo2-gbs-sweep/{2b,4b,10b,20b}_gbs{192,768,1536,6144}.csv`
(2B exists for all four; 10B/20B for 192 and 768; 4B only for 192). Columns:
`learning_rate, loss, timestamp, job_id, hostname, world_size, global_batch_size, seq_len`.

## Related

- LR-finder methodology: [`../README.md`](../README.md)
- v2 OLMo-2 evals: [`../evals/2026-12-17-v2-sunspot-sweep.md`](../../../evals/2026-12-17-v2-sunspot-sweep.md)
- Aurora 10B/20B LR findings (GBS 192) referenced by the v2 production configs
