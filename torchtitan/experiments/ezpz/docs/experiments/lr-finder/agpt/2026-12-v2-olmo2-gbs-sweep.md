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

Left: 2B at GBS 192 / 768 / 1536 / 6144. Right: 4B / 10B / 20B at GBS 192.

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

Job IDs are the `job_id` field recorded in each CSV by the finder itself;
no separate bookkeeping was needed to reconstruct them.

## What the curves show

- The 2B curves all show a clean descent-to-minimum-then-rise, with the minimum
  landing between ~5e-3 and ~9e-3 across GBS 192..6144. Within the flat-band
  tolerance the usable LR range for 2B is roughly **3e-3 .. 9e-3** at every GBS
  tested, i.e. the 2B optimum is essentially batch-size independent over this
  range, and there is no sign of the GBS=6144 run being squeezed into an
  unstable region.
- 4B shifts the minimum down to ~3.8e-3 and narrows the band to ~[1.9e-3, 5.7e-3].
- 10B and 20B at GBS 192 continue the shift: ~1.4e-3 and ~7.1e-4. The minimum
  is well inside the swept range (1e-8 .. 1e-2), so these are interior
  estimates, not lower bounds pinned to an edge.
- 10B and 20B bottom out inside the window (min at ~1.4e-3 and ~7.1e-4) and
  rise toward the right edge, so the min is an interior estimate, not an edge
  artifact.
- All curves descend then rise again (the expected finder shape). The loss
  starts rising steeply past ~1e-2; treat the right edge of every curve as the
  blow-up region, not signal.

## Pending

- **10B and 20B at GBS 768**: jobs `12488664` / `12488665` were still
  running when this page was written (~1 h in, sweep not yet complete).
  They are expected to be valid curves (the finder runs fine on current
  `ezpz`); they are just not included here yet, and this page should be
  updated once they land.
- **4B at GBS 768/1536/6144** and **10B/20B at GBS 1536/6144** were never
  run; the current data cannot distinguish a true GBS trend for 4B+ from
  noise. Any production LR decision for those sizes should wait for those
  sweeps, not extrapolate from 192-only.
- **2B at exactly 12288+** is untested.

## Caveats

- These are **sweep endpoints**, not converged training losses. The numbers
  diagnose a good starting LR; they are not evidence that any of these LRs
  produces a good long run.
- All sweeps are AdamW. No mano / sophiag / muon arm exists for the v2 configs.
- `min_loss` values are EMA-smoothed (`smooth_frac=0.05`, bias-corrected), so
  they differ slightly from the raw per-step loss in the CSV.

## CSV layout

`data/2026-12-v2-olmo2-gbs-sweep/{2b,4b,10b,20b}_gbs{192,768,1536,6144}.csv`
(2B exists for all four; 4B/10B/20B only for 192). Columns:
`learning_rate, loss, timestamp, job_id, hostname, world_size, global_batch_size, seq_len`.

## Related

- LR-finder methodology: [`../README.md`](../README.md)
- v2 OLMo-2 evals: [`../evals/2026-12-17-v2-sunspot-sweep.md`](../../../evals/2026-12-17-v2-sunspot-sweep.md)
- Aurora 10B/20B LR findings (GBS 192) referenced by the v2 production configs
