# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Collect the OLMo-2 ladder LR sweeps into one table.

Twelve sweeps (3 sizes x 4 optimizers) are too many to read off plots and
hand-transcribe into a report -- that transcription is where a digit gets
dropped and a training arm launches at 10x its measured LR. This reads the
CSVs the finder writes and reports each arm's suggested LR (the grid point
where the smoothed loss bottoms out), its flat band (smoothed loss within
0.05 nats of the minimum), and the minimum loss, using the finder's OWN
analysis function, so the number here cannot disagree with the number the
finder computed.

An arm whose smoothed minimum sits on the last sweep point reports
"MIN AT EDGE" instead of a suggestion: the curve never turned up, so the
window is too narrow and LRF_MAX_LR needs widening. That is the case worth
catching: the finder exits 0 in that situation, so an edge minimum looks
like a healthy run. Muon's cliff at 30B/GBS=960 was 5.68e-03, 5.7x above
the 1e-3 window the other optimizers use, which is exactly how a window
ends up too narrow.

Usage:
  python -m torchtitan.experiments.ezpz.scripts.summarize_lr_finder_ladder \
      [--root outputs] [--markdown]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

from torchtitan.experiments.ezpz.lr_finder import analyze_lr_curve

SIZES = ("5b", "10b", "30b")
OPTIMIZERS = ("adamw", "mano", "muon", "sophiag")


def _read(csv_path: str) -> tuple[list[float], list[float]]:
    lrs: list[float] = []
    losses: list[float] = []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            try:
                lr = float(row["learning_rate"])
                loss = float(row["loss"])
            except (KeyError, TypeError, ValueError):
                continue
            # Keep non-finite losses; the smoothed curve needs the rise
            # to locate the minimum.
            lrs.append(lr)
            losses.append(loss)
    return lrs, losses


def _find_csv(root: str, size: str, opt: str) -> str | None:
    # run_lr_finder.sh writes under <dump>/lr_finder/ezpz/ezpz.agpt/<flavor>/<opt>/,
    # and lr_finder.py now adds a gbs<N>/ (or tokens<N>/) level below <opt>.
    # Glob rather than reconstruct: the flavor segment has varied across
    # campaigns (30b vs 30b_olmo2tok), and a wrong guess reads as "no data".
    def _glob(dump: str) -> list[str]:
        hits: list[str] = []
        for leaf in ((opt,), (opt, "gbs*"), (opt, "tokens*")):
            pat = os.path.join(root, dump, "**", *leaf, "lr_finder_data.csv")
            hits += glob.glob(pat, recursive=True)
        return sorted(set(hits), key=os.path.getmtime)

    hits = _glob(f"lr_finder_*{size}_olmo2tok_gbs6144*{opt}*")
    if not hits:
        # adamw's first submissions predate the per-optimizer dump suffix.
        hits = _glob(f"lr_finder_{size}_olmo2tok_gbs6144")
    return hits[-1] if hits else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--smooth-frac", type=float, default=0.05)
    args = ap.parse_args()

    rows = []
    for size in SIZES:
        for opt in OPTIMIZERS:
            path = _find_csv(args.root, size, opt)
            if path is None:
                rows.append((size, opt, None, None, None, "no csv yet"))
                continue
            lrs, losses = _read(path)
            if len(lrs) < 5:
                rows.append(
                    (size, opt, None, None, None, f"{len(lrs)} rows -- too few")
                )
                continue
            analysis = analyze_lr_curve(lrs, losses, smooth_frac=args.smooth_frac)
            finite = [x for x in losses if x == x and abs(x) != float("inf")]
            raw_min = min(finite) if finite else None
            if analysis is None:
                rows.append(
                    (
                        size,
                        opt,
                        None,
                        None,
                        raw_min,
                        f"<5 usable points ({len(lrs)} rows)",
                    )
                )
                continue
            note = f"{len(lrs)} rows"
            if analysis["lr"] >= lrs[-1]:
                # Argmin sits on the last grid point: the curve never turned
                # up, so the window closed before the minimum was bracketed.
                note = f"MIN AT RIGHT EDGE -- widen LRF_MAX_LR ({note})"
            rows.append(
                (
                    size,
                    opt,
                    analysis["lr"],
                    (analysis["band_lo"], analysis["band_hi"]),
                    analysis["min_loss"],
                    note,
                )
            )

    def fmt_band(band):
        if band is None:
            return "-"
        lo, hi = band
        return f"{lo:.1e}-{hi:.1e}"

    if args.markdown:
        print(
            "| size | optimizer | suggested LR | flat band (+0.05) | min loss | note |"
        )
        print("|---|---|---:|---|---:|---|")
        for size, opt, sug, band, ml, note in rows:
            f = lambda v, p=".3e": f"{v:{p}}" if v is not None else ""
            print(
                f"| {size} | {opt} | {f(sug)} | {fmt_band(band)} | "
                f"{f(ml, '.4f')} | {note} |"
            )
    else:
        print(
            f"{'size':>5} {'opt':>8} {'suggested':>11} {'flat band':>22} "
            f"{'min loss':>9}  note"
        )
        for size, opt, sug, band, ml, note in rows:
            f = lambda v, p=".3e": f"{v:{p}}" if v is not None else "-"
            print(
                f"{size:>5} {opt:>8} {f(sug):>11} {fmt_band(band):>22} "
                f"{f(ml, '.4f'):>9}  {note}"
            )

    missing = [r for r in rows if r[2] is None]
    if missing:
        print(f"\n{len(missing)} of {len(rows)} arms have no suggestion yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
