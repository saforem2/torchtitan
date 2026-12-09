# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Loss of the 20B fork chains against their parents and siblings (2026-12-06).

Reads ``20b-forks-20261206-data.csv`` next to this file (validator loss per
100 steps, and train loss as the median over 50-step bins with the one-step
~1000x spikes dropped). Writes ``20b-forks-20261206.{svg,png}``.

    python3 torchtitan/experiments/ezpz/docs/production/figures/plot_20b_forks_20261206.py
"""

import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
# Load plot_style by path so this runs without importing torch.
_spec = importlib.util.spec_from_file_location(
    "plot_style", HERE.parents[2] / "utils" / "plot_style.py"
)
_ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ps)
_ps.apply_style()

LABELS = {
    "20b512_parent": "20B-512 pre-fixedpos (to step 10,800)",
    "20b512_fixedpos": "20B-512 fixedpos (from step-10800)",
    "20b256_parent": "20B-256 pre-fixedpos (to step 20,900)",
    "20b256_fixedpos": "20B-256 fixedpos (from step-20900)",
    "from3000": "20B from3000 fork (from step-3000)",
}
COLORS = {
    "20b512_parent": "#f4a261",
    "20b512_fixedpos": "#e76f51",
    "20b256_parent": "#8ecae6",
    "20b256_fixedpos": "#219ebc",
    "from3000": "#2a9d8f",
}

data = {}
with open(HERE / "20b-forks-20261206-data.csv") as f:
    for r in csv.DictReader(f):
        data.setdefault((r["series"], r["kind"]), []).append(
            (float(r["tokens_T"]), float(r["loss"]))
        )


def _break_gaps(pts, gap=0.03):
    """Insert a NaN where consecutive points are > gap T apart (no record)."""
    out = []
    for i, (x, y) in enumerate(sorted(pts)):
        if out and x - out[-1][0] > gap:
            out.append((x, float("nan")))
        out.append((x, y))
    return zip(*out)


fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5.5))
for key, label in LABELS.items():
    pts = data.get((key, "val"), [])
    if pts:
        x, y = _break_gaps(pts)
        ax0.plot(x, y, "o-", ms=2.5, lw=1.2, color=COLORS[key], label=label)
ax0.set_xlabel("tokens (T)")
ax0.set_ylabel("validator loss")
ax0.set_ylim(2.35, 2.80)
ax0.set_title("Validator loss, all 20B chains (gaps = no record)")
ax0.legend(fontsize=8, loc="upper right")

# Zoom: the from3000 fork against its parent, same GBS, same steps.
for key, kind, style in [
    ("20b512_parent", "train", "-"),
    ("from3000", "train", "-"),
    ("20b256_parent", "val", "o--"),
    ("20b512_parent", "val", "o--"),
    ("from3000", "val", "o--"),
]:
    pts = [(x, y) for x, y in data.get((key, kind), []) if 0.25 <= x <= 0.60]
    if pts:
        x, y = _break_gaps(pts)
        ax1.plot(
            x,
            y,
            style,
            ms=3,
            lw=1.2,
            color=COLORS[key],
            label=f"{LABELS[key].split(' (')[0]} {kind}",
        )
for t, txt in [
    (3000 * 12288 * 8192 / 1e12, "fork: RoPE switch\nstep 3001"),
    (4400 * 12288 * 8192 / 1e12, "parent: RoPE switch\nstep 4401"),
]:
    ax1.axvline(t, color="gray", ls=":", lw=1)
    ax1.text(t + 0.003, 2.92, txt, fontsize=7, va="top")
ax1.set_xlabel("tokens (T)")
ax1.set_ylabel("loss")
ax1.set_ylim(2.45, 2.95)
ax1.set_title("from3000 fork vs parent, 0.25-0.60T")
ax1.legend(fontsize=7, loc="lower left")

fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(HERE / f"20b-forks-20261206.{ext}", dpi=150)
print("wrote", HERE / "20b-forks-20261206.svg")
