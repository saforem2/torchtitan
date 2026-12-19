#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""20B MMLU-5 (letter format) vs tokens, against the always-D baseline.

Reads the tracked ``mmlu5-20261204.json`` next to this script (collected from
the per-step ``mmlu5.json`` files the Aurora backfill wrote; see
``docs/evals/2026-12-04-20b-mmlu-aurora-oom.md``), so unlike
``plot_eval_overview.py`` it runs anywhere.

Usage:
    python3 plot_mmlu5.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from torchtitan.experiments.ezpz.utils.eval_svg_theme import apply_svg_text_contrast

from torchtitan.experiments.ezpz.utils.palette import (
    COLOR_20B_256N,
    COLOR_20B_512N,
    COLOR_RANDOM,
)
from torchtitan.experiments.ezpz.utils.plot_style import apply_style

apply_style()

HERE = Path(__file__).parent
DATA = HERE / "mmlu5-20261204.json"
OUT = HERE / "figures" / "mmlu5_letter.svg"
SEQ = 8192

# chain -> (label, color, marker, tokens(step) in B).
CHAINS = {
    "20b-512-fixedpos": (
        "20B-512 (GBS 12288)",
        COLOR_20B_512N,
        "D",
        lambda s: s * 12_288 * SEQ / 1e9,
    ),
    "20b-256-fixedpos": (
        "20B-256 (GBS 6144)",
        COLOR_20B_256N,
        "^",
        lambda s: s * 6_144 * SEQ / 1e9,
    ),
    # Forked from 20B-256 step-3000 (GBS 6144), then GBS 12288.
    "20b-3000-fork": (
        "20B fork from step-3000 (GBS 12288)",
        COLOR_20B_256N,
        "s",
        lambda s: (3_000 * 6_144 + (s - 3_000) * 12_288) * SEQ / 1e9,
    ),
}


def main() -> None:
    data = json.loads(DATA.read_text())
    always_d = data["always_d"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0.25, color=COLOR_RANDOM, lw=1, ls=":", label="random (0.25)")
    ax.axhline(always_d, color="#c62828", lw=1, ls="--", label=f"always-D ({always_d})")
    for chain, (label, color, marker, tokens) in CHAINS.items():
        # One point per step: prefer this backfill's run over the peer's.
        by_step: dict[int, dict] = {}
        for row in data["rows"]:
            if row["chain"] != chain:
                continue
            if row["step"] not in by_step or row["source"] == "agent":
                by_step[row["step"]] = row
        if not by_step:
            continue
        steps = sorted(by_step)
        ax.errorbar(
            [tokens(s) for s in steps],
            [by_step[s]["acc"] for s in steps],
            yerr=[by_step[s]["stderr"] or 0 for s in steps],
            color=color,
            linestyle="--" if chain == "20b-3000-fork" else "-",
            marker=marker,
            ms=5,
            lw=1.4,
            capsize=2,
            label=f"{label} (n={len(steps)})",
        )
        print(f"{chain}: {len(steps)} steps")
    ax.set_xlabel("Tokens consumed (B)")
    ax.set_ylabel("MMLU 5-shot acc (letter)")
    ax.set_title("AuroraGPT 20B MMLU-5 (letter format) sits at the always-D baseline")
    ax.set_ylim(0.23, 0.30)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", transparent=True)
    apply_svg_text_contrast(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
