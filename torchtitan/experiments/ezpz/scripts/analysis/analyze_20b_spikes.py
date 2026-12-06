#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Spike scan for AuroraGPT umbrella seat logs.

Reads trainer console logs (the `trainer-<idx>-*.console.log` files the
umbrella writes under `logs/multi-autoretry-<jobid>/`) and flags single
steps whose loss or grad_norm jumps far above the neighbouring steps. A
spike in this codebase's 20B seats looked like a ~1000x loss with a ~1000x
grad_norm and a normal `global_max_loss`; see
`docs/production/2026-12-06-20b-loss-spikes.md`.

This is a detector, not a proof of cause. For a spike it prints the step and,
when the token-count diagnostic from PR #130 (or its backport) is present in
the log, the DP min/max and min/expected ratio for that step and the steps
flanking it.

Usage:
    analyze_20b_spikes.py FILE [FILE ...]
    analyze_20b_spikes.py --json FILE ...     # machine-readable output
    analyze_20b_spikes.py --threshold 50 FILE # flag steps > 50x the rolling median

Input lines look like:

    step:  12245  loss: 2442.25  grad_norm:  318.7  ...
    step:  12245  global_valid_tokens: 196608  dp min/max: 180000/196608  min/expected: 0.916667

Either form may appear alone in a log. Steps are matched by number.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# step:  12245  loss:  2.41  grad_norm:  0.267  memory: ... tps:  ...
LOSS_RE = re.compile(
    r"step:\s*(?P<step>\d+)\s+loss:\s*(?P<loss>[\d.]+)"
    r"(?:\s+grad_norm:\s*(?P<gn>[\d.]+))?"
)
# step:  12245  global_valid_tokens: 196608  dp min/max: 180000/196608  min/expected: 0.916667
TOK_RE = re.compile(
    r"step:\s*(?P<step>\d+)\s+global_valid_tokens:\s*(?P<cnt>\d+)"
    r"\s+dp min/max:\s*(?P<tmin>\d+)/(?P<tmax>\d+)"
    r"\s+min/expected:\s*(?P<ratio>[\d.]+)"
    r"|step:\s*(?P<step2>\d+)\s+global_valid_tokens:\s*(?P<cnt2>\d+)"
)
# The same metric written as JSON (W&B-style or rank-0 jsonl).
JSON_RE = re.compile(r"global_valid_tokens")


def parse(path: Path):
    steps: dict[int, dict] = {}

    def get(s):
        return steps.setdefault(s, {})

    with path.open(errors="replace") as f:
        for raw in f:
            line = ANSI_RE.sub("", raw).strip()
            if not line:
                continue
            if "{" in line and JSON_RE.search(line):
                # Best effort: both flat and nested records. Skip on any error;
                # the console line is the authoritative source.
                try:
                    obj = json.loads(line[line.index("{") :])
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    d = obj.get("metrics", obj) if isinstance(obj.get("metrics"), dict) else obj
                    step = obj.get("step") or obj.get("global_step")
                    if isinstance(step, int):
                        rec = get(step)
                        for src, key in ((d, "global_valid_tokens"), (d, "global_valid_tokens_min"),
                                         (d, "global_valid_tokens_max"), (d, "global_valid_tokens_min_ratio")):
                            if isinstance(src, dict) and src.get(key) is not None:
                                rec[key] = src[key]
                    continue
            m = LOSS_RE.search(line)
            if m:
                rec = get(int(m["step"]))
                rec["loss"] = float(m["loss"])
                if m["gn"] is not None:
                    rec["grad_norm"] = float(m["gn"])
                continue
            m = TOK_RE.search(line)
            if m:
                step = int(m["step"] or m["step2"])
                rec = get(step)
                rec["global_valid_tokens"] = int(m["cnt"] or m["cnt2"])
                if m["tmin"]:
                    rec["global_valid_tokens_min"] = int(m["tmin"])
                    rec["global_valid_tokens_max"] = int(m["tmax"])
                    rec["global_valid_tokens_min_ratio"] = float(m["ratio"])
    return steps


def median(xs):
    if not xs:
        return None
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def spikes(steps, threshold):
    losses = {s: r["loss"] for s, r in steps.items() if "loss" in r}
    out = []
    for s, r in sorted(steps.items()):
        if "loss" not in r:
            continue
        lo, hi = max(0, s - 5), s + 6
        neighbours = [v for k, v in losses.items() if lo <= k < s and abs(k - s) <= 5]
        neighbours += [v for k, v in losses.items() if s < k < hi]
        ref = median(neighbours)
        if ref and r["loss"] > threshold * ref:
            out.append((s, r, ref))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true", help="emit JSON lines")
    ap.add_argument("--threshold", type=float, default=20.0,
                    help="ratio to neighbour median that flags a step as a spike")
    args = ap.parse_args()

    for path in args.files:
        steps = parse(path)
        flagged = spikes(steps, args.threshold)
        # A logged token-count is first-class evidence; print it for every flagged step.
        rows = []
        for s, r, ref in flagged:
            rows.append({
                "step": s,
                "loss": r.get("loss"),
                "grad_norm": r.get("grad_norm"),
                "neighbour_median_loss": ref,
                "global_valid_tokens": r.get("global_valid_tokens"),
                "global_valid_tokens_min": r.get("global_valid_tokens_min"),
                "global_valid_tokens_max": r.get("global_valid_tokens_max"),
                "global_valid_tokens_min_ratio": r.get("global_valid_tokens_min_ratio"),
            })
        if args.json:
            for row in rows:
                print(json.dumps({"file": str(path), **row}))
            continue
        print(f"== {path}: {len(steps)} steps, {len(rows)} spike candidate(s)")
        for row in rows:
            line = (f"  step {row['step']}: loss={row['loss']:.5f} "
                    f"grad_norm={row['grad_norm']} vs neighbours {row['neighbour_median_loss']:.5f}")
            gvt = row["global_valid_tokens"]
            if gvt is None:
                print(line + "  (no token-count metric logged)")
            else:
                print(line + (f"  gvt={gvt} dp min/max={row.get('global_valid_tokens_min')}/"
                              f"{row.get('global_valid_tokens_max')} "
                              f"ratio={row.get('global_valid_tokens_min_ratio')}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
