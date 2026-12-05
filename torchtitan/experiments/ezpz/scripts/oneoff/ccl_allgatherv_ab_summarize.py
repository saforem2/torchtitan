# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize ccl_allgatherv_ab*.pbs consoles: per run and per (model, arm).

Usage: python3 ccl_allgatherv_ab_summarize.py <ab-JOB dir> [--skip 10]
    [--tokens-per-rank-step 16384] [--warmup-rep 0]

Steady state = logged steps > --skip. tps/mfu are as logged by rank 0 (tps is
per rank). Step time is derived from tps: tokens per rank per step / tps
(LBS 2 x seq 8192 = 16384), because the log timestamps have 1 s resolution.
Runs with rep == --warmup-rep (default r0, the compile/cache warm-up) are
listed per run but left out of the per-arm table. Median delta vs D and the
spread of the D runs are both printed: a delta inside the D spread is noise.
"""

import argparse
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(
    r"step:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+).*?tps:\s*([\d,]+).*?mfu:\s*([\d.]+)%"
)


def parse(path):
    rows = {}
    for raw in path.read_text(errors="replace").splitlines():
        m = LINE.search(ANSI.sub("", raw))
        if not m:
            continue
        step, loss, gn, tps, mfu = m.groups()
        rows[int(step)] = (
            float(loss),
            float(gn),
            float(tps.replace(",", "")),
            float(mfu),
        )
    return dict(sorted(rows.items()))


def q10_90(v):
    if len(v) < 2:
        return v[0], v[0]
    q = st.quantiles(v, n=10)
    return q[0], q[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("d", type=Path)
    ap.add_argument("--skip", type=int, default=10)
    ap.add_argument("--tokens-per-rank-step", type=int, default=16384)
    ap.add_argument("--warmup-rep", default="0")
    a = ap.parse_args()
    tok = a.tokens_per_rank_step
    runs = {}
    for p in sorted(a.d.glob("*.console.log")):
        runs[p.name[: -len(".console.log")]] = parse(p)
    groups = defaultdict(list)
    print(
        "| run | steps | median tps | median MFU % | median step s | p10-p90 step s |"
    )
    print("|---|---:|---:|---:|---:|---|")
    for tag, rows in runs.items():
        steps = [s for s in rows if s > a.skip]
        if len(steps) < 3:
            print(f"| {tag} | {len(rows)} | -- | -- | -- | -- |")
            continue
        tps = [rows[s][2] for s in steps]
        mfu = [rows[s][3] for s in steps]
        dts = [tok / t for t in tps]
        lo, hi = q10_90(dts)
        print(
            f"| {tag} | {len(rows)} | {st.median(tps):,.0f} | {st.median(mfu):.2f} | "
            f"{st.median(dts):.3f} | {lo:.3f}-{hi:.3f} |"
        )
        model, arm, rep = tag.split("-")[:3]
        if rep == f"r{a.warmup_rep}":
            continue
        key = (model, arm, "det" if tag.endswith("-det") else "")
        groups[key].append((tps, mfu, dts))
    print()
    print(
        "| model | arm | runs | median tps | median MFU % | median step s | p10-p90 step s | per-run median tps | delta tps vs D |"
    )
    print("|---|---|---:|---:|---:|---:|---|---|---:|")
    base = {}
    for key in sorted(groups, key=lambda k: (k[0], k[2], k[1] != "D", k[1])):
        g = groups[key]
        tps = st.median([x for r in g for x in r[0]])
        mfu = st.median([x for r in g for x in r[1]])
        dts = [x for r in g for x in r[2]]
        lo, hi = q10_90(dts)
        per_run = ", ".join(f"{st.median(r[0]):,.0f}" for r in g)
        if key[1] == "D":
            base[(key[0], key[2])] = tps
        b = base.get((key[0], key[2]))
        delta = f"{100 * (tps / b - 1):+.2f}%" if b else "--"
        print(
            f"| {key[0]}{'-det' if key[2] else ''} | {key[1]} | {len(g)} | {tps:,.0f} | {mfu:.2f} | "
            f"{st.median(dts):.3f} | {lo:.3f}-{hi:.3f} | {per_run} | {delta} |"
        )
    print()
    print("Loss by step (first 12 steps), per run:")
    for tag, rows in runs.items():
        print(tag, " ".join(f"{rows[s][0]:.5f}" for s in list(rows)[:12]))
    print("grad_norm by step (first 12 steps), per run:")
    for tag, rows in runs.items():
        print(tag, " ".join(f"{rows[s][1]:.4f}" for s in list(rows)[:12]))
    print("Max |loss - D median| over all logged steps, per run (same model):")
    for model in sorted({t.split("-")[0] for t in runs}):
        tags = [t for t in runs if t.startswith(model + "-") and runs[t]]
        dtags = [t for t in tags if t.split("-")[1] == "D" and not t.endswith("-det")]
        if not dtags:
            continue
        common = set.intersection(*(set(runs[t]) for t in tags))
        ref = {s: st.median([runs[t][s][0] for t in dtags]) for s in common}
        for t in tags:
            if common:
                print(
                    t,
                    f"{max(abs(runs[t][s][0] - ref[s]) for s in common):.5f} over {len(common)} steps",
                )


if __name__ == "__main__":
    main()
