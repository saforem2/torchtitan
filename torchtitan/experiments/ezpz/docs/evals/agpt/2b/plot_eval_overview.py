#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlay v1 (fp32 master) 2B eval scores
against the 2B-MDS reference ceiling on a single figure per task.

v1 (bf16-master, archived) results are now at
docs/production/agpt/historical/v1-bf16/ and no longer plotted here.

Usage:
    python3 plot_eval_overview.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: F401

# Shared ambivalent + Iosevka styling (identical to the production
# charts) via the one helper, so eval + production charts match.
from torchtitan.experiments.ezpz.utils.palette import (
    COLOR_2B_256N,
    COLOR_2B_512N,
    COLOR_FORK,
    COLOR_MDS,
    COLOR_RANDOM,
)
from torchtitan.experiments.ezpz.utils.eval_svg_theme import apply_svg_text_contrast
from torchtitan.experiments.ezpz.utils.plot_style import apply_style

apply_style()

REPO_ROOT = Path(__file__).resolve().parents[7]
# Per-trajectory v2 eval roots; gbs differs per node count, so they
# can't be conflated.
V2_TRAJECTORIES = {
    # node_count -> (results dir, GBS)
    256: (
        REPO_ROOT / "outputs" / "evals" / "agpt-2b-v2-256n",
        6_144,
    ),  # LBS=2 × 256N × 12 GPUs
    512: (
        REPO_ROOT / "outputs" / "evals" / "agpt-2b-v2-512n",
        12_288,
    ),  # LBS=2 × 512N × 12 GPUs
}

# Only the 512N chain changed RoPE convention (at step 30,401); evals exported
# at or after that used the wrong convention and understate the model.
# Corrected re-exports live in a parallel `-ropefix` dir.
#
# 256N is DELIBERATELY ABSENT: it used the complex convention end to end across
# all 22 runs, so its evals were never corrupted. Giving it a corrected source
# would be the bug, not the fix.
#
# node_count -> (corrected dir, switch step)
V2_CORRECTED = {
    512: (REPO_ROOT / "outputs" / "evals" / "agpt-2b-v2-512n-ropefix", 30401),
}

# 2B-512 constant-LR fork, -REAL-fixedpos lineage (branched from the
# canonical chain at step-9200, re-forked from its own step-39900; done at
# step-46429). Same corpus and GBS as the canonical 512N chain, so it shares
# its token axis. cos_sin throughout (rope_flavor_for_step.py -> 2b_real).
# Written by scripts/eval/prod-chain/eval-prod-chain.sh (CHAIN=2b-real), which
# tags every task with its shot count, so it is read through _task_metrics:
# its bare `arc_challenge` key is 25-shot and must not land on a 0-shot curve.
FORK_TRAJECTORIES = {
    "512c": (REPO_ROOT / "outputs" / "evals" / "2b-real", 12_288),
}

# Pin every number to one shot count -- the eval scripts write a bare `<task>`
# alias for whichever shot group ran LAST, so mixing sources can splice two
# different measurements into one curve.
SHOTS = "0shot"
# 2B-MDS reference baseline (pre-torchtitan SophiaG, 140K steps / 7.77T tokens).
# Three stage dirs all symlink to the same physical ckpt dir — same step
# can appear up to 3 times; we average across replicates.
MDS_RESULTS_BASE = REPO_ROOT / "outputs" / "evals" / "agpt-2b-mds"
# MDS tokens/iter is CONSTANT across all 3 stages: micro=1 x grad-acc=2 x
# (256 nodes x 12 GPU) = GBS 6144, x seq 8192 = 50,331,648 tok/iter.
#
# The old 7_770e9/140_000 (~55.5M) figure was WRONG by +10.3%: it divided the
# 7.770T budget by 140,000 steps, but the run reached that budget at iteration
# 154,391, not 140,000. It stretched the MDS curve right, drawing the eval
# point at iter 92,859 some 480B too far along and ending the curve at a
# phantom 7.790T. On a v1-vs-v2 chart that systematically flatters v2.
#
# 6144*8192 is corroborated three ways: iter 92,859 -> 4.674T (exactly the
# olmo-mix stage-1 target), iter 140,353 -> 7.064T (exactly the dolmino
# cumulative), and iter 154,391 -> 7.771T (the real MDS budget). Verified
# against the Megatron-DeepSpeed train_aGPT_2B_*.sh TRAIN_TOKENS budgets.
MDS_TOKENS_PER_STEP = 6144 * 8192  # 50,331,648 tok/iter (GBS 6144 x seq 8192)
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

V2_SEQ = 8192

TASKS = ["hellaswag", "arc_easy", "arc_challenge", "winogrande"]
TASK_TITLES = {
    "hellaswag": "HellaSwag",
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "winogrande": "Winogrande",
}
RANDOM_BASELINE = {
    "hellaswag": 0.25,
    "arc_easy": 0.25,
    "arc_challenge": 0.25,
    "winogrande": 0.50,
}


def _task_metrics(results: dict, task: str) -> dict | None:
    """Metrics for `task`, pinned to SHOTS when the file records shot counts.

    Returns None when shot-tagged keys exist but not at SHOTS, rather than
    falling back to the bare key -- that alias holds whichever shot group ran
    LAST, so trusting it splices two different measurements into one curve.
    """
    tagged = results.get(f"{task}@{SHOTS}")
    if isinstance(tagged, dict):
        return tagged
    if any(k.startswith(f"{task}@") for k in results):
        return None
    # Untagged few-shot: SHOTS_SPEC="5:mmlu;25:arc_challenge" batches wrote no
    # @Nshot keys, so they look 0-shot by key shape while holding 25-shot
    # numbers. mmlu's presence is the tell -- a plain 0-shot commonsense pass
    # never includes it. Measured ~4pp high on 2b_v2_256's ARC-C.
    if task == "arc_challenge" and any(k.startswith("mmlu") for k in results):
        return None
    m = results.get(task)
    return m if isinstance(m, dict) else None


def _acc(metrics: dict) -> float | None:
    for k in ("acc_norm,none", "acc,none"):
        if k in metrics:
            return float(metrics[k])
    return None


def load_v2_trajectory(
    results_base: Path,
    corrected_base: Path | None = None,
    switch_step: int | None = None,
) -> dict[int, dict[str, float]]:
    """Load a chain's evals, splicing corrected results over the post-switch half.

    Chains that never switched convention pass corrected_base=None and read one
    dir unchanged -- which is the 256N case here, deliberately.
    """
    out = _load_one(results_base)
    if corrected_base is None or switch_step is None:
        return out
    corrected = _load_one(corrected_base)
    dropped: dict[str, int] = {}
    merged: dict[int, dict[str, float]] = {}
    for step, scores in out.items():
        if step < switch_step:
            merged[step] = scores
            continue
        fixed = corrected.get(step, {})
        for t in scores:
            if t not in fixed:
                dropped[t] = dropped.get(t, 0) + 1
        if fixed:
            merged[step] = dict(fixed)
    for step, scores in corrected.items():
        if step >= switch_step:
            merged.setdefault(step, scores)
    for t, n in sorted(dropped.items()):
        print(
            f"  NOTE [{results_base.name}/{t}]: {n} post-switch point(s) dropped"
            " -- corrected sweep did not cover this task; original values are"
            " wrongly permuted."
        )
    return merged


def _load_one(
    results_base: Path, *, pin_shots: bool = False
) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    if not results_base.exists():
        return out
    for step_dir in sorted(results_base.glob("step-*")):
        results_file = step_dir / "results" / "results.json"
        if not results_file.exists():
            continue
        try:
            step = int(step_dir.name.split("-")[1])
        except ValueError:
            continue
        with results_file.open() as f:
            payload = json.load(f)
        scores: dict[str, float] = {}
        results = payload.get("results", payload)
        for task in TASKS:
            m = _task_metrics(results, task) if pin_shots else results.get(task)
            if isinstance(m, dict) and (acc := _acc(m)) is not None:
                scores[task] = acc
        if scores:
            out[step] = scores
    return out


def load_mds() -> dict[int, dict[str, float]]:
    """MDS layout: <stage>/step-<N>/results/results.json with 3 stages all
    symlinked to the same physical ckpt dir for SophiaG. Average across
    replicates (XPU lm-eval is not bitwise-deterministic)."""
    if not MDS_RESULTS_BASE.exists():
        return {}
    by_step: dict[int, dict[str, list[float]]] = {}
    for p in sorted(MDS_RESULTS_BASE.glob("*/step-*/results/results.json")):
        try:
            step = int(p.parent.parent.name.split("-")[1])
        except ValueError:
            continue
        with p.open() as f:
            payload = json.load(f)
        results = payload.get("results", payload)
        for task in TASKS:
            m = _task_metrics(results, task)
            if m is not None and (acc := _acc(m)) is not None:
                by_step.setdefault(step, {}).setdefault(task, []).append(acc)
    return {
        step: {task: sum(vs) / len(vs) for task, vs in d.items()}
        for step, d in sorted(by_step.items())
    }


def _tokens_for(step: int, gbs: int, seq: int) -> float:
    return step * gbs * seq / 1e9


# Per-trajectory plot styles (one entry per V2_TRAJECTORIES key).
V2_STYLE = {
    256: {"color": COLOR_2B_256N, "marker": "s", "label_prefix": "v1 256N"},
    512: {"color": COLOR_2B_512N, "marker": "D", "label_prefix": "v1 512N"},
    "512c": {
        "color": COLOR_FORK,
        "marker": "o",
        "label_prefix": "v1 512N const-LR fork",
    },
}


def plot_per_task(
    v2_by_nodes: dict[int, dict[int, dict[str, float]]],
    v2_gbs: dict[int, int],
    mds: dict[int, dict[str, float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "AuroraGPT 2B  —  v1 (fp32 master) vs MDS (SophiaG reference)",
        fontsize=12,
        fontweight="bold",
    )
    for ax, task in zip(axes.flat, TASKS):
        ax.axhline(
            RANDOM_BASELINE[task],
            color=COLOR_RANDOM,
            lw=1,
            ls=":",
            label="random",
        )

        # MDS reference (pre-torchtitan SophiaG, 7.77T tokens).
        mds_steps = sorted(s for s in mds if task in mds[s])
        if mds_steps:
            mds_tokens = [s * MDS_TOKENS_PER_STEP / 1e9 for s in mds_steps]
            mds_y = [mds[s][task] for s in mds_steps]
            ax.plot(
                mds_tokens,
                mds_y,
                marker="x",
                ms=5,
                lw=1.4,
                color=COLOR_MDS,
                alpha=0.85,
                linestyle="--",
                label=f"MDS SophiaG ref (n={len(mds_steps)})",
            )

        all_y_max = 0.55
        if mds_steps:
            all_y_max = max(all_y_max, max(mds[s][task] for s in mds_steps))
        for nodes, v2_traj in v2_by_nodes.items():
            if not v2_traj:
                continue
            style = V2_STYLE.get(
                nodes, {"color": "#666", "marker": "x", "label_prefix": f"v1 {nodes}N"}
            )
            gbs = v2_gbs[nodes]
            v2_steps = sorted(v2_traj)
            v2_tokens = [_tokens_for(s, gbs, V2_SEQ) for s in v2_steps]
            v2_y = [v2_traj[s].get(task) for s in v2_steps]
            v2_pts = [(t, y) for t, y in zip(v2_tokens, v2_y) if y is not None]
            if not v2_pts:
                continue
            xs, ys = zip(*v2_pts)
            ax.plot(
                xs,
                ys,
                marker=style["marker"],
                ms=6,
                lw=1.8,
                color=style["color"],
                alpha=1.0,
                label=f"{style['label_prefix']} (n={len(xs)})",
            )
            all_y_max = max(all_y_max, max(ys))

        ax.set_xlabel("Tokens consumed (B)")
        ax.set_ylabel("Accuracy")
        ax.set_title(TASK_TITLES[task])
        ax.set_ylim(0.20, max(0.55, all_y_max * 1.10))
        ax.grid(alpha=0.25)

    # Single shared legend above the grid — per-axis legends were landing
    # directly over the climbing v2 trajectories.
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=min(len(labels), 4),
        fontsize=9,
        frameon=False,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150, bbox_inches="tight", transparent=True)
    apply_svg_text_contrast(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def print_table(
    v2_by_nodes: dict[int, dict[int, dict[str, float]]],
    v2_gbs: dict[int, int],
) -> None:
    print("\n## v2 — by training step\n")
    print("| Run | Step | Tokens (B) | HellaSwag | ARC-Easy | ARC-Chall | Winogrande |")
    print("|-----|-----:|-----------:|----------:|---------:|----------:|-----------:|")
    for nodes in v2_by_nodes:
        v2 = v2_by_nodes[nodes]
        gbs = v2_gbs[nodes]
        for step in sorted(v2):
            s = v2[step]
            tok = _tokens_for(step, gbs, V2_SEQ)
            cells = [f"{s[t]:.4f}" if t in s else "—" for t in TASKS]
            # Use {tok:.1f} (no width) so we don't get leading-space-in-bold
            # rendering like `** 10.1**`.
            print(
                f"| **{V2_STYLE[nodes]['label_prefix']}** | **{step:,}** | **{tok:.1f}** | "
                + " | ".join(f"**{c}**" for c in cells)
                + " |"
            )


def main() -> None:
    v2_by_nodes = {}
    v2_gbs = {}
    for nodes, (path, gbs) in V2_TRAJECTORIES.items():
        corrected_path, switch = V2_CORRECTED.get(nodes, (None, None))
        traj = load_v2_trajectory(path, corrected_path, switch)
        v2_by_nodes[nodes] = traj
        v2_gbs[nodes] = gbs
        print(f"loaded v1 {nodes}N: {len(traj)} steps from {path}")
    for key, (path, gbs) in FORK_TRAJECTORIES.items():
        v2_by_nodes[key] = _load_one(path, pin_shots=True)
        v2_gbs[key] = gbs
        print(
            f"loaded {V2_STYLE[key]['label_prefix']}: {len(v2_by_nodes[key])} steps from {path}"
        )
    mds = load_mds()
    print(f"loaded MDS reference: {len(mds)} steps from {MDS_RESULTS_BASE}")

    # Refuse to overwrite a good figure with an empty one. outputs/evals is
    # gitignored and lives on the cluster, so running this from a laptop
    # loads 0 steps for every series -- and matplotlib will happily render
    # and save the axes anyway. refresh_all.sh then auto-commits the result,
    # so a chart silently loses its data with every step reporting success.
    # Happened 2026-08-25: agpt 2b went 5 series -> 2, 20b 6 -> 3.
    out_path = FIG_DIR / "eval_overview.svg"
    total_points = sum(len(t) for t in v2_by_nodes.values()) + len(mds)
    if total_points == 0 and out_path.exists():
        # SKIP, not fail. The committed figure is good and the source data is
        # gitignored (outputs/evals, cluster-only), so having nothing to plot
        # off-cluster is the expected case -- not an error. Exiting 1 here made
        # refresh_all report a FAILURE on every off-cluster run, which trains
        # everyone to ignore its failure count. rc=0 with a clear line keeps
        # the guard (the committed figure is still not overwritten) while
        # reserving a non-zero exit for something actually wrong.
        print(
            f"SKIP {out_path.name}: every series loaded 0 steps, so the "
            f"committed figure is left alone.\n"
            f"  eval results are gitignored (outputs/evals) and live on the "
            f"cluster -- run this where the data is."
        )
        raise SystemExit(0)

    plot_per_task(v2_by_nodes, v2_gbs, mds, out_path)
    print_table(v2_by_nodes, v2_gbs)


if __name__ == "__main__":
    main()
