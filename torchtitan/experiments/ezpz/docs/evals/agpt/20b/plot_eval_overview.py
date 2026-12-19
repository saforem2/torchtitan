#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlay the BF16-master baseline and FP32-master v1 20B
eval scores on a single figure per task.

The v1 scores are hardcoded from the eval table in this directory's
README (frozen-RMSNorm regime, all hover near random). The v2 scores
are loaded fresh from outputs/evals/agpt-20b-v2-512n/step-{N}/results/results.json
each run, so this script can be re-run as new v2 ckpts get evaluated.

If v2 even moves a few percentage points above v1's flat line, the
fp32-master fix is validated end-to-end.

Usage:
    python3 plot_eval_overview.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: F401
from torchtitan.experiments.ezpz.utils.eval_svg_theme import apply_svg_text_contrast

# Shared ambivalent + Iosevka styling (identical to the production
# charts) via the one helper, so eval + production charts match.
from torchtitan.experiments.ezpz.utils.palette import (
    COLOR_20B_256N,
    COLOR_20B_512N,
    COLOR_MDS,
    COLOR_RANDOM,
    COLOR_V1,
)
from torchtitan.experiments.ezpz.utils.plot_style import apply_style

apply_style()

REPO_ROOT = Path(__file__).resolve().parents[7]
# Per-trajectory v2 eval roots; gbs differs per node count, so they
# can't be conflated. Mirror docs/evals/agpt/2b/plot_eval_overview.py.
V2_TRAJECTORIES = {
    # node_count -> (results dir, GBS)
    256: (REPO_ROOT / "outputs" / "evals" / "agpt-20b-v2-256n", 6_144),
    512: (REPO_ROOT / "outputs" / "evals" / "agpt-20b-v2-512n", 12_288),
}

# BOTH 20B chains changed RoPE convention mid-flight, and every eval exported
# at or after the switch used the wrong convention -- understating the model by
# up to 0.089 on ARC-C, growing with training, which INVERTS the trend rather
# than shifting it. Corrected re-exports live in parallel `-ropefix` dirs
# covering exactly the post-switch steps.
#
# node_count -> (corrected dir, switch step)
V2_CORRECTED = {
    256: (REPO_ROOT / "outputs" / "evals" / "agpt-20b-v2-256n-ropefix", 3101),
    512: (REPO_ROOT / "outputs" / "evals" / "agpt-20b-v2-512n-ropefix", 4401),
}

# Later, correctly exported segments of the same trajectories. These must be
# applied after the RoPE splice: they already used ``20b_real`` and therefore
# must not be discarded merely because the dedicated ropefix sweep ended
# earlier. Keep this aligned with plot_evals_combined.py::extra_subdirs.
V2_EXTRA = {
    512: [REPO_ROOT / "outputs" / "evals" / "agpt-20b-v2-512n-constlr"],
}

# Correctly exported production-tail results that landed in the legacy base
# directory. Whitelist exact steps rather than re-admitting every post-switch
# base result, because the others were exported with the wrong RoPE flavor.
V2_TRUSTED_BASE_STEPS = {256: {16_000, 17_500}}

# Pin every number to one shot count. The eval scripts write `<task>@<N>shot`
# keys plus a bare `<task>` alias for whichever group ran LAST, so on steps
# where a 25-shot ARC-C pass followed the 0-shot pass the bare key IS the
# 25-shot number. The corrected sweep ran 0-shot throughout, so reading bare
# keys splices two different measurements into one curve.
SHOTS = "0shot"
# 2B-MDS reference baseline overlaid for cross-size capacity comparison
# (pre-torchtitan SophiaG, 140K steps / 7.77T tokens). Same trajectory
# overlay used on the 2B eval page.
MDS_RESULTS_BASE = REPO_ROOT / "outputs" / "evals" / "agpt-2b-mds"
MDS_RESULTS_EXTRA = [
    REPO_ROOT / "outputs" / "evals" / "agpt-2b-mds-7771T" / "stage3-mix"
]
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

# v1 (bf16-tainted) scores from the eval README. Steps × GBS=3072 × seq=8192.
V1_RESULTS = {
    100: {
        "hellaswag": 0.2650,
        "arc_easy": 0.2571,
        "arc_challenge": 0.2560,
        "winogrande": 0.4957,
    },
    500: {
        "hellaswag": 0.2562,
        "arc_easy": 0.2712,
        "arc_challenge": 0.2355,
        "winogrande": 0.4886,
    },
    1000: {
        "hellaswag": 0.2549,
        "arc_easy": 0.2647,
        "arc_challenge": 0.2440,
        "winogrande": 0.5178,
    },
    1500: {
        "hellaswag": 0.2505,
        "arc_easy": 0.2681,
        "arc_challenge": 0.2398,
        "winogrande": 0.4807,
    },
    2000: {
        "hellaswag": 0.2480,
        "arc_easy": 0.2740,
        "arc_challenge": 0.2543,
        "winogrande": 0.5020,
    },
    2500: {
        "hellaswag": 0.2462,
        "arc_easy": 0.2736,
        "arc_challenge": 0.2483,
        "winogrande": 0.5193,
    },
}
V1_GBS = 3072  # LBS=1
V1_SEQ = 8192
V2_SEQ = 8192

TASKS = ["hellaswag", "arc_easy", "arc_challenge", "winogrande"]
TASK_TITLES = {
    "hellaswag": "HellaSwag",
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "winogrande": "Winogrande",
}
RANDOM_BASELINE = {
    "hellaswag": 0.25,  # 4-way
    "arc_easy": 0.25,  # 4-way
    "arc_challenge": 0.25,  # 4-way
    "winogrande": 0.50,  # 2-way
}


def _acc(metrics: dict, task: str) -> float | None:
    """Read the canonical metric used by the published 20B tables."""
    keys = (
        ("acc_norm,none", "acc,none")
        if task in {"hellaswag", "arc_challenge"}
        else ("acc,none", "acc_norm,none")
    )
    for k in keys:
        if k in metrics:
            return float(metrics[k])
    return None


def _task_metrics(results: dict, task: str, n_shot: dict | None = None) -> dict | None:
    """Metrics for `task`, pinned to SHOTS when the file records shot counts.

    Returns None when shot-tagged keys exist but not at SHOTS, rather than
    falling back to the bare key -- that key aliases whichever shot group ran
    last, and trusting it is what splices a 25-shot segment onto a 0-shot one.
    """
    tagged = results.get(f"{task}@{SHOTS}")
    if isinstance(tagged, dict):
        return tagged
    if any(k.startswith(f"{task}@") for k in results):
        return None
    if isinstance(n_shot, dict) and task in n_shot:
        try:
            if int(n_shot[task]) != 0:
                return None
        except (TypeError, ValueError):
            return None
    # Untagged few-shot: SHOTS_SPEC="5:mmlu;25:arc_challenge" batches wrote no
    # @Nshot keys, so they look 0-shot by key shape while holding 25-shot
    # numbers. mmlu's presence is the tell -- a plain 0-shot commonsense pass
    # never includes it. Measured ~4pp high on 2b_v2_256's ARC-C.
    if (
        task == "arc_challenge"
        and any(k.startswith("mmlu") for k in results)
        and not (isinstance(n_shot, dict) and task in n_shot)
    ):
        return None
    m = results.get(task)
    return m if isinstance(m, dict) else None


def load_v2_trajectory(
    results_base: Path,
    corrected_base: Path | None = None,
    switch_step: int | None = None,
    extra_bases: list[Path] | None = None,
    trusted_base_steps: set[int] | None = None,
) -> dict[int, dict[str, float]]:
    """Load a chain's evals, splicing corrected results over the post-switch half.

    Pre-switch numbers come from `results_base` (correct -- exported with the
    matching RoPE convention); at/after `switch_step` they come from
    `corrected_base`. A post-switch step the corrected sweep did not cover is
    DROPPED, never backfilled from the original: the original value there is
    the wrongly-permuted one this exists to remove, and a visible gap beats a
    plausible wrong point.

    Optional `extra_bases` contain correctly exported continuation segments
    and are merged last. Duplicate steps are allowed: later extra bases win
    over earlier ones, and all extras win over the base/corrected splice.
    `trusted_base_steps` explicitly restores known-good exports that were
    written to the legacy base directory after the RoPE switch.
    """
    out = _load_one(results_base)
    extra: dict[int, dict[str, float]] = {}
    for base in extra_bases or []:
        for step, scores in _load_one(base).items():
            extra.setdefault(step, {}).update(scores)
    if corrected_base is None or switch_step is None:
        for step, scores in extra.items():
            out.setdefault(step, {}).update(scores)
        return out

    corrected = _load_one(corrected_base)
    dropped: dict[str, int] = {}
    merged: dict[int, dict[str, float]] = {}
    for step, scores in out.items():
        if step < switch_step:
            merged[step] = scores
            continue
        fixed = corrected.get(step, {})
        keep = {t: v for t, v in fixed.items()}
        for t in scores:
            if t not in fixed:
                dropped[t] = dropped.get(t, 0) + 1
        if keep:
            merged[step] = keep
    for step, scores in corrected.items():
        if step >= switch_step:
            merged.setdefault(step, scores)
    for step in trusted_base_steps or set():
        if step in out:
            merged[step] = out[step]
    # Correctly exported continuation segments win their own steps outright.
    for step, scores in extra.items():
        merged.setdefault(step, {}).update(scores)
    for t, n in sorted(dropped.items()):
        print(
            f"  NOTE [{results_base.name}/{t}]: {n} post-switch point(s) dropped"
            " -- corrected sweep did not cover this task; original values are"
            " wrongly permuted. Re-run the sweep with this task to restore."
        )
    return merged


def _load_one(results_base: Path) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    if not results_base.exists():
        print(f"no v2 results at {results_base}")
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
        # lm-eval JSON either has {task: {metric: value, ...}} or wraps in
        # {"results": {task: ...}}. Handle both.
        results = payload.get("results", payload)
        n_shot = payload.get("n-shot")
        for task in TASKS:
            m = _task_metrics(results, task, n_shot)
            if m is not None and (acc := _acc(m, task)) is not None:
                scores[task] = acc
        if scores:
            out[step] = scores
    return out


def load_mds() -> dict[int, dict[str, float]]:
    """2B-MDS reference layout: <stage>/step-<N>/results/results.json with 3
    stages all symlinked to the same physical ckpt dir for SophiaG. Average
    across replicates (XPU lm-eval is not bitwise-deterministic)."""
    bases = [MDS_RESULTS_BASE] + MDS_RESULTS_EXTRA
    if not any(base.exists() for base in bases):
        return {}
    by_step: dict[int, dict[str, list[float]]] = {}
    for base in bases:
        if not base.exists():
            continue
        paths = sorted(base.glob("*/step-*/results/results.json"))
        paths += sorted(base.glob("step-*/results/results.json"))
        for p in paths:
            try:
                step = int(p.parent.parent.name.split("-")[1])
            except ValueError:
                continue
            with p.open() as f:
                payload = json.load(f)
            results = payload.get("results", payload)
            n_shot = payload.get("n-shot")
            for task in TASKS:
                m = _task_metrics(results, task, n_shot)
                if m is not None and (acc := _acc(m, task)) is not None:
                    by_step.setdefault(step, {}).setdefault(task, []).append(acc)
    return {
        step: {task: sum(vs) / len(vs) for task, vs in d.items()}
        for step, d in sorted(by_step.items())
    }


def _tokens_for(step: int, gbs: int, seq: int) -> float:
    return step * gbs * seq / 1e9  # billions


# Per-trajectory plot styles (one entry per V2_TRAJECTORIES key).
V2_STYLE = {
    256: {"color": COLOR_20B_256N, "marker": "^", "label_prefix": "v1 256N"},
    512: {
        "color": COLOR_20B_512N,
        "marker": "D",
        "label_prefix": "v1 512N sync -> const-LR",
    },
}


def plot_per_task(
    v1: dict[int, dict[str, float]],
    v2_by_nodes: dict[int, dict[int, dict[str, float]]],
    v2_gbs: dict[int, int],
    mds: dict[int, dict[str, float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "AuroraGPT 20B  —  bf16-master baseline vs v1 (fp32) vs 2B-MDS reference",
        fontsize=12,
        fontweight="bold",
    )
    for ax, task in zip(axes.flat, TASKS):
        v1_steps = sorted(v1)
        v1_tokens = [_tokens_for(s, V1_GBS, V1_SEQ) for s in v1_steps]
        v1_y = [v1[s][task] for s in v1_steps]

        ax.axhline(
            RANDOM_BASELINE[task],
            color=COLOR_RANDOM,
            lw=1,
            ls=":",
            label="random",
        )
        ax.plot(
            v1_tokens,
            v1_y,
            marker="o",
            ms=4,
            lw=1.4,
            color=COLOR_V1,
            alpha=0.85,
            label=f"bf16-master 256N (n={len(v1_steps)})",
        )

        # 2B-MDS reference (different model size — included to show the
        # token-budget ceiling that 7.77T training of a 2B can reach).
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
                label=f"2B-MDS SophiaG ref (n={len(mds_steps)})",
            )

        all_y_max = max(v1_y) if v1_y else 0.55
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
    # directly over the climbing trajectories.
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
    v1: dict[int, dict[str, float]],
    v2_by_nodes: dict[int, dict[int, dict[str, float]]],
    v2_gbs: dict[int, int],
) -> None:
    print("\n## BF16-master baseline and v1 — by training step\n")
    print("| Run | Step | Tokens (B) | HellaSwag | ARC-Easy | ARC-Chall | Winogrande |")
    print("|-----|-----:|-----------:|----------:|---------:|----------:|-----------:|")
    for step in sorted(v1):
        s = v1[step]
        tok = _tokens_for(step, V1_GBS, V1_SEQ)
        print(
            f"| v1 256N | {step:,} | {tok:.1f} | "
            f"{s['hellaswag']:.4f} | {s['arc_easy']:.4f} | "
            f"{s['arc_challenge']:.4f} | {s['winogrande']:.4f} |"
        )
    for nodes in sorted(v2_by_nodes):
        v2 = v2_by_nodes[nodes]
        gbs = v2_gbs[nodes]
        label = "v1 512N sync -> const-LR" if nodes == 512 else f"v1 {nodes}N"
        for step in sorted(v2):
            s = v2[step]
            tok = _tokens_for(step, gbs, V2_SEQ)
            cells = [f"{s[t]:.4f}" if t in s else "—" for t in TASKS]
            # Use {tok:.1f} (no width) so we don't get leading-space-in-bold
            # rendering like `** 10.1**`.
            print(
                f"| **{label}** | **{step:,}** | **{tok:.1f}** | "
                + " | ".join(f"**{c}**" for c in cells)
                + " |"
            )


def main() -> None:
    v2_by_nodes = {}
    v2_gbs = {}
    for nodes, (path, gbs) in V2_TRAJECTORIES.items():
        corrected_path, switch = V2_CORRECTED.get(nodes, (None, None))
        traj = load_v2_trajectory(
            path,
            corrected_path,
            switch,
            V2_EXTRA.get(nodes),
            V2_TRUSTED_BASE_STEPS.get(nodes),
        )
        v2_by_nodes[nodes] = traj
        v2_gbs[nodes] = gbs
        print(f"loaded v1 {nodes}N: {len(traj)} steps from {path}")
    mds = load_mds()
    print(f"loaded 2B-MDS reference: {len(mds)} steps from {MDS_RESULTS_BASE}")
    print(f"loaded BF16-master: {len(V1_RESULTS)} steps")

    # Refuse to overwrite a good figure with an empty one. outputs/evals is
    # gitignored and lives on the cluster, so running this from a laptop
    # loads 0 steps for every disk-backed series -- and matplotlib will
    # happily render and save the axes anyway. refresh_all.sh then
    # auto-commits the result, so a chart silently loses its data with every
    # step reporting success. Happened 2026-08-25: this figure went 6 series
    # -> 3. V1_RESULTS is excluded from the count deliberately: it is
    # hardcoded in this file, so it is present even when nothing loaded.
    out_path = FIG_DIR / "eval_overview.svg"
    loaded_points = sum(len(t) for t in v2_by_nodes.values()) + len(mds)
    if loaded_points == 0 and out_path.exists():
        # SKIP, not fail -- see the 2b twin. rc=0 keeps the guard (the
        # committed figure is untouched) without reporting a FAILURE on every
        # off-cluster run, which is the expected case since the source data is
        # gitignored and cluster-only.
        print(
            f"SKIP {out_path.name}: every disk-backed series loaded 0 steps,\n"
            f"  so the committed figure is left alone. Eval results are\n"
            f"  gitignored (outputs/evals) and live on the cluster -- run this\n"
            f"  where the data is."
        )
        raise SystemExit(0)

    plot_per_task(V1_RESULTS, v2_by_nodes, v2_gbs, mds, out_path)
    print_table(V1_RESULTS, v2_by_nodes, v2_gbs)


if __name__ == "__main__":
    main()
