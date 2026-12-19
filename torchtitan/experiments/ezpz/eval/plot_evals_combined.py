#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Combined-overlay eval chart across all 5 production trajectories.

One figure, 4 subplot panels (HellaSwag acc_norm, ARC-Easy acc, ARC-C acc_norm,
Winogrande acc), with 5 curves per panel — one per production trajectory —
plotted against **tokens consumed** so trajectories with different GBS can
be compared directly:

    - 2B-MDS (Megatron-DeepSpeed reference, ~7.77T tokens)
    - 2B 256N async (current production comparator)
    - 2B 512N sync (canonical 2B chain)
    - 20B 256N (per-token comparator)
    - 20B 512N sync -> const-LR (canonical 20B chain plus continuation)

Writes to <eval-docs>/figures/all_production_evals.svg (single artifact
referenced from the eval README as the landing-page chart). The eval docs dir
is resolved at import by locating the README.md that embeds this chart.

Run:
    python3 -m torchtitan.experiments.ezpz.eval.plot_evals_combined
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# Shared ambivalent + Iosevka styling (identical to the production
# charts). apply_style registers Iosevka when installed and falls back
# to a monospace chain otherwise; ambivalent itself is a hard dep there
# (silent fallback previously gave us months of wrong-style charts).
import matplotlib.pyplot as plt  # noqa: F401,E402

# Load plot_style by path rather than through the package: importing
# torchtitan.experiments.ezpz pulls in the ezpz runtime (torch, ezpz launcher),
# which is not importable off-cluster, and this module does not need it.
_STYLE_PATH = Path(__file__).resolve().parents[1] / "utils" / "plot_style.py"
_spec = importlib.util.spec_from_file_location("ezpz_plot_style", _STYLE_PATH)
_plot_style = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_plot_style)
_plot_style.apply_style()


def _repo_root() -> Path:
    # Walk up to the repo root instead of counting parents: a depth-counted
    # path silently resolves to the wrong directory if this file ever moves,
    # and the chart then writes somewhere nobody reads rather than failing.
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "torchtitan").is_dir():
            return parent
    raise RuntimeError("could not locate torchtitan repo root from " + __file__)


REPO_ROOT = _repo_root()
# Off-cluster regeneration (e.g. a laptop holding a mirror of the results
# tree) sets EZPZ_EVALS_DIR; otherwise the cluster path is used as before.
EVALS_DIR = (
    Path(os.environ["EZPZ_EVALS_DIR"])
    if os.environ.get("EZPZ_EVALS_DIR")
    else REPO_ROOT / "outputs" / "evals"
)

# Where the eval docs live. The docs lifecycle reorg moves `docs/evals/` to
# `docs/records/evals/` (dated, immutable results are `records/`), so the
# destination differs by branch. Resolve it instead of hardcoding: a hardcoded
# path does not merely break at the merge, it breaks SILENTLY -- mkdir(parents=
# True) below would recreate the retired tree, write the chart into it, and exit
# 0 while every README still points at the live one.
#
# Probe on README.md, NOT on the directory existing. Both paths exist
# simultaneously on the pre-reorg branch (docs/records/evals/agpt/{2b,20b} holds
# the per-model overviews while docs/evals/ is still the landing page), so a
# bare is_dir() test picks whichever the list happens to name first and is
# wrong on one branch or the other. README.md marks the landing page, which is
# the doc that embeds this chart -- exactly the thing the path must track.
_DOCS = REPO_ROOT / "torchtitan/experiments/ezpz/docs"
_EVAL_DOC_DIRS = [_DOCS / "records" / "evals", _DOCS / "evals"]
for _d in _EVAL_DOC_DIRS:
    if (_d / "README.md").is_file():
        EVAL_DOCS_DIR = _d
        break
else:
    raise SystemExit(
        "No eval docs landing page found (looked for README.md in):\n"
        + "".join("  - %s\n" % d for d in _EVAL_DOC_DIRS)
        + "This chart is embedded from that README; create it, or add the\n"
        "new location to _EVAL_DOC_DIRS."
    )
OUT_PATH = EVAL_DOCS_DIR / "figures" / "all_production_evals.svg"

# Tokens-per-step for each trajectory (computed from GBS × SEQ_LEN where
# SEQ_LEN=8192 across the board).
# Canonical per-trajectory palette, shared across eval + training charts.
# Single source of truth in utils/palette.py -- this used to be a hand-copied
# block under a "keep these consistent with ..." comment, and it drifted: it
# never even defined COLOR_20B_TT_256N, so the 20B family had no consistent
# color at all.
from importlib import util as _ilu  # noqa: E402


def _load_util_module(name: str):
    # Standalone utils loaded by path so this script runs off-cluster where
    # the torchtitan.experiments.ezpz package (and its torch dependency) is
    # not importable. Both modules are stdlib-only.
    path = Path(__file__).resolve().parents[1] / "utils" / f"{name}.py"
    spec = _ilu.spec_from_file_location(f"ezpz_{name}", path)
    mod = _ilu.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


_pal = _load_util_module("palette")
_svg_theme = _load_util_module("eval_svg_theme")

COLOR_2B_MDS = _pal.COLOR_MDS
COLOR_2B_TT_256N = _pal.COLOR_2B_256N
COLOR_2B_TT_512N = _pal.COLOR_2B_512N
COLOR_20B_TT_256N = _pal.COLOR_20B_256N
COLOR_20B_TT_512N = _pal.COLOR_20B_512N
COLOR_4B = _pal.COLOR_4B
COLOR_10B = _pal.COLOR_10B
COLOR_RANDOM = _pal.COLOR_RANDOM
COLOR_STAGE2 = _pal.COLOR_STAGE2
COLOR_FORK = _pal.COLOR_FORK

# Stage-1 budget of the 512N chain, reused as the stage-2 chains' token
# offset. Imported rather than re-typed: it is the registry's number.
OLMO_MIX_1124_TOKENS = _load_util_module(
    "trajectories"
).OLMO_MIX_1124_TOKENS  # noqa: E402

TRAJECTORIES: list[dict] = [
    {
        "label": "2B-MDS (SophiaG)",
        "eval_subdir": "agpt-2b-mds",
        # The MDS history is split across sibling result dirs, and reading only
        # the first truncates the flagship run at 7.06T of its 7.77T tokens --
        # exactly the tail that makes it the reference chain. `agpt-2b-mds`
        # covers steps 5,000-140,352 (its three ntok* stages are replicates of
        # the same physical ckpts); `agpt-2b-mds-7771T` carries 140,400-154,391
        # in the same <stage>/step-*/results/results.json layout. Same chain,
        # two directories, so read both and let the replicate-averaging in
        # load_mds handle the overlap it already handles within one dir.
        "extra_subdirs": ["agpt-2b-mds-7771T"],
        "layout": "mds",
        # 6144 x 8192 = 50,331,648. NOT 7_770e9/140_000 (~55.5M), which was
        # wrong by +10.3%: the 7.770T budget was reached at iteration 154,391,
        # not 140,000, so that figure stretched the MDS curve right and ended
        # it at a phantom 7.790T. See utils/plot_production_combined.py:69.
        "tokens_per_step": 6144 * 8192,
        "color": COLOR_2B_MDS,
        "linestyle": "--",
        "marker": "x",
    },
    {
        "label": "2B v1 256N (6144)",
        "eval_subdir": "agpt-2b-v2-256n",
        "layout": "dcp",
        "tokens_per_step": 6144 * 8192,
        "color": COLOR_2B_TT_256N,
        "linestyle": (0, (5, 2.5)),
        "marker": "o",
        "hollow_marker": True,
    },
    {
        "label": "2B v1 512N (12288)",
        "eval_subdir": "agpt-2b-v2-512n",
        "corrected_subdir": "agpt-2b-v2-512n-ropefix",
        "switch_step": 30401,
        "layout": "dcp",
        "tokens_per_step": 12288 * 8192,
        "color": COLOR_2B_TT_512N,
        "linestyle": "-",
        "marker": "s",
    },
    # 20B-256 was excluded here with the note "a one-off 364-step NODE_FAIL
    # run, 18.3B tokens ... a noisy 3-pt cluster that crowded the legend."
    # That was true when written and has not been true for months: it is a
    # full production chain (cls="live" in trajectories.py, 8,333 steps) with
    # 43 eval points on disk. The exclusion silently kept all of them off the
    # chart. Restored 2026-08-16.
    {
        "label": "20B v1 256N (6144)",
        "eval_subdir": "agpt-20b-v2-256n",
        "corrected_subdir": "agpt-20b-v2-256n-ropefix",
        "switch_step": 3101,
        # These production-tail exports used the corrected 20b_real flavor but
        # were written to the legacy base directory. Admit only these exact steps.
        "trusted_base_steps": [16000, 17500],
        "layout": "dcp",
        "tokens_per_step": 6144 * 8192,
        "color": COLOR_20B_TT_256N,
        "linestyle": (0, (5, 2.5)),
        "marker": "^",
        "hollow_marker": True,
        "alpha": 0.88,
    },
    {
        "label": "20B v1 512N -> const-LR",
        "eval_subdir": "agpt-20b-v2-512n",
        # The chain did not stop at 7,600. It forked to a constant LR at
        # step 9,000 and kept running; those evals land in a sibling dir
        # (steps 10,800+) under the same step numbering. Reading only the
        # first dir ends the 20B-512 curve at 7,600 with nothing to say it
        # was truncated -- the same failure that cut the MDS chain short.
        "extra_subdirs": ["agpt-20b-v2-512n-constlr"],
        "corrected_subdir": "agpt-20b-v2-512n-ropefix",
        "switch_step": 4401,
        "layout": "dcp",
        "tokens_per_step": 12288 * 8192,
        "color": COLOR_20B_TT_512N,
        "linestyle": "-",
        "marker": "D",
    },
    # Stage-2 (dolmino anneal) and the constant-LR fork. All three are
    # registered in trajectories.py with results on disk; without entries here
    # _assert_no_missing_live_chains() fails, which is the check doing its job.
    # Stage-2 chains restart their step counter at 1 but carry the parent's
    # tokens, so the token axis needs prior_tokens -- see load_dcp below.
    {
        "label": "2B v1 512N stage-2",
        "eval_subdir": "agpt-2b-v2-512n-stage2",
        "layout": "dcp",
        "tokens_per_step": 12288 * 8192,
        "prior_tokens": OLMO_MIX_1124_TOKENS,
        "color": _pal.COLOR_STAGE2_512N,
        "linestyle": "-",
        "marker": "P",
    },
    {
        "label": "2B v1 256N stage-2",
        "eval_subdir": "agpt-2b-v2-256n-stage2",
        "layout": "dcp",
        "tokens_per_step": 6144 * 8192,
        # 256N stage-2 seeds from the 256N stage-1 head (step 92,859), not
        # from the 512N chain, so its prior budget is that chain's, not
        # OLMO_MIX_1124_TOKENS.
        "prior_tokens": 92_859 * 6144 * 8192,
        "color": COLOR_STAGE2,
        "linestyle": "--",
        "marker": "X",
    },
    {
        "label": "2B v1 512N const-LR",
        "eval_subdir": "agpt-2b-v2-512n-constlr",
        "layout": "dcp",
        "tokens_per_step": 12288 * 8192,
        "color": COLOR_FORK,
        "linestyle": "-",
        "marker": "v",
    },
    # 4B / 10B v2 chains (seq 4096, GBS 6144). Step counters are per-chain, so
    # their eval step numbers are not comparable to the 8k-seq chains; the
    # token axis is.
    {
        "label": "4B v2 512N (seq 4096)",
        "eval_subdir": "4b-v2",
        "layout": "dcp",
        "tokens_per_step": 6144 * 4096,
        "color": COLOR_4B,
        "linestyle": "-",
        "marker": "o",
    },
    {
        "label": "10B v2 512N (seq 4096)",
        "eval_subdir": "10b-v2",
        "layout": "dcp",
        "tokens_per_step": 6144 * 4096,
        "color": COLOR_10B,
        "linestyle": "-",
        "marker": "s",
    },
    # Continues the parent 20B-512N step counter (step 3000 seed), so no
    # prior_tokens offset; token axis is comparable to the 20B-512N chain.
    {
        "label": "20B v1 256N from-3000",
        "eval_subdir": "20b-3000-fork",
        "layout": "dcp",
        "tokens_per_step": 12288 * 8192,
        "color": "#008f7c",
        "linestyle": ":",
        "marker": "X",
    },
    # Steps continue the parent 2B 512N chain (39901-46429); no prior_tokens.
    {
        "label": "2B v1 512N REAL fixedpos",
        "eval_subdir": "2b-real",
        "layout": "dcp",
        "tokens_per_step": 12288 * 8192,
        "color": COLOR_FORK,
        "linestyle": ":",
        "marker": "v",
    },
]

PANELS: list[tuple[str, str, str]] = [
    ("hellaswag", "acc_norm,none", "HellaSwag (acc_norm)"),
    ("arc_easy", "acc,none", "ARC-Easy (acc)"),
    ("arc_challenge", "acc_norm,none", "ARC-Challenge (acc_norm)"),
    ("winogrande", "acc,none", "Winogrande (acc)"),
    ("piqa", "acc_norm,none", "PIQA (acc_norm)"),
    ("openbookqa", "acc_norm,none", "OpenBookQA (acc_norm)"),
    ("boolq", "acc,none", "BoolQ (acc)"),
]

RANDOM_BASELINE = {
    "hellaswag": 0.25,
    "arc_easy": 0.25,
    "arc_challenge": 0.25,
    "winogrande": 0.5,
    "piqa": 0.5,  # binary choice
    "openbookqa": 0.25,  # 4-way MCQ
    "boolq": 0.5,  # yes/no
}


# Every number on this chart must be the SAME shot count, or the curve compares
# two different measurements. That is not hypothetical here: the eval scripts
# write `<task>@<N>shot` keys AND a bare `<task>` alias for whichever group ran
# last, so on steps where a 25-shot ARC-C pass followed the 0-shot pass, the
# bare key IS the 25-shot number. MEASURED on the affected chains: 14 of 36
# post-switch steps on 20b_v2_512 and 15 of 37 on 20b_v2_256 have a bare
# arc_challenge equal to arc_challenge@25shot, with an unused @0shot alias
# sitting right beside it.
#
# The corrected (-ropefix) sweep ran plain 0-shot throughout. So reading the
# bare key would have spliced a 25-shot pre-switch segment onto a 0-shot
# post-switch one -- in the ARC-Challenge panel, the exact panel this work
# exists to fix.
SHOTS = "0shot"


def _read_metric(path: Path, task: str, metric: str) -> float | None:
    """Read one metric, pinned to SHOTS when the file records shot counts.

    Prefers the explicit `<task>@<SHOTS>` key. Falls back to the bare key ONLY
    when no `<task>@` variant exists at all -- i.e. the file predates shot
    tagging and is unambiguous. If shot-tagged keys exist but not the one we
    want, returns None rather than silently substituting a different shot
    count: a missing point is visible, a wrong point is not.
    """
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:
        return None

    tagged = f"{task}@{SHOTS}"
    if tagged in d:
        t = d[tagged]
        return t.get(metric) if isinstance(t, dict) else None

    if any(k.startswith(f"{task}@") for k in d):
        # Shot-tagged results exist for this task, but not at SHOTS. The bare
        # key aliases whichever group ran last, so trusting it here is what
        # produces a spliced curve.
        return None

    # UNTAGGED few-shot results. Some batches ran SHOTS_SPEC="5:mmlu;25:arc_challenge"
    # WITHOUT writing @Nshot keys, so the file looks 0-shot by key shape while
    # holding 25-shot numbers. The tell is the company it keeps: that spec always
    # pulls mmlu in alongside, and a plain 0-shot commonsense pass never does.
    # MEASURED on 2b_v2_256: the 8 mmlu-bearing files average 0.3638 on ARC-C
    # against 0.320-0.333 for the 185 without -- a ~4pp step that read as the
    # curve "oscillating" between two levels across the whole plateau.
    if task == "arc_challenge" and any(k.startswith("mmlu") for k in d):
        return None

    t = d.get(task)
    if not isinstance(t, dict):
        return None
    return t.get(metric)


def load_dcp(
    subdir: str,
    task: str,
    metric: str,
    corrected_subdir: str | None = None,
    switch_step: int | None = None,
    extra_subdirs: list[str] | None = None,
    trusted_base_steps: list[int] | None = None,
) -> list[tuple[int, float]]:
    """Load a chain's eval series, splicing in corrected results if it has any.

    A chain that changed RoPE convention mid-flight has TWO valid sources: its
    original dir is correct BELOW ``switch_step`` and wrongly-permuted at or
    above it, while ``corrected_subdir`` holds re-exported results for exactly
    the post-switch steps. Neither alone is right -- the original loses the
    corrected numbers, and the corrected dir alone throws away all pre-switch
    history. So take pre-switch from the original and post-switch from the
    corrected dir.

    Shot-tagged task results are pinned to ``SHOTS`` by ``_read_metric``; a
    bare alias is used only when the file has no tagged variant for that task.
    This prevents a later 25-shot ARC-Challenge pass from entering the 0-shot
    aggregate curve.

    Chains that never switched pass ``corrected_subdir=None`` and read one dir,
    unchanged. Optional ``extra_subdirs`` are merged last and override earlier
    values at duplicate steps. ``trusted_base_steps`` explicitly restores
    known-good exports that landed in the legacy base directory after the RoPE
    switch. ``agpt-2b-v2-256n`` is deliberately in the no-switch group: it used
    the complex convention end to end, so its results were never corrupted.
    """

    def _series(d: str) -> dict[int, float]:
        base = EVALS_DIR / d
        out: dict[int, float] = {}
        for p in sorted(base.glob("step-*/results/results.json")):
            step = int(p.parent.parent.name.split("-")[1])
            val = _read_metric(p, task, metric)
            if val is not None:
                out[step] = val
        return out

    original = _series(subdir)
    # ``extra_subdirs`` names sibling dirs holding LATER segments of the SAME
    # chain under the same step numbering (a schedule fork that kept training,
    # e.g. 20B-512 continuing into -constlr at step 10,800).
    #
    # These are held OUT of `original` and re-applied after the RoPE splice
    # below, because they are not subject to it. Whether an export is
    # wrongly-permuted is decided by the --model_flavor passed to
    # convert_to_hf.py, not by which directory it landed in; every extra dir
    # here was exported after the flavor fix. Merging them into `original`
    # instead puts them above `switch_step`, where the splice keeps only what
    # the corrected dir has -- and the corrected sweep stopped at 7,600. The
    # 10,800 point vanished with no warning, which is the precise failure this
    # function already carries two comments about.
    extra: dict[int, float] = {}
    for d in extra_subdirs or []:
        extra.update(_series(d))
    if corrected_subdir is None or switch_step is None:
        original.update(extra)
        return sorted(original.items())

    corrected = _series(corrected_subdir)

    # The corrected sweep only re-ran arc_challenge, arc_easy and hellaswag.
    # For any OTHER task the corrected dir is empty, so splicing would silently
    # delete the whole post-switch history -- MEASURED: 36 winogrande points on
    # 20b_v2_512 and 31 on 20b_v2_256. Falling back to the original would be
    # worse (those numbers are the wrongly-permuted ones this exists to remove),
    # so drop them, but say so on stderr. A silent gap in a published chart is
    # exactly the failure this workstream started from.
    post_original = {s for s in original if s >= switch_step}
    post_corrected = {s for s in corrected if s >= switch_step}
    if post_original and not post_corrected:
        print(
            f"  NOTE [{subdir}/{task}]: {len(post_original)} post-switch point(s) "
            f"dropped -- the corrected sweep did not cover this task, and the "
            f"original values are wrongly permuted. Re-run the sweep with "
            f"{task} to restore them.",
        )

    # Pre-switch from the original; at/after the switch, corrected only. A
    # post-switch step with no corrected result is DROPPED rather than back-
    # filled from the original -- showing a known-wrong point would defeat the
    # entire exercise, and a gap is at least visible.
    merged = {s: v for s, v in original.items() if s < switch_step}
    merged.update({s: v for s, v in corrected.items() if s >= switch_step})
    for step in trusted_base_steps or []:
        if step in original:
            merged[step] = original[step]
    # Applied last so a continuation segment wins its own steps outright.
    merged.update(extra)
    return sorted(merged.items())


def load_mds(
    subdir: str,
    task: str,
    metric: str,
    extra_subdirs: list[str] | None = None,
) -> list[tuple[int, float]]:
    """MDS layout: stage dirs containing step-{N}/results/results.json.

    Stages symlink to the same physical ckpt dir for the SophiaG sweep -- the
    same step appears up to 3 times. Average across replicates (XPU lm-eval
    isn't bit-deterministic).

    ``extra_subdirs`` names sibling dirs holding LATER segments of the SAME
    chain. They share the layout and the step numbering, so they merge into the
    one series: a step present in several dirs averages exactly as replicate
    stages within one dir already do.
    """
    by_step: dict[int, list[float]] = {}
    for d in [subdir] + list(extra_subdirs or []):
        base = EVALS_DIR / d
        if not base.is_dir():
            print(f"  NOTE [{d}/{task}]: results dir absent -- skipped")
            continue
        for p in sorted(base.glob("*/step-*/results/results.json")):
            step = int(p.parent.parent.name.split("-")[1])
            val = _read_metric(p, task, metric)
            if val is not None:
                by_step.setdefault(step, []).append(val)
    return sorted((s, sum(v) / len(v)) for s, v in by_step.items())


def _assert_no_missing_live_chains() -> None:
    """Fail if a plotted-class chain with an eval_subdir is absent from TRAJECTORIES.

    Same failure mode as the training chart: this module keeps its own display
    list, so a chain can be fully registered in trajectories.py, have results
    sitting on disk, and simply never appear. 20B-256 was excluded here as "a
    noisy 3-pt cluster" and stayed excluded after it grew into a full
    production chain with 43 eval points -- an exclusion that was correct when
    written and silently wrong for months afterward. Reconcile the two lists
    rather than trusting them to stay in sync.
    """
    _ALL = _load_util_module("trajectories").TRAJECTORIES

    # Both plotted classes, not just "live". A chain that stops running becomes
    # wandb_only rather than disappearing, and its eval history stays just as
    # valid -- gating on "live" alone would drop a chain from the chart on the
    # day it finished, which is the day its final numbers matter most.
    plotted_cls = ("live", "wandb_only")
    have = {t["eval_subdir"] for t in TRAJECTORIES}
    have |= {d for t in TRAJECTORIES for d in (t.get("extra_subdirs") or ())}
    have |= {t["corrected_subdir"] for t in TRAJECTORIES if t.get("corrected_subdir")}

    want = {
        t["eval_subdir"]
        for t in _ALL
        if t.get("cls") in plotted_cls and t.get("eval_subdir")
    }
    missing = sorted(want - have)
    if missing:
        raise SystemExit(
            "Chains with eval results missing from this chart:\n"
            + "".join(f"  - {k}\n" for k in missing)
            + "\nAdd an entry to TRAJECTORIES here, or clear that chain's\n"
            "eval_subdir in utils/trajectories.py if it is intentionally\n"
            "not plotted. Do not leave it registered-but-undrawn."
        )

    # Second, weaker check: an eval dir holding real results that NO trajectory
    # references. This is how the MDS chain lost its last 14k steps -- the tail
    # sat in a sibling dir (agpt-2b-mds-7771T) that nothing pointed at, so the
    # flagship 7.77T run plotted as if it ended at 7.06T, with no error anywhere.
    # A warning, not a failure: plenty of dirs here are SFT/IFEval/one-off sweeps
    # that legitimately do not belong on a pretraining-token chart. The point is
    # that dropping one becomes a decision someone made, not an oversight.
    if EVALS_DIR.is_dir():
        unreferenced = []
        for d in sorted(EVALS_DIR.iterdir()):
            if not d.is_dir() or d.name in have:
                continue
            if not d.name.startswith("agpt-"):
                continue  # sft / ifeval / harness one-offs, not chains
            n = sum(1 for _ in d.glob("**/step-*/results/results.json"))
            if n:
                unreferenced.append((d.name, n))
        if unreferenced:
            print("  NOTE: eval dirs with results that no trajectory reads:")
            for name, n in unreferenced:
                print(f"    - {name} ({n} result file(s))")
            print(
                "    Add them to a trajectory (eval_subdir / extra_subdirs) "
                "or ignore deliberately."
            )


def main() -> None:
    _assert_no_missing_live_chains()
    # Grid: 2 columns, enough rows to fit every panel. With 7 panels
    # that's a 4x2 (one empty cell, hidden below). constrained_layout
    # (not tight_layout) so the legend and title below, which sit OUTSIDE
    # the axes area, are measured when the figure extent is computed --
    # tight_layout only resolves overlapping axes, so the old fixed
    # bbox_to_anchor=(0.5, 1.02)/y=1.06 offsets collided with the top row
    # as soon as the legend grew past the height they were tuned for.
    ncols = 2
    nrows = (len(PANELS) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(12.5, 4.4 * nrows), constrained_layout=True
    )
    axes = axes.flatten()

    # Guard against the silent-empty-chart failure. EVALS_DIR holds results
    # that live on Aurora, NOT in the repo -- so running this on a laptop
    # (or anywhere the evals are not mounted) used to emit a clean, plausible
    # chart containing only axes and the gray random-chance lines. One such
    # figure was committed and pushed on 2026-08-16 before anyone noticed.
    # Count what actually gets drawn and fail loudly if the answer is nothing.
    n_series = 0

    for ax, (task, metric, title) in zip(axes, PANELS):
        for traj in TRAJECTORIES:
            if traj["layout"] == "mds":
                pts = load_mds(
                    traj["eval_subdir"],
                    task,
                    metric,
                    traj.get("extra_subdirs"),
                )
            else:
                pts = load_dcp(
                    traj["eval_subdir"],
                    task,
                    metric,
                    traj.get("corrected_subdir"),
                    traj.get("switch_step"),
                    traj.get("extra_subdirs"),
                    traj.get("trusted_base_steps"),
                )
            if not pts:
                print(f"  [{title}] no data for {traj['label']}")
                continue
            n_series += 1
            steps, accs = zip(*pts)
            # Stage-2 chains restart the step counter at 1 while carrying
            # their parent's tokens. Without the offset they plot on top of
            # the base chains' first few hundred billion tokens, reading as a
            # wild accuracy jump at ~0T rather than as an anneal at ~4.7T.
            prior_b = traj.get("prior_tokens", 0) / 1e9
            tokens_b = [prior_b + s * traj["tokens_per_step"] / 1e9 for s in steps]
            ax.plot(
                tokens_b,
                accs,
                marker=traj["marker"],
                color=traj["color"],
                linestyle=traj["linestyle"],
                label=traj["label"],
                markersize=5,
                linewidth=1.8,
                markerfacecolor="none" if traj.get("hollow_marker") else traj["color"],
                alpha=traj.get("alpha", 1.0),
            )
            print(
                f"  [{title}] {traj['label']}: "
                f"{len(pts)} pts, tokens {tokens_b[0]:.1f}B → {tokens_b[-1]:.1f}B, "
                f"acc {accs[0]:.3f} → {accs[-1]:.3f}"
            )

        ax.axhline(
            y=RANDOM_BASELINE[task],
            color=COLOR_RANDOM,
            linestyle=":",
            alpha=0.6,
            linewidth=1,
            label="random",
        )
        ax.set_xlabel("Tokens consumed (B)")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    # Hide any unused cells when len(PANELS) doesn't fill the grid evenly.
    for ax in axes[len(PANELS) :]:
        ax.set_visible(False)

    legend_entries = {}
    for ax in axes[: len(PANELS)]:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            legend_entries.setdefault(label, handle)
    labels = [traj["label"] for traj in TRAJECTORIES if traj["label"] in legend_entries]
    labels.append("random")
    if n_series == 0:
        plt.close()
        # SKIP with rc=0, not rc=1. The guard itself stays -- nothing is
        # written -- but "the cluster-only data is not here" is the expected
        # case off-cluster, and reporting it as a FAILURE every run is what
        # trains people to ignore refresh_all's failure count. A non-zero exit
        # is reserved for something actually wrong.
        print(
            "SKIP: not one trajectory yielded a\n"
            f"single point. Looked under: {EVALS_DIR}\n"
            "\n"
            "Eval results live on Aurora, not in the repo. Regenerate there:\n"
            "  ssh aurora; cd .../torchtitan-ezpz\n"
            "  ./.venv/bin/python3 torchtitan/experiments/ezpz/eval/"
            "plot_evals_combined.py\n"
            "\n"
            "The previous behaviour was to emit axes plus the gray\n"
            "random-chance lines and exit 0, which is indistinguishable from a\n"
            "real chart at a glance -- that is how an empty figure reached the\n"
            "branch on 2026-08-16. Do not 'fix' this by removing the check."
        )
        raise SystemExit(0)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for ax in axes[: len(PANELS)]:
        x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks(axis.get_majorticklocs())
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)

    views = [(None, OUT_PATH)]
    views.extend(
        (family, OUT_PATH.with_name(f"production_evals_{family.lower()}.svg"))
        for family in ("2B", "4B", "10B", "20B")
    )
    for family, output in views:
        visible_labels = [
            label
            for label in labels
            if family is None
            or label == "random"
            or label.startswith((f"{family} ", f"{family}-"))
        ]
        if family is not None and len(visible_labels) == 1:
            continue
        for ax in axes[: len(PANELS)]:
            for line in ax.lines:
                line.set_visible(line.get_label() in visible_labels)
        scope = family or "All production chains"
        legend = fig.legend(
            [legend_entries[label] for label in visible_labels],
            visible_labels,
            loc="outside upper center",
            ncols=2,
            frameon=False,
            fontsize=12,
            handlelength=2.5,
            title=f"{scope} | Accuracy vs training tokens",
            title_fontsize=15,
        )
        fig.savefig(output, dpi=150, bbox_inches="tight", transparent=True)
        _svg_theme.theme_svg(
            output,
            _svg_theme.EVAL_COLORS,
            f"{scope} | Accuracy vs training tokens",
            "Seven benchmark panels use the full overlay's token and accuracy limits. "
            "The legend identifies chains by color, marker shape, and line pattern.",
        )
        legend.remove()
    plt.close()
    print(f"\nSaved: {OUT_PATH}  ({n_series} series drawn)")


if __name__ == "__main__":
    main()
