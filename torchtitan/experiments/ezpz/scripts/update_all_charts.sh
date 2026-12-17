#!/bin/bash --login
# Run all production + eval chart-generating scripts in parallel.
#
# Re-renders:
#   - Per-trajectory production figures (loss / MFU / grad_norm / tokens-vs-time)
#     under docs/production/agpt/{2b,20b}/n{N}/figures/
#   - The all_production_training.{svg,png} cross-chain overview
#   - W&B-pulled per-chain figures (loss/MFU/tokens) for the SophiaG + LR-fork chains
#   - The all_production_evals.svg cross-eval overview
#   - 2B + 20B v1-vs-v2 eval comparison figures
#
# Usage (from repo root):
#   bash torchtitan/experiments/ezpz/scripts/update_all_charts.sh
#
# All scripts run in parallel and write to their own paths; failures in one
# don't block the others. Exit status is 0 iff all six succeeded.

set -o pipefail

cd "$(dirname "$0")/../../../.."   # repo root

PY="${PY:-.venv/bin/python3}"
if [[ ! -x "$PY" ]]; then
    echo "ERROR: python interpreter not found at $PY" >&2
    echo "       set PY env to override (e.g. PY=python3 bash $0)" >&2
    exit 1
fi

# PYTHONPATH=. is required because plot_production_combined.py imports
# from torchtitan.experiments.ezpz.utils.plot_production_wandb — a
# top-level torchtitan import that needs the repo root on sys.path.
export PYTHONPATH=.

# The W&B-sourced production charts (plot_production_wandb.py) fetch run
# histories over the network. On the Aurora/Sunspot login nodes that needs
# the ALCF proxy, or the fetch fails and the charts silently stay stale
# (refresh_all.sh treats the chart step as non-fatal). Export the proxy if
# it isn't already set so an unattended refresh actually regenerates them.
# ...but ONLY on a host that can actually reach it. Off-cluster (a laptop) the
# proxy is unroutable, so every W&B call hangs until wandb's service process
# gives up and reports
#   AuthenticationError: Failed to verify credentials with https://api.wandb.ai:
#   Failed to execute API request: the service process is busy ...
# which names credentials and is not about credentials -- the same call with no
# proxy set authenticates instantly. Probe once, cheaply, and only export on a
# hit.
_ALCF_PROXY="http://proxy.alcf.anl.gov:3128"
if [[ -z "${http_proxy:-}${https_proxy:-}" ]]; then
    if curl -s -o /dev/null --max-time 3 --proxy "$_ALCF_PROXY" https://api.wandb.ai 2>/dev/null; then
        export http_proxy="$_ALCF_PROXY"
        export https_proxy="$_ALCF_PROXY"
        echo "ALCF proxy reachable -- exporting it for the W&B fetches"
    else
        echo "ALCF proxy not reachable -- going direct (expected off-cluster)"
    fi
fi

declare -A SCRIPTS=(
    # plot_production.py (PBS-.o-file plotter) dropped 2026-06-24: it is
    # DEPRECATED, its default .o files are gone, and no README embeds its
    # output. Use plot_production_wandb.py instead.
    [production_combined]="torchtitan/experiments/ezpz/utils/plot_production_combined.py"
    [production_wandb]="torchtitan/experiments/ezpz/utils/plot_production_wandb.py"
    [evals_combined]="torchtitan/experiments/ezpz/eval/plot_evals_combined.py"
    [evals_2b_overview]="torchtitan/experiments/ezpz/docs/evals/agpt/2b/plot_eval_overview.py"
    [evals_20b_overview]="torchtitan/experiments/ezpz/docs/evals/agpt/20b/plot_eval_overview.py"
    # Non-manifest production subtrees with their own bespoke plotters. These
    # run no-arg (CPT reads its in-repo figures/*.tsv; SFT/GRPO read a Sunspot
    # trainer_state.json and skip cleanly if absent), so they slot into the
    # same parallel/failure-isolated contract as the chains above. Wiring them
    # here is what puts them under refresh_all.sh's catch-all.
    [cpt_loss]="torchtitan/experiments/ezpz/docs/production/cpt/plot_cpt_loss.py"
    [cpt_eval]="torchtitan/experiments/ezpz/docs/production/cpt/plot_cpt_eval.py"
    # Polaris 20B. These were never wired in, so refresh_all exited 0 for weeks
    # while both figures sat at 2026-07-22 -- 40 days stale. The /eagle paths in
    # plot_polaris_20b.py are only .o-log FALLBACKS; the primary source is W&B,
    # which works from anywhere. Verified rendering off-cluster.
    [polaris_20b]="torchtitan/experiments/ezpz/utils/plot_polaris_20b.py"
    [polaris_20b_evals]="torchtitan/experiments/ezpz/utils/plot_polaris_20b_evals.py"
    # 20B fork chains vs parents (figure of the 2026-12-06 fork-status page).
    # Uses the tracked CSV and shared plot style, so it runs off-cluster.
    [forks_20b_20261206]="torchtitan/experiments/ezpz/docs/production/figures/plot_20b_forks_20261206.py"
    [mds_2b_loss]="torchtitan/experiments/ezpz/docs/production/agpt/2b-mds/loss_data/plot_loss.py"
    [sft_curves]="torchtitan/experiments/ezpz/docs/production/sft/agpt/2b-mds/tulu_math_uc_mix/scripts/plot_sft_curves.py"
    [sft_curves_full]="torchtitan/experiments/ezpz/docs/production/sft/agpt/2b-mds/tulu_math_uc_mix_full/scripts/plot_sft_curves.py"
    [eval_curves_full]="torchtitan/experiments/ezpz/docs/production/sft/agpt/2b-mds/tulu_math_uc_mix_full/evals/scripts/plot_eval_curves.py"
    [grpo_curves]="torchtitan/experiments/ezpz/docs/production/rl/grpo/aurora2b/sft_arithmetic/scripts/plot_grpo_curves.py"
    [grpo_ceiling]="torchtitan/experiments/ezpz/docs/production/rl/grpo/plot_ceiling.py"
    [sft_b4]="torchtitan/experiments/ezpz/docs/production/sft/agpt/2b-mds/b4-finish-and-reweight/plot_b4.py"
    # LR-finder trend + per-GBS figures (2B/80B). Regenerates from the
    # isolated per-GBS CSVs under outputs/lrtrend*/; tolerates missing CSVs
    # (a queued/incomplete GBS just plots fewer curves), so it is safe to run
    # every refresh -- it auto-picks-up new points as reruns land.
    [lr_finder_trend]="torchtitan/experiments/ezpz/scripts/plot_lr_trend.py"
    # Not a chart, but the same "every-time-we-refresh-docs" cadence: rewrite
    # the docs/README.md table Modified column from `git log -1 --format=%cs`
    # for each linked path. Keeps the top-level index honest.
    [docs_readme_dates]="torchtitan/experiments/ezpz/utils/refresh_docs_readme_table.py"
)

declare -A PIDS LOGS
LOGDIR="$(mktemp -d -t update_all_charts.XXXXXX)"
echo "Per-script logs: $LOGDIR"

t0=$SECONDS

for name in "${!SCRIPTS[@]}"; do
    log="$LOGDIR/$name.log"
    LOGS[$name]="$log"
    echo "  [$name] launching: $PY ${SCRIPTS[$name]}"
    "$PY" "${SCRIPTS[$name]}" > "$log" 2>&1 &
    PIDS[$name]=$!
done

fail=0
skipped=0
wrote=0
for name in "${!PIDS[@]}"; do
    if wait "${PIDS[$name]}"; then
        # rc=0 alone does not mean a figure was produced. Several plotters
        # correctly print "skip: <data> not found" and exit 0 when their source
        # lives on a cluster filesystem -- reporting those as OK is
        # indistinguishable from real work, so five charts sat two weeks stale
        # while every run said OK. Separate the two.
        if grep -qiE "^\s*(skip|SKIP|REFUSING)" "${LOGS[$name]}" 2>/dev/null; then
            reason=$(grep -iE "^\s*(skip|SKIP|REFUSING)" "${LOGS[$name]}" \
                     | head -1 | cut -c1-96)
            echo "  [$name] SKIPPED -- $reason"
            skipped=$((skipped + 1))
        else
            echo "  [$name] OK ($(wc -l < "${LOGS[$name]}") lines)"
            wrote=$((wrote + 1))
        fi
    else
        echo "  [$name] FAILED (rc=$?, see ${LOGS[$name]})"
        fail=$((fail + 1))
    fi
done

elapsed=$((SECONDS - t0))
n_files=$(find torchtitan/experiments/ezpz/docs -type f \
    \( -name "*.svg" -o -name "*.png" \) \
    -newer "$LOGDIR" 2>/dev/null | wc -l)
echo ""
echo "=== done in ${elapsed}s -- $n_files figure files updated; ${wrote} plotted, ${skipped} skipped (no local data), $fail/${#SCRIPTS[@]} failed ==="
if [[ "$skipped" -gt 0 ]]; then
    echo "    NOTE: skipped charts keep their COMMITTED figures, which may be"
    echo "    stale. Regenerate them where the source data lives."
fi
exit $fail
