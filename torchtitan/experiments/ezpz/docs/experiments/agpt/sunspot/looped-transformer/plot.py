"""Regenerate the AGPT pilot reference figures from the cited repo tables."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
sys.path.insert(0, str(HERE.parents[4] / "utils"))
from plot_style import apply_style, house_font

apply_style([house_font()])
DENSE, LOOPED = plt.rcParams["axes.prop_cycle"].by_key()["color"][:2]


def save(fig, filename):
    fig.savefig(FIGURES / filename, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_parameters():
    # (width, vocabulary, depth, FFN width, KV heads, head width)
    presets = [
        (2048, 256128, 12, 11008, 4, 128),
        (3072, 100352, 40, 8448, 8, 128),
        (4096, 100352, 48, 11520, 8, 128),
        (5120, 256128, 64, 14336, 8, 128),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    dense, looped = [], []
    for dim, vocab, depth, hidden, kv_heads, head_dim in presets:
        fixed = 2 * dim * vocab + dim
        block = dim * (2 * dim + 2 * kv_heads * head_dim) + 3 * dim * hidden + 2 * dim
        dense.append((fixed + depth * block) / 1e9)
        looped.append((fixed + depth // 2 * block) / 1e9)
    for values, offset, color, label in [
        (dense, -0.18, DENSE, "Dense"),
        (looped, 0.18, LOOPED, "Looped (two passes)"),
    ]:
        bars = ax.bar([i + offset for i in range(4)], values, 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set(xticks=range(4), xticklabels=["2B", "4B", "10B", "20B"],
           ylabel="Unique trainable parameters (billions)", ylim=(0, 24),
           title="AGPT parameter counts from model configs")
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False)
    save(fig, "parameter-counts.png")


def plot_sunspot_throughput():
    # April 2026 Sunspot weak scaling tables in scaling/agpt-{2b,20b}.md.
    nodes = [1, 2, 4, 8, 16, 32, 64]
    series = [
        ("AGPT-2B dense · 4K", [6457, 5529, 5580, 5384, 5032, 5091, 4783], DENSE),
        ("AGPT-20B dense · 8K", [406, 358, 368, 366, 360, 366, 353], LOOPED),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, (title, values, color) in zip(axes, series, strict=True):
        ax.plot(nodes, values, marker="o", color=color)
        ax.set_xscale("log", base=2)
        ax.set(xticks=nodes, xticklabels=nodes, ylim=(0, max(values) * 1.2),
               xlabel="Nodes", ylabel="Tokens/s per XPU", title=title)
        ax.grid(axis="y", alpha=0.24)
    fig.suptitle("Historical Sunspot dense throughput · PyTorch 2.10")
    save(fig, "historical-sunspot-throughput.png")


def plot_aurora_loss():
    # Production AGPT 4B report, Aurora job 9053470 seat 3.
    steps = [10, 50, 250, 500, 750, 1000]
    losses = [11.92056, 9.77805, 6.58036, 5.71695, 5.11663, 4.69840]
    tokens = [step * 6144 * 4096 / 1e9 for step in steps]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.plot(tokens, losses, marker="o", color=DENSE)
    ax.axvline(10, linestyle="--", color="0.45", label="Pilot token target")
    ax.set(xlabel="Training tokens (billions)", ylabel="Training cross-entropy",
           title="Historical Aurora AGPT-4B dense training loss · job 9053470")
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False)
    save(fig, "historical-aurora-training-loss.png")


def plot_pilot():
    with (HERE / "pilot-steps.csv").open() as fp:
        steps = list(csv.DictReader(fp))
    performance = [line.split() for line in (HERE / "pilot-performance.tsv").read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, col, ylabel in zip(axes, (1, 3), ("Thousands of tokens/s", "Peak memory (GiB/tile)"), strict=True):
        for index, (label, color) in enumerate((("Dense", DENSE), ("Looped", LOOPED))):
            ax.bar([i + (index - 0.5) * 0.38 for i in range(len(performance))],
                   [float(row[col + index]) for row in performance], 0.38, label=label, color=color)
        ax.set(xticks=range(len(performance)), xticklabels=[r[0].upper() for r in performance], ylabel=ylabel)
        ax.legend()
    save(fig, "pilot-measured.png")

    fig, axes = plt.subplots(1, len(performance), figsize=(11, 3.8), layout="constrained", sharey=True)
    for ax, (size, *_) in zip(axes, performance, strict=True):
        for suffix, label, color in (("", "Dense", DENSE), ("-looped", "Looped", LOOPED)):
            series = [r for r in steps if r["model"] == f"agpt-{size}{suffix}"]
            ax.plot([int(r["step"]) for r in series], [float(r["training_loss"]) for r in series],
                    label=label, color=color)
        ax.set(title=f"AGPT {size.upper()}", xlabel="Optimizer step")
    axes[0].set_ylabel("Training cross-entropy")
    axes[-1].legend()
    save(fig, "pilot-loss.png")


def plot_validation():
    with (HERE / "quality-100m.tsv").open() as fp:
        rows = [r for r in csv.DictReader(fp, delimiter=" ") if int(r["tokens"]) > 1_000_000]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, metric, ylabel in zip(axes, ("loss", "ppl"), ("Validation cross-entropy", "Validation perplexity"), strict=True):
        for label, color, marker in (("Dense", DENSE, "o"), ("Looped", LOOPED, "s")):
            ax.plot([int(r["tokens"]) / 1e6 for r in rows], [float(r[f"{label.lower()}_{metric}"]) for r in rows],
                    label=label, color=color, marker=marker)
        ax.set(xlabel="Training tokens (millions)", ylabel=ylabel, xticks=[50, 100])
        ax.legend()
    save(fig, "quality-100m.png")


def plot_billion():
    from statistics import median

    with (HERE / "quality-1b.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for arm, color in (("dense", DENSE), ("looped", LOOPED)):
        series = [r for r in rows if r["arm"] == arm]
        for ax, field in zip(axes[:2], ("training_loss", "grad_norm"), strict=True):
            blocks = [series[i:i + 100] for i in range(0, len(series), 100)]
            ax.plot([int(b[-1]["tokens"]) / 1e9 for b in blocks],
                    [median(float(r[field]) for r in b) for b in blocks],
                    label=arm.title(), color=color)
        evaluated = [r for r in series if r["validation_loss"] and int(r["step"]) > 1]
        axes[2].plot([int(r["tokens"]) / 1e9 for r in evaluated],
                     [float(r["perplexity"]) for r in evaluated], marker="o", color=color)
    for ax, label in zip(axes, ("Training loss (100-step median)", "Grad norm (100-step median)", "Held-out perplexity"), strict=True):
        ax.set(xlabel="Training tokens (billions)", ylabel=label)
    axes[0].legend()
    save(fig, "quality-1b.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plot_parameters()
    plot_sunspot_throughput()
    plot_aurora_loss()
    plot_pilot()
    plot_validation()
    plot_billion()
