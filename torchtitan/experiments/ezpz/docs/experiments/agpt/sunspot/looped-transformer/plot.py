"""Regenerate the AGPT pilot reference figures from the cited repo tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent / "figures"
DENSE = "#234b78"
LOOPED = "#c45432"

plt.rcParams.update({
    "figure.dpi": 160,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
})


def save(fig, filename):
    fig.savefig(FIGURES / filename, bbox_inches="tight", facecolor="white")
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
        ("AGPT-20B dense · 8K", [406, 358, 368, 366, 360, 366, 353], "#24776e"),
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


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plot_parameters()
    plot_sunspot_throughput()
    plot_aurora_loss()
