"""Plot shape accuracy before and after ball removal. Place next to plot_style.py.
Run from the repo root with python src/plot_shape_uncertainty.py.
The plot shows mean +/- 1 sample SD for each accuracy. The console also
reports mean +/- 1 sample SD of the paired differences in percentage points.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plot_style as ps

SIZES = (250, 500, 1000, 2000)
METHODS = {"stats": "Statistics", "curves": "Betti curves", "silh": "Silhouettes", "images": "Images"}


def read_scores(folder):
    """Use the same test-set order for all methods within each N."""
    keys = ["d2", *METHODS, *(k + " + ball" for k in METHODS)]
    scores = {k: [] for k in keys}
    for n in SIZES:
        with np.load(folder / f"predictions_{n}.npz", allow_pickle=False) as results:
            truth = results["y_test"]
            if truth.shape != (10, 520):
                raise ValueError(f"N={n}: expected 10 test sets of 520, got {truth.shape}")
            acc = {}
            for key in keys:
                pred = results["shape " + key].reshape(truth.shape)
                acc[key] = 100 * (pred == truth).mean(axis=1)
                scores[key].append((acc[key].mean(), acc[key].std(ddof=1)))
            for key, name in METHODS.items():
                gain = acc[key + " + ball"] - acc[key]
                print(f"N={n:4}  {name:13}  gain {gain.mean():+.2f} ± {gain.std(ddof=1):.2f} pp")
    return {key: np.array(values) for key, values in scores.items()}


def paired(scores, output):
    ps.use_style()
    before, after = ps.COLORS[:2]
    fig, axes = plt.subplots(1, 4, figsize=ps.figsize(0.398), sharey=True)
    fig.subplots_adjust(left=0.151, right=0.987, top=0.856, bottom=0.273, wspace=0.16)
    plotted = [scores[k] for k in ["d2", *METHODS, *(k + " + ball" for k in METHODS)]]
    low = min(np.min(s[:, 0] - s[:, 1]) for s in plotted)
    high = max(np.max(s[:, 0] + s[:, 1]) for s in plotted)
    limits = min(83.4, low - 0.45), max(101.6, high + 0.6)
    for i, (n, ax) in enumerate(zip(SIZES, axes)):
        ps.panel_title(ax, rf"$N={n}$")
        ax.set(xlim=limits, ylim=(3.47, -0.62), xticks=[85, 90, 95, 100])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set_yticks(range(4), list(METHODS.values()))
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.4, color="#dfe7ed")
        ref, ref_sd = scores["d2"][i]
        ax.axvspan(ref - ref_sd, ref + ref_sd, color=ps.RULE, alpha=0.42, lw=0, zorder=0)
        ax.axvline(ref, color=ps.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for j, k in enumerate(METHODS):
            x0, s0 = scores[k][i]
            x1, s1 = scores[k + " + ball"][i]
            ax.plot([x0, x1], [j, j], color=ps.RULE, lw=1.2, zorder=2)
            for x, sd, color, marker in [(x0, s0, before, "o"), (x1, s1, after, "D")]:
                ax.errorbar(x, j, xerr=sd, fmt=marker, ms=3.1, color=color, capsize=2.8, elinewidth=0.9, capthick=0.72, zorder=3)
            center = (x0 + x1) / 2
            # Keep labels to the left of the shaded D2 band when gains are small.
            label_x = min(center, ref - ref_sd - 1.65)
            ax.annotate(
                f"{x1 - x0:+.1f}",
                (label_x, j),
                xytext=(0, 4.1),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
            )
    fig.text(0.565, 0.137, "Mean accuracy (%)", ha="center", color=ps.MUTED)
    ps.bottom_legend(
        fig,
        [
            Line2D([], [], marker="o", ls="none", color=before, ms=4, label="Original cloud"),
            Line2D([], [], marker="D", ls="none", color=after, ms=3.7, label="With ball removal"),
            Line2D([], [], color=ps.MUTED, ls=(0, (3, 2)), lw=0.9, label="D2"),
        ],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("report_results"))
    parser.add_argument("--out", type=Path, default=Path("report_results/shape_paired_sd.pdf"))
    args = parser.parse_args()
    paired(read_scores(args.results), args.out)
