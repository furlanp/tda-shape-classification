"""
Use --n 250 500 1000 2000 to process several cloud sizes separately.
Reads report_experiments.main_comparison() predictions in their saved order.
No training or PD computations are needed. Use the same class order as at training.
"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm

import plot_style as ps
from make_datasets import BETTI_BY_CLASS, CLASSES

ROOT = Path(__file__).resolve().parents[1]
BASE = {"stats": "Statistics", "curves": "Betti curves", "silh": "Silhouettes", "images": "Images"}
METHODS = {"d2": "D2", "counts": "Radial fractions", **BASE, **{k + " + ball": v + " + ball" for k, v in BASE.items()}}
NAMES = list(METHODS.values())
# Group shapes by their true Betti triples, preserving dataset order within groups.
ORDER = sorted(range(len(CLASSES)), key=lambda c: tuple(BETTI_BY_CLASS[c]))
TRIPLES = [tuple(map(int, BETTI_BY_CLASS[c])) for c in ORDER]


def load_errors(path):
    """Pool test sets in the same order used by report_experiments.test_sets."""
    with np.load(path, allow_pickle=False) as data:
        y = data["y_test"].ravel()
        if not np.isin(y, ORDER).all():
            raise ValueError(f"{path}: unexpected class labels")
        rows = []
        for key in METHODS:
            pred = data["shape " + key].ravel()
            if pred.shape != y.shape:
                raise ValueError(f"{key}: found {pred.size} predictions for {y.size} clouds")
            rows.append(pred != y)
    return y, np.array(rows, dtype=np.int64)


def analyse(y, errors, classes):
    """Rows are methods. Error counts use integer arithmetic throughout."""
    # 1. Count errors in each true shape class, using the actual class sizes.
    masks = np.asarray(classes)[:, None] == y[None, :]
    sizes = masks.sum(axis=1)
    if np.any(sizes == 0):
        raise ValueError("Some shape classes are missing from the test set")
    counts = errors.astype(np.int64) @ masks.T
    rates = counts / sizes

    # 2. Pearson correlation over classes (each shape gets equal weight).
    # A constant error profile has undefined correlation, left as NaN.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(rates)

    # 3. Count clouds both methods misclassify, regardless of the labels predicted.
    # Within each class c, randomly reassign B's errors to clouds of that class.
    # Expected intersection = sum_c errors_A[c] * errors_B[c] / size[c].
    e = errors.astype(np.int64, copy=False)
    observed = e @ e.T
    expected = rates @ counts.T
    return sizes, counts, rates, corr, observed, expected


def save_csv(folder, sizes, counts, rates, corr, observed, expected):
    with (folder / "class_errors.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["shape", "beta0", "beta1", "beta2", "clouds", "method", "errors", "error_pct"])
        for j, c in enumerate(ORDER):
            for i, method in enumerate(NAMES):
                out.writerow([CLASSES[c], *TRIPLES[j], sizes[j], method, counts[i, j], 100 * rates[i, j]])
    with (folder / "class_correlations.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["method", *NAMES])
        for method, row in zip(NAMES, corr):
            out.writerow([method, *row])
    with (folder / "shared_errors.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["method_A", "method_B", "errors_A", "errors_B", "observed", "expected_within_classes", "observed_minus_expected"])
        for i, j in combinations(range(len(NAMES)), 2):
            out.writerow(
                [NAMES[i], NAMES[j], observed[i, i], observed[j, j], observed[i, j], expected[i, j], observed[i, j] - expected[i, j]]
            )


def heatmap(ax, values, rows, cols, labels, norm, cmap, angle, fontsize):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols)), cols, rotation=angle, rotation_mode="anchor", ha="right", fontsize=6.4)
    ax.set_yticks(range(len(rows)), rows, fontsize=6.6)
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(values):
        if not labels[i, j]:
            continue
        rgb = image.to_rgba(v)[:3]
        color = "white" if np.dot(rgb, [0.21, 0.72, 0.07]) < 0.53 else ps.INK
        ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=fontsize, color=color)


def plot_classes(folder, rates):
    fig, ax = plt.subplots(figsize=ps.figsize(0.59), layout="constrained")
    shapes = [CLASSES[c].replace("_", " ").replace("mobius", "Möbius") for c in ORDER]
    pct = 100 * rates
    labels = np.array([[f"{v:.1f}".removesuffix(".0") for v in row] for row in pct])
    heatmap(ax, pct, NAMES, shapes, labels, PowerNorm(0.6, vmin=0, vmax=100), "Blues", 63, 5.2)
    for triple in dict.fromkeys(TRIPLES):
        left = TRIPLES.index(triple)
        width = TRIPLES.count(triple)
        if left:
            ax.axvline(left - 0.5, color=ps.RULE, lw=1.2)
        ax.text(left + (width - 1) / 2, -0.82, str(triple), ha="center", va="bottom", fontsize=7.1)
    for y in (1.5, 5.5):
        ax.axhline(y, color=ps.RULE, lw=0.9)
    ax.set_title("Error rate by shape class (%)", pad=20, weight="bold")
    fig.savefig(folder / "class_errors.pdf")
    plt.close(fig)


def plot_pairs(folder, corr, observed, expected):
    cmap = LinearSegmentedColormap.from_list("signed", [ps.COLORS[1], "#f6f8fa", ps.COLORS[0]])
    excess = observed - expected
    scale = max(1.0, np.abs(excess[np.tril_indices(len(NAMES), -1)]).max())
    for name, title, matrix, limit in [
        ("class_correlations", "Correlation of error rates across shape classes", corr, 1),
        ("shared_errors", "Shared errors per pair of methods", excess, scale),
    ]:
        fig, ax = plt.subplots(figsize=ps.figsize(0.79), layout="constrained")
        idx = np.tril_indices(len(NAMES), -1)
        vals = np.full(corr.shape, np.nan)
        vals[idx] = matrix[idx]
        labels = np.full(corr.shape, "", dtype=object)
        for i, j in zip(*idx):
            if name == "class_correlations":
                labels[i, j] = f"{corr[i, j]:.2f}" if np.isfinite(corr[i, j]) else "–"
            else:
                labels[i, j] = f"{observed[i, j]}\n({expected[i, j]:.1f})"
        heatmap(
            ax,
            vals[1:, :-1],
            NAMES[1:],
            NAMES[:-1],
            labels[1:, :-1],
            Normalize(-limit, limit),
            cmap,
            43,
            7 if name == "class_correlations" else 6.5,
        )
        ax.set_title(title, weight="bold", pad=10)
        ax.plot([0, 1], [1.02, 1.02], transform=ax.transAxes, color=ps.RULE, lw=0.6, clip_on=False)
        if name == "shared_errors":
            ax.text(0.96, 0.93, "Observed count\n(expected within classes)", ha="right", va="top", transform=ax.transAxes, fontsize=7.5)
            ax.text(
                0.96,
                0.79,
                "Blue indicates more shared errors\nthan expected, orange fewer.",
                ha="right",
                va="top",
                transform=ax.transAxes,
                fontsize=7,
                color=ps.MUTED,
            )
        else:
            ax.text(
                0.96,
                0.93,
                "Pearson correlation across\nthe 26 class error rates",
                transform=ax.transAxes,
                ha="right",
                va="top",
                color=ps.MUTED,
            )
        fig.savefig(folder / f"{name}.pdf")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[500])
    parser.add_argument("--results", type=Path, default=ROOT / "report_results")
    parser.add_argument("--out", type=Path, default=ROOT / "error_analysis" / "overall")
    args = parser.parse_args()
    ps.use_style()
    for n in args.n:
        y, errors = load_errors(args.results / f"predictions_{n}.npz")
        sizes, counts, rates, corr, obs, exp = analyse(y, errors, ORDER)
        folder = args.out / f"N{n}"
        folder.mkdir(parents=True, exist_ok=True)
        save_csv(folder, sizes, counts, rates, corr, obs, exp)
        plot_classes(folder, rates)
        plot_pairs(folder, corr, obs, exp)
        print(f"N={n}, {len(y)} test clouds, {len(METHODS)} methods. Saved to {folder}")


if __name__ == "__main__":
    main()
