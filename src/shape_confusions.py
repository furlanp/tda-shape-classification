"""Which shapes are confused? Run from the repository root.
    python src/shape_confusions.py
    python src/shape_confusions.py --shape cylinder solid_ellipsoid torus --parameters
    python src/shape_confusions.py --n 250 500 1000 2000

Uses predictions_{N}.npz from report_experiments.main_comparison(). Keep this
file beside plot_style.py and make_datasets.py. No models are fitted here.
--parameters replays the test sampler and requires the original sampler, class
order, seeds and noise setting. It never recomputes persistence diagrams.

Output in shape_plots/report/confusions/N{n}:
* confusions.csv includes every nonzero count, including correct predictions.
  Percentages are out of all test clouds of the true class (sets pooled).
* ball_removal.csv tracks which individual predictions improve or deteriorate.
* same_wrong_label.csv compares method pairs on clouds both get wrong.
* four_methods.csv counts errors shared by the four PD vectorizations.
* homology_of_errors.csv compares the true and predicted Betti triples.
* frequent_confusions.pdf shows the union of the top six true -> predicted
  pairs for each condition, ranked by mean rate over the four vectorizations.
* --shape generates a detailed heatmap and console summary per requested class.
* --parameters adds per-cloud predictions with shape parameters, summary
  statistics by predicted label and a height-ordered plot for cylinders.

"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

import plot_style as ps
from make_datasets import BETTI_BY_CLASS, CLASSES, make_split

ROOT = Path(__file__).resolve().parents[1]
C = len(CLASSES)
BASE = ["stats", "curves", "silh", "images"]
BALL = [s + " + ball" for s in BASE]
KEYS = BASE + BALL + ["d2", "counts"]
SHORT = ["Statistics", "Betti curves", "Silhouettes", "Images"]
LABELS = SHORT + [s + " + ball" for s in SHORT] + ["D2", "Radial fractions"]
SAME = (BETTI_BY_CLASS[:, None] == BETTI_BY_CLASS[None, :]).all(axis=-1)


def pretty(i):
    return CLASSES[i].replace("_", " ").replace("mobius", "Möbius")


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(header)
        w.writerows(rows)


def load(path):
    with np.load(path, allow_pickle=False) as d:
        y = d["y_test"]
        pred = np.stack([d["shape " + k].ravel() for k in KEYS])
    if y.ndim != 2 or pred.shape[1] != y.size:
        raise ValueError(f"{path}: expected y_test with one row per test set and aligned predictions")
    for a in (y, pred):
        if a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= C:
            raise ValueError("Check class order and integer labels in the prediction file")
    return y.astype(int), pred.astype(int)


def analyse(y, pred, folder):
    """cm[m, a, b] counts true class a predicted as b using method m."""
    cm = np.array([np.bincount(y * C + p, minlength=C * C).reshape(C, C) for p in pred])
    size = np.bincount(y, minlength=C)
    if np.any(size == 0):
        raise ValueError("Expected examples from every shape class")
    rates = 100 * cm / size[:, None]
    rows = []
    for m, method in enumerate(LABELS):
        for a in range(C):
            for b in np.argsort(-cm[m, a], kind="stable"):
                if cm[m, a, b]:
                    rows.append([method, CLASSES[a], CLASSES[b], size[a], cm[m, a, b], rates[m, a, b], a == b, SAME[a, b]])
    write(
        folder / "confusions.csv",
        ["method", "true", "predicted", "clouds_in_class", "count", "pct_of_true_class", "correct", "same_betti_triple"],
        rows,
    )

    wrong = pred != y
    changes, overlap, homology, consensus = [], [], [], []
    for a in [None, *range(C)]:
        label = "ALL" if a is None else CLASSES[a]
        mask = np.ones(len(y), bool) if a is None else y == a
        for i, method in enumerate(SHORT):
            u, v = wrong[i, mask], wrong[i + 4, mask]
            changes.append([label, method, mask.sum(), (~u & ~v).sum(), (u & ~v).sum(), (~u & v).sum(), (u & v).sum()])
        for i, method in enumerate(LABELS):
            err = wrong[i] & mask
            same = SAME[y[err], pred[i, err]].sum()
            homology.append([label, method, err.sum(), same, err.sum() - same, 100 * same / err.sum() if err.any() else ""])
        for i, j in combinations(range(len(KEYS)), 2):
            both = mask & wrong[i] & wrong[j]
            agree = (pred[i, both] == pred[j, both]).sum()
            overlap.append(
                [label, LABELS[i], LABELS[j], both.sum(), agree, both.sum() - agree, 100 * agree / both.sum() if both.any() else ""]
            )
        for start, stage in [(0, "Original"), (4, "With removal")]:
            p = pred[start : start + 4, mask]
            all_wrong = np.all(p != y[mask], axis=0)
            unanimous = np.all(p == p[0], axis=0)
            consensus.append([label, stage, mask.sum(), all_wrong.sum(), (all_wrong & unanimous).sum()])
    write(folder / "ball_removal.csv", ["true", "method", "clouds", "both_correct", "corrected", "new_errors", "both_wrong"], changes)
    write(
        folder / "same_wrong_label.csv",
        ["true", "method_A", "method_B", "both_wrong", "same_wrong_label", "different_wrong_labels", "same_pct_of_both_wrong"],
        overlap,
    )
    write(
        folder / "homology_of_errors.csv",
        ["true", "method", "errors", "same_betti_triple", "different_betti_triple", "same_pct_of_errors"],
        homology,
    )
    write(folder / "four_methods.csv", ["true", "stage", "clouds", "all_wrong", "same_wrong_label"], consensus)
    return cm, rates


def draw(ax, values, names, title, labels=LABELS, by_pair=False):
    img = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="Blues", norm=PowerNorm(0.6, vmin=0, vmax=100))
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=8.5, weight="bold", pad=18 if by_pair else 8)
    for (i, j), v in np.ndenumerate(values):
        color = "white" if img.norm(v) > 0.58 else ps.INK if v else ps.DIAGONAL
        ax.text(j, i, f"{v:.1f}".removesuffix(".0"), color=color, ha="center", va="center", fontsize=6.5)
    if not by_pair:
        for y in [3.5, 7.5]:
            ax.axhline(y, color=ps.RULE, lw=1)


def top_pairs(rates, folder, n):
    # Rank by the mean directional error rate over four representations
    # separately before and after removal, then take the union.
    pairs = []
    for block in (rates[:4], rates[4:8]):
        mean = block.mean(axis=0)
        np.fill_diagonal(mean, 0)
        ranked = [divmod(int(k), C) for k in np.argsort(-mean.ravel(), kind="stable")]
        top = [pair for pair in ranked if mean[pair] > 0][:6]
        pairs.extend(p for p in top if p not in pairs)
    if not pairs:
        return
    a, b = np.array(pairs).T
    values = rates[:8, a, b].T
    fig, ax = plt.subplots(figsize=ps.figsize(0.32 + 0.045 * len(pairs)), layout="constrained")
    labels = [f"{pretty(i)} → {pretty(j)}" for i, j in pairs]
    draw(ax, values, SHORT * 2, f"True → predicted shape (% of true class), $N={n}$", labels=labels, by_pair=True)
    ax.axvline(3.5, color=ps.RULE, lw=1.5)
    for pos, txt in [(1.5, "Original cloud"), (5.5, "With ball removal")]:
        ax.text(pos, -0.56, txt, va="bottom", ha="center", weight="bold", fontsize=7.6, transform=ax.transData, clip_on=False)
    fig.savefig(folder / "frequent_confusions.pdf")
    plt.close(fig)


def focus(a, cm, rates, y, pred, folder, n):
    # Keep the correct label first, then the most common alternatives.
    order = np.argsort(-cm[:, a].sum(axis=0), kind="stable")
    alt = [b for b in order if b != a and cm[:, a, b].any()]
    cols = [a] + alt[:7]
    display = rates[:, a, cols]
    names = [pretty(b) for b in cols]
    if len(alt) > 7:
        names.append("other")
        display = np.column_stack((display, rates[:, a, alt[7:]].sum(axis=1)))
    fig, ax = plt.subplots(figsize=ps.figsize(0.60), layout="constrained")
    draw(ax, display, names, f"True shape: {pretty(a)}   ·   Predicted labels (%)   ·   $N={n}$")
    if len(names) > 1:
        ax.axvline(0.5, color=ps.RULE, lw=1.2)
    fig.savefig(folder / f"{CLASSES[a]}_predictions.pdf")
    plt.close(fig)
    mask = y == a
    print(f"\n{pretty(a)} ({mask.sum()} test clouds). Wrong labels by frequency")
    for i, method in enumerate(LABELS):
        idx = np.argsort(-cm[i, a], kind="stable")
        entries = [f"{pretty(b)} {cm[i, a, b]}" for b in idx if b != a and cm[i, a, b]]
        print(f"  {method:21} {mask.sum() - cm[i, a, a]:3} errors   " + ", ".join(entries))
    for start, label in [(0, "Original"), (4, "With removal")]:
        p = pred[start : start + 4, mask]
        print(
            f"  {label}: all four wrong {np.all(p != a, axis=0).sum()}, "
            f"all four give the same wrong label {np.sum((p[0] != a) & np.all(p == p[0], axis=0))}"
        )


def replay(args, n, sets, traces):
    """Recover parameters only when the generated labels match in every position.
    If test radial fractions are available, also check the sampled geometry.
    """
    meta = []
    signature = None
    if traces.exists():
        with np.load(traces, allow_pickle=False) as z:
            if "test counts" in z:
                if not np.array_equal(sets, z["y_test"]):
                    raise ValueError("Feature and prediction labels differ")
                signature = z["test counts"]
    for i, labels in enumerate(sets):
        sizes = np.bincount(labels, minlength=C)
        if not np.all(sizes == sizes[0]):
            raise ValueError("Expected balanced test sets for sampler replay")
        d = make_split(int(sizes[0]), n, args.noise, args.seed + i)
        if not np.array_equal(d["y"], labels):
            raise ValueError(f"Sampler order mismatch in test set {i + 1}. Check seed, sampler and noise.")
        if signature is not None:
            radii = np.arange(signature.shape[1]) / signature.shape[1]
            for j, x in enumerate(d["X"]):
                r = np.linalg.norm(x - x.mean(axis=0), axis=1)
                r = r / r.max() if r.max() else r
                if not np.allclose((r[:, None] >= radii).mean(axis=0), signature[i * len(labels) + j]):
                    raise ValueError(f"Sample mismatch in test set {i + 1}, cloud {j + 1}")
        meta.extend(zip(d["params"], d["noise"]))
    print(
        "Sampler replay checked against labels"
        + (" and radial fractions." if signature is not None else " only. Verify the sampler and noise settings.")
    )
    return meta


def cylinder_plot(folder, heights, p, n):
    """One column per cloud, with aligned predictions before and after removal."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    order = np.argsort(heights, kind="stable")
    h = heights[order]
    p = p[:8, order]
    palette = {"cylinder": "#e0e8ed", "cube": ps.COLORS[0], "ball": "#6ebbd1", "solid_ellipsoid": ps.COLORS[1], "pyramid": "#7049a0"}
    colors = [palette.get(k, "#21754f") for k in CLASSES]
    legend = [
        Patch(color=color, label="Cylinder (correct)" if k == "cylinder" else pretty(CLASSES.index(k)).capitalize())
        for k, color in palette.items()
        if CLASSES.index(k) in p
    ]
    if any(CLASSES[k] not in palette for k in np.unique(p)):
        legend.append(Patch(color="#21754f", label="Other"))
    fig, ax = plt.subplots(figsize=ps.figsize(0.35))
    fig.subplots_adjust(left=0.158, right=0.989, bottom=0.211, top=0.898)
    # Equal-width columns. Tick positions mark the first cloud at or above h.
    ax.imshow(p, aspect="auto", interpolation="none", cmap=ListedColormap(colors), vmin=-0.5, vmax=C - 0.5)
    ax.set_yticks(range(8), SHORT * 2)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for j in range(7):
        ax.axhline(j + 0.5, color="white", lw=3.0 if j == 3 else 0.65)
    ax.set_title(f"Predictions for {len(h)} solid cylinders, $N={n}$", weight="bold", pad=5)
    for y, txt in ((0.75, "Original"), (0.25, "With removal")):
        ax.text(-0.161, y, txt, rotation=90, ha="center", va="center", transform=ax.transAxes, fontsize=6.9, weight="bold")
    ticks = np.arange(1.0, 4.1, 0.5)
    positions = np.searchsorted(h, ticks)
    ax.set_xticks(positions - 0.5, [f"{v:g}" for v in ticks])
    ax.set_xlabel("Test clouds ordered by cylinder height $h$ before normalization", labelpad=2)
    for pos in positions[1:-1]:
        ax.axvline(pos - 0.5, color=ps.INK, alpha=0.5, ls=(0, (2, 2)), lw=0.55)
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=len(legend),
        handlelength=1.0,
        fontsize=7.1,
        columnspacing=1.4,
        handletextpad=0.45,
        borderpad=0,
        borderaxespad=0.35,
    )
    fig.savefig(folder / "cylinder_height.pdf")
    plt.close(fig)


def parameter_report(args, n, sets, pred, folder):
    meta = replay(args, n, sets, args.results / f"features_{n}.npz")
    y = sets.ravel()
    # Row indices within a test set are zero-based, just like NumPy indices.
    rows = []
    for i, (params, noise) in enumerate(meta):
        si, row = divmod(i, sets.shape[1])
        fields = json.dumps(params, default=lambda x: np.asarray(x).tolist())
        rows.append([args.seed + si, row, CLASSES[y[i]], noise, params.get("height", ""), fields, *[CLASSES[v] for v in pred[:, i]]])
    write(folder / "cloud_predictions.csv", ["seed", "index", "true", "noise", "height", "parameters", *LABELS], rows)
    a = CLASSES.index("cylinder")
    p = pred[:, y == a]
    h = np.array([meta[i][0]["height"] for i in np.flatnonzero(y == a)])
    noise = np.array([meta[i][1] for i in np.flatnonzero(y == a)])
    data = []
    for i, method in enumerate(LABELS):
        for j in np.unique(p[i]):
            mask = p[i] == j
            data.append([method, CLASSES[j], mask.sum(), h[mask].min(), np.median(h[mask]), h[mask].max(), np.median(noise[mask])])
    write(
        folder / "cylinder_parameters.csv",
        ["method", "predicted", "count", "min_height", "median_height", "max_height", "median_noise"],
        data,
    )
    if len(h) >= 30:
        cylinder_plot(folder, h, p, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "report_results")
    parser.add_argument("--out", type=Path, default=ROOT / "error_analysis" / "confusions")
    parser.add_argument("--n", type=int, nargs="+", default=[500])
    parser.add_argument("--shape", nargs="+", choices=CLASSES, default=["cylinder"])
    parser.add_argument("--parameters", action="store_true", help="Replay test sets to recover cylinder heights and noise")
    parser.add_argument("--seed", type=int, default=11, help="First test seed")
    parser.add_argument("--noise", type=float, default=0.02, help="Maximum relative noise in make_split")
    args = parser.parse_args()
    ps.use_style()
    for n in args.n:
        sets, pred = load(args.results / f"predictions_{n}.npz")
        y = sets.ravel()
        folder = args.out / f"N{n}"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"N={n}, {len(y)} test clouds. Output in {folder}")
        cm, rates = analyse(y, pred, folder)
        top_pairs(rates, folder, n)
        for name in args.shape:
            focus(CLASSES.index(name), cm, rates, y, pred, folder, n)
        if args.parameters:
            parameter_report(args, n, sets, pred, folder)


if __name__ == "__main__":
    main()
