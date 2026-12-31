"""report_figures2.py: figures of Sections 3.2, 4 and 5 (needs report_results/ from report_experiments.py).

Run:     python src/report_figures2.py [folder] [names of figures]
Output:  invariance.pdf, main_comparison.pdf, unseen.pdf, error_correlation.pdf, provided_clouds.pdf
"""

import json
import sys
from pathlib import Path

import gudhi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plot_style as ps
from make_datasets import CLASSES, HOMOLOGY_CLASSES, HOMOLOGY_LABELS, normalize
from persistence import DiagramCache
from q5_analysis import load_clouds
from report_experiments import OUT, SIZES, accuracy
from sampler import sample_shape

ROOT = OUT.parent
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "shape_plots" / "report"
FOLDER.mkdir(parents=True, exist_ok=True)
ps.use_style()
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
GRID = "#e3e8ec"
LOOK = {  # name -> (label, color, marker)
    "stats": ("Statistics", ps.COLORS[0], "o"), "curves": ("Betti curves", ps.COLORS[1], "s"),
    "silh": ("Silhouettes", ps.COLORS[2], "^"), "images": ("Images", "#a63d86", "D"),
}
NAMES = {"d2": "D2", "counts": "Point counts", "stats": "Statistics", "curves": "Betti curves", "silh": "Silhouettes",
         "images": "Images", "betti": "Betti numbers", "stats + counts": "Statistics + counts", "dictionary": "Dictionary"}


def nice(name):
    return NAMES[name[:-7]] + " + ball" if name.endswith(" + ball") else NAMES[name]


def shape_name(s):
    return s.replace("mobius", "Möbius").replace("two_", "2_").replace("_", " ")


def invariance():
    """Claim 1: the same shape before and after rotation, translation and scaling."""
    rng = np.random.default_rng(3)
    x = sample_shape("torus", 500, {"R": 1.0, "r": 0.45}, rng, noise_std=0.01)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    moved = 2.5 * x @ q.T + np.array([4.0, -3.0, 2.0])
    diagrams = DiagramCache()
    fig, axes = plt.subplots(1, 4, figsize=ps.figsize(0.3), constrained_layout=True)
    dgms = [diagrams(normalize(c)) for c in (x, moved)]
    top = 1.05 * max(d[np.isfinite(d[:, 1]), 1].max() for d in dgms[0])
    for i, (cloud, dgm, title) in enumerate(zip((x, moved), dgms, (r"$\tilde{X}$", r"$\widetilde{g(X)}$"))):
        ps.point_cloud(axes[2 * i], normalize(cloud), 1.42)
        ps.panel_title(axes[2 * i], title + " (3D)", bold=False)
        ax = axes[2 * i + 1]
        ps.diagonal(ax, 0, top)
        for d, color, marker in zip(dgm, ps.COLORS, ps.MARKERS):
            ax.scatter(d[:, 0], d[:, 1], s=8, color=color, marker=marker, alpha=0.6, lw=0)
        ax.set(xlabel="birth", ylabel="death", aspect="equal", xlim=(-0.015, top), ylim=(-0.015, top), xticks=[0, 0.2, 0.4], yticks=[0, 0.2, 0.4])
        ps.panel_title(ax, "PDs of " + title, bold=False)
    for k, (d, e) in enumerate(zip(*dgms)):
        d, e = (v[np.isfinite(v[:, 1])] for v in (d, e))
        print("H", k, "bottleneck distance", gudhi.bottleneck_distance(d, e, 0))
    ps.bottom_legend(fig, ps.homology_handles(), outside=True)
    fig.savefig(FOLDER / "invariance.pdf")


def main_comparison():
    preds = {n: np.load(OUT / f"predictions_{n}.npz") for n in SIZES}
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize(0.45), sharey=True, constrained_layout=True)
    x = np.arange(len(SIZES))

    def line(ax, key, shift, **style):
        m, s = np.array([accuracy(preds[n][f"shape {key}"], preds[n]["y_test"]) for n in SIZES]).T
        return ax.errorbar(x + shift, m, yerr=s, lw=1.3, ms=3.8, capsize=2.2, elinewidth=0.9, **style)

    for ax, end, title in zip(axes, ("", " + ball"), ("Full cloud", "With ball removal")):
        for i, (key, (label, color, marker)) in enumerate(LOOK.items()):
            line(ax, key + end, 0.07 * (i - 1.5), color=color, marker=marker, label=label)
        line(ax, "d2", 0.19, color=ps.DIAGONAL, marker="", ls=(0, (4, 2)), label="D2")
        ps.panel_title(ax, title)
        ax.set_xticks(x, SIZES)
        ax.set_xlabel("points per cloud, $N$")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=5, loc="outside lower center", columnspacing=1.4)
    fig.savefig(FOLDER / "main_comparison.pdf")


def heat(ax, values, rows, columns, cmap="Blues", vmin=0, vmax=100, fmt="{:.0f}", size=5.6):
    ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(columns)), columns, rotation=50, ha="right", rotation_mode="anchor", fontsize=6.4)
    ax.set_yticks(range(len(rows)), rows, fontsize=6.8)
    middle = (vmin + vmax) / 2 + 0.1 * (vmax - vmin)
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=size, color="white" if v > middle else ps.INK)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def unseen(n=500):
    """Accuracy for every left-out shape."""
    d = np.load(OUT / f"unseen_{n}.npz")
    y = d["y_test"].ravel()
    order = sorted(range(len(CLASSES)), key=lambda c: (HOMOLOGY_LABELS[c], c))
    keys = [k for k in ("d2", "counts", "stats", "curves", "silh", "images", "betti", "stats + ball", "curves + ball", "silh + ball", "images + ball", "betti + ball") if k in d.files]
    table = np.array([[100 * (d[k][y == c] == HOMOLOGY_LABELS[c]).mean() for c in order] for k in keys])
    fig, ax = plt.subplots(figsize=ps.figsize(0.52), constrained_layout=True)
    heat(ax, table, [nice(k) for k in keys], [shape_name(CLASSES[c]) for c in order], size=5.2)
    groups = [HOMOLOGY_LABELS[c] for c in order]
    for g in range(len(HOMOLOGY_CLASSES)):
        where = [i for i, v in enumerate(groups) if v == g]
        if g:
            ax.axvline(where[0] - 0.5, color="white", lw=2.5)
        ax.text(np.mean(where), -0.75, "(" + ", ".join(map(str, HOMOLOGY_CLASSES[g])) + ")", ha="center", va="bottom", fontsize=7.4)
    fig.savefig(FOLDER / "unseen.pdf")


def error_correlation(n=500):
    """Phi coefficient between "method A is wrong" and "method B is wrong" over all test clouds."""
    d = np.load(OUT / f"predictions_{n}.npz")
    keys = ["d2", "counts", "stats", "curves", "silh", "images", "stats + ball", "curves + ball", "silh + ball", "images + ball"]
    wrong = np.array([d[f"shape {k}"] != d["y_test"].ravel() for k in keys], float)
    phi = np.corrcoef(wrong)
    print(phi.round(2))
    phi[np.triu_indices(len(keys))] = np.nan
    fig, ax = plt.subplots(figsize=ps.figsize(0.62, 0.62 * ps.TEXT_WIDTH), constrained_layout=True)
    heat(ax, phi[1:, :-1], [nice(k) for k in keys[1:]], [nice(k) for k in keys[:-1]], vmax=1, fmt="{:.2f}", size=6.2)
    fig.savefig(FOLDER / "error_correlation.pdf")


def provided_clouds(t=0.3):
    names = ["sphere", "projective plane", "torus", "Clifford torus", "Klein bottle"]
    caches = {z: DiagramCache(ROOT / "cache" / "s5", field=z) for z in (2, 3)}
    fig = plt.figure(figsize=ps.figsize(0.5))
    for i, (p, name) in enumerate(zip(load_clouds(ROOT / "examples.jld2").values(), names)):
        x = normalize(p)
        ax = fig.add_subplot(2, 5, i + 1, projection="3d")
        four = x.shape[1] == 4
        points = ax.scatter(*x[:, :3].T, c=x[:, 3] if four else ps.COLORS[0], cmap="viridis" if four else None, vmin=-1.2 if four else None, vmax=1.2 if four else None, s=1.4, lw=0, rasterized=True, clip_on=False)
        if four:
            colored = points
        m = 0.93 * np.linalg.norm(x[:, :3], axis=1).max() * (1.15 if i == 3 else 1)
        ax.set(xlim=(-m, m), ylim=(-m, m), zlim=(-m, m))
        ax.set_box_aspect((1, 1, 1), zoom=1.4)
        ax.set_axis_off()
        ax.set_title(f"Cloud {i + 1} ({x.shape[1]}D)\n{name}", fontsize=7.8, pad=0)
        ax = fig.add_subplot(2, 5, 6 + i)
        top = 1.12
        ps.diagonal(ax, 0, top)
        ax.add_patch(plt.Rectangle((0, t), t, top - t, fc=ps.REGION, lw=0, zorder=0))
        ax.plot([0, t, t], [t, t, top], color=ps.REGION_EDGE, lw=0.6, zorder=0.5)
        for z in (2, 3):
            for k in (1, 2):
                d = caches[z](x)[k]
                style = {"marker": "o", "facecolors": "none", "edgecolors": ps.COLORS[k], "s": 17, "lw": 0.8} if z == 2 else {"marker": "x", "color": ps.COLORS[k], "s": 8, "lw": 0.8}
                ax.scatter(d[:, 0], d[:, 1], rasterized=True, zorder=3, label=f"$H_{k}$, $\\mathbb{{Z}}_{z}$", **style)
        ax.set(xlim=(-0.04, top), ylim=(-0.04, top), aspect="equal", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel="birth")
        if i == 0:
            ax.set_ylabel("death")
            handles = ax.get_legend_handles_labels()[0]
    fig.legend(handles=[*handles, ps.region_handle(f"Alive at $t={t:g}$")], ncols=5, loc="lower left", bbox_to_anchor=(0.04, 0.0), fontsize=7, columnspacing=1.0, handletextpad=0.2)
    bar = fig.add_axes([0.85, 0.045, 0.12, 0.02])
    fig.colorbar(colored, cax=bar, orientation="horizontal", ticks=[-1, 0, 1]).outline.set_visible(False)
    bar.tick_params(labelsize=6, length=1.5, pad=1)
    fig.text(0.84, 0.055, "4th coordinate", ha="right", va="center", fontsize=6.8)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.23, top=0.9, wspace=0.32, hspace=0.12)
    fig.savefig(FOLDER / "provided_clouds.pdf")


if __name__ == "__main__":
    wanted = sys.argv[2:] or ["invariance", "main_comparison", "unseen", "error_correlation", "provided_clouds"]
    for name in wanted:
        globals()[name]()
        print("saved", name, flush=True)
