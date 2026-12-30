"""report_figures.py: the figures of the report that are not made by another script.

Run:     python src/report_figures.py [folder]
Output:  shapes.pdf, filtration.pdf, ball_growing.pdf, rips_vs_alpha.pdf, compare_sizes.pdf, provided.pdf
"""

import csv
import sys
from pathlib import Path

import gudhi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

import plot_style as ps
from ball_dictionary import remove_ball
from betti_alpha import betti_alpha
from make_datasets import CLASSES
from persistence import DiagramCache
from q5_analysis import load_clouds
from sampler import BETTI_NUMBERS, sample_shape

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "shape_plots" / "report"
OUT.mkdir(parents=True, exist_ok=True)
WIDTH = ps.TEXT_WIDTH
BLUE, ORANGE, GREEN = ps.COLORS     # H0, H1, H2, as in the other figures
GRAY, GRID = ps.DIAGONAL, "#e3e8ec"
ps.use_style()
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 8, "savefig.dpi": 300})
FLAT = {"line", "circle", "disk", "annulus", "square_outline", "disk_two_holes", "figure_eight"}
PARAMS = {
    "line": {"length": 1}, "circle": {"radius": 1}, "disk": {"radius": 1}, "ball": {"radius": 1}, "sphere": {"radius": 1},
    "cube": {"side_length": 1}, "solid_ellipsoid": {"radius": 1, "elongation": 2}, "torus": {"R": 1, "r": 0.4},
    "annulus": {"R": 1, "r": 0.5}, "ellipsoid": {"equatorial_radius": 1, "polar_radius": 2},
    "mobius_strip": {"radius": 1, "half_width": 0.4}, "cylinder": {"radius": 1, "height": 2.5}, "figure_eight": {"scale": 1},
    "punctured_sphere": {"radius": 1, "alpha": np.pi / 3}, "cube_surface": {"side_length": 1},
    "cylinder_surface": {"radius": 1, "height": 2.5}, "square_outline": {"side_length": 1}, "open_tube": {"radius": 1, "height": 2},
    "solid_torus": {"R": 1, "r": 0.4}, "disk_two_holes": {"r": 1, "r1": 0.28, "r2": 0.28},
    "punctured_torus": {"R": 1, "r": 0.45, "alpha": np.pi / 2, "phi0": 0.8}, "elliptical_torus": {"R": 1, "a": 0.6, "b": 0.3},
    "square_torus": {"L": 1, "l": 0.45, "h": 0.28}, "sphere_two_loops": {"R": 1, "r1": 0.6, "r2": 0.6},
}
for name in ("pyramid", "pyramid_surface"):
    PARAMS[name] = {"apex": np.array([0, 0, 1.5]), "base": np.array([[1, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]])}


def label(name):
    return name.replace("mobius", "Möbius").replace("_", " ")


def reach(p, flat):
    """Half of the width of the picture, so that every shape fits."""
    return 1.05 * np.abs(p).max() if flat else 0.93 * np.linalg.norm(p, axis=1).max()


def draw_cloud(fig, place, p, limit, flat=False, size=0.6, color=BLUE):
    """One cloud without axes. Points are drawn as pixels, so that the PDF stays small."""
    ax = fig.add_subplot(*place, projection=None if flat else "3d")
    if flat:
        ax.scatter(p[:, 0], p[:, 1], s=size, color=color, lw=0, rasterized=True)
        ax.set_aspect("equal")
    else:
        ax.scatter(*p[:, :3].T, s=size, color=color, lw=0, rasterized=True, clip_on=False)
        ax.set_zlim(-limit, limit)
        ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    ax.set_axis_off()
    return ax


def shapes():
    fig = plt.figure(figsize=(WIDTH, 0.72 * WIDTH))
    order = sorted(CLASSES, key=lambda s: ([(1, 0, 0), (1, 1, 0), (1, 2, 0), (1, 0, 1), (1, 2, 1)].index(BETTI_NUMBERS[s]), CLASSES.index(s)))
    for i, s in enumerate(order):
        p = sample_shape(s, 1500, PARAMS[s], np.random.default_rng(3))
        p = p - (p.max(axis=0) + p.min(axis=0)) / 2
        ax = draw_cloud(fig, (4, 7, i + 1), p, reach(p, s in FLAT), s in FLAT)
        ax.set_title(f"{label(s)}\n{list(BETTI_NUMBERS[s])}  {'2D' if s in FLAT else '3D'}", fontsize=6.2, pad=1)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.08, hspace=0.42)
    fig.savefig(OUT / "shapes.pdf")


def filtration():
    p = sample_shape("circle", 28, {"radius": 1}, np.random.default_rng(11), noise_std=0.07)[:, :2]
    tree = gudhi.AlphaComplex(points=p).create_simplex_tree(output_squared_values=False)
    tree.compute_persistence(homology_coeff_field=2)
    bars = [tree.persistence_intervals_in_dimension(k).reshape(-1, 2) for k in range(2)]
    loop = bars[1][np.argmax(bars[1][:, 1] - bars[1][:, 0])]
    radii = [0.10, 1.12 * loop[0], 0.8 * loop[1]]
    fig = plt.figure(figsize=(WIDTH, 0.3 * WIDTH))
    axes = [fig.add_axes([0.24 * i, 0.0, 0.235, 0.8]) for i in range(3)] + [fig.add_axes([0.785, 0.24, 0.21, 0.6])]
    for ax, r in zip(axes, radii):
        simplices = [(s, f) for s, f in tree.get_filtration() if f <= r]
        for q in p:
            ax.add_patch(plt.Circle(q, r, color="#dfe9f1", lw=0, zorder=0))
        ax.add_collection(PolyCollection([p[s] for s, _ in simplices if len(s) == 3], facecolor="#8fb4d0", lw=0, zorder=1))
        ax.add_collection(LineCollection([p[s] for s, _ in simplices if len(s) == 2], color=BLUE, lw=0.8, zorder=2))
        ax.scatter(*p.T, s=5, color=ps.INK, lw=0, zorder=3)
        b0 = int((bars[0][:, 1] > r).sum())
        b1 = int(((bars[1][:, 0] <= r) & (bars[1][:, 1] > r)).sum())
        ax.set(xlim=(-1.85, 1.85), ylim=(-1.85, 1.85), title=f"$r = {r:.2f}$ (2D)\n$b_0 = {b0},\\ b_1 = {b1}$")
        ax.set_aspect("equal")
        ax.set_axis_off()
    ax, top = axes[3], 1.25 * loop[1]
    ps.diagonal(ax, 0, top)
    for k, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
        ax.scatter(bars[k][:, 0], np.minimum(bars[k][:, 1], top), s=12, color=color, marker=marker, lw=0, label=f"$H_{k}$", clip_on=False, zorder=3)
    ax.set(title="persistence diagram", xlabel="birth", ylabel="death", xlim=(0, top), ylim=(0, top), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right", handletextpad=0, borderpad=0, borderaxespad=0.1)
    fig.savefig(OUT / "filtration.pdf")


def ball_growing():
    show = [("disk", [0, 0.3, 0.6, 0.9]), ("cube", [0, 0.5, 0.75, 0.9]),
            ("cylinder", [0, 0.5, 0.7, 0.9]), ("torus", [0, 0.4, 0.6, 0.8])]
    fig = plt.figure(figsize=(WIDTH, 0.9 * WIDTH))
    for row, (s, sizes) in enumerate(show):
        points = sample_shape(s, 10000, PARAMS[s], np.random.default_rng(1))
        points = points - points.mean(axis=0)
        for column, size in enumerate(sizes):
            rest = remove_ball(points, size)
            flat = s in FLAT
            ax = draw_cloud(fig, (len(show), 4, 4 * row + column + 1), rest[:3500], reach(points, flat), flat, 1.2)
            what = f"{label(s)} ({'2D' if flat else '3D'})" if size == 0 else f"$f = {size}$"
            ax.set_title(f"{what}\n{betti_alpha(rest)[0]}", pad=1)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.925, wspace=0.05, hspace=0.36)
    fig.savefig(OUT / "ball_growing.pdf")


def rips_vs_alpha():
    with open(ROOT / "stress_results" / "rips_vs_alpha.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"different sizes": "sphere with a small handle", "k separate circles": "3 to 12 separate circles", "empty box 1 x 1 x h": "flat empty box",
             "noise: torus r=0.5": "noisy torus", "noise: circle": "noisy circle", "noise: sphere": "noisy sphere",
             "flower: k petals meeting in one point": "loops meeting in one point", "mobius strip": "Möbius strip",
             "trefoil knot": "trefoil knot *", "2 linked rings": "2 linked rings *"}
    kinds = {}
    for r in rows:
        name = r["shape"].split(" (")[0]
        name = names.get(name, name)
        n, a, b = kinds.get(name, (0, 0, 0))
        kinds[name] = (n + int(r["tests"]), a + int(r["rips 1000 wrong"]), b + int(r["alpha 10000 wrong"]))
    values = [(k, 100 * (1 - a / n), 100 * (1 - b / n)) for k, (n, a, b) in kinds.items()]
    perfect = [v[0] for v in values if v[1] == v[2] == 100]
    shown = sorted((v for v in values if v[0] not in perfect), key=lambda v: v[2] - v[1])
    print(len(perfect), "kinds are 100% right with both:", perfect)
    fig, ax = plt.subplots(figsize=(WIDTH, 0.72 * WIDTH), constrained_layout=True)
    y = np.arange(len(shown))
    ax.hlines(y, [v[1] for v in shown], [v[2] for v in shown], color=ps.RULE, lw=1.6, zorder=1)
    ax.scatter([v[1] for v in shown], y, s=26, color=ORANGE, marker="D", label="Rips, 1000 points", zorder=2, clip_on=False)
    ax.scatter([v[2] for v in shown], y, s=30, color=BLUE, label="alpha, 10 000 points", zorder=3, clip_on=False)
    ax.set_yticks(y, [v[0] for v in shown])
    ax.set(xlabel="right answers (%)", xlim=(-2, 102), ylim=(-0.7, len(shown) - 0.3))
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    fig.legend(frameon=False, ncols=2, loc="outside upper center")
    fig.savefig(OUT / "rips_vs_alpha.pdf")


def compare_sizes():
    with open(ROOT / "stress_results" / "compare_sizes.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == "shape" and r["classifier"] in ("rf", "dictionary")]
    colors = {"stats": BLUE, "curves": ORANGE, "silh": GREEN, "images": "#a63d86"}
    names = {"stats": "statistics", "curves": "Betti curves", "silh": "silhouettes", "images": "persistence images"}
    markers = {"stats": "o", "curves": "s", "silh": "^", "images": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.46 * WIDTH), sharey=True, constrained_layout=True)

    def line(ax, features, classifier="rf", **style):
        found = sorted((int(r["points"]), float(r["right %"])) for r in rows if r["features"] == features and r["classifier"] == classifier)
        return ax.plot(*zip(*found), lw=1.5, ms=4, **style)[0]

    handles = []
    for key in names:
        for ax, end in zip(axes, ("", " + ball")):
            handle = line(ax, key + end, color=colors[key], marker=markers[key], label=names[key])
        handles.append(handle)
    for ax in axes:
        base = line(ax, "d2", color=GRAY, ls="--", marker="", label="distance histogram")
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2500, 5000], ["500", "1000", "2500", "5000"])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set(xlabel="points per cloud", ylim=(85, 100.6))
    axes[0].set(title="full cloud", ylabel="right shapes (%)")
    axes[1].set_title("with ball removal")
    fig.legend(handles=handles + [base], frameon=False, ncols=5, loc="outside lower center", columnspacing=1.2, handlelength=1.8)
    fig.savefig(OUT / "compare_sizes.pdf")


def provided():
    clouds = load_clouds(ROOT / "examples.jld2")
    names = ["sphere", "projective plane", "torus", "flat torus", "Klein bottle"]
    fig = plt.figure(figsize=(WIDTH, 0.52 * WIDTH))
    for i, ((key, p), name) in enumerate(zip(clouds.items(), names)):
        color = BLUE if p.shape[1] == 3 else p[:, 3]
        ax = draw_cloud(fig, (2, 5, i + 1), p, reach(p[:, :3], False), size=1.5, color=None if p.shape[1] == 4 else BLUE)
        if p.shape[1] == 4:                          # the 4th coordinate is shown as color
            ax.clear()
            ax.scatter(*p[:, :3].T, c=color, cmap="viridis", s=1.5, lw=0, rasterized=True, clip_on=False)
            m = (1.2 if i == 3 else 1) * reach(p[:, :3], False)
            ax.set(xlim=(-m, m), ylim=(-m, m), zlim=(-m, m))
            ax.set_box_aspect((1, 1, 1), zoom=1.45)
            ax.set_axis_off()
        ax.set_title(f"cloud {i + 1} ({p.shape[1]}D)\n{name}", pad=1)
        ax = fig.add_subplot(2, 5, 6 + i)
        dgms = {z: DiagramCache(ROOT / "cache" / "report", field=z)(p) for z in (2, 3)}
        everything = np.vstack([d for z in dgms for d in dgms[z][1:]])
        long = everything[(everything[:, 1] > 1.8 * everything[:, 0]) & np.isfinite(everything[:, 1])]
        top = 1.12 * long[:, 1].max()
        ps.diagonal(ax, 0, top)
        for z in (2, 3):
            for k, c in ((1, ORANGE), (2, GREEN)):
                d = dgms[z][k]
                d = d[d[:, 1] <= top]
                style = {"marker": "o", "facecolors": "none", "edgecolors": c, "s": 18, "lw": 0.9} if z == 2 else {"marker": "x", "color": c, "s": 9, "lw": 0.9}
                ax.scatter(d[:, 0], d[:, 1], label=f"$H_{k}$, $\\mathbb{{Z}}_{z}$", rasterized=True, **style)
        ax.set(xlim=(-0.03 * top, top), ylim=(-0.03 * top, top), xlabel="birth")
        ax.set_aspect("equal")
        ax.locator_params(nbins=3)
        if i == 0:
            ax.set_ylabel("death")
            handles, labels = ax.get_legend_handles_labels()
        print(key, name, "done", flush=True)
    fig.legend(handles, labels, frameon=False, ncols=4, loc="lower center")
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.235, top=0.9, wspace=0.35, hspace=0.1)
    fig.savefig(OUT / "provided.pdf")


if __name__ == "__main__":
    for draw in (shapes, filtration, ball_growing, rips_vs_alpha, compare_sizes, provided):
        draw()
        print("saved", draw.__name__, flush=True)
