"""Explore the point clouds in a .jld2 file with the extractors from features.py.

python q5_analysis.py --input examples.jld2 [--out results]
"""

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from betti_alpha import count_bars
from features import BettiCurves, PersistenceImages, PersistenceSilhouette, radial_distances, remove_ball
from persistence import DiagramCache

DIMS = range(3)  # H0, H1, H2
FIELDS = [2, 3]  # homology coefficients
STYLES = {2: {"color": "tab:blue", "linestyle": "-"}, 3: {"color": "tab:orange", "linestyle": "--"}}
MARKERS = {2: {"marker": "o", "facecolors": "none"}, 3: {"marker": "x"}}
DIM_COLORS = ["tab:blue", "tab:orange", "tab:green"]
BALL_RADII = np.linspace(0, 0.9, 11)  # the full cloud, then ten balls


def load_clouds(path):
    """Read every Vector of Float64 tuples as a (points, coordinates) array."""
    clouds = {}
    with h5py.File(path, "r") as f:
        for name, item in f.items():
            if isinstance(item, h5py.Dataset) and item.dtype.names:
                records = item[()]
                clouds[name] = np.column_stack([records[k] for k in item.dtype.names])
    if not clouds:
        raise ValueError(f"No point clouds found in {path}")
    return dict(sorted(clouds.items()))


def plot_cloud(fig, position, points):
    """First three coordinates; a 4th one is shown as color."""
    is_3d = points.shape[1] >= 3
    ax = fig.add_subplot(position, projection="3d" if is_3d else None)
    color = points[:, 3] if points.shape[1] >= 4 else None
    shown = ax.scatter(*points[:, :3].T, c=color, s=2)
    ax.set_aspect("equal")
    ax.set_title("Point cloud")
    if color is not None:
        fig.colorbar(shown, ax=ax, shrink=0.6, label="4th coordinate")


def betti_after_removals(points, diagrams):
    """(number of radii, 3) array of Betti numbers; zeros if almost nothing is left."""
    bettis = np.zeros((len(BALL_RADII), len(DIMS)), dtype=int)
    for i, radius in enumerate(BALL_RADII):
        rest = remove_ball(points, radius)
        if len(rest) >= 2:
            bettis[i] = count_bars(diagrams(rest), rest)
    return bettis


def vectorize(points, diagrams):
    """Diagrams and fitted extractors of one cloud, for one field."""
    return {
        "diagrams": diagrams(points),
        "curves": BettiCurves(diagrams, n_times=100).fit([points]),
        "silhouettes": PersistenceSilhouette(diagrams, n_times=100).fit([points]),
        "images": PersistenceImages(diagrams).fit([points]),
        "removal_bettis": betti_after_removals(points, diagrams),
    }


def plot_diagrams(ax, results):
    """Both fields together: circles are Z/2, crosses are Z/3."""
    deaths = np.concatenate([dg[:, 1] for r in results.values() for dg in r["diagrams"]])
    top = 1.05 * (deaths[np.isfinite(deaths)].max(initial=0) or 1)

    for field, result in results.items():
        for d, dg in enumerate(result["diagrams"]):
            death = np.where(np.isfinite(dg[:, 1]), dg[:, 1], top)  # inf goes on the top line
            ax.scatter(dg[:, 0], death, s=25, label=f"H{d}, Z/{field}", color=DIM_COLORS[d], **MARKERS[field])

    ax.plot([0, top], [0, top], color="gray", linewidth=0.8)
    ax.axhline(top, color="gray", linestyle=":")
    ax.set(title="Persistence diagrams", xlabel="Birth", ylabel="Death")
    ax.legend(loc="lower right", ncols=2)


def plot_silhouettes(ax, points, results, d):
    for field, result in results.items():
        extractor = result["silhouettes"]
        values = extractor.extract(points).reshape(len(DIMS), -1)
        ax.plot(extractor.times[d], values[d], label=f"Z/{field}", **STYLES[field])
    ax.set(title=f"Silhouette H{d}", xlabel="Radius")
    ax.legend()


def plot_betti_curves(ax, points, results, d):
    for field, result in results.items():
        extractor = result["curves"]
        values = extractor.extract(points).reshape(len(DIMS), -1)
        ax.step(extractor.times[d], values[d], where="post", label=f"Z/{field}", **STYLES[field])
    ax.set_yscale("symlog")  # keeps counts of 1 or 2 visible next to large spikes
    ax.set(title=f"Betti curve H{d}", xlabel="Radius")
    ax.legend()


def plot_images(fig, axes, points, results, d):
    """One image per field, with a shared color scale."""
    images = {field: r["images"].images(points)[d] for field, r in results.items()}
    vmax = max(image.max() for image in images.values()) or 1

    for ax, (field, image) in zip(axes, images.items()):
        b_edges, p_edges, *_ = results[field]["images"].grids[d]
        # b_edges is None when all births coincide: a single column
        left, right = (0, 1) if b_edges is None else b_edges[[0, -1]]
        shown = ax.imshow(image, origin="lower", aspect="auto", vmin=0, vmax=vmax, extent=(left, right, p_edges[0], p_edges[-1]))
        ax.set(title=f"Persistence image H{d}, Z/{field}", xlabel="Birth", ylabel="√ lifetime")
        fig.colorbar(shown, ax=ax)


def plot_removal_bettis(ax, results):
    """Colors are homology dimensions, line styles are fields."""
    for field, result in results.items():
        for d in DIMS:
            ax.plot(
                BALL_RADII,
                result["removal_bettis"][:, d],
                label=f"H{d}, Z/{field}",
                color=DIM_COLORS[d],
                linestyle=STYLES[field]["linestyle"],
                marker=MARKERS[field]["marker"],
                fillstyle="none",
                markersize=8,
            )
    ax.set(title="Betti numbers after ball removal", xlabel="Ball radius / maximum distance", xticks=BALL_RADII)
    ax.legend(ncols=2)


def retained_figure(clouds):
    """Fraction of points left after each removal, all shapes together."""
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    markers = "osD^vPX*"
    for i, (name, points) in enumerate(clouds.items()):
        distances = radial_distances(points)
        fractions = [np.mean(distances >= radius) for radius in BALL_RADII]
        # shrinking line widths keep identical curves visible
        ax.plot(BALL_RADII, fractions, label=name, marker=markers[i % len(markers)], linewidth=max(6 - 1.2 * i, 1))
    ax.set(
        title="Fraction of points left after ball removal",
        xlabel="Ball radius / maximum distance",
        ylabel="Fraction left",
        xticks=BALL_RADII,
        ylim=(0, 1.05),
    )
    ax.legend()
    return fig


def cloud_figure(name, points, results):
    fig = plt.figure(figsize=(16, 21), layout="constrained")
    top, silhouette_row, betti_row, image_row, removal_row = fig.subfigures(5, 1, height_ratios=[1.4, 1, 1, 1, 1.2])

    plot_cloud(top, 121, points)
    plot_diagrams(top.add_subplot(122), results)

    for d, ax in zip(DIMS, silhouette_row.subplots(1, 3)):
        plot_silhouettes(ax, points, results, d)
    for d, ax in zip(DIMS, betti_row.subplots(1, 3)):
        plot_betti_curves(ax, points, results, d)

    # H1 Z/2, H1 Z/3, H2 Z/2, H2 Z/3
    axes = image_row.subplots(1, 4)
    plot_images(image_row, axes[:2], points, results, d=1)
    plot_images(image_row, axes[2:], points, results, d=2)

    plot_removal_bettis(removal_row.subplots(), results)

    fig.suptitle(f"{name}: {len(points)} points in {points.shape[1]}D")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples.jld2"))
    parser.add_argument("--out", type=Path, default=Path("q5_analysis"))
    parser.add_argument("--cache_dir", type=Path, default=Path("cache/q5_analysis"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    caches = {field: DiagramCache(args.cache_dir, field=field) for field in FIELDS}

    with PdfPages(args.out / "report.pdf") as pdf:
        clouds = load_clouds(args.input)

        for name, points in clouds.items():
            print(f"Processing {name}", flush=True)
            results = {field: vectorize(points, cache) for field, cache in caches.items()}
            fig = cloud_figure(name, points, results)
            pdf.savefig(fig)
            plt.close(fig)

        fig = retained_figure(clouds)
        pdf.savefig(fig)
        plt.close(fig)

    print("Saved", args.out / "report.pdf")


if __name__ == "__main__":
    main()
