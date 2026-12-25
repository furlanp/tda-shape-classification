import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gudhi import AlphaComplex
from persim import plot_diagrams
from ripser import ripser

from features import PersistenceImages
from sampler import sample_shape

SHAPES = [
    ("line", {"length": 1.0}),
    ("circle", {"radius": 1.0}),
    ("disk", {"radius": 1.0}),
    ("ball", {"radius": 1.0}),
    ("sphere", {"radius": 1.0}),
    ("cube", {"side_length": 1.0}),
    ("solid_ellipsoid", {"radius": 1.0, "elongation": 1.5}),
    ("solid_ellipsoid", {"radius": 1.0, "elongation": 3.0}),
    ("torus", {"R": 1.0, "r": 0.2}),
    ("torus", {"R": 1.0, "r": 0.8}),
    ("annulus", {"R": 1.0, "r": 0.2}),
    ("annulus", {"R": 1.0, "r": 0.8}),
    ("pyramid", {"apex": [0, 0, 1.5], "base": [[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]]}),
    ("ellipsoid", {"equatorial_radius": 1.0, "polar_radius": 1.5}),
    ("ellipsoid", {"equatorial_radius": 1.0, "polar_radius": 3.0}),
    ("mobius_strip", {"radius": 1.0, "half_width": 0.2}),
    ("mobius_strip", {"radius": 1.0, "half_width": 0.8}),
    ("cylinder", {"radius": 1.0, "height": 1.0}),
    ("cylinder", {"radius": 1.0, "height": 4.0}),
    ("figure_eight", {"scale": 1.0}),
    ("punctured_sphere", {"radius": 1.0, "alpha": np.pi / 6}),
    ("punctured_sphere", {"radius": 1.0, "alpha": np.pi / 2}),
    ("cube_surface", {"side_length": 1.0}),
    ("pyramid_surface", {"apex": [0, 0, 1.5], "base": [[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]]}),
    ("cylinder_surface", {"radius": 1.0, "height": 1.0}),
    ("cylinder_surface", {"radius": 1.0, "height": 4.0}),
    ("square_outline", {"side_length": 1.0}),
    ("open_tube", {"radius": 1.0, "height": 1.0}),
    ("open_tube", {"radius": 1.0, "height": 4.0}),
    ("solid_torus", {"R": 1.0, "r": 0.2}),
    ("solid_torus", {"R": 1.0, "r": 0.8}),
    ("disk_two_holes", {"r": 1.0, "r1": 0.2, "r2": 0.6}),
    ("disk_two_holes", {"r": 1.0, "r1": 0.4, "r2": 0.4}),
    ("punctured_torus", {"R": 1.0, "r": 0.5, "alpha": np.pi / 2, "phi0": 0}),
    ("elliptical_torus", {"R": 3.0, "a": 0.4, "b": 2.0}),
    ("square_torus", {"L": 2.0, "l": 1.8, "h": 0.5}),
    ("sphere_two_loops", {"R": 2.0, "r1": 1.8, "r2": 0.5}),
]


def plot_image(ax, img, grid, vmax, title):
    b_edges, p_edges, _, _ = grid
    single_column = b_edges is None
    if single_column:
        b_edges = np.array([-0.5, 0.5])  # placeholder, birth carries no information

    mesh = ax.pcolormesh(b_edges, p_edges, img, vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_ylabel("persistence")
    if single_column:
        ax.set_xticks([])
    else:
        ax.set_xlabel("birth")
    ax.figure.colorbar(mesh, ax=ax)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_points", type=int, default=500)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--plots_dir", type=Path, default=Path("shape_plots/furlan"))
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    plots_dir = args.plots_dir
    plots_dir.mkdir(parents=True, exist_ok=True)

    # sample all shapes and compute PDs
    results = []

    for name, params in SHAPES:
        scalars = [f"{k}={v:.3g}" for k, v in params.items() if np.isscalar(v)]
        label = "_".join([name, *scalars])
        print(label)

        points = sample_shape(name, args.n_points, params, rng, args.noise)
        rips_dgms = ripser(points, maxdim=2, n_perm=max(len(points), 500))["dgms"]

        alpha_complex = AlphaComplex(points=points)
        st = alpha_complex.create_simplex_tree()
        st.compute_persistence()
        alpha_dgms = [np.sqrt(np.maximum(st.persistence_intervals_in_dimension(d), 0)) for d in range(3)]

        dgms = {"Rips": rips_dgms, "Alpha": alpha_dgms}
        results.append((label, points, dgms))

    # Fit one common grid per filtration, then compute all images.
    # The inputs are already diagrams, so the `diagrams` function is the identity.
    extractors, images, vmax = {}, {}, {}
    for kind in ("Rips", "Alpha"):
        all_dgms = [dgms[kind] for _, _, dgms in results]
        extractors[kind] = PersistenceImages(lambda d: d).fit(all_dgms)
        images[kind] = [extractors[kind].images(d) for d in all_dgms]
        # Shared color scale per dimension, so shapes are comparable
        vmax[kind] = [max(imgs[d].max() for imgs in images[kind]) or 1.0 for d in range(3)]

    for i, (label, points, dgms) in enumerate(results):
        fig = plt.figure(figsize=(15, 14))

        # Row 1: point cloud and diagrams
        extent = np.ptp(points, axis=0)
        ax = fig.add_subplot(3, 3, 1, projection="3d")
        ax.scatter(*points.T, s=2)
        ax.set_box_aspect(extent + 1e-9)
        for axis, size in zip([ax.xaxis, ax.yaxis, ax.zaxis], extent):
            if size < 0.1 * extent.max():
                axis.set_ticks([])  # degenerate dimension
        ax.set_title(label)

        for col, kind in enumerate(("Rips", "Alpha"), start=2):
            ax = fig.add_subplot(3, 3, col)
            plot_diagrams(dgms[kind], ax=ax, title=f"Persistence Diagram ({kind})")

        # Rows 2 and 3: persistence images for H0, H1, H2
        for row, kind in enumerate(("Rips", "Alpha"), start=1):
            for d in range(3):
                ax = fig.add_subplot(3, 3, 3 * row + d + 1)
                plot_image(ax, images[kind][i][d], extractors[kind].grids[d], vmax[kind][d], f"{kind} image H{d}")

        fig.tight_layout()
        fig.savefig(args.plots_dir / f"{label}.png", dpi=150)
        plt.close(fig)
