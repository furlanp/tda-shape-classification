from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plot_style as ps
from sampler import BETTI_NUMBERS, SAMPLERS, sample_shape

# Fixed illustration parameters, chosen from the ranges in make_datasets.py.
# Matched solid/surface pairs share the same parameters and camera.
PYRAMID = {"apex": [0, 0, 1.65], "base": [[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [-0.5, -np.sqrt(3) / 2, 0]]}
CYLINDER = {"radius": 1.0, "height": 2.5}
UNIT = {"radius": 1.0}
BOX = {"side_length": 1.0}
TORUS = {"R": 1.0, "r": 0.36}
# Order matches the reference. Each entry is (figure label, parameters, elevation, azimuth).
# All sampler outputs are in R^3. An elevation of 90 gives the planar xy view.
SHAPES = {
    "line": ("Line", {"length": 1.0}, 90, -90),
    "disk": ("Disk", UNIT, 90, -90),
    "ball": ("Ball", UNIT, 18, 24),
    "cube": ("Cube", BOX, 20, 28),
    "solid_ellipsoid": ("Solid ellipsoid", {"radius": 1.0, "elongation": 1.86}, 14, 24),
    "pyramid": ("Pyramid", PYRAMID, 14, 14),
    "cylinder": ("Cylinder", CYLINDER, 18, 24),
    "punctured_sphere": ("Punctured sphere", {"radius": 1.0, "alpha": 1.12}, 21, 24),
    "circle": ("Circle", UNIT, 90, -90),
    "annulus": ("Annulus", {"R": 1.0, "r": 0.52}, 90, -90),
    "mobius_strip": ("Möbius strip", {"radius": 1.0, "half_width": 0.46}, 32, -40),
    "square_outline": ("Square outline", BOX, 90, -90),
    "open_tube": ("Open tube", CYLINDER, 28, 24),
    "solid_torus": ("Solid torus", TORUS, 39, 24),
    "figure_eight": ("Figure eight", {"scale": 1.0}, 90, -90),
    "disk_two_holes": ("Disk, two holes", {"r": 1.0, "r1": 0.295, "r2": 0.295}, 90, -90),
    "punctured_torus": ("Punctured torus", {"R": 1.0, "r": 0.45, "alpha": 1.12, "phi0": 1.05}, 50, -23),
    "sphere": ("Sphere", UNIT, 18, 24),
    "ellipsoid": ("Ellipsoid", {"equatorial_radius": 1.0, "polar_radius": 1.86}, 14, 24),
    "cube_surface": ("Cube surface", BOX, 20, 28),
    "pyramid_surface": ("Pyramid surface", PYRAMID, 14, 14),
    "cylinder_surface": ("Cylinder surface", CYLINDER, 18, 24),
    "torus": ("Torus", TORUS, 39, 24),
    "elliptical_torus": ("Elliptical torus", {"R": 1.0, "a": 0.45, "b": 0.29}, 39, 24),
    "square_torus": ("Square torus", {"L": 1.0, "l": 0.46, "h": 0.27}, 38, 22),
    "sphere_two_loops": ("Sphere, two loops", {"R": 1.0, "r1": 0.67, "r2": 0.67}, 38, -90),
}


def sample_examples(n_points, seed):
    """One reproducible noiseless point cloud per class, with an independent RNG."""
    clouds = {}
    seeds = np.random.SeedSequence(seed).spawn(len(SHAPES))
    for (name, (_, params, _, _)), child in zip(SHAPES.items(), seeds):
        if name not in SAMPLERS or name not in BETTI_NUMBERS:
            raise KeyError(f"Missing sampler or Betti triple for {name}")
        x = sample_shape(name, n_points, params, np.random.default_rng(child))
        if x.shape != (n_points, 3) or not np.isfinite(x).all():
            raise ValueError(f"Invalid point cloud for {name}")
        clouds[name] = x
    return clouds


def draw_cloud(fig, x, name, center, top, size, height):
    """Place a square panel. The layout uses a width of 442 design units."""
    _, _, elev, azim = SHAPES[name]
    ax = fig.add_axes([(center - size / 2) / 442, 1 - (top + size) / height, size / 442, size / height])
    # Compute display limits in the same orthographic view as ps.point_cloud.
    # This translation and isotropic scaling affect the drawing only.
    e, a = np.radians([elev, azim])
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    basis = np.stack([right, np.cross(view, right), view], axis=1)
    xyz = x @ basis
    offset = (xyz.max(axis=0) + xyz.min(axis=0)) / 2
    xyz -= offset
    extent = np.max(np.abs(xyz[:, :2]))
    pt = (xyz @ basis.T) / extent
    ps.point_cloud(ax, pt, limit=1.04, elev=elev, azim=azim)
    # Smaller markers than the large ball-removal panels. Retain vector text.
    scatter = ax.collections[0]
    planar = elev == 90
    curve = name in ("line", "circle", "square_outline", "figure_eight")
    marker = 0.63 if curve else np.clip(0.55 * (size / 50) ** 2 * (1600 / len(x)) ** 0.62, 0.18, 1.35)
    scatter.set_sizes([marker])
    if planar:
        scatter.set_array(None)
        scatter.set_facecolor(ps.COLORS[0])
        scatter.set_alpha(0.88 if curve else 0.74)
    else:
        depth = np.abs(xyz[:, 2]).max() / extent
        scatter.set_clim(-1.6 * depth, 1.16 * depth)
        scatter.set_alpha(0.91)
    if name == "punctured_torus":
        mark_puncture(ax, x, SHAPES[name][1], basis, offset, extent, marker)
    return ax


def mark_puncture(ax, x, params, basis, offset, extent, marker):
    """Show the boundary of the parameter patch removed in sample_punctured_torus.

    The orange curve is an annotation. No points are added to or deleted from x.
    """
    R, r = params["R"], params["r"]
    alpha, phi0 = params["alpha"], params["phi0"]

    # Lighten back-facing points while preserving plot_style's depth order.
    normal = x.copy()
    normal[:, :2] -= R * x[:, :2] / np.linalg.norm(x[:, :2], axis=1, keepdims=True)
    view = basis[:, 2]
    order = np.argsort(x @ view)
    facing = (normal @ view)[order] > 0
    scatter = ax.collections[0]
    scatter.set_alpha(np.where(facing, 0.94, 0.22))
    scatter.set_sizes([1.32 * marker])

    # The sampler excludes theta**2 + (phi - phi0)**2 <= alpha**2
    # in wrapped angular coordinates. Project its boundary like the cloud.
    u = np.linspace(0, 2 * np.pi, 361)
    theta = alpha * np.cos(u)
    phi = phi0 + alpha * np.sin(u)
    rho = R + r * np.cos(phi)
    rim = np.column_stack((rho * np.cos(theta), rho * np.sin(theta), r * np.sin(phi)))
    projected = (rim @ basis - offset) / extent
    ax.plot(*projected[:, :2].T, color=ps.ACCENT, lw=0.5, zorder=3)


def text_at(fig, height, x, y, label, size, **kwargs):
    fig.text(x / 442, 1 - y / height, label, fontsize=size, ha="center", va="center", **kwargs)


def gallery(clouds):
    """Reference layout with 7 columns and a centered final row."""
    height = 305
    fig = plt.figure(figsize=ps.figsize(aspect=height / 442))
    for i, (name, x) in enumerate(clouds.items()):
        row, col = divmod(i, 7)
        w = (442 - 6) / 7
        center = 3 + w * (col + 0.5 + (row == 3))
        top = row * 77
        label, _, elev, _ = SHAPES[name]
        # The reference's 2D/3D tags distinguish planar and spatial drawings.
        tag = "2D" if elev == 90 else "3D"
        b = tuple(int(k) for k in BETTI_NUMBERS[name])
        text_at(fig, height, center, top + 6, label, 6.55 if len(label) > 14 else 7.1)
        text_at(fig, height, center, top + 15, f"{b}  ·  {tag}", 6.5, color=ps.MUTED)
        draw_cloud(fig, x, name, center, top + 20, 51, height)
    return fig


def grouped(clouds):
    """One heading per Betti triple. Keep the 26 panels at the same size."""
    height = 306
    fig = plt.figure(figsize=ps.figsize(aspect=height / 442))
    groups = {}
    for name in clouds:
        key = tuple(int(v) for v in BETTI_NUMBERS[name])
        groups.setdefault(key, []).append(name)

    def group(betti, top, x0, width, ncols):
        names = groups[betti]
        mid = x0 + width / 2
        text_at(fig, height, mid, top + 6, str(betti), 8.6, weight="bold")
        for left, right in [(x0 + 2, mid - 24), (mid + 24, x0 + width - 2)]:
            fig.add_artist(
                Line2D([left / 442, right / 442], [1 - (top + 6) / height] * 2, transform=fig.transFigure, lw=0.6, color=ps.RULE)
            )
        for i, name in enumerate(names):
            row, col = divmod(i, ncols)
            center = x0 + width * (col + 0.5) / ncols
            y = top + 13 + row * 65
            draw_cloud(fig, clouds[name], name, center, y, 49, height)
            label = SHAPES[name][0]
            text_at(fig, height, center, y + 54, label, 6.6 if len(label) > 14 else 7.1)

    group((1, 0, 0), 1, 1, 248, 4)
    group((1, 1, 0), 1, 255, 186, 3)
    group((1, 2, 0), 148, 1, 186, 3)
    group((1, 2, 1), 148, 193, 248, 4)
    group((1, 0, 1), 232, 24, 394, 5)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--points", type=int, default=1600, help="Points per cloud (default 1600)")
    parser.add_argument("--layout", choices=["gallery", "grouped", "both"], default="grouped")
    parser.add_argument("--out", type=Path, default=Path("shape_plots"))
    args = parser.parse_args()
    if args.points < 100:
        parser.error("Use at least 100 points to sample the sphere and two loops.")
    ps.use_style()
    clouds = sample_examples(args.points, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for layout, render in [("gallery", gallery), ("grouped", grouped)]:
        if args.layout not in ("both", layout):
            continue
        fig = render(clouds)
        path = args.out / f"synthetic_shapes_{layout}.pdf"
        fig.savefig(path, facecolor="white", metadata={"Title": "Synthetic point clouds"})
        print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
