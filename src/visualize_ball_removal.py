"""Ball and cube, with persistence diagrams, before and after removing the core."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps
from make_datasets import normalize
from persistence import DiagramCache
from sampler import sample_shape

CUT = 1.15  # points closer to the origin than this are removed
T = 0.40  # illustrative alpha radius
SEED = 0
N = 2500


def make_data():
    """Return [(name, points, diagrams)] in the order ball, ball cut, cube, cube cut."""
    rng = np.random.default_rng(SEED)
    clouds = [
        ("Ball", normalize(sample_shape("ball", N, {"radius": 1.0}, rng))),
        ("Cube", normalize(sample_shape("cube", N, {"side_length": 1.0}, rng))),
    ]
    cache = DiagramCache()
    rows = []
    for name, x in clouds:
        outside = x[np.linalg.norm(x, axis=1) >= CUT]
        for points in (x, outside):
            rows.append((name, points, cache(points)))
    return rows


def add_axes(fig, x, y, size):
    """Square axes, positioned on a 442 x 260 layout grid."""
    return fig.add_axes([x / 442, y / 260, size / 442, size / 260])


def plot(rows):
    # Common limits, so that all panels are comparable.
    max_death = max(d[np.isfinite(d[:, 1]), 1].max(initial=0.0) for _, _, diagrams in rows for d in diagrams)
    diagram_limit = max(1.2, np.ceil(10 * max_death) / 10)
    cloud_limit = 1.025 * max(np.linalg.norm(p, axis=1).max() for _, p, _ in rows)

    fig = plt.figure(figsize=ps.figsize(aspect=0.6))
    ps.column_header(fig, 0.25, "Before removal", width=0.47, y=0.965)
    ps.column_header(fig, 0.75, "After removal", width=0.47, y=0.965)

    for i, (name, points, diagrams) in enumerate(rows):
        row, col = divmod(i, 2)
        x0, y0 = col * 221, 154 - row * 108

        ax = add_axes(fig, x0 + 1, y0 - 5, 96)
        ps.point_cloud(ax, points, cloud_limit, cut_radius=CUT)
        ps.caption(ax, f"{name}  ·  {len(points):,} points")

        ax = add_axes(fig, x0 + 127, y0, 82)
        betti = ps.persistence_diagram(ax, diagrams, diagram_limit, T)
        print(name, len(points), "Betti numbers at", T, betti)

    ps.bottom_legend(
        fig,
        ps.homology_handles()
        + [
            ps.guide_handle(rf"Cut radius $r={CUT:g}$"),
            ps.region_handle(rf"Alive at $t={T:g}$"),
        ],
    )
    return fig


def main():
    ps.use_style()
    fig = plot(make_data())
    folder = Path("shape_plots")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "ball_removal.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
