from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from persim import plot_diagrams
from ripser import ripser

from sampler import sample_shape

N = 2500
OUT = Path("shape_plots")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


shapes = {
    "line": {"length": 2.0},
    "circle": {"radius": 1.5},
    "disk": {"radius": 1.5},
    "ball": {"radius": 1.5},
    "sphere": {"radius": 1.5},
    "cube": {"side_length": 3.0},
    "potato": {"radius": 1.5, "elongation": 2.0},
    "torus": {"R": 3.0, "r": 1.5},
    "annulus": {"R": 2.0, "r": 0.5},
    "pyramid": {"apex": [1, 1, 2], "base": [[0, 0, 0], [2, 0, 0], [1, 2, 0]]},
    "ellipsoid": {"equatorial_radius": 1.5, "polar_radius": 3.0},
    "mobius_strip": {"radius": 3, "half_width": 1},
    "cylinder": {"radius": 0.5, "height": 1},
    "figure_eight": {"scale": 1},
    "hollow_sphere": {"radius": 1, "alpha": np.pi / 2},
}

for name, params in shapes.items():
    print(name)
    p = sample_shape(name, N, params, rng)
    dgms = ripser(p, maxdim=2, n_perm=500)["dgms"]

    extent = np.ptp(p, axis=0)
    fig = plt.figure(figsize=(10, 5))

    # Left subplot: 3D point cloud
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(*p.T, s=2)
    ax1.set_box_aspect(extent + 1e-9)
    for axis, size in zip("xyz", extent):
        if size < 1e-9:  # zero-sized axis: drop its ticks and tick labels
            getattr(ax1, f"set_{axis}ticks")([])
    ax1.set_title(f"{name}")

    # Right subplot: Persistence diagram
    ax2 = fig.add_subplot(1, 2, 2)
    plot_diagrams(dgms, ax=ax2, title="Persistence Diagram")

    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
