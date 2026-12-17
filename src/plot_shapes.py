from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from persim import plot_diagrams
from ripser import ripser

from sampler import sample_shape

N = 2500
NOISE_STD = 0.01
OUT = Path("shape_plots")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


shapes = {
    "line": {"length": 1.0},
    "circle": {"radius": 1.0},
    "disk": {"radius": 1.0},
    "ball": {"radius": 1.0},
    "sphere": {"radius": 1.0},
    "cube": {"side_length": 1.0},
    # "potato": {"radius": 1.0, "elongation": 1.5},
    "potato": {"radius": 1.0, "elongation": 3.0},
    # "torus": {"R": 1.0, "r": 0.2},
    "torus": {"R": 1.0, "r": 0.8},
    # "annulus": {"R": 1.0, "r": 0.2},
    "annulus": {"R": 1.0, "r": 0.8},
    "pyramid": {"apex": [0, 0, 1.5], "base": [[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]]},
    # "ellipsoid": {"equatorial_radius": 1.0, "polar_radius": 1.5},
    "ellipsoid": {"equatorial_radius": 1.0, "polar_radius": 3.0},
    # "mobius_strip": {"radius": 1.0, "half_width": 0.2},
    "mobius_strip": {"radius": 1.0, "half_width": 0.8},
    # "cylinder": {"radius": 1.0, "height": 1.0},
    "cylinder": {"radius": 1.0, "height": 4.0},
    "figure_eight": {"scale": 1.0},
    # "hollow_sphere": {"radius": 1.0, "alpha": np.pi / 6},
    "hollow_sphere": {"radius": 1.0, "alpha": np.pi / 2},
}

for name, params in shapes.items():
    print(name)
    p = sample_shape(name, N, params, rng, NOISE_STD)
    dgms = ripser(p, maxdim=2, n_perm=500)["dgms"]

    extent = np.ptp(p, axis=0)
    max_extent = extent.max()
    fig = plt.figure(figsize=(10, 5))

    # Left subplot: 3D point cloud
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(*p.T, s=2)
    ax1.set_box_aspect(extent + 1e-9)
    for axis, size in zip([ax1.xaxis, ax1.yaxis, ax1.zaxis], extent):
        if size < 0.1 * max_extent:
            axis.set_ticks([])  # Degenerate dimension
    ax1.set_title(name)

    # Right subplot: Persistence diagram
    ax2 = fig.add_subplot(1, 2, 2)
    plot_diagrams(dgms, ax=ax2, title="Persistence Diagram")

    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
