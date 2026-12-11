from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ripser import ripser

from sampler import sample_shape

N = 2500
OUT = Path("shape_plots")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def betti_numbers(points, rng, n_sub=500):
    """Estimate b0, b1, b2 by counting long-lived bars in the persistence diagram."""
    sub = points[rng.choice(len(points), n_sub, replace=False)]
    dgms = ripser(sub, maxdim=2)["dgms"]

    b = []
    for dg in dgms:
        lifetimes = np.sort(dg[:, 1] - dg[:, 0])
        if len(lifetimes) == 0:
            b.append(0)
            continue
        if len(lifetimes) == 1:
            b.append(1)
            continue

        idx_max_diff = np.argmax(lifetimes[1:] - lifetimes[:-1]) + 1
        if lifetimes[idx_max_diff] / lifetimes[idx_max_diff - 1] > 3:
            b.append(len(lifetimes) - idx_max_diff)
        else:
            b.append(0)
    return b


shapes = {
    "line": {"length": 2.0},
    "circle": {"radius": 1.5},
    "disk": {"radius": 1.5},
    "ball": {"radius": 1.5},
    "sphere": {"radius": 1.5},
    "cube": {"side_length": 3.0},
    "potato": {"radius": 1.5, "elongation": 2.0},
    "torus": {"R": 2.0, "r": 0.5},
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
    b0, b1, b2 = betti_numbers(p, rng)

    extent = np.ptp(p, axis=0)
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*p.T, s=2)
    ax.set_box_aspect(extent + 1e-9)
    for axis, size in zip("xyz", extent):
        if size < 1e-9:  # zero-sized axis: drop its ticks and tick labels
            getattr(ax, f"set_{axis}ticks")([])
    ax.set_title(f"{name}\nb0={b0}, b1={b1}, b2={b2}")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
