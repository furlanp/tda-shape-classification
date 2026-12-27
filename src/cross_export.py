"""cross_export.py: save furlans 15 shapes as CSV files for the Julia pipeline.

Run from the repo root:  python src/cross_export.py
Writes data/python/<shape>.csv, one point per line: x,y,z
"""
from pathlib import Path

import numpy as np

from sampler import sample_shape

N = 1000                      # same number of points as the Julia demo
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "python"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# Same shapes and parameters as in plot_shapes.py
SHAPES = {
    "line": {"length": 2.0},
    "circle": {"radius": 1.5},
    "disk": {"radius": 1.5},
    "ball": {"radius": 1.5},
    "sphere": {"radius": 1.5},
    "cube": {"side_length": 3.0},
    "solid_ellipsoid": {"radius": 1.5, "elongation": 2.0},
    "torus": {"R": 3.0, "r": 1.5},
    "annulus": {"R": 2.0, "r": 0.5},
    "pyramid": {"apex": [1, 1, 2], "base": [[0, 0, 0], [2, 0, 0], [1, 2, 0]]},
    "ellipsoid": {"equatorial_radius": 1.5, "polar_radius": 3.0},
    "mobius_strip": {"radius": 3, "half_width": 1},
    "cylinder": {"radius": 0.5, "height": 1},
    "figure_eight": {"scale": 1},
    "punctured_sphere": {"radius": 1, "alpha": np.pi / 2},
}

for name, params in SHAPES.items():
    points = sample_shape(name, N, params, rng)
    np.savetxt(OUT / f"{name}.csv", points, delimiter=",")
    print(f"saved {name}.csv")
