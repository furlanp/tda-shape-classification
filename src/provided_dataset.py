"""provided_dataset.py: Betti numbers of the 5 point clouds that came with the project (step 5 of the brief).

Three of the clouds are in R^4. We use the Rips rule from betti.py, because the points are not evenly
spread and the alpha rule needs that (see report). Z2 cannot tell a torus from a Klein bottle, Z3 can.

Install: pip install h5py ripser
Run:     python src/provided_dataset.py "path/to/examples 2.jld2"
Output:  stress_results/provided_dataset.csv
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured
from ripser import ripser

from betti import count_bars, normalize

OUT = Path(__file__).resolve().parent.parent / "stress_results"

# (b0, b1, b2) with Z2 and with Z3  ->  closed surface with these Betti numbers
SURFACES = {
    ((1, 0, 1), (1, 0, 1)): "sphere",
    ((1, 2, 1), (1, 2, 1)): "torus",
    ((1, 2, 1), (1, 1, 0)): "Klein bottle",
    ((1, 1, 1), (1, 0, 0)): "projective plane",
}


def betti_with(points, p):
    """Betti numbers with Z_p coefficients: the same steps as betti() in betti.py."""
    r = ripser(normalize(points), maxdim=2, n_perm=500, thresh=1.0, coeff=p)
    return tuple(count_bars(r["dgms"], r["r_cover"]))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Give the path of the data file:  python src/provided_dataset.py "path/to/examples 2.jld2"')
    OUT.mkdir(exist_ok=True)
    with h5py.File(sys.argv[1], "r") as data, open(OUT / "provided_dataset.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cloud", "points", "dimension", "Betti Z2", "Betti Z3", "surface"])
        for name in sorted(k for k in data if k.startswith("cloud")):
            points = structured_to_unstructured(data[name][()])        # Julia tuples -> array (n, 3) or (n, 4)
            z2, z3 = betti_with(points, 2), betti_with(points, 3)
            row = [name, len(points), f"R^{points.shape[1]}", z2, z3, SURFACES.get((z2, z3), "not recognised")]
            w.writerow(row)
            print(*row, sep="   ", flush=True)
