"""single_scale.py: Betti numbers of the 5 provided clouds, read from the Rips complex at one scale.

provided_dataset.py counts all long bars. Here we look at the whole complex Rips(Q, r) for every r and report the
first range of scales, longer than MIN_LENGTH, on which it is connected and its Betti numbers with Z2 and Z3 do not change.

Run:     python src/single_scale.py
Output:  stress_results/single_scale.csv
"""

import csv

import numpy as np
from ripser import ripser

from betti import normalize
from provided_dataset import OUT, SURFACES
from q5_analysis import load_clouds

MIN_LENGTH = 0.1


def betti_at(diagrams, r):
    return tuple(int(((d[:, 0] <= r) & (d[:, 1] > r)).sum()) for d in diagrams)


def stable_ranges(points):
    """List of (start, end, Betti numbers with Z2, Betti numbers with Z3), in order of scale."""
    dgms = {p: ripser(normalize(points), maxdim=2, n_perm=500, thresh=1.0, coeff=p)["dgms"] for p in (2, 3)}
    scales = np.unique(np.concatenate([d.ravel() for p in dgms for d in dgms[p]] + [[1.0]]))
    scales = scales[scales <= 1]
    ranges = []
    for start, end in zip(scales, scales[1:]):
        now = [betti_at(dgms[p], (start + end) / 2) for p in (2, 3)]
        if ranges and ranges[-1][2:] == now:
            ranges[-1][1] = end
        else:
            ranges.append([start, end, *now])
    return ranges


if __name__ == "__main__":
    with open(OUT / "single_scale.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cloud", "from r", "to r", "Betti Z2", "Betti Z3", "surface"])
        for name, points in load_clouds(OUT.parent / "examples.jld2").items():
            start, end, z2, z3 = next(s for s in stable_ranges(points) if s[2][0] == 1 and s[1] - s[0] > MIN_LENGTH)
            row = [name, round(float(start), 3), round(float(end), 3), z2, z3, SURFACES.get((z2, z3), "not recognised")]
            w.writerow(row)
            print(*row, sep="   ", flush=True)
