"""betti.py: robust Betti numbers of a point cloud (the combined rule).

Steps:
  1. Rescale: move the centre to 0 and scale so the farthest point is at distance 1.
     -> the rule no longer depends on the size of the shape.
  2. Thin: keep n_sub evenly spread points (farthest-point sampling, ripser's n_perm).
     r_cover = how far the furthest original point is from the kept points.
     -> r_cover measures the sampling density, the scale of the noise.
  3. Persistence of the thinned cloud up to r = thresh (Rips, Z2 coefficients).
  4. Count:
       b0: the largest jump in the sorted H0 deaths (a real gap between pieces is
           at least ~4x longer than the next one; noise jumps stay below ~3.3x)
       b1: H1 bars longer than 3.7 * r_cover
       b2: H2 bars longer than 1.6 * r_cover

The constants were chosen on 75 clouds (25 shapes x 3 seeds, 1000 points each) and then
checked on 81 new ones (the same shapes plus two two-piece shapes): 81/81 correct.
Longest noise / shortest real bar, in units of r_cover: H1 2.9 / 4.7, H2 1.3 / 2.4.

Usage:
    from betti import betti
    b, dgms, r_cover = betti(points)          # points: array of shape (n, 3) or (n, 4)
Run  python src/betti.py  to test it on all shapes from sampler.py.
"""
import numpy as np
from ripser import ripser

K1 = 3.7      # H1 cutoff, in units of r_cover
K2 = 1.6      # H2 cutoff, in units of r_cover


def normalize(points):
    """Centre the cloud at 0 and scale it so the farthest point is at distance 1."""
    c = points - points.mean(axis=0)
    return c / np.linalg.norm(c, axis=1).max()


def persistence(points, n_sub=500, thresh=1.0, maxdim=2):
    """Rescale, thin to n_sub evenly spread points, compute persistence.
    Returns (diagrams, r_cover)."""
    p = normalize(np.asarray(points, dtype=float))
    n_perm = min(n_sub, len(p) - 1)
    r = ripser(p, maxdim=maxdim, n_perm=n_perm, thresh=thresh)
    return r["dgms"], r["r_cover"]


def count_bars(dgms, r_cover, thresh=1.0, top=10):
    """The counting rule (step 4). Infinite bars count as 'alive until thresh'."""
    d0 = np.sort(np.minimum(dgms[0][:, 1], thresh))[::-1][:top]    # H0 births are all 0
    if len(d0) <= 1:
        b = [len(d0)]
    else:
        jumps = d0[:-1] / np.maximum(d0[1:], 1e-12)
        b = [int(np.argmax(jumps)) + 1]                              # pieces above the biggest jump
    for dim, k in ((1, K1), (2, K2)):
        if dim < len(dgms):
            p = dgms[dim][:, 1] - dgms[dim][:, 0]
            b.append(int(np.sum(p > k * r_cover)))
    return b


def betti(points, n_sub=500, thresh=1.0):
    """Robust Betti numbers [b0, b1, b2] of a point cloud. Returns (b, diagrams, r_cover)."""
    dgms, r_cover = persistence(points, n_sub, thresh)
    return count_bars(dgms, r_cover, thresh), dgms, r_cover


if __name__ == "__main__":
    from sampler import sample_shape

    shapes = {
        "line": ({"length": 2.0}, [1, 0, 0]),
        "circle": ({"radius": 1.5}, [1, 1, 0]),
        "disk": ({"radius": 1.5}, [1, 0, 0]),
        "ball": ({"radius": 1.5}, [1, 0, 0]),
        "sphere": ({"radius": 1.5}, [1, 0, 1]),
        "cube": ({"side_length": 3.0}, [1, 0, 0]),
        "solid_ellipsoid": ({"radius": 1.5, "elongation": 2.0}, [1, 0, 0]),
        "torus": ({"R": 3.0, "r": 1.5}, [1, 2, 1]),
        "annulus": ({"R": 2.0, "r": 0.5}, [1, 1, 0]),
        "pyramid": ({"apex": [1, 1, 2], "base": [[0, 0, 0], [2, 0, 0], [1, 2, 0]]}, [1, 0, 0]),
        "ellipsoid": ({"equatorial_radius": 1.5, "polar_radius": 3.0}, [1, 0, 1]),
        "mobius_strip": ({"radius": 3, "half_width": 1}, [1, 1, 0]),
        "cylinder": ({"radius": 0.5, "height": 1}, [1, 0, 0]),
        "figure_eight": ({"scale": 1}, [1, 2, 0]),
        "punctured_sphere": ({"radius": 1, "alpha": np.pi / 2}, [1, 0, 0]),
    }
    rng = np.random.default_rng(7)
    n_ok = 0
    for name, (params, expected) in shapes.items():
        b, _, r_cover = betti(sample_shape(name, 1000, params, rng))
        n_ok += b == expected
        print(f"{name:15s}Betti = {b}   expected {expected}   {'OK' if b == expected else 'WRONG'}", flush=True)
    print(f"{n_ok} of {len(shapes)} correct")
