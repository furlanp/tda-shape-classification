
import csv
import time
from multiprocessing import Pool

import numpy as np
import trimesh
import trimesh.creation as make
from scipy.spatial.transform import Rotation

from betti import betti
from betti_alpha import betti_alpha
from sampler import sample_shape
from stress_test import CASES as STRESS, OUT

N = 10000
SEEDS = 5
WORKERS = 2
FIRST_SEED = 300       # different random clouds than the ones used to choose the cutoffs
# With 10000 points alpha needs too much memory for these two (more than 6 GB), so it is not run.
TOO_BIG_FOR_ALPHA = {"2 linked rings", "trefoil knot"}


# ---------------------------------------------------------------- the shapes from our samplers
def ours(shape, **params):
    return lambda s, n: sample_shape(shape, n, params, np.random.default_rng(s))


def solid(mesh):
    """Points inside a closed trimesh mesh."""
    def draw(seed, n):
        parts = []
        while sum(map(len, parts)) < n:         # each round gives fewer than n points, so repeat
            parts.append(trimesh.sample.volume_mesh(mesh, n, seed=[seed, len(parts)]))
        return np.concatenate(parts)[:n]
    return draw


def bumpy_ball():
    """The Julia potato: a ball whose radius changes smoothly with the direction."""
    rng = np.random.default_rng(2)
    mesh = make.icosphere(subdivisions=3)
    directions = rng.normal(size=(4, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    frequency, phase = 1.5 + 1.5 * rng.random(4), 2 * np.pi * rng.random(4)
    bump = np.sin(frequency * (mesh.vertices @ directions.T) + phase).mean(axis=1)
    mesh.vertices *= 1 + 0.25 * bump[:, None]
    return mesh


PYTHON = {
    "line": (ours("line", length=2.0), [1, 0, 0]),
    "circle": (ours("circle", radius=1.5), [1, 1, 0]),
    "disk": (ours("disk", radius=1.5), [1, 0, 0]),
    "ball": (ours("ball", radius=1.5), [1, 0, 0]),
    "sphere": (ours("sphere", radius=1.5), [1, 0, 1]),
    "cube": (ours("cube", side_length=3.0), [1, 0, 0]),
    "solid_ellipsoid": (ours("solid_ellipsoid", radius=1.5, elongation=2.0), [1, 0, 0]),
    "torus": (ours("torus", R=3.0, r=1.5), [1, 2, 1]),
    "annulus": (ours("annulus", R=2.0, r=0.5), [1, 1, 0]),
    "pyramid": (ours("pyramid", apex=[1, 1, 2], base=[[0, 0, 0], [2, 0, 0], [1, 2, 0]]), [1, 0, 0]),
    "ellipsoid": (ours("ellipsoid", equatorial_radius=1.5, polar_radius=3.0), [1, 0, 1]),
    "mobius_strip": (ours("mobius_strip", radius=3, half_width=1), [1, 1, 0]),
    "cylinder": (ours("cylinder", radius=0.5, height=1), [1, 0, 0]),
    "figure_eight": (ours("figure_eight", scale=1), [1, 2, 0]),
    "punctured_sphere": (ours("punctured_sphere", radius=1, alpha=np.pi / 2), [1, 0, 0]),
}
ball = ours("ball", radius=1.0)
JULIA = {
    "segment": (ours("line", length=2.0), [1, 0, 0]),
    "disk": (ours("disk", radius=1.0), [1, 0, 0]),
    "sphere": (ours("sphere", radius=1.0), [1, 0, 1]),
    "ball": (ball, [1, 0, 0]),
    "cube_surface": (lambda s, n: np.asarray(trimesh.sample.sample_surface(make.box((2, 2, 2)), n, seed=s)[0]), [1, 0, 1]),
    "torus_surface": (ours("torus", R=1.0, r=0.35), [1, 2, 1]),
    "solid_torus": (solid(make.torus(1.0, 0.35)), [1, 1, 0]),
    "potato (bumpy)": (solid(bumpy_ball()), [1, 0, 0]),
    "pyramid (square)": (solid(make.cone(radius=np.sqrt(2), height=2, sections=4)), [1, 0, 0]),
    "ellipsoid (solid)": (lambda s, n: ball(s, n) * [1.0, 0.7, 0.45], [1, 0, 0]),
}


def turned(draw):
    """The same cloud, randomly rotated and moved."""
    return lambda s, n: Rotation.random(random_state=s).apply(draw(s, n)) + np.random.default_rng(s).uniform(-5, 5, 3)


CASES = list(STRESS)
for title, shapes in (("Python sampler", PYTHON), ("Julia sampler", JULIA)):
    CASES += [(title, name, draw, expected) for name, (draw, expected) in shapes.items()]
    CASES += [(title + ", rotated and moved", name, turned(draw), expected) for name, (draw, expected) in shapes.items()]


# ---------------------------------------------------------------- run both methods
def test(method, clouds, expected):
    """Returns (number of wrong answers, seconds per cloud, the wrong answers)."""
    start = time.perf_counter()
    answers = [method(p)[0] for p in clouds]
    seconds = (time.perf_counter() - start) / len(clouds)
    wrong = [str(b) for b in answers if b != expected]
    return len(wrong), round(seconds, 2), " ".join(sorted(set(wrong)))


def run(i):
    family, variant, draw, expected = CASES[i]
    small = [draw(FIRST_SEED + s, 1000) for s in range(SEEDS)]
    clouds = [draw(FIRST_SEED + s, N) for s in range(SEEDS)]
    rips_small, rips = test(betti, small, expected), test(betti, clouds, expected)
    alpha = (SEEDS, "", "out of memory") if family in TOO_BIG_FOR_ALPHA else test(betti_alpha, clouds, expected)
    return make_row(family, variant, expected, rips_small, rips, alpha)


def make_row(family, variant, expected, rips_small, rips, alpha):
    best_rips = min(rips_small[0], rips[0])         # compare alpha with the better Rips setting
    better = "same" if alpha[0] == best_rips else "alpha" if alpha[0] < best_rips else "rips"
    return [family, variant, expected, SEEDS, rips_small[0], rips[0], alpha[0], better,
            rips_small[1], rips[1], alpha[1], rips_small[2], rips[2], alpha[2]]


HEADER = ["shape", "variant", "expected", "tests", "rips 1000 wrong", "rips 10000 wrong", "alpha 10000 wrong", "better",
          "rips 1000 seconds", "rips 10000 seconds", "alpha 10000 seconds",
          "rips 1000 wrong answers", "rips 10000 wrong answers", "alpha 10000 wrong answers"]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "rips_vs_alpha.csv", "w", newline="") as f, Pool(WORKERS) as pool:
        w = csv.writer(f)
        w.writerow(HEADER)
        rows = []
        for r in pool.imap(run, range(len(CASES))):
            rows.append(r)
            w.writerow(r)
            f.flush()
            print(f"wrong of {SEEDS}:  rips 1000: {r[4]}  rips 10000: {r[5]}  alpha: {r[6]}   {r[0]:42s}{r[1]:28s}{r[2]}", flush=True)
    for name, k in (("rips 1000", 4), ("rips 10000", 5), ("alpha 10000", 6)):
        print(f"{name}: {sum(r[k] for r in rows)} of {len(rows) * SEEDS} answers wrong, "
              f"{sum(r[k] == 0 for r in rows)} of {len(rows)} shapes always right")
