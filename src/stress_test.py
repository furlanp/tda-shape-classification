"""stress_test.py: on which shapes does our Betti rule (betti.py) work, with 500 and with 1000 points?

The rule itself is NOT changed here, only tested.
  Part A: our own shapes from sampler.py, from thin to fat.
  Part B: new shapes. Surfaces come from trimesh, flat regions from shapely.
Every shape is sampled SEEDS times for every number of points in POINTS.

Install:  pip install trimesh manifold3d shapely networkx
Run:      python src/stress_test.py             (all sizes in POINTS)
          python src/stress_test.py 1000        (only 1000 points)
Output:   stress_results/results_500.csv, results_1000.csv
The picture gallery.png is made by stress_plot.py.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
import trimesh.creation as make
from shapely.geometry import Point, Polygon
from trimesh.path.polygons import sample as sample_polygon

from betti import K1, K2, betti
from sampler import sample_shape

POINTS = [500, 1000]      # <- change the number of points here
SEEDS = 5
OUT = Path("stress_results")
CASES = []      # each case: (family, variant, function (seed, n) -> n points, expected Betti numbers)


# ---------------------------------------------------------------- helpers
def ours(family, variant, expected, shape, noise=0.0, **params):
    """A shape from our sampler.py."""
    CASES.append((family, variant,
                  lambda s, n: sample_shape(shape, n, params, np.random.default_rng(s), noise), expected))


def surface(family, variant, expected, *meshes):
    """The surface of one or more trimesh meshes."""
    mesh = trimesh.util.concatenate(meshes)
    b0, b1, b2 = expected                       # safety check of OUR expected answer:
    assert b0 - b1 + b2 == mesh.euler_number, (family, variant, mesh.euler_number)
    CASES.append((family, variant,
                  lambda s, n: np.asarray(trimesh.sample.sample_surface(mesh, n, seed=s)[0]), expected))


def flat(family, variant, expected, polygon):
    """A filled flat region (z = 0)."""
    CASES.append((family, variant,
                  lambda s, n: np.c_[sample_polygon(polygon, n, seed=s)[:n], np.zeros(n)], expected))


def curves(family, variant, expected, *lines):
    """One or more curves, each given as a list of corner points (x, y, z)."""
    lines = [np.asarray(c, float) for c in lines]
    a = np.concatenate([c[:-1] for c in lines])           # start and end of every small piece
    b = np.concatenate([c[1:] for c in lines])
    length = np.linalg.norm(b - a, axis=1)

    def draw(seed, n):
        rng = np.random.default_rng(seed)
        i = rng.choice(len(a), n, p=length / length.sum())  # longer pieces get more points
        return a[i] + rng.random((n, 1)) * (b[i] - a[i])
    CASES.append((family, variant, draw, expected))


def circle(r=1.0, center=(0, 0, 0), part=1.0):
    """Points along a circle. part < 1 leaves a gap (the letter C)."""
    t = np.linspace(0, 2 * np.pi * part, 400)
    return np.c_[r * np.cos(t), r * np.sin(t), 0 * t] + center


def ngon(k, r=1.0):
    return circle(r)[np.linspace(0, 399, k + 1).round().astype(int)]


def moved(mesh, x=0, y=0, z=0):
    return mesh.copy().apply_translation([x, y, z])


def glue(*meshes):
    return trimesh.boolean.union(meshes)


# ---------------------------------------------------------------- part A: thin <-> fat
for r in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9, 0.95):
    ours("torus (tube r, R=1)", f"r={r}", [1, 2, 1], "torus", R=1.0, r=r)
for r in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9):
    ours("annulus (hole r, R=1)", f"r={r}", [1, 1, 0], "annulus", R=1.0, r=r)
for w in (0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95):
    ours("mobius strip (half width w, R=1)", f"w={w}", [1, 1, 0], "mobius_strip", radius=1.0, half_width=w)
for c in (1.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0):
    ours("ellipsoid surface (length c, width 1)", f"c={c}", [1, 0, 1], "ellipsoid", equatorial_radius=1.0, polar_radius=c)
for d in (5, 10, 20, 30, 40, 50, 60, 90, 120, 150):
    ours("sphere with a hole (angle)", f"{d} deg", [1, 0, 0], "hollow_sphere", radius=1.0, alpha=np.radians(d))
for h in (0.1, 1.0, 4.0, 15.0):
    ours("solid cylinder (height h, radius 1)", f"h={h}", [1, 0, 0], "cylinder", radius=1.0, height=h)
for e in (0.1, 1.5, 3.0, 10.0):
    ours("potato (stretch e)", f"e={e}", [1, 0, 0], "potato", radius=1.0, elongation=e)
for h in (0.3, 1.5, 6.0):
    ours("solid pyramid (height h)", f"h={h}", [1, 0, 0], "pyramid", apex=[0, 0, h],
         base=[[1, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]])
ours("line, disk, ball, cube", "line", [1, 0, 0], "line", length=1.0)
ours("line, disk, ball, cube", "disk", [1, 0, 0], "disk", radius=1.0)
ours("line, disk, ball, cube", "ball", [1, 0, 0], "ball", radius=1.0)
ours("line, disk, ball, cube", "cube", [1, 0, 0], "cube", side_length=1.0)
ours("figure eight", "", [1, 2, 0], "figure_eight", scale=1.0)

# noise
for s in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
    ours("noise: torus r=0.5", f"noise={s}", [1, 2, 1], "torus", noise=s, R=1.0, r=0.5)
    ours("noise: sphere", f"noise={s}", [1, 0, 1], "sphere", noise=s, radius=1.0)
    ours("noise: circle", f"noise={s}", [1, 1, 0], "circle", noise=s, radius=1.0)

# ---------------------------------------------------------------- part B: new shapes
ball = make.icosphere(subdivisions=4)

# connected toruses: each extra torus adds 2 loops
for r in (0.15, 0.25, 0.35, 0.45):
    t = make.torus(1.0, r)
    surface("2 connected toruses (tube r)", f"r={r}", [1, 4, 1], glue(t, moved(t, x=2 + r)))
t = make.torus(1.0, 0.35)
surface("3 connected toruses", "in a row", [1, 6, 1], glue(t, moved(t, x=2.35), moved(t, x=4.7)))
surface("3 connected toruses", "in a triangle", [1, 8, 1], glue(t, moved(t, x=2.35), moved(t, x=1.175, y=2.035)))
for g in (0.1, 0.3, 1.0):
    surface("2 separate toruses (gap)", f"gap={g}", [2, 4, 2], t, moved(t, x=2.7 + g))
small = make.torus(0.3, 0.1)
surface("different sizes", "big sphere with small handle", [1, 2, 1],
        glue(ball, moved(small.copy().apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])), x=1.1)))

# several pieces
for g in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
    surface("2 spheres (gap)", f"gap={g}", [2, 0, 2], ball, moved(ball, x=2 + g))
for r in (0.2, 0.4, 0.6, 0.8, 0.9):
    surface("sphere inside a sphere (inner r)", f"r={r}", [2, 0, 2], ball, ball.copy().apply_scale(r))
for k in (3, 5, 8, 9, 10, 12):
    curves("k separate circles", f"k={k}", [k, k, 0], *[circle(1, (4 * (i % 4), 4 * (i // 4), 0)) for i in range(k)])
curves("2 linked rings", "", [2, 2, 0], circle(), circle()[:, [0, 2, 1]] + [1, 0, 0])

# polygons and curves
for k, name in ((3, "triangle"), (4, "square"), (6, "hexagon")):
    curves("polygon outline", name, [1, 1, 0], ngon(k))
    flat("polygon filled", name, [1, 0, 0], Polygon(ngon(k)[:, :2]))
flat("polygon filled", "hexagon with a round hole", [1, 1, 0], Polygon(ngon(6)[:, :2]) - Point(0, 0).buffer(0.4))
for part in (0.80, 0.90, 0.95, 0.98):
    curves("almost closed circle (letter C)", f"{100 * (1 - part):.0f}% missing", [1, 0, 0], circle(part=part))
for w in (0.05, 0.1, 0.2, 0.5):
    curves("long thin rectangle (width w, length 2)", f"w={w}", [1, 1, 0], [(0, 0, 0), (2, 0, 0), (2, w, 0), (0, w, 0), (0, 0, 0)])
for k in (3, 5, 7):                                      # a rose curve: petals meet only in the centre
    a = np.linspace(0, np.pi, 1200)
    curves("flower: k petals meeting in one point", f"k={k}", [1, k, 0],
           np.c_[np.cos(k * a) * np.cos(a), np.cos(k * a) * np.sin(a), 0 * a])
u = np.linspace(0, 2 * np.pi, 600)
curves("trefoil knot", "", [1, 1, 0], np.c_[np.sin(u) + 2 * np.sin(2 * u), np.cos(u) - 2 * np.cos(2 * u), -np.sin(3 * u)])
for turns in (1.5, 3, 5):
    v = np.linspace(0.15, 1, 600)
    curves("spiral", f"{turns} turns", [1, 0, 0], np.c_[v * np.cos(2 * np.pi * turns * v), v * np.sin(2 * np.pi * turns * v), 0 * v])
corner = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
edges = [(p, q) for p in corner for q in corner if p < q and np.sum(np.abs(np.subtract(p, q))) == 1]
curves("cube made of wire", "12 edges", [1, 5, 0], *edges)

# flat disk with holes (cheese)
for k in (2, 4, 7):
    holes = [Point(0.6 * np.cos(a), 0.6 * np.sin(a)).buffer(0.2) for a in 2 * np.pi * np.arange(k) / k]
    disk = Point(0, 0).buffer(1.0)
    for h in holes:
        disk = disk - h
    flat("disk with k holes", f"k={k}", [1, k, 0], disk)

# closed surfaces with corners, and flat boxes
surface("closed surface", "tetrahedron", [1, 0, 1], trimesh.creation.cone(radius=1, height=1.4, sections=3))
surface("closed surface", "cone", [1, 0, 1], make.cone(radius=1, height=2))
surface("closed surface", "closed can", [1, 0, 1], make.cylinder(radius=1, height=2))
surface("closed surface", "hexagonal prism", [1, 0, 1], make.cylinder(radius=1, height=1, sections=6))
for h in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
    surface("empty box 1 x 1 x h", f"h={h}", [1, 0, 1], make.box((1, 1, h)))
for h in (0.5, 2.0, 5.0, 10.0):
    pipe = make.cylinder(radius=1, height=h, sections=64)
    pipe.update_faces(np.abs(pipe.face_normals[:, 2]) < 0.5)      # remove the two lids
    surface("open pipe (length h, radius 1)", f"h={h}", [1, 1, 0], pipe)


# ---------------------------------------------------------------- run everything
def lengths(dgm, r_cover, k):
    """The k-th longest bar (should be real) and the next one (should be noise), in units of r_cover."""
    p = np.sort((np.minimum(dgm[:, 1], 1.0) - dgm[:, 0]) / r_cover)[::-1]
    p = np.append(p, np.zeros(k + 1))
    return (round(p[k - 1], 2) if k else ""), round(p[k], 2)


def run(case, n):
    family, variant, draw, expected = case
    answers, bars1, bars2, seconds = [], [], [], 0
    for seed in range(SEEDS):
        points = draw(seed, n)
        start = time.perf_counter()
        b, dgms, r_cover = betti(points)
        seconds += time.perf_counter() - start          # time of the Betti calculation only
        answers.append(b)
        bars1.append(lengths(dgms[1], r_cover, expected[1]))
        bars2.append(lengths(dgms[2], r_cover, expected[2]))
    good = sum(b == expected for b in answers)
    verdict = "WORKS" if good == SEEDS else "FAILS" if good == 0 else "SOMETIMES"
    wrong = sorted({str(b) for b in answers if b != expected})
    weakest = lambda bars: min((r for r, _ in bars if r != ""), default="")
    return [family, variant, verdict, SEEDS - good, SEEDS, round(seconds / SEEDS, 2), expected, " ".join(wrong),
            weakest(bars1), max(n for _, n in bars1), weakest(bars2), max(n for _, n in bars2)]


HEADER = ["shape", "variant", "verdict", "wrong", "tests", "seconds per test", "expected", "wrong answers",
          f"shortest real H1 bar (needs > {K1})", f"longest noise H1 bar (needs < {K1})",
          f"shortest real H2 bar (needs > {K2})", f"longest noise H2 bar (needs < {K2})"]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for n in [int(a) for a in sys.argv[1:]] or POINTS:
        rows = []
        with open(OUT / f"results_{n}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for case in CASES:
                rows.append(r := run(case, n))
                w.writerow(r)
                f.flush()
                print(f"{n:5d} {r[2]:10s}{r[3]}/{SEEDS} wrong {r[5]:7.1f}s  {r[0]:40s}{r[1]:28s}{r[6]}  got: {r[7][:60]}", flush=True)
        tests = len(rows) * SEEDS
        wrong = sum(r[3] for r in rows)
        print(f"\n{n} points: {wrong} of {tests} answers wrong ({100 * wrong / tests:.0f}%), "
              f"{sum(r[5] for r in rows) * SEEDS / 60:.1f} minutes\n", flush=True)
