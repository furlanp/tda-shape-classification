"""stress_plot.py: picture of some shapes with 1000 points. Blue = works, red = doesn't.
Each title also says how the same shape did with 500 points.

Run after stress_test.py:  python src/stress_plot.py  ->  stress_results/gallery.png
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from stress_test import CASES, OUT

SHOW = [("torus (tube r, R=1)", "r=0.15"), ("torus (tube r, R=1)", "r=0.4"), ("torus (tube r, R=1)", "r=0.8"),
        ("2 connected toruses (tube r)", "r=0.35"),
        ("sphere with a hole (angle)", "20 deg"), ("sphere with a hole (angle)", "90 deg"),
        ("2 spheres (gap)", "gap=0.2"), ("2 spheres (gap)", "gap=1.0"),
        ("polygon outline", "hexagon"), ("almost closed circle (letter C)", "10% missing"),
        ("open pipe (length h, radius 1)", "h=2.0"), ("cube made of wire", "12 edges"),
        ("disk with k holes", "k=4"), ("trefoil knot", ""), ("spiral", "3 turns"), ("empty box 1 x 1 x h", "h=0.1")]


def read(n):
    with open(OUT / f"results_{n}.csv", newline="") as f:
        return {(r["shape"], r["variant"]): r for r in csv.DictReader(f)}


results, results_500 = read(1000), read(500)
draw = {(family, variant): function for family, variant, function, _ in CASES}

fig = plt.figure(figsize=(15, 16))
for k, key in enumerate(SHOW, 1):
    p, r, r500 = draw[key](0, 1000), results[key], results_500[key]
    works = r["verdict"] == "WORKS"
    color = "tab:blue" if works else "tab:red"
    flat = np.ptp(p[:, 2]) == 0
    if flat:
        ax = fig.add_subplot(4, 4, k)
        ax.scatter(p[:, 0], p[:, 1], s=2, color=color)
        ax.set_aspect("equal", "datalim")
    else:
        ax = fig.add_subplot(4, 4, k, projection="3d")
        ax.scatter(*p.T, s=2, color=color)
        ax.set_aspect("equal")
    ax.set_axis_off()
    answer = "" if works else f", we got {r['wrong answers']}"
    name = r["shape"].split(" (")[0]
    ax.set_title(f"{name} {r['variant']}\n1000 points: {r['verdict']}, 500 points: {r500['verdict']}\n"
                 f"correct is {r['expected']}{answer}", color=color, fontsize=10)
    ax.text2D(0.5, 0, "3D", transform=ax.transAxes) if not flat else ax.text(0.5, -0.02, "2D", transform=ax.transAxes)
fig.tight_layout()
fig.savefig(OUT / "gallery.png", dpi=110)
