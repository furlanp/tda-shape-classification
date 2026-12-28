
import csv

import matplotlib.pyplot as plt
import numpy as np

from ball_dictionary import remove_ball
from betti_alpha import betti_alpha
from sampler import sample_shape
from stress_test import OUT, ROOT

PICTURES = ROOT / "shape_plots" / "cross_python"
PICTURES.mkdir(parents=True, exist_ok=True)

SHOW = [                       # shape, 2D or 3D, parameters, ball sizes to show
    ("line", "2D", {"length": 1}, [0, 0.3, 0.6, 0.9]),
    ("disk", "2D", {"radius": 1}, [0, 0.3, 0.6, 0.9]),
    ("ball", "3D", {"radius": 1}, [0, 0.5, 0.8, 0.94]),
    ("cube", "3D", {"side_length": 1}, [0, 0.5, 0.75, 0.9]),
    ("pyramid", "3D", {"apex": [0, 0, 1.5], "base": [[1, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]]}, [0, 0.25, 0.45, 0.75]),
    ("cylinder", "3D", {"radius": 1, "height": 2.5}, [0, 0.5, 0.7, 0.9]),
    ("solid_ellipsoid", "3D", {"radius": 1, "elongation": 2}, [0, 0.4, 0.6, 0.8]),
]

fig = plt.figure(figsize=(12, 3 * len(SHOW)))
for row, (shape, dimension, params, sizes) in enumerate(SHOW):
    points = sample_shape(shape, 10000, params, np.random.default_rng(1))
    limit = np.abs(points - points.mean(axis=0)).max()
    for column, size in enumerate(sizes):
        rest = remove_ball(points, size)
        betti = betti_alpha(rest)[0]
        p = (rest - points.mean(axis=0))[:3000]            # draw fewer points, the calculation uses all
        place = (len(SHOW), 4, 4 * row + column + 1)
        if dimension == "2D":
            ax = fig.add_subplot(*place)
            ax.scatter(p[:, 0], p[:, 1], s=1.5, color="#257de0")
        else:
            ax = fig.add_subplot(*place, projection="3d")
            ax.scatter(*p.T, s=1.5, color="#257de0", clip_on=False)
            ax.set_zlim(-limit, limit)
            ax.set_box_aspect((1, 1, 1), zoom=1.1)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        if dimension == "2D":
            ax.set_aspect("equal")
        ax.set_axis_off()
        what = f"{shape} ({dimension})" if size == 0 else f"ball of size {size} removed"
        ax.set_title(f"{what}\n{betti}", fontsize=11)
fig.tight_layout()
fig.savefig(PICTURES / "ball_removal.png", dpi=100)
print("saved", PICTURES / "ball_removal.png")

with open(OUT / "compare_sizes.csv", newline="") as f:             # made by compare_sizes.py
    rows = [r for r in csv.DictReader(f) if r["task"] == "shape" and r["classifier"] == "rf"]
points = min(int(r["points"]) for r in rows)
wrong = {r["features"]: int(r["wrong"]) for r in rows if int(r["points"]) == points}
groups = {"stats": "statistics", "curves": "Betti curves", "silh": "silhouettes", "images": "persistence images"}
fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(groups))
for shift, end, color, label in ((-0.19, "", "#f47230", "full cloud only"), (0.19, " + ball", "#257de0", "with ball removal")):
    values = [wrong[g + end] for g in groups]
    ax.barh(y + shift, values, height=0.34, color=color, label=label)
    for yy, v in zip(y + shift, values):
        ax.text(v + 1, yy, str(v), va="center", color="#666666")
ax.set_yticks(y, groups.values())
ax.invert_yaxis()
ax.set_xlabel(f"wrong answers out of {rows[0]['test clouds']} test clouds ({points} points each)")
ax.set_title("Removing a ball helps features made from persistence diagrams", loc="left", fontsize=11)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout()
fig.savefig(PICTURES / "ball_features.png", dpi=130)
print("saved", PICTURES / "ball_features.png")
