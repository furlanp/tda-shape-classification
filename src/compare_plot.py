
import csv

import matplotlib.pyplot as plt
import numpy as np

from stress_test import OUT, ROOT

PICTURES = ROOT / "shape_plots" / "cross_python"
PICTURES.mkdir(parents=True, exist_ok=True)

with open(OUT / "rips_vs_alpha.csv", newline="") as f:
    rows = list(csv.DictReader(f))

# percentage of correct answers for every kind of shape
kinds = {}
for r in rows:
    name = r["shape"].split(" (")[0].replace("different sizes", "sphere with a small handle")
    tests, rips, alpha = kinds.get(name, (0, 0, 0))
    kinds[name] = (tests + int(r["tests"]), rips + int(r["rips 1000 wrong"]), alpha + int(r["alpha 10000 wrong"]))
percent = [(name, 100 * (1 - rips / n), 100 * (1 - alpha / n)) for name, (n, rips, alpha) in kinds.items()]
both_perfect = [name for name, rips, alpha in percent if rips == alpha == 100]
shown = sorted([p for p in percent if p[0] not in both_perfect], key=lambda p: p[2] - p[1])

y = np.arange(len(shown))
fig, ax = plt.subplots(figsize=(10, 0.5 * len(shown) + 1.6))
for shift, k, color, label in ((0.19, 2, "#257de0", "alpha, 10000 points"), (-0.19, 1, "#f47230", "Rips, 1000 points")):
    values = [s[k] for s in shown]
    ax.barh(y + shift, values, height=0.34, color=color, label=label)
    for yy, v in zip(y + shift, values):
        ax.text(v + 1, yy, f"{v:.0f}%", va="center", fontsize=8, color="#666666")
ax.set_yticks(y, [s[0] for s in shown])
ax.set_xlim(0, 108)
ax.set_xlabel("correct answers (%)")
ax.set_title(f"Rips or alpha: which one finds the right Betti numbers?\n"
             f"({len(both_perfect)} more kinds of shapes are 100% correct with both. Knot and linked rings: alpha ran out of memory)", loc="left", fontsize=11)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(PICTURES / "rips_vs_alpha.png", dpi=130)
print("saved", PICTURES / "rips_vs_alpha.png")
print("both 100% correct:", ", ".join(both_perfect))
