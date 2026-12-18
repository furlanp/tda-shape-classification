"""cross_test.py: my Julia point clouds through furl Python pipeline.

Run from the repo root, AFTER  julia --project=. src/cross_test.jl :
    python src/cross_test.py
Reads data/julia/*.csv, prints Betti numbers with his rule and with the combined rule
(betti.py), saves pictures to shape_plots/cross_python/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from persim import plot_diagrams
from ripser import ripser

from betti import betti as betti_combined

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "julia"
OUT = ROOT / "shape_plots" / "cross_python"
OUT.mkdir(parents=True, exist_ok=True)


# Copied unchanged from plot_shapes.py (it can't be imported: importing that file
# would run its whole loop). Keep the two copies the same.
def betti_numbers(points, rng, n_sub=500, scale_factor=2.5):
    """Estimate b0, b1, b2 by counting long-lived bars in the persistence diagram."""
    dgms = ripser(points, maxdim=2, n_perm=n_sub)["dgms"]

    # Estimate typical point spacing from finite H0 bars
    h0_lifetimes = dgms[0][:, 1] - dgms[0][:, 0]
    h0_finite = h0_lifetimes[np.isfinite(h0_lifetimes)]
    noise_level = np.median(h0_finite) * scale_factor

    # Compute b0: count infinite bars + finite bars way larger than point spacing
    n_inf = np.sum(~np.isfinite(h0_lifetimes))
    b0 = int(n_inf + np.sum(h0_finite > noise_level))

    # Compute b1, b2: require bars to exceed the noise level and large gaps
    b = [b0]
    for dg in dgms[1:]:
        lifetimes = np.sort(dg[:, 1] - dg[:, 0])
        # Keep only bars that exceed the noise level
        cands = lifetimes[lifetimes > noise_level]

        if len(cands) <= 1:
            b.append(len(cands))
            continue

        # Optional: if multiple significant bars exist, check if there is a large gap
        diffs = cands[1:] - cands[:-1]
        idx_max = np.argmax(diffs) + 1

        if cands[idx_max] / cands[idx_max - 1] > 3:
            b.append(len(cands) - idx_max)
        else:
            b.append(len(cands))

    return b, dgms


# Correct Betti numbers of my shapes (names as written by cross_test.jl)
EXPECTED = {
    "segment": [1, 0, 0], "disk": [1, 0, 0], "sphere": [1, 0, 1], "ball": [1, 0, 0],
    "cube_surface": [1, 0, 1], "torus_surface": [1, 2, 1], "solid_torus": [1, 1, 0],
    "potato": [1, 0, 0], "pyramid": [1, 0, 0], "ellipsoid": [1, 0, 0],
}

if not IN.is_dir():
    raise SystemExit("No folder data/julia. Run  julia --project=. src/cross_test.jl  first.")

rng = np.random.default_rng(0)
files = sorted(IN.glob("*.csv"))
n_ok = 0
print("My clouds through furls pipeline: his rule vs the combined rule (betti.py)")
for path in files:
    name = path.stem
    p = np.loadtxt(path, delimiter=",")
    b_his, dgms = betti_numbers(p, rng)
    b_his = [int(x) for x in b_his]
    b, _, _ = betti_combined(p)
    expected = EXPECTED.get(name)
    n_ok += b == expected
    print(f"   {name:15s}his {str(b_his):14s}combined {str(b):12s}expected {expected}"
          f"   {'OK' if b == expected else 'WRONG'}", flush=True)

    # Same picture layout as plot_shapes.py: 3D cloud + persistence diagram
    extent = np.ptp(p, axis=0)
    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(*p.T, s=2)
    ax1.set_box_aspect(extent + 1e-9)
    ax1.set_title(f"{name} (My cloud)\nfurl rule {b_his}, combined {b}")
    ax2 = fig.add_subplot(1, 2, 2)
    plot_diagrams(dgms, ax=ax2, title="Persistence Diagram")
    fig.tight_layout()
    fig.savefig(OUT / f"My_{name}.png", dpi=150)
    plt.close(fig)

print(f"   combined rule: {n_ok} of {len(files)} correct. Pictures in shape_plots/cross_python/")
