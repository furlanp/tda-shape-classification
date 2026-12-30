from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps
from features import PersistenceImages
from persistence import DiagramCache
from sampler import sample_shape


def plot_pipeline(pi, points, dim=1, fine=300):
    dg = pi.diagrams(points)[dim]
    dg = dg[np.isfinite(dg[:, 1])]
    b_edges, p_edges, sigma, p_max = pi.grids[dim]
    if b_edges is None:
        raise ValueError("All births coincide in this dimension; plot H1 or H2.")

    # Same transform and weight as in PersistenceImages.images
    b, p = pi.birth_persistence(dg).T
    weight = np.clip(p / p_max, 0, 1)

    # Persistence surface: weighted sum of 2D Gaussians on a fine grid
    x = np.linspace(b_edges[0], b_edges[-1], fine)
    y = np.linspace(p_edges[0], p_edges[-1], fine)
    X, Y = np.meshgrid(x, y)
    surface = np.zeros_like(X)
    for bi, pers, w in zip(b, p, weight):
        g = np.exp(-((X - bi) ** 2 + (Y - pers) ** 2) / (2 * sigma**2))
        surface += w * g / (2 * np.pi * sigma**2)

    image = pi.images(points)[dim]
    extent = [b_edges[0], b_edges[-1], p_edges[0], p_edges[-1]]

    ps.use_style()
    fig, ax = plt.subplots(1, 4, figsize=ps.figsize(0.28), constrained_layout=True)
    style = {"s": 7, "color": ps.COLORS[dim], "marker": ps.MARKERS[dim], "lw": 0}

    ax[0].scatter(dg[:, 0], dg[:, 1], **style)
    lo, hi = (dg.min(), dg.max()) if len(dg) else (0, 1)
    ps.diagonal(ax[0], lo, hi)
    ps.panel_title(ax[0], rf"$\mathbfit{{D}}_\mathbf{{{dim}}}\mathbf{{(}}\mathbfit{{X}}\mathbf{{)}}$")
    ax[0].set(xlabel="birth", ylabel="death")

    ax[1].scatter(b, p, **style)
    ps.panel_title(ax[1], "Birth-lifetime")
    ax[1].set(xlabel="birth", ylabel="lifetime")

    ax[2].imshow(surface, origin="lower", extent=extent, aspect="auto")
    ps.panel_title(ax[2], "Persistence surface")
    ax[2].set(xlabel="birth", ylabel="lifetime")

    ax[3].imshow(image, origin="lower", extent=extent, aspect="auto", interpolation="nearest")
    ps.panel_title(ax[3], "Persistence image")
    ax[3].set(xlabel="birth", ylabel="lifetime")

    for a in ax:
        a.set_box_aspect(1)
        a.set_xticks([])
        a.set_yticks([])
    for a in ax[2:]:  # closed frame around the images
        a.spines[["top", "right"]].set_visible(True)
    return fig


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    torus = sample_shape("torus", 500, {"R": 1.0, "r": 0.5}, rng)

    diagrams = DiagramCache()
    pi = PersistenceImages(diagrams).fit([torus])

    fig = plot_pipeline(pi, torus, dim=1)
    Path("shape_plots").mkdir(exist_ok=True)
    fig.savefig("shape_plots/persistence_images.pdf")
