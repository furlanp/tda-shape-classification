from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_style as ps

BLUE = ps.COLORS[0]


def plot_curves(dg, width=ps.TEXT_WIDTH, n_times=1000, normalize=False):
    """dg: (n, 2) array of H1 (birth, death) pairs."""
    dg = dg[np.isfinite(dg[:, 1])]
    d_max = dg[:, 1].max()
    d_star = d_max if normalize else 1.0
    dg = dg / d_star
    b, d = dg.T
    life = d - b
    top = np.argsort(life)[-2:]

    unit = " $/d_*$" if normalize else ""
    t = np.linspace(0, d_max / d_star, n_times)
    tents = np.maximum(0, np.minimum(t[:, None] - b, d - t[:, None]))  # (times, pairs)
    betti = ((b <= t[:, None]) & (t[:, None] < d)).sum(axis=1)

    ps.use_style()
    fig, ax = plt.subplots(1, 4, figsize=ps.figsize(0.33, width), constrained_layout=True)

    ps.diagonal(ax[0], 0, t[-1])
    rest = np.delete(dg, top, axis=0)
    ax[0].scatter(rest[:, 0], rest[:, 1], s=5, color=BLUE, alpha=0.53, lw=0)
    ax[0].scatter(b[top], d[top], s=20, color=ps.ACCENT, marker="D", edgecolors="white", lw=0.32, zorder=3, clip_on=False)
    ps.panel_title(ax[0], r"$\mathbfit{D}_\mathbf{1}\mathbf{(}\mathbfit{X}\mathbf{)}$")
    ax[0].set(xlabel="birth" + unit, ylabel="death" + unit)

    ax[1].plot(t, betti, color=BLUE, lw=1, drawstyle="steps-post")
    # stretch on which only the two longest-lived pairs are alive
    end = d[top].min()
    others = np.delete(d, top)
    start = max(b[top].max(), others[others < end].max(initial=0))
    if start < end:
        ax[1].plot([start, end], [2, 2], color=ps.ACCENT, lw=1.8)
        ax[1].annotate(
            r"$\beta_1 = 2$",
            xy=((start + end) / 2, 2),
            xytext=(0.78, 0.3),
            textcoords="axes fraction",
            ha="center",
            color=ps.ACCENT,
            arrowprops={"arrowstyle": "-", "color": ps.ACCENT, "lw": 0.6},
        )
    ps.panel_title(ax[1], r"Betti curve $\mathbfit{\beta}_\mathbf{1}$")
    ax[1].set(xlabel="$t$" + unit)

    for a, p in zip(ax[2:], (0, 2)):
        w = life**p
        full = tents @ w / w.sum()
        part = tents[:, top] @ w[top] / w.sum()
        scale = full.max() if normalize else 1.0
        a.fill_between(t, part / scale, color=ps.ACCENT_FILL, lw=0)
        a.plot(t, full / scale, color=BLUE, lw=1.2)
        ps.panel_title(a, rf"Silhouette, $\mathbfit{{p}} \mathbf{{= {p}}}$")
        a.set(xlabel="$t$" + unit)

    for a in ax:
        a.set_box_aspect(1)
        a.locator_params(nbins=3)
        a.set_axisbelow(True)

    handles = [
        Line2D([], [], color=BLUE, lw=1.5, label="Full curve"),
        Line2D([], [], color=ps.ACCENT, marker="D", ls="", label="Two longest-lived pairs"),
        Patch(color=ps.ACCENT_FILL, label="Their contribution to each silhouette"),
    ]
    ps.bottom_legend(fig, handles, outside=True)
    return fig


if __name__ == "__main__":
    from persistence import DiagramCache
    from sampler import sample_shape

    rng = np.random.default_rng(0)
    torus = sample_shape("torus", 500, {"R": 1.0, "r": 0.5}, rng)

    fig = plot_curves(DiagramCache()(torus)[1])
    Path("shape_plots").mkdir(exist_ok=True)
    fig.savefig("shape_plots/persistence_curves.pdf")
