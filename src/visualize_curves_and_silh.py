import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BLUE, RED, ORANGE = "#1b6399", "#ab430f", "#f4b277"


def plot_curves(dg, width=443.57848 / 72.27, n_times=1000, normalize=False):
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

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})
    fig, ax = plt.subplots(1, 4, figsize=(width, 0.32 * width), constrained_layout=True)

    ax[0].plot([0, t[-1]], [0, t[-1]], "--", color="gray", lw=0.8)
    rest = np.delete(dg, top, axis=0)
    ax[0].scatter(rest[:, 0], rest[:, 1], s=5, color=BLUE, alpha=0.6, lw=0)
    ax[0].scatter(b[top], d[top], s=20, color=RED, marker="D", zorder=3, clip_on=False)
    ax[0].set(title="$D_1(X)$", xlabel="birth" + unit, ylabel="death" + unit)

    ax[1].plot(t, betti, color=BLUE, lw=1, drawstyle="steps-post")
    # stretch on which only the two longest-lived pairs are alive
    end = d[top].min()
    others = np.delete(d, top)
    start = max(b[top].max(), others[others < end].max(initial=0))
    if start < end:
        ax[1].plot([start, end], [2, 2], color=RED, lw=1.8)
        ax[1].annotate(
            r"$\beta_1 = 2$",
            xy=((start + end) / 2, 2),
            xytext=(0.78, 0.3),
            textcoords="axes fraction",
            ha="center",
            color=RED,
            arrowprops={"arrowstyle": "-", "color": RED},
        )
    ax[1].set(title=r"Betti curve $\beta_1$", xlabel="$t$" + unit)

    for a, p in zip(ax[2:], (0, 2)):
        w = life**p
        full = tents @ w / w.sum()
        part = tents[:, top] @ w[top] / w.sum()
        scale = full.max() if normalize else 1.0
        a.fill_between(t, part / scale, color=ORANGE, lw=0)
        a.plot(t, full / scale, color=BLUE, lw=1.2)
        a.set(title=f"Silhouette, $p = {p}$", xlabel="$t$" + unit)

    for a in ax:
        a.set_box_aspect(1)
        a.locator_params(nbins=3)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#d5dde5", lw=0.6)
        a.set_axisbelow(True)

    handles = [
        Line2D([], [], color=BLUE, lw=1.5, label="Full curve"),
        Line2D([], [], color=RED, marker="D", ls="", label="Two longest-lived pairs"),
        Patch(color=ORANGE, label="Their contribution to each silhouette"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    return fig


if __name__ == "__main__":
    from persistence import DiagramCache
    from sampler import sample_shape

    rng = np.random.default_rng(0)
    torus = sample_shape("torus", 500, {"R": 1.0, "r": 0.5}, rng)

    fig = plot_curves(DiagramCache()(torus)[1])
    fig.savefig("shape_plots/persistence_curves.pdf")
