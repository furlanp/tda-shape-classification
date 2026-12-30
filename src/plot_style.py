"""Shared plot style.

Needs only numpy and matplotlib. Minimal use:

    import plot_style as ps
    ps.use_style()                 # call once, BEFORE creating figures
    fig, ax = plt.subplots(figsize=ps.figsize(aspect=0.6))
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

# ---------------------------------------------------------------- settings
TEXT_WIDTH = 443.57848 / 72.27  # LaTeX \textwidth: pt -> inches

INK = "#182f43"  # main text
MUTED = "#425a6c"  # axes, ticks, axis labels
GUIDE = "#7049a0"  # guide lines, e.g. a cut radius
REGION = "#e5f3ed"  # highlighted region (fill)
REGION_EDGE = "#579580"  # highlighted region (outline)
DIAGONAL = "#8a969d"
ACCENT = "#ab430f"  # highlighted data
ACCENT_FILL = "#f4b277"  # area belonging to the highlighted data
RULE = "#bdcbd3"  # line under column headers

COLORS = ("#1b6399", "#b7490a", "#168054")  # H0, H1, H2
MARKERS = ("o", "^", "s")

RC = {
    "font.size": 7.5,
    "axes.titlesize": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.prop_cycle": plt.cycler(color=COLORS),  # default colors of ax.plot
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "image.cmap": "Blues",
    "pdf.fonttype": 42,  # embed TrueType fonts in the PDF
}


# ---------------------------------------------------------------- general helpers
def use_style():
    plt.rcParams.update(RC)


def figsize(aspect=0.6, width=TEXT_WIDTH):
    """Figure size in inches; aspect = height / width."""
    return width, width * aspect


def column_header(fig, center, title, width=0.47, y=0.956):
    """Bold title with a thin rule below it (figure coordinates, 0 to 1)."""
    # "bold", not "semibold": the default DejaVu Sans font has no semibold.
    fig.text(center, y, title, ha="center", va="center", weight="bold", fontsize=9.6)
    fig.add_artist(Line2D([center - width / 2, center + width / 2], [y - 0.035] * 2, transform=fig.transFigure, color=RULE, lw=0.6))


def panel_title(ax, title, bold=True):
    """Bold panel title with a thin rule below it, like column_header."""
    if bold:
        ax.set_title(title, weight="bold", pad=9)
    else:
        ax.set_title(title, pad=9)

    ax.add_artist(Line2D([0, 1], [1.045] * 2, transform=ax.transAxes, color=RULE, lw=0.6, clip_on=False))


def diagonal(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color=DIAGONAL, lw=0.6, ls=(0, (3, 2)))


def bottom_legend(fig, handles, outside=False):
    """One-row legend centered at the bottom of the figure.

    Use outside=True with constrained_layout, so that space is reserved for it.
    """
    position = {"loc": "outside lower center"} if outside else {"loc": "lower center", "bbox_to_anchor": (0.5, 0.012), "borderaxespad": 0}
    fig.legend(handles=handles, ncols=len(handles), handlelength=1.6, handletextpad=0.45, columnspacing=1.5, **position)


# ---------------------------------------------------------------- legend entries
def homology_handles():
    return [
        Line2D([], [], color=c, marker=m, ms=5, markeredgewidth=0, linestyle="none", label=rf"$H_{k}$")
        for k, (c, m) in enumerate(zip(COLORS, MARKERS))
    ]


def guide_handle(label):
    return Line2D([], [], color=GUIDE, lw=1.1, ls=(0, (3, 1.7)), label=label)


def region_handle(label):
    return Patch(facecolor=REGION, edgecolor=REGION_EDGE, linewidth=0.55, label=label)


# ---------------------------------------------------------------- panels
def point_cloud(ax, points, limit, cut_radius=None, elev=18, azim=24):
    """Orthographic view of 3D points, shaded by depth.

    limit: half-width of the view (use the same value to compare panels).
    cut_radius: if given, draw the outline of the ball with this radius.
    """
    e, a = np.radians([elev, azim])
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    up = np.cross(view, right)

    depth = points @ view
    far_to_near = depth.argsort()
    p = points[far_to_near]
    ax.scatter(p @ right, p @ up, c=depth[far_to_near], cmap="Blues", vmin=-1.85, vmax=1.4, s=1.85, lw=0)

    if cut_radius is not None:
        # White halo first, so the outline stays visible over dark points.
        for color, lw in (("white", 1.65), (GUIDE, 1.0)):
            ax.add_patch(Circle((0, 0), cut_radius, fill=False, ec=color, lw=lw, ls=(0, (3 / lw, 1.9 / lw)), zorder=4))

    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.axis("off")


def caption(ax, text):
    """Small centered text below a panel."""
    ax.text(0.5, -0.055, text, transform=ax.transAxes, ha="center", va="top", fontsize=7.6)


def persistence_diagram(ax, diagrams, limit, t):
    """Draw diagrams [H0, H1, H2], each an (n, 2) array of (birth, death).

    Highlights the pairs alive at t (birth <= t < death) and returns the
    Betti numbers at t. Infinite pairs are counted but not drawn.
    """
    ax.add_patch(Rectangle((0, t), t, limit - t, fc=REGION, lw=0, zorder=0))
    ax.plot([0, t, t], [t, t, limit], color=REGION_EDGE, lw=0.6, zorder=0.5)
    ax.plot([0, limit], [0, limit], color=DIAGONAL, lw=0.6, ls=(0, (3, 2)))

    betti = []
    for dg, color, marker in zip(diagrams, COLORS, MARKERS):
        birth, death = dg.T
        betti.append(int(((birth <= t) & (t < death)).sum()))

        finite = np.isfinite(death)
        late = finite & (death > t)  # dies after t: drawn larger
        early = finite & ~late
        ax.scatter(birth[early], death[early], color=color, marker=marker, s=5, alpha=0.53, lw=0)
        ax.scatter(birth[late], death[late], color=color, marker=marker, s=12, edgecolors="white", lw=0.32, zorder=5)

    ticks = np.linspace(0, limit, 4)
    labels = [f"{v:.2g}" for v in ticks]
    ax.set(xlim=(-0.035 * limit, limit), ylim=(-0.035 * limit, limit), aspect="equal")
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("birth", labelpad=1.0)
    ax.set_ylabel("death", labelpad=1.0)

    ax.text(
        0.995,
        0.135,
        rf"$\beta({t:g}) = (" + ",".join(map(str, betti)) + ")$",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.1,
    )
    return tuple(betti)
