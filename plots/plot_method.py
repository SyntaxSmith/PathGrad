"""Toy model, Langevin paths and gradient estimates (Fig. 1).

The input contains the first 24 paths of the seed-73 illustration and the
archived estimator batches, including the finite-difference reference.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.transforms import ScaledTranslation
from plot_style import BLUE, DATA, GREY, ORANGE, axes
from plot_style import DOUBLE_WIDTH as WIDTH

HEIGHT = 159


def method() -> Figure:
    with np.load(DATA / "figure_tables/toy_seed73.npz") as toy:
        paths, scores = toy["trajectories"], toy["score"]
        ks, pg, td = toy["direct_ks"], toy["path_batches"], toy["direct_batches"]
        reference = toy["fd_batches"][-1]
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    potential = axes(fig, 27, 27, 108, 108)
    spatial = axes(fig, 171, 27, 108, 108)
    bar = axes(fig, 285, 27, 5, 108)
    gradient = axes(fig, 350, 27, 154, 108)
    for i, x in enumerate([2, 146, 323]):
        fig.text(
            x / WIDTH,
            146 / HEIGHT,
            f"({'abc'[i]})",
            fontsize=9,
            weight="bold",
            va="center",
        )

    half = 2 * np.ceil(np.max(np.abs(paths)) / 2)
    ticks = [-half, 0, half]
    xy = np.linspace(-half, half, 360)
    profile = np.cos(np.pi * xy)
    energy = -0.5 * (profile[None, :] + profile[:, None])
    potential.contourf(xy, xy, energy, levels=16, cmap="Blues_r")
    potential.contour(
        xy, xy, energy, levels=8, colors=BLUE, linewidths=0.25, alpha=0.55
    )
    for ax, title in ((potential, r"Potential $U(x,y)$"), (spatial, "Langevin paths")):
        ax.set(
            xlim=(-half, half),
            ylim=(-half, half),
            xticks=ticks,
            yticks=ticks,
            xlabel=r"$x$",
            ylabel=r"$y$",
            aspect="equal",
        )
        ax.yaxis.labelpad = 1
        ax.set_title(title, fontsize=9, pad=8)

    bound = float(np.max(abs(scores)))
    norm = TwoSlopeNorm(0, -bound, bound)
    cmap = LinearSegmentedColormap.from_list("score", [BLUE, "#bababa", ORANGE])
    lines = LineCollection(paths, cmap=cmap, norm=norm, linewidths=0.82)
    lines.set_array(scores)
    spatial.add_collection(lines)
    spatial.plot(0, 0, "*", ms=5, color="black", mec="white", mew=0.45, zorder=5)
    colorbar = fig.colorbar(lines, cax=bar, ticks=[-bound, 0, bound])
    if colorbar.solids is not None:
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")
    bar.set_yticks([-bound, 0, bound], [f"−{bound:.1f}", "0", f"{bound:.1f}"])
    bar.tick_params(labelsize=7.5, pad=1.5)
    bar.set_title(r"$S_{\theta}$", fontsize=9, pad=8)

    mean, sd = reference.mean(), reference.std(ddof=1)
    gradient.axhspan(mean - sd, mean + sd, color=GREY, alpha=0.18, lw=0)
    fd = gradient.axhline(mean, color="#243C99", ls="--", lw=1.1)
    gradient.set_xscale("log")
    gradient.set(
        xlim=(24, 2670),
        ylim=(-8, 8),
        yticks=[-6, -3, 0, 3, 6],
        xlabel=r"Trajectories per batch $K$",
        ylabel=r"$\partial D/\partial\theta$",
    )
    gradient.yaxis.labelpad = 2
    gradient.set_xticks(ks, [str(k) for k in ks])
    gradient.tick_params(axis="x", labelsize=7.5)
    gradient.minorticks_off()
    pg_marks = gradient.errorbar(
        ks,
        pg.mean(1),
        yerr=pg.std(1, ddof=1),
        fmt="o-",
        color=BLUE,
        ms=3.3,
        lw=1,
        capsize=2,
        zorder=4,
        transform=gradient.transData
        + ScaledTranslation(-2.3 / 72, 0, fig.dpi_scale_trans),
    )
    td_marks = gradient.errorbar(
        ks,
        td.mean(1),
        yerr=td.std(1, ddof=1),
        fmt="s",
        color=ORANGE,
        transform=gradient.transData
        + ScaledTranslation(2.3 / 72, 0, fig.dpi_scale_trans),
        ms=3.4,
        lw=0.9,
        capsize=2,
    )

    upper = gradient.legend(
        [pg_marks, fd],
        ["PathGrad", "Finite difference"],
        bbox_to_anchor=(0.5, 1.155),
        ncols=2,
        fontsize=7.5,
        loc="center",
        handlelength=1.65,
    )
    gradient.add_artist(upper)
    gradient.legend(
        [td_marks],
        ["Trajectory differentiation"],
        bbox_to_anchor=(0.5, 1.061),
        fontsize=7.5,
        loc="center",
        handlelength=1.65,
    )
    return fig
