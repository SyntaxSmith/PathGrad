"""Oxygen VACF and its cumulative integral at iteration 680 (Fig. S5)."""

import matplotlib.pyplot as plt
import numpy as np
from plot_style import BLUE, GREY, ORANGE, axes, table
from scipy.integrate import cumulative_trapezoid


def vacf_panel():
    # Mean oxygen VACF after removing the mass-weighted velocity of the entire box.
    data = table("water_diagnostics/oxygen_vacf_680.csv")
    t, vacf = data["time_ps"], data["oxygen_VACF"]
    np.testing.assert_array_equal(t, np.arange(2001) / 1000)
    area = cumulative_trapezoid(vacf, x=t, initial=0)
    ratio = area / area[-1]
    np.testing.assert_allclose(ratio, data["integral_over_2ps"], rtol=1e-12, atol=1e-12)

    fig = plt.figure(figsize=(385 / 72, 173 / 72))
    ax = axes(fig, 35, 29, 342, 122)
    for level in (0, 1):
        ax.axhline(level, color=GREY, lw=0.65, ls=(0, (4, 3)), zorder=1)
    ax.plot(t, ratio, color=BLUE, label=r"Cumulative integral $I(t)/I(2\,\mathrm{ps})$")
    ax.plot(t, vacf, color=ORANGE, label=r"Oxygen VACF $C_v(t)/C_v(0)$")
    ax.set(
        xlim=(-0.02, 2.02),
        xticks=np.arange(0, 2.01, 0.25),
        xlabel="Time (ps)",
        ylim=(-0.22, 2.5),
        yticks=np.arange(0, 2.51, 0.5),
        ylabel="Normalized value",
    )
    ax.tick_params(labelsize=8.5)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.525, 0.946),
        ncols=2,
        fontsize=8.5,
        handlelength=2.3,
        columnspacing=1.6,
    )
    return fig
