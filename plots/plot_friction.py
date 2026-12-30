"""S4. Retain the PathGrad series and oxygen MSD estimates in the PRL draft."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from plot_style import BLUE, DATA, axes
from plot_style import DOUBLE_WIDTH as WIDTH


def friction():
    with (DATA / "water_diagnostics/main_layout_abc.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(WIDTH / 72, 131 / 72))
    for i, group in enumerate(("b", "c")):
        points = [
            r
            for r in rows
            if r["panel"] == group and (group == "c" or r["method"] == "PathGrad")
        ]
        gamma = [float(r["x"]) for r in points]
        values = [float(r["value"]) for r in points]
        np.testing.assert_array_equal(gamma, [0.1, 0.3, 1, 3, 10])
        ax = axes(fig, 48 if i == 0 else 296, 28, 196 if i == 0 else 203, 86)
        fig.text(
            (2 if i == 0 else 259) / WIDTH,
            0.93,
            f"({'ab'[i]})",
            va="center",
            weight="bold",
            fontsize=10,
        )
        ax.plot(gamma, values, "o-", color=BLUE, ms=4, lw=1.25)
        ax.set_xscale("log")
        ax.set(xlim=(0.08, 12.5), xlabel="γ (ps⁻¹)")
        ax.set_xticks(gamma, ["0.1", "0.3", "1", "3", "10"])
        ax.tick_params(labelsize=8.5)
        if i == 0:
            np.testing.assert_allclose(
                np.square(values), [float(r["source_variance"]) for r in points]
            )
            ax.set_yscale("log")
            ax.set(ylim=(4e4, 2.2e6), ylabel="Gradient s.d.")
            ax.set_yticks(
                [5e4, 1e5, 2e5, 5e5, 1e6, 2e6],
                ["5×10⁴", "10⁵", "2×10⁵", "5×10⁵", "10⁶", "2×10⁶"],
            )
        else:
            ax.set(
                ylim=(0.2, 0.7),
                yticks=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                ylabel="D (10⁻⁹ m²/s)",
            )
        ax.minorticks_off()
    return fig
