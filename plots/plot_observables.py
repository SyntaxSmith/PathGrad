"""PRL Fig. 3. Structure and independently evaluated water dynamics at 298.15 K."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from plot_style import BLUE, GREY, ORANGE, axes, table
from plot_style import DOUBLE_WIDTH as WIDTH

HEIGHT = 234
EXPERIMENT = (0, (3.2, 1.9))


def panel(fig: Figure, index: int):
    row, col = divmod(index, 3)
    left = 37 + 168 * col
    bottom = 136 if row == 0 else 27
    ax = axes(fig, left, bottom, 129, 74)
    ax.yaxis.set_label_coords(-26 / 129, 0.5)
    fig.text(
        (left - 35) / WIDTH,
        (bottom + 76) / HEIGHT,
        f"({'abcdef'[index]})",
        fontsize=9,
        weight="bold",
        va="bottom",
    )
    return ax


def observables() -> Figure:
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    rdf = table("figure_tables/observables/fig04_RDF.csv")
    oo = table("figure_tables/observables/fig04_reference_OO.csv")
    sites = table("figure_tables/observables/fig04_reference_Soper2013.csv")
    for i, (pair, lower, ref) in enumerate(
        [("OO", 2.0, oo), ("OH", 1.3, sites), ("HH", 2.0, sites)]
    ):
        key = "g" + pair
        ax = panel(fig, i)
        mask = (rdf["r_A"] >= lower) & (rdf["r_A"] <= 6)
        for step, color, style, name in [
            (0, GREY, (0, (5, 2)), "Initial"),
            (680, ORANGE, "-", "Fine-tuned"),
        ]:
            ax.plot(
                rdf["r_A"][mask],
                rdf[f"param{step}_{key}"][mask],
                color=color,
                ls=style,
                label=name,
            )
        band = "quoted_error" if i == 0 else f"{key}_RMS_deviation"
        keep = (ref["r_A"] >= lower) & (ref["r_A"] <= 6)
        r, g, error = (ref[name][keep] for name in ("r_A", key, band))
        ax.fill_between(r, g - error, g + error, color=BLUE, alpha=0.14, lw=0)
        ax.plot(r, g, color=BLUE, ls=EXPERIMENT, lw=1, label="Experiment")
        ax.set(
            xlim=(lower, 6),
            xticks=[2, 3, 4, 5, 6],
            ylabel=rf"$g_{{\mathrm{{{pair}}}}}(r)$",
            ylim=(0, 4 if i == 0 else 2.3),
            yticks=[0, 1, 2, 3, 4] if i == 0 else [0, 0.5, 1, 1.5, 2],
        )
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncols=3,
        handlelength=2.7,
        columnspacing=2.4,
        fontsize=8.5,
    )

    for i, (key, label, ticks) in enumerate(
        [
            ("D", "D (10⁻⁹ m²/s)", [0, 0.5, 1, 1.5, 2, 2.5]),
            ("eta", "η (mPa s)", [0, 2, 4, 6]),
            ("tau2_HH", "τ₂ (ps)", [0, 5, 10, 15]),
        ]
    ):
        ax = panel(fig, i + 3)
        data = table(f"figure_tables/observables/fig04_{key}.csv")
        ref = table(f"figure_tables/temperature/fig05_{key}_reference.csv")
        target = ref["value"][ref["temperature_K"] == 298.15].item()
        np.testing.assert_array_equal(data["iteration"], [0, 200, 400, 680])
        np.testing.assert_equal(data["n"], 5)
        ax.axhline(target, color=BLUE, ls=EXPERIMENT, lw=1)
        ax.errorbar(
            data["iteration"],
            data["mean"],
            yerr=data["sample_SD"],
            fmt="o-",
            color=ORANGE,
            ms=3.5,
            capsize=2,
            elinewidth=0.85,
            capthick=0.8,
        )
        ax.set(
            xlim=(-30, 710),
            xticks=data["iteration"],
            ylabel=label,
            ylim=(0, ticks[-1] * 1.035),
            yticks=ticks,
        )
    fig.axes[1].set_xlabel(r"Distance $r$ (Å)", labelpad=3)
    fig.axes[4].set_xlabel("Training iteration", labelpad=3)
    return fig
