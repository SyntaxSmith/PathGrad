"""Water gradient fluctuations and temperature transfer (Figs. 2 and 4)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from plot_style import BLUE, DATA, GREY, ORANGE, WIDTH, axes, table


def gradient() -> Figure:
    long = table("water_diagnostics/si_stability.csv")
    with (DATA / "water_diagnostics/main_layout_abc.csv").open() as data:
        short = np.genfromtxt(
            (s for s in data if s.startswith(("panel,", "a_short,"))),
            names=True,
            delimiter=",",
            dtype=None,
            encoding="utf8",
        )
    np.testing.assert_allclose(short["value"] ** 2, short["source_variance"])
    np.testing.assert_allclose(long["gradient_sd"] ** 2, long["gradient_variance"])
    fig = plt.figure(figsize=(WIDTH / 72, 167 / 72))
    outer = axes(fig, 31, 27, 208, 119)
    outer.plot(
        long["time_ps"], long["gradient_sd"] / 1e5, "o-", color=BLUE, ms=4, lw=1.4
    )
    outer.set(
        xlim=(0, 41.5),
        ylim=(0, 3.05),
        xticks=[2, 5, 10, 20, 30, 40],
        yticks=[0, 1, 2, 3],
        xlabel="Trajectory length (ps)",
        ylabel="Gradient s.d. (×10⁵)",
    )
    # The 2 ps estimates use different MSD fits and samples.
    inset = axes(fig, 96, 55, 107, 54)
    for label, color, fmt in (
        ("PathGrad", BLUE, "o-"),
        ("Trajectory differentiation", ORANGE, "s--"),
    ):
        row = short[short["method"] == label]
        inset.plot(row["x"], row["value"], fmt, color=color, ms=2.8, label=label, lw=1)
    inset.set_yscale("log")
    inset.set(xlim=(0, 2.09), ylim=(1e3, 2e9))
    inset.set_xticks([0.1, 0.5, 1, 1.5, 2], ["0.1", "0.5", "1", "1.5", "2"])
    inset.set_yticks([1e3, 1e5, 1e7, 1e9], ["10³", "10⁵", "10⁷", "10⁹"])
    inset.minorticks_off()
    inset.set_xlabel(outer.get_xlabel(), fontsize=8, labelpad=1)
    inset.set_ylabel("Gradient s.d.", fontsize=8, labelpad=2)
    inset.tick_params(labelsize=7.5, pad=1.5, length=2)
    fig.legend(
        *inset.get_legend_handles_labels(),
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.986),
        fontsize=8.5,
        markerscale=1.2,
    )
    return fig


def temperature() -> Figure:
    fig = plt.figure(figsize=(WIDTH / 72, 145 / 72))
    simulations = [
        ("param-0", GREY, "o", "--", "Initial (NVT)"),
        ("param-680", ORANGE, "s", "-", "Fine-tuned (NVT)"),
    ]
    panels = [
        ("D", "D (10⁻⁹ m²/s)", 3.15, [0, 1, 2, 3]),
        ("eta", "η (mPa s)", 11, [0, 2, 4, 6, 8, 10]),
        ("tau2_HH", "τ₂ (ps)", 29, [0, 5, 10, 15, 20, 25]),
    ]
    for i, (key, title, top, ticks) in enumerate(panels):
        ax = axes(fig, 16 + i * 80, 42, 64, 69)
        refs = table(f"figure_tables/temperature/fig05_{key}_reference.csv")
        temp = refs["temperature_K"]
        for model, color, marker, ls, _ in simulations:
            dat = table(f"figure_tables/temperature/fig05_{key}_{model}.csv")
            np.testing.assert_array_equal(dat["temperature_K"], temp)
            np.testing.assert_equal(dat["n"], 5)
            ax.errorbar(
                temp,
                dat["mean"],
                yerr=dat["sample_SD"],
                fmt=marker,
                ls=ls,
                color=color,
                lw=1,
                ms=2.8,
                mew=0.6,
                mec="white",
                zorder=3,
                capsize=1.75,
                capthick=0.75,
                elinewidth=0.8,
            )
        # Larger triangles remain visible behind nearly coincident model points.
        for direct, fill in [(1, BLUE), (0, "white")]:
            idx = refs["directly_tabulated"] == direct
            ax.plot(
                temp[idx],
                refs["value"][idx],
                "^",
                mfc=fill,
                mec=BLUE,
                ms=5.6,
                mew=0.8,
                zorder=2,
            )
        ax.set(xlim=(284.9, 311.4), ylim=(0, top), yticks=ticks)
        ax.set_xticks(
            temp,
            [f"{t:.2f}" for t in temp],
            rotation=39,
            ha="right",
            rotation_mode="anchor",
        )
        ax.tick_params(axis="x", labelsize=7.5, pad=3)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.text(
            -0.22,
            1.07,
            f"({'abc'[i]})",
            transform=ax.transAxes,
            fontsize=8.5,
            weight="bold",
            va="bottom",
        )
        ax.text(
            0.50,
            1.07,
            title,
            transform=ax.transAxes,
            fontsize=8,
            va="bottom",
            ha="center",
        )
    handles = [
        Line2D([], [], marker=m, ls=ls, color=color, ms=3.4, label=label)
        for _, color, m, ls, label in simulations
    ]
    handles.append(
        Line2D([], [], marker="^", ls="", color=BLUE, ms=4, label="Experiment")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncols=3,
        bbox_to_anchor=(0.5, 0.985),
        columnspacing=1.05,
        handlelength=1.4,
        fontsize=8,
    )
    fig.text(0.5, 0.015, "Temperature (K)", ha="center", va="bottom", fontsize=9)
    return fig
