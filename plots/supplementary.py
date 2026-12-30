"""Supplementary figures for trajectory statistics, training and water transport."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.transforms import ScaledTranslation
from plot_style import BLUE, DATA, GREY, ORANGE, table

SUPP_STYLE: dict = {
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.handlelength": 2.1,
    "legend.labelspacing": 0.35,
    "figure.dpi": 120,
}


def label(ax, text, dx=-27, dy=5):
    trans = ax.transAxes + ScaledTranslation(
        dx / 72, dy / 72, ax.figure.dpi_scale_trans
    )
    ax.text(
        0, 1, text, transform=trans, fontsize=8, weight="bold", va="bottom", ha="left"
    )


@mpl.rc_context({"xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "figure.dpi": 100})
def water_variance() -> Figure:
    """S1. Decompose the standard deviation of the water gradient."""
    rows = table("water_diagnostics/si_stability.csv")
    t = rows["time_ps"]
    np.testing.assert_array_equal(t, [2, 5, 10, 20, 40])
    fig = plt.figure(figsize=(183 / 25.4, 72 / 25.4))
    grid = fig.add_gridspec(
        1, 3, left=17 / 183, right=178 / 183, bottom=0.22, top=0.81, wspace=0.56
    )
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    settings = [
        ("D_sd", "D_variance", "D s.d. (10⁻⁹ m² s⁻¹)"),
        ("path_score_sd", "path_score_variance", "Path-score s.d."),
        ("gradient_sd", "gradient_variance", "Gradient s.d."),
    ]
    for ax, tag, (field, varfield, title) in zip(axes, "abc", settings):
        y, v = rows[field], rows[varfield]
        assert np.isfinite(y).all() and np.all(y >= 0) and np.all(np.diff(t) > 0)
        np.testing.assert_allclose(y * y, v, rtol=4e-16)
        ax.plot(t, y, "o-", color=BLUE, ms=3, lw=1.0)
        ax.set(
            xlim=(0, 41.5),
            xticks=[2, 10, 20, 40],
            ylim=(0, 1.15 * y.max()),
            xlabel="Trajectory length (ps)",
            ylabel=title,
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        if field != "D_sd":
            formatter = ScalarFormatter(useMathText=False)
            formatter.set_powerlimits((0, 0))
            ax.yaxis.set_major_formatter(formatter)
        label(ax, tag, -23, 9)
    return fig


def copper_training() -> Figure:
    """S2. Average consecutive blocks of four log entries, retaining the final partial block."""
    lines = (DATA / "training/EAM_finetune.log").read_text().strip().splitlines()[2::19]
    raw = np.array(" ".join(lines).split(), float).reshape(-1, 5)
    avg = np.array([raw[i : i + 4].mean(axis=0) for i in range(0, len(raw), 4)])
    structure = table("copper/structure_history.csv")
    np.testing.assert_array_equal(structure["iteration"], raw[:, 0])
    assert len(raw) == 2383 and len(avg) == 596
    np.testing.assert_allclose(structure["L_eq_A"], 4 * structure["a_eq_A"], rtol=1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(160 / 25.4, 65 / 25.4))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.23, top=0.80, wspace=0.56)
    axes[0].plot(avg[:, 0], avg[:, 2], color=ORANGE, lw=0.75)
    axes[0].axhline(4.3, color=BLUE, ls="--", lw=0.85, label="Training target")
    axes[0].set(ylabel="D (10⁻⁹ m² s⁻¹)", ylim=(4.12, 5.05))
    for ax, key, target, ylab in zip(
        axes[1:],
        ["a_eq_A", "B_eq_GPa"],
        [3.615, 140.0],
        ["Lattice constant (Å)", "Bulk modulus (GPa)"],
    ):
        y = structure[key]
        assert np.isfinite(y).all()
        lo, hi = min(float(y.min()), target), max(float(y.max()), target)
        ax.plot(structure["iteration"], y, color=ORANGE, lw=0.6)
        ax.axhline(target, color=BLUE, ls="--", lw=0.85)
        ax.set(ylabel=ylab, ylim=(lo - 0.13 * (hi - lo), hi + 0.25 * (hi - lo)))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax, tag in zip(axes, "abc"):
        ax.set(xlabel="Iteration", xlim=(-40, 2402), xticks=[0, 1000, 2000])
        label(ax, tag)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.55, 1),
        ncols=1,
    )
    return fig


def water_training() -> Figure:
    """S3. Keep the continuation's measurement at the restart iteration."""
    root = DATA / "training"
    first = np.loadtxt(root / "07081937.out")
    second = np.loadtxt(root / "07091335.out")
    second[:, 0] += 450
    raw = np.vstack([first[:450], second])
    np.testing.assert_array_equal(raw[:, 0], np.arange(689))
    c1 = np.loadtxt(root / "07081937.ccsd.out")
    c2 = np.loadtxt(root / "07091335.ccsd")
    fi = np.r_[np.arange(len(c1)) * 10, 450 + np.arange(len(c2)) * 10]
    fig, axes = plt.subplots(1, 3, figsize=(160 / 25.4, 64 / 25.4))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.25, top=0.85, wspace=0.52)
    axes[0].plot(raw[:, 0], raw[:, 2], color=ORANGE, lw=0.65)
    axes[0].axhline(2.3, color=BLUE, ls="--", label="Target")
    axes[0].set_ylabel("D (10⁻⁹ m² s⁻¹)")
    axes[0].legend(loc="lower right")
    axes[1].plot(raw[:, 0], np.sqrt(raw[:, -1]), color=ORANGE, lw=0.75)
    axes[1].set_ylabel("O–O RDF RMSE")
    axes[2].plot(fi, np.r_[c1, c2], color=ORANGE)
    axes[2].axhline(c1[0], color=BLUE, ls="--", lw=0.65, label="Initial")
    axes[2].set(ylim=(0.11, 0.17), ylabel="Force RMSE (eV Å⁻¹)")
    axes[2].legend(loc="upper right")
    for ax, tag in zip(axes, "abc"):
        ax.set(xlim=(0, 688), xlabel="Iteration")
        label(ax, tag)
    return fig


def transport_estimators() -> Figure:
    """S6. Fit diffusion and integrate the H–H correlation on each model's own time axis."""
    fig, axes = plt.subplots(2, 2, figsize=(160 / 25.4, 103 / 25.4))
    fig.subplots_adjust(
        left=0.11, right=0.97, bottom=0.13, top=0.88, wspace=0.42, hspace=0.65
    )
    folder = DATA / "transport/T298.15K"
    with (
        np.load(folder / "nep_msd.npz") as msd,
        np.load(folder / "nep_eta.npz") as eta,
        np.load(folder / "nep_c2.npz") as correlation,
    ):
        for step, color, style in [
            (0, GREY, "-."),
            (200, "#56B4E9", ":"),
            (400, "#009E73", "--"),
            (680, ORANGE, "-"),
        ]:
            model = f"param-{step}__"
            opts = {"color": color, "ls": style, "label": f"Iter. {step}"}
            mt = msd[model + "t"]
            curve = msd[model + "c1"].mean(0)
            sel = mt <= 150
            axes[0, 0].plot(mt[sel], curve[sel], **opts)
            fit_mask = (mt >= 20) & (mt <= 100)
            fit_t = mt[fit_mask]
            fit = np.polyfit(fit_t, curve[fit_mask], 1)
            axes[0, 0].plot(fit_t, np.polyval(fit, fit_t), color=color, ls="--", lw=1.2)
            et = eta[model + "t"]
            sel = et <= 120
            axes[0, 1].plot(
                et[sel], eta[model + "c4"].mean(0)[sel] * 160.2176634, **opts
            )
            ct = correlation[model + "t"]
            y = correlation[model + "c10"].mean(0)
            axes[1, 0].plot(ct, y, **opts)
            integral = np.r_[0, np.cumsum((y[1:] + y[:-1]) * 0.5 * np.diff(ct))]
            axes[1, 1].plot(ct, integral, **opts)
    axes[0, 0].axvspan(20, 100, color=BLUE, alpha=0.07, lw=0)
    axes[0, 0].set(xlim=(0, 150), ylabel="MSD (Å²)")
    axes[0, 1].axvspan(25, 75, color=BLUE, alpha=0.07, lw=0)
    axes[0, 1].set(xlim=(0, 120), ylim=(0, 6), ylabel="η running integral (mPa s)")
    axes[1, 0].set(xlim=(0, 150), ylabel="C₂(H–H)")
    axes[1, 1].set(xlim=(0, 150), ylabel="C₂ integral (ps)", ylim=(0, 14.5))
    for ax, tag in zip(axes.flat, "abcd"):
        ax.set_xlabel("Lag time (ps)")
        label(ax, tag)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncols=4,
        bbox_to_anchor=(0.56, 1.01),
    )
    return fig


def arrhenius() -> Figure:
    """S7. Fit the logged means against inverse temperature and check the energies in Table S5."""
    models = [
        ("param-0", GREY, "o", "--", "Initial (NVT)"),
        ("param-680", ORANGE, "s", "-", "Fine-tuned (NVT)"),
    ]
    quantities = [
        ("D", "ln[D/(10⁻⁹ m² s⁻¹)]", -1, (40.86, 19.44, 18.25)),
        ("eta", "ln[η/(mPa s)]", +1, (45.35, 16.47, 16.94)),
        ("tau2_HH", "ln[τ₂/ps]", +1, (47.17, 22.11, 17.75)),
    ]
    limits = (3.223, 3.493)
    xx = np.linspace(*limits, 200)
    fig, axes = plt.subplots(1, 3, figsize=(160 / 25.4, 65 / 25.4))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.24, top=0.80, wspace=0.52)
    for ax, (key, ylab, sign, reference), tag in zip(
        axes, quantities, "abc", strict=True
    ):
        prefix = f"figure_tables/temperature/fig05_{key}_"
        refs = table(prefix + "reference.csv")
        x = 1000 / refs["temperature_K"]
        # For x = 1000 / T, R times the slope gives energy in kJ/mol.
        factor = sign * 8.314462618
        energies = []
        ylo, yhi = np.inf, -np.inf
        for model, color, marker, ls, _ in models:
            data = table(prefix + model + ".csv")
            np.testing.assert_array_equal(data["temperature_K"], refs["temperature_K"])
            y = np.log(data["mean"])
            sem_ln = data["sample_SD"] / np.sqrt(data["n"]) / data["mean"]
            b, a = np.polyfit(x, y, 1)
            energies.append(factor * b)
            ax.plot(xx, a + b * xx, color=color, ls=ls, lw=0.9, zorder=2)
            ax.errorbar(
                x,
                y,
                yerr=sem_ln,
                fmt=marker,
                ls="none",
                color=color,
                ms=3,
                capsize=2,
                elinewidth=0.8,
                zorder=4,
            )
            ylo, yhi = min(ylo, (y - sem_ln).min()), max(yhi, (y + sem_ln).max())
        primary = refs["directly_tabulated"].astype(bool)
        y = np.log(refs["value"])
        b, a = np.polyfit(x, y, 1)
        energies.append(factor * b)
        np.testing.assert_array_equal(np.round(energies, 2), reference)
        ax.plot(xx, a + b * xx, color=BLUE, ls=":", lw=1.0, zorder=2)
        ax.plot(x[primary], y[primary], "^", color=BLUE, ms=4, zorder=5)
        ax.plot(x[~primary], y[~primary], "^", mfc="white", mec=BLUE, ms=4.5, zorder=6)
        ylo, yhi = min(ylo, y.min()), max(yhi, y.max())
        pad = 0.08 * (yhi - ylo)
        ax.set(
            xlabel="1000/T (K⁻¹)", ylabel=ylab, xlim=limits, ylim=(ylo - pad, yhi + pad)
        )
        ax.set_xticks([3.25, 3.35, 3.45])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        label(ax, tag)
    handles = [
        Line2D([], [], color=c, marker=m, ls=ls, ms=3, lw=0.9)
        for _, c, m, ls, _ in models
    ]
    handles.append(Line2D([], [], color=BLUE, marker="^", ls=":", ms=4, lw=1.0))
    fig.legend(
        handles,
        [s[-1] for s in models] + ["Experiment"],
        loc="upper center",
        bbox_to_anchor=(0.55, 1),
        ncols=3,
    )
    return fig


SUPPLEMENTARY = [
    ("figS_water_variance_components", water_variance),
    ("fig02_copper", copper_training),
    ("fig03_water_optimization", water_training),
    ("figS02_transport_estimators", transport_estimators),
    ("figS03_water_arrhenius", arrhenius),
]
