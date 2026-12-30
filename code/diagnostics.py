"""Redraw the frozen manuscript water diagnostics from published source tables."""
import csv
import shutil
import matplotlib.pyplot as plt
import numpy as np

from paths import DATA
from records import save_figure


def run(out):
    source = DATA / "water_diagnostics"
    with (source / "main_layout_abc.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), layout="constrained")
    for ax, panel, xlabel in zip(axes[:2], ["a_short", "b"], ["Time (ps)", "γ (ps⁻¹)"]):
        for method in ("PathGrad", "Trajectory differentiation"):
            selected = [r for r in rows if r["panel"] == panel and r["method"] == method]
            x = [float(r["x"]) for r in selected]
            y = np.array([float(r["value"]) for r in selected])
            np.testing.assert_allclose(y*y, [float(r["source_variance"]) for r in selected], rtol=1e-12)
            ax.plot(x, y, "o-", label=method)
        ax.set(xlabel=xlabel, ylabel="Gradient SD", yscale="log")
    axes[0].legend(fontsize=6)
    axes[1].set_xscale("log")
    selected = [r for r in rows if r["panel"] == "c"]
    axes[2].plot([float(r["x"]) for r in selected], [float(r["value"]) for r in selected], "o-")
    axes[2].set(xlabel="γ (ps⁻¹)", ylabel="D (10⁻⁹ m²/s)", xscale="log")
    vacf = np.genfromtxt(source / "fig06_water_vacf.csv", delimiter=",", names=True)
    axes[3].plot(vacf["time_ps"], vacf["normalized_mean"])
    axes[3].fill_between(vacf["time_ps"], vacf["mean_minus_SD"], vacf["mean_plus_SD"], alpha=0.2)
    axes[3].set(xlabel="Lag (ps)", ylabel="Normalized VACF", xlim=(0, 1))
    save_figure(fig, out, "water_gradient_diagnostics")
    si = np.genfromtxt(source / "si_stability.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, prefix, label in zip(axes, ["D", "path_score", "gradient"],
                                ["D SD (10⁻⁹ m²/s)", "Path-score SD", "Gradient SD"]):
        np.testing.assert_allclose(si[prefix+"_sd"]**2, si[prefix+"_variance"], rtol=1e-12)
        ax.plot(si["time_ps"], si[prefix+"_sd"], "o-")
        ax.set(xlabel="Trajectory length (ps)", ylabel=label)
    save_figure(fig, out, "water_SI_variance")
    for filename in ("main_layout_abc.csv", "fig06_water_vacf.csv", "si_stability.csv"):
        shutil.copyfile(source / filename, out / filename)
