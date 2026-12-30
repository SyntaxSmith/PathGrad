"""Recompute statistics from archived curves; regenerate compact review plots."""
import json

import matplotlib.pyplot as plt
import numpy as np

from diagnostics import run as diagnostics
from paths import DATA, RESULTS
from records import save_figure, write_csv, write_json

OUT = RESULTS / "analysis"
RESTART = 450  # the archived water run was restarted from its iteration-450 checkpoint


def table(name, rows):
    write_csv(OUT / f"{name}.csv", rows)


def save(fig, name):
    save_figure(fig, OUT, name)


def transport():
    rows = []
    max_relative_error = 0.0
    for temp in (288.15, 298.15, 308.15):
        folder = DATA / "transport" / f"T{temp}K"
        expected = json.loads((folder.parent / "json" / f"T{temp}K.json").read_text())
        for quantity, filename, column in [("D", "msd", "c1"), ("eta", "eta", "c4"),
                                           ("tau2_HH", "c2", "c10")]:
            with np.load(folder / f"nep_{filename}.npz") as archive:
                models = json.loads(str(archive["_meta"]))["models"]
                for model in models:
                    t, curves = archive[model+"__t"], archive[model+"__"+column]
                    if quantity == "D":
                        mask = (t >= 20) & (t <= 100)
                        design = np.column_stack([t[mask], np.ones(mask.sum())])
                        values = np.linalg.lstsq(design, curves[:, mask].T, rcond=None)[0][0]/6*10
                    elif quantity == "eta":
                        values = curves[:, (t >= 25) & (t <= 75)].mean(1)*160.2176634
                    else:
                        values = np.trapezoid(curves, t, axis=1)
                    reference = np.asarray(expected["models"][model]["runs"][quantity])
                    # Curves and scalar files were exported separately. Check 0.01%
                    # agreement and report the actual discrepancy, not bitwise identity.
                    np.testing.assert_allclose(values, reference, rtol=1e-4, atol=1e-6)
                    max_relative_error = max(max_relative_error,
                                             float(np.max(np.abs(values/reference-1))))
                    for i, value in enumerate(values):
                        rows.append(dict(temperature_K=temp, model=model, quantity=quantity,
                                         trajectory=i+1, value=float(value)))
    table("transport_per_trajectory", rows)
    summary = []
    for key in dict.fromkeys((r["temperature_K"], r["model"], r["quantity"]) for r in rows):
        values = np.array([r["value"] for r in rows
                           if (r["temperature_K"], r["model"], r["quantity"]) == key])
        summary.append(dict(temperature_K=key[0], model=key[1], quantity=key[2],
                            mean=float(values.mean()), sample_SD=float(values.std(ddof=1)),
                            n_trajectories=len(values)))
    table("transport_summary", summary)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for col, (quantity, label) in enumerate([
            ("D", "D (10⁻⁹ m²/s)"), ("eta", "Viscosity (mPa s)"), ("tau2_HH", "HH τ₂ (ps)")]):
        selected = [r for r in summary if r["temperature_K"] == 298.15 and r["quantity"] == quantity]
        axes[0, col].errorbar([int(r["model"].split("-")[1]) for r in selected],
                             [r["mean"] for r in selected], yerr=[r["sample_SD"] for r in selected],
                             fmt="o-", capsize=3)
        axes[0, col].set(xlabel="Checkpoint", ylabel=label, title="298.15 K; mean ± trajectory SD")
        for model in ("param-0", "param-680"):
            selected = [r for r in summary if r["model"] == model and r["quantity"] == quantity]
            axes[1, col].errorbar([r["temperature_K"] for r in selected], [r["mean"] for r in selected],
                                 yerr=[r["sample_SD"] for r in selected], fmt="o-", capsize=3, label=model)
        axes[1, col].set(xlabel="Temperature (K)", ylabel=label)
        axes[1, col].legend(fontsize=8)
    save(fig, "water_transport")
    return dict(trajectories=len(rows), groups=len(summary),
                scalar_archive_check_rtol=1e-4,
                max_relative_error_against_scalar_json=max_relative_error)


def training():
    folder = DATA / "training"
    lines = (folder / "EAM_finetune.log").read_text().strip().splitlines()[2::19]
    copper = np.array(" ".join(lines).split(), dtype=float).reshape(-1, 5)
    structure = np.genfromtxt(DATA / "copper/structure_history.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(copper[:, 0], structure["iteration"])
    table("copper_training", [dict(iteration=int(r[0]), D=r[2], structural_loss=r[4],
                                   lattice_A=s["a_eq_A"], bulk_modulus_GPa=s["B_eq_GPa"])
                               for r, s in zip(copper, structure)])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, values, target, label in zip(axes,
            [copper[:, 2], structure["a_eq_A"], structure["B_eq_GPa"]],
            [4.3, 3.615, 140], ["D (10⁻⁹ m²/s)", "Lattice constant (Å)", "Bulk modulus (GPa)"]):
        ax.plot(copper[:, 0], values, lw=0.7)
        ax.axhline(target, color="tab:orange", ls="--", label="Target")
        ax.set(xlabel="Iteration", ylabel=label)
        ax.legend(fontsize=8)
    save(fig, "copper_training")
    first, second = np.loadtxt(folder / "07081937.out"), np.loadtxt(folder / "07091335.out")
    second[:, 0] += RESTART
    # Iteration 450 appears in both logs; keep the continuation's measurement.
    water = np.vstack([first[:RESTART], second])
    table("water_training", [dict(iteration=int(r[0]), D=r[2], OO_RDF_RMSE=np.sqrt(r[-1])) for r in water])
    f1, f2 = np.loadtxt(folder / "07081937.ccsd.out"), np.loadtxt(folder / "07091335.ccsd")
    force_x = np.r_[np.arange(len(f1))*10, RESTART+np.arange(len(f2))*10]
    table("archived_force_RMSE", [dict(iteration=int(i), RMSE=float(v)) for i, v in zip(force_x, np.r_[f1, f2])])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, x, y, label in zip(axes, [water[:, 0], water[:, 0], force_x],
                              [water[:, 2], np.sqrt(water[:, -1]), np.r_[f1, f2]],
                              ["D (10⁻⁹ m²/s)", "O–O RDF RMSE", "Archived force RMSE (eV/Å)"]):
        ax.plot(x, y, lw=0.8)
        ax.set(xlabel="Iteration", ylabel=label)
    axes[0].axhline(2.3, color="tab:orange", ls="--")
    save(fig, "water_training")


def rdf():
    with np.load(DATA / "transport/T298.15K/nep_rdf.npz") as archive:
        r = archive["r"]
        models = ["param-0", "param-680"]
        curves = {m: [archive[m], archive[m+"__gOH"], archive[m+"__gHH"]] for m in models}
    skinner = (DATA / "transport/g_OO_Skinner2014.txt").read_text().splitlines()
    header = next(i for i, line in enumerate(skinner) if line.startswith("T(K)"))
    labels = skinner[header].strip().split("\t")
    column = next(i for i in range(1, len(labels), 2) if labels[i] == "299.50")
    oo = np.loadtxt(DATA / "transport/g_OO_Skinner2014.txt", skiprows=header+2)
    soper = np.genfromtxt(DATA / "validation/soper2013_table5_0to6A.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    rows = []
    for index, (ax, pair, lower) in enumerate(zip(axes, ["OO", "OH", "HH"], [0, 1.3, 2.0])):
        for model in models:
            y = curves[model][index]
            ax.plot(r, y, label=model)
            rows.extend(dict(model=model, pair=pair, r_A=float(x), g=float(v)) for x, v in zip(r, y))
        ex, ey = (oo[:, 0], oo[:, column]) if index == 0 else (soper["r_A"], soper["g"+pair])
        ax.plot(ex, ey, "--", color="black", label="Experiment")
        selected = (r >= lower) & (r <= 6)
        max_y = max(float(curves[m][index][selected].max()) for m in models)
        ax.set(xlim=(lower, 6), ylim=(0, max_y*1.1), xlabel="r (Å)", ylabel=f"g{pair}(r)")
        ax.legend(fontsize=7)
    table("water_RDF", rows)
    save(fig, "water_RDF")


def toy_archive():
    with np.load(DATA / "validation/toy_validation.npz") as archive:
        sizes = archive["direct_ks"]
        fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
        rows = []
        for method, key in [("PathGrad", "path_batches"), ("Finite difference", "fd_batches"),
                            ("Trajectory differentiation", "direct_batches")]:
            batches = archive[key]
            ax.errorbar(sizes, batches.mean(1), yerr=batches.std(1, ddof=1), marker="o", label=method)
            rows.extend(dict(method=method, trajectories=int(k), batch=b, gradient=float(value))
                        for k, group in zip(sizes, batches) for b, value in enumerate(group))
        ax.set(xlabel="Trajectories per batch", ylabel="Diffusion gradient", xscale="log",
               title="Archived paper toy batches (mean ± SD)")
        ax.legend(fontsize=8)
        table("archived_toy", rows)
        save(fig, "archived_toy")


def run():
    report = transport()
    training()
    rdf()
    toy_archive()
    diagnostics(OUT)
    report.update(status="pass", scope="Reanalysis of stored curves and logs; no new MD or training.",
                  derived_only=["force RMSE", "Cu lattice/bulk history", "water gradient/VACF/SI summaries"])
    write_json(OUT / "verification.json", report)
    print(f"Archived analysis complete: {report['groups']} transport groups checked", flush=True)


if __name__ == "__main__":
    run()
