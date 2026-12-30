# Manuscript figure guide

Run `MPLBACKEND=Agg python plots/render.py` from the repository root after [installing the dependencies](../README.md#quick-start). Each row below gives the output stem under `results/figures/`. The PDF and SVG files share the same stem. The [Figshare guide](https://figshare.com/ndownloader/files/73134406) maps the data archive to the same figures and tables.

| Figure | Output stem | Function | Input under `data/` |
| --- | --- | --- | --- |
| 1 | `prl_method` | [method](plot_method.py) | `figure_tables/toy_seed73.npz` |
| 2 | `water_gradient` | [gradient](plot_water.py) | `water_diagnostics/si_stability.csv` and `main_layout_abc.csv` |
| 3 | `prl_observables` | [observables](plot_observables.py) | `figure_tables/observables/` and `figure_tables/temperature/` |
| 4 | `water_temperature` | [temperature](plot_water.py) | `figure_tables/temperature/` |
| S1 | `figS_water_variance_components` | [water_variance](supplementary.py) | `water_diagnostics/si_stability.csv` |
| S2 | `fig02_copper` | [copper_training](supplementary.py) | `training/EAM_finetune.log` and `copper/structure_history.csv` |
| S3 | `fig03_water_optimization` | [water_training](supplementary.py) | Water training and force logs in `training/` |
| S4 | `prl_friction` | [friction](plot_friction.py) | `water_diagnostics/main_layout_abc.csv` |
| S5 | `liquid_water_vacf_2ps` | [vacf_panel](plot_vacf.py) | `water_diagnostics/oxygen_vacf_680.csv` |
| S6 | `figS02_transport_estimators` | [transport_estimators](supplementary.py) | `transport/T298.15K/` |
| S7 | `figS03_water_arrhenius` | [arrhenius](supplementary.py) | `figure_tables/temperature/` |

## Reading the data

- **Fig. 2 and S1.** The trajectory prefixes use all complete time origins with a fixed 1.00–1.99 ps lag window. The Fig. 2 inset uses one origin and fits the second half of each trajectory. The two 2 ps values therefore differ in sampling and estimator.
- **Fig. 3 and S3.** Fig. 3 shows independent evaluations at iterations 0, 200, 400 and 680. Fig. S3 follows the training logs through the restart at iteration 450 and includes that iteration once.
- **Fig. S4.** Panel a selects the PathGrad rows of panel `b` in the source table. Panel b uses the oxygen MSD diffusion estimates from panel `c`.
- **Fig. S5.** The oxygen VACF comes from five 40 ps trajectories of the iteration-680 model. The mass-weighted velocity of the entire box was removed before computing the correlations. The script checks the cumulative trapezoidal integral against the archived ratio at all 2,001 lag times. The ratio equals one at 2 ps by construction. The older `fig06_water_vacf.csv` is only used by the capsule diagnostic in `bash code/run analysis`.
- **Figs. S6 and S7.** The MSD fit covers 20–100 ps and the viscosity average covers 25–75 ps. For S7, the script fits the log of each observable against 1000/T and checks all nine activation energies against the values reported to two decimals.
