# PathGrad

Code and data for **Inferring Interatomic Potentials from Dynamical Observables without Differentiating Trajectories**.

Zhongyao Wang, Lun Song, Yakun Zeng, Xingao Gong, Rui Shi and Mao Su

PathGrad fits interatomic potentials to dynamical observables using the probability of a Langevin trajectory. This repository includes the Code Ocean examples for a two-dimensional toy model, liquid copper and liquid water, together with the scripts and inputs for all 11 manuscript figures.

[Quick start](#quick-start) · [Recreate the figures](#recreate-the-figures) · [Figshare dataset](https://figshare.com/articles/dataset/_/34981222) · [Download data (ZIP)](https://figshare.com/ndownloader/files/73134409) · [Verification](VERIFICATION.md)

## Quick start

The CPU example uses Python 3.11 and Bash. All required inputs are included in [data/](data/). Once the dependencies are installed, the examples run offline.

```bash
git clone https://github.com/SyntaxSmith/PathGrad.git
cd PathGrad
conda create -n pathgrad python=3.11 pip -y
conda activate pathgrad
python -m pip install -r code/requirements.txt
bash code/run
```

The default run takes about 10 seconds on the tested Apple Silicon CPU, excluding installation. It checks the path score, refits archived transport curves, generates fresh toy trajectories and performs three copper training updates with two replicas.

| Open this file | What to look for |
| --- | --- |
| `results/toy/gradients.png` | PathGrad, finite differences and trajectory differentiation on matched samples |
| `results/copper_demo/metrics.csv` | Three updates with nonzero `parameter_update_l2` |
| `results/analysis/verification.json` | Agreement between estimates from the archived curves and 120 stored scalar values |
| `results/kernel_check.json` | Error against the derivative of the fixed-path transition log density |

## Recreate the figures

```bash
MPLBACKEND=Agg python plots/render.py
```

The script writes PDF and SVG files to `results/figures/`. It reads the bundled data and takes no training steps. See [the figure guide](plots/README.md) for the output names, data sources and measurement definitions. The folder and file numbers in the Figshare archive retain the original analysis layout.

| Figures | Contents |
| --- | --- |
| 1–4 | Toy model, gradient fluctuations, water structure and transport, temperature transfer |
| S1–S3 | Gradient variance components, copper training and water training |
| S4–S5 | Langevin friction and oxygen velocity autocorrelation |
| S6–S7 | Transport estimators and Arrhenius analysis |

## Examples

Run individual tasks from the repository root.

```bash
# Check the A–BO Langevin path score
bash code/run check

# Compare gradient estimators on the toy system
bash code/run toy
bash code/run toy --paper

# Fit the copper EAM potential with a structural constraint
bash code/run copper --updates 3 --replicas 2

# Check the 512-molecule water model and path score in two MD steps
bash code/run water --check --out water_setup

# Fit the water NEP to diffusion and the O–O radial distribution function
bash code/run water --updates 3 --replicas 2

# Recompute the archived statistics and generate diagnostic plots
bash code/run analysis
```

The training commands start from the bundled configurations. They write metrics and the latest checkpoint to `results/copper/` or `results/water/`. Use `--out NAME` to choose a separate directory. Reusing a name overwrites earlier outputs. The short runs demonstrate parameter updates. Assessing convergence requires longer runs and independent evaluation.

**NVIDIA GPU.** The water example took about eight minutes on the tested CPU and four minutes on a Tesla T4. To reproduce the CUDA 12 capsule environment, use a separate Python 3.11 environment with [the GPU requirements](code/requirements-gpu.txt).

```bash
conda create -n pathgrad-gpu python=3.11 pip -y
conda activate pathgrad-gpu
python -m pip install -r code/requirements-gpu.txt
bash code/run_water
```

## Data and reproduction scope

The [Figshare archive](https://doi.org/10.6084/m9.figshare.34981222) provides the source tables, fitted copper parameters, GPUMD water models at iterations 0, 200, 400 and 680, training logs, transport curves and simulation inputs. The [dataset guide](https://figshare.com/ndownloader/files/73134406) maps the manuscript figures and tables to the files in the [ZIP archive](https://figshare.com/ndownloader/files/73134409). The examples and plotting scripts run without downloading the archive.

- [Toy estimators](code/toy_kernel.py) use the same random draws for the three methods. `--paper` runs 2,000 steps for five batch sizes and five batches per size.
- [Copper training](code/train_copper.py) projects the diffusion update onto the tangent plane of the structural constraint.
- [Water training](code/train_water.py) retains the original `1/K` covariance normalization, initial-state score and single-origin, all-atom MSD fit over 1.000–1.999 ps. The archived driver initializes velocities at 300 K and sets the Langevin thermostat to 290 K. The [NEP neighbor lists](code/water_model.py) use fixed capacities for the supplied setup. Exceeding them can silently drop neighbors, so check capacities before changing the density, cell or model.
- [Transport analysis](code/analysis.py) fits diffusion over 20–100 ps, averages running viscosity over 25–75 ps and integrates the H–H rotational correlation. It reports the sample standard deviation across five trajectories. The plots use stored curves and summaries. The raw GPUMD trajectories and variance bootstrap are outside this package.

<details>
<summary>Longer runs and Code Ocean layout</summary>

The commands below request 64 replicas and the historical update counts. Full-batch memory and runtime have not been benchmarked for this package. The archived water run restarted at iteration 450, while the command below starts a continuous run from the initial model.

```bash
bash code/run copper --updates 2383 --replicas 64 --out copper_long
bash code/run water --updates 680 --replicas 64 --out water_long
```

The [launcher](code/run) resolves `data/` and `results/` as siblings of `code/`. Set `PATHGRAD_DATA` and `PATHGRAD_RESULTS` to override those paths. In Code Ocean, put the contents of `code/` in **Code** and the contents of `data/` in **Data**. For the GPU capsule, replace the contents of `run` with [run_water](code/run_water) and install the GPU requirements.

</details>

## License and credits

The code is distributed under the [MIT License](LICENSE) and the accompanying data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [VERIFICATION.md](VERIFICATION.md) for the original CPU and GPU checks.

The starting water potential is the [SCAN NEP model](https://doi.org/10.5281/zenodo.18335947) of Fan et al., *J. Chem. Theory Comput.* **22**, 4787 (2026), trained on data from Xu et al., *J. Chem. Phys.* **158**, 204114 (2023). The O–O RDF target derives from Soper, *Chem. Phys.* **258**, 121 (2000). The experimental RDF comparisons use the 299.50 K O–O data of Skinner et al., *J. Chem. Phys.* **141**, 214507 (2014), and Soper, *ISRN Phys. Chem.* **2013**, 279463.
