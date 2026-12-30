# Verification — updated 2026-11-11

Completed in a fresh `pathgrad-review` conda environment, Python 3.11, with the
packages pinned in `code/requirements.txt`. `pip check` reports no broken
requirements.

| Check | Result |
|---|---|
| Default `bash code/run` | Passed in 9.8 s on Apple Silicon CPU |
| Code Ocean Reproducible Run (CPU) | Default workflow passed in 37.7 s (Python 3.12.8, packages from `requirements.txt`); Cu iteration-0 *D* agrees with the macOS run to 4e-16 relative, iteration 2 to 3e-7; same transport discrepancy 2.82e-5 |
| Fresh toy | 3 batches × 256 trajectories × 200 steps; finite estimates |
| Paper toy protocol | K = 30 and 100 batches reproduce the archived toy batches to float32 round-off |
| Conditional A–BO score | Matches fixed-path Gaussian log-density derivative |
| Archived transport analysis | 24 model/temperature/quantity groups, 120 trajectory scalars |
| Scalar archive agreement | Maximum relative discrepancy 2.82e-5; tolerance 1e-4 |
| Cu training | 3 updates, 2 replicas; finite states and nonzero updates |
| Water training | 3 updates, 2 replicas, 512 molecules; passed in 460 s; nonzero updates |
| Code Ocean GPU Cloud Workstation | Snapshot 4395332: 3 water updates, 2 replicas on Tesla T4; 228.8 s total, 225.4 s training; all metrics finite and update norms positive |
| Code Ocean GPU Reproducible Run | Run 4396432: default 3 water updates, 2 replicas, `cuda:0`; 235.9 s total, 231.5 s training; platform time 8 min 33 s; all metrics finite and update norms 0.01735035, 0.01498422, 0.04678588 |
| Scientific source comparison | Cu energy/gradient and structural loss/gradient, water energy/gradient, RDF loss/gradient, preconditioner, species/masses/box, and diffusion observable agree with archived definitions |
| Input integrity | All 40 copied files match their recorded SHA256 hashes; in the 13 transport archives only the metadata strings were changed (translated to English, cluster paths removed), and their numerical data equal the sources |

Both training paths were exercised, including the optimizer update and checkpoint
write; these checks are more than model import or forward-only tests. Every
recorded parameter update norm was positive. These short runs establish execution,
not scientific convergence or superiority of any method.

The source comparison uses identical inputs and the archived definitions: the
c203c2b Cu `run.py`/`EAM.py` and the 6291a49 water `run_water.py` (`direct=False`)
and `medium.py`. The water RDF gradient and preconditioner share one parameter
gradient over the sampled frames; against the archived functions the RDF loss is
identical and the gradient and preconditioner agree to floating-point round-off.
The Cu demonstration output is bitwise identical to the previous package version,
and the first water update is bitwise identical as well.

The Cu state was equilibrated with initialization seed 42 before being bundled.
Its 64 replicas contain 256 atoms each. The default demonstration takes the first
two replicas and uses training seed 41. Water uses training seed 42 and two of the
64 bundled 1,536-atom configurations. On these configurations the NEP neighbor
lists stay below their fixed capacities (largest radial count 138,246 of 139,776).

The portable drivers remove import-time simulations, cluster paths, Fire/Git
requirements and unbounded training loops. The water driver exposes only the
paper diffusion-plus-RDF PathGrad configuration; direct differentiation, pressure
fitting and proximal variants are not exposed. The figures are numerical review
plots, not replacements for the manuscript's publication layouts. The analysis
retains small differences between stored curves and separately exported scalar
summaries; it does not claim byte-identical scalar regeneration.

Water training passed with native macOS ARM64 wheels and on a Code Ocean Tesla T4
Cloud Workstation (driver 525.147.05, Python 3.12.4, JAX/jaxlib 0.4.38, Flax 0.10.4),
followed by a successful Reproducible Run using the pinned capsule environment.
The GPU environment's `pip check` passed. Two parameterized JIT decorators now use
`functools.partial`; the A–BO conditional path-score check also passed after this change.
The Code Ocean CPU run covers the default workflow including Cu training. The small
Cu differences between platforms grow over the 3,000 MD steps as expected for chaotic
dynamics. Full-batch 64-replica
training, full historical convergence, the entire `toy --paper` grid, and fresh
GPUMD transport/variance experiments were not run during packaging.
