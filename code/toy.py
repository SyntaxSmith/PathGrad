"""Generate fresh toy trajectories and compare three gradient estimators."""
import argparse
import time

import jax
import numpy as np
import matplotlib.pyplot as plt

from paths import RESULTS
from records import require_finite, save_figure, write_csv, write_json
import toy_kernel as kernel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true",
                        help="paper time horizon, five batch sizes and five seeds each")
    args = parser.parse_args(argv)
    if args.paper:  # figures/compute_toy_data.py protocol and seed rule
        kernel.N_STEPS, sizes, batches, folder = 2000, [30, 100, 300, 1000, 2000], 5, "toy_paper"
    else:
        kernel.N_STEPS, sizes, batches, folder = 200, [256], 3, "toy"
    folder = RESULTS / folder
    rows = []
    started = time.perf_counter()
    estimate = jax.jit(kernel.matched_estimators)
    for size in sizes:
        for batch in range(batches):
            seed = 10000 + size + batch
            keys = jax.random.split(jax.random.key(seed), size)
            values = np.asarray(estimate(keys), dtype=float)
            require_finite(values)
            rows.append(dict(trajectories=size, batch=batch, seed=seed,
                             pathgrad=values[0], finite_difference=values[1], direct=values[2]))
        print(f"Toy: K={size}, {batches} batches complete", flush=True)
    write_csv(folder / "gradients.csv", rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    for field, label in [("pathgrad", "PathGrad"), ("finite_difference", "Finite difference"),
                         ("direct", "Trajectory differentiation")]:
        groups = [np.array([r[field] for r in rows if r["trajectories"] == k]) for k in sizes]
        ax.errorbar(sizes, [g.mean() for g in groups], yerr=[g.std(ddof=1) for g in groups],
                    marker="o", capsize=3, label=label)
    ax.set(xlabel="Trajectories per batch", ylabel="Diffusion gradient",
           title="Fresh toy simulation (mean ± batch SD)")
    ax.legend(fontsize=8)
    save_figure(fig, folder, "gradients")
    meta = dict(mode="paper protocol" if args.paper else "short CPU demonstration",
                steps=kernel.N_STEPS, dt=kernel.DT, gamma=kernel.GAMMA,
                theta=kernel.THETA0, finite_difference_epsilon=kernel.EPS_FD,
                batches=batches, batch_sizes=sizes, normalization="1/K, means within batch",
                seconds=time.perf_counter()-started, jax_version=jax.__version__,
                float64=jax.config.x64_enabled,
                note="Fresh stochastic estimates; quick mode is not a paper-scale result.")
    write_json(folder / "settings.json", meta)


if __name__ == "__main__":
    main()
