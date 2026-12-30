"""Bounded paper water training: all-atom diffusion + oxygen RDF."""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from langevin_reweight import langevin
from observables import diffusion
from paths import RESULTS
from records import require_finite, write_csv, write_json
import water_model as model

# 6291a49 run_water.py, direct=False, launched with --diffusion_gamma=1e-3
# --diffusion_lr=1e-3 --diffusion_target=2.3 --rdf_lr=1e-2.
DT, EQ_GAMMA, EQ_STEPS = 1.0, 1e-2, 1000
GAMMA, STEPS, MSD_START, FRAME_STRIDE = 1e-3, 2000, 1000, 100
TARGET, LR_D, LR_RDF = 2.3, 1e-3, 1e-2
PROTOCOL = dict(dt_fs=DT, temperature_K=model.TEMPERATURE_K,
                initial_velocity_temperature_K=model.INITIAL_TEMPERATURE_K,
                equilibration_gamma_fs_inverse=EQ_GAMMA, equilibration_steps_per_update=EQ_STEPS,
                gamma_fs_inverse=GAMMA, trajectory_steps=STEPS, msd_start=MSD_START,
                rdf_frame_stride=FRAME_STRIDE,
                observable="single-origin all-atom MSD, no COM subtraction", normalization="1/K",
                diffusion_target=TARGET, diffusion_lr=LR_D, rdf_lr=LR_RDF)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="two MD steps only; CPU supported")
    parser.add_argument("--out", type=Path, default="water", help="folder under the results directory")
    args = parser.parse_args(argv)
    if args.updates < 1 or not 2 <= args.replicas <= 64:
        parser.error("updates >= 1 and 2 <= replicas <= 64 are required")
    if not args.check and not any(d.platform == "gpu" for d in jax.devices()):
        print("Water training on CPU; an NVIDIA GPU is recommended for larger batches.", flush=True)
    out = RESULTS / args.out
    param, positions, mass, species, box, energy = model.load()
    x = positions[:args.replicas]
    key = jax.random.key(args.seed)
    key, subkey = jax.random.split(key)
    v = jax.random.normal(subkey, x.shape)*jnp.sqrt(model.initial_temperature/mass)
    energy_grad = jax.jit(jax.vmap(jax.grad(energy), in_axes=(None, 0), out_axes=-1))
    started = time.perf_counter()
    if args.check:
        _, _, score, xs = langevin(energy, param, x, v, key, DT, GAMMA, model.temperature, mass, 2)
        require_finite(*jax.tree.leaves(score), xs)
        report = dict(status="pass", mode="two-step setup check, no training update",
                      atoms=int(x.shape[1]), replicas=args.replicas,
                      parameters=sum(p.size for p in jax.tree.leaves(param)),
                      seconds=time.perf_counter()-started)
        write_json(out / "check.json", report)
        print(report, flush=True)
        return
    rdf_update = model.make_rdf_update(species, box)
    rows = []
    for iteration in range(args.updates):
        key, subkey = jax.random.split(key)
        x, v, _, _ = langevin(energy, param, x, v, subkey, DT, EQ_GAMMA,
                              model.temperature, mass, EQ_STEPS, False, False)
        initial_score = jax.tree.map(lambda de: -de/model.temperature, energy_grad(param, x))
        key, subkey = jax.random.split(key)
        x, v, score, xs = langevin(energy, param, x, v, subkey, DT, GAMMA,
                                  model.temperature, mass, STEPS)
        values = diffusion(xs, DT, MSD_START)
        total_score = jax.tree.map(jnp.add, initial_score, score)
        grad_d = jax.tree.map(lambda s: (s*(values-values.mean())).mean(-1), total_score)
        # One dE/dθ pass over the sampled frames feeds both the RDF gradient and the preconditioner.
        frames = xs[::FRAME_STRIDE].reshape((-1,)+xs.shape[-2:])
        dE = energy_grad(param, frames)
        rdf_loss, grad_rdf = rdf_update(dE, frames)
        precond = jax.tree.map(lambda a: (a*a).mean(), dE)
        previous = param
        param = jax.tree.map(lambda p, gd, gr, pc: p+(TARGET-values.mean())*LR_D*gd/pc+LR_RDF*gr/pc,
                             param, grad_d, grad_rdf, precond)
        require_finite(*jax.tree.leaves(param), values, rdf_loss)
        update_norm = jnp.sqrt(sum(jnp.sum((a-b)**2) for a, b in zip(jax.tree.leaves(param), jax.tree.leaves(previous))))
        rows.append(dict(iteration=iteration, D=float(values.mean()),
                         D_SEM=float(values.std()/jnp.sqrt(args.replicas)),
                         temperature_K=float((v*v*mass).mean()/model.kelvin), OO_RDF_MSE=float(rdf_loss),
                         parameter_update_l2=float(update_norm)))
        write_csv(out / "metrics.csv", rows)
        print(rows[-1], flush=True)
        np.savez_compressed(out / "parameters.npz", *[np.asarray(p) for p in jax.tree.leaves(param)])
        np.savez_compressed(out / "state.npz", x=np.asarray(x), v=np.asarray(v),
                            key=jax.random.key_data(key), completed_updates=iteration+1)
    write_json(out / "settings.json", dict(
        PROTOCOL, updates=args.updates, replicas=args.replicas, seed=args.seed,
        seconds=time.perf_counter()-started, devices=[str(d) for d in jax.devices()],
        note="Fresh protocol rerun; not an exact replay of historical training checkpoints."))


if __name__ == "__main__":
    main()
