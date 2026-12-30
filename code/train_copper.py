"""Bounded Cu training with the original PathGrad projection update."""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import copper_model as model
from langevin_reweight import langevin
from observables import diffusion
from paths import DATA, RESULTS
from records import require_finite, write_csv, write_json

# c203c2b run.py, launched as `run.py 1e-4 1e-6` (identity preconditioner).
DT, GAMMA, STEPS, MSD_START = 1.0, 1e-3, 1000, 500
TARGET, LR_D, LR_C = 4.3, 1e-4, 1e-6
PROTOCOL = dict(dt_fs=DT, gamma_fs_inverse=GAMMA, trajectory_steps=STEPS, msd_start=MSD_START,
                diffusion_target=TARGET, diffusion_lr=LR_D, constraint_lr=LR_C,
                preconditioner="identity")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out", type=Path, default="copper", help="folder under the results directory")
    args = parser.parse_args(argv)
    if args.updates < 1 or not 2 <= args.replicas <= 64:
        parser.error("updates >= 1 and 2 <= replicas <= 64 are required")
    out = RESULTS / args.out
    with np.load(DATA / "copper/initial_state.npz") as initial:
        x, v = jnp.asarray(initial["x"][:args.replicas]), jnp.asarray(initial["v"][:args.replicas])
        param, box = jnp.asarray(initial["param"]), float(initial["box_A"])
    energy = lambda p, positions: model.EAM(p, box, positions/box)
    energy_grad = jax.vmap(jax.grad(energy), in_axes=(None, 0), out_axes=-1)

    @jax.jit
    def pathgrad(p, positions, velocities, key):
        initial_score = -energy_grad(p, positions)/model.temperature
        xn, vn, score, xs = langevin(energy, p, positions, velocities, key, DT, GAMMA,
                                    model.temperature, model.mass, STEPS)
        values = diffusion(xs, DT, MSD_START)
        gradient = ((initial_score+score)*(values-values.mean())).mean(-1)
        return xn, vn, values, gradient

    started = time.perf_counter()
    key = jax.random.key(args.seed)
    rows = []
    for iteration in range(args.updates):
        key, subkey = jax.random.split(key)
        x, v, values, gd = pathgrad(param, x, v, subkey)
        constraint, gc = model.grad_structural_constraint(param)
        projected = gd - jnp.dot(gd, gc)*gc/jnp.dot(gc, gc)
        update = LR_D*(TARGET-values.mean())*projected - LR_C*gc
        param = param + update
        require_finite(x, v, param, values)
        rows.append(dict(iteration=iteration, D=float(values.mean()),
                         D_SEM=float(values.std()/jnp.sqrt(args.replicas)),
                         temperature_K=float((v*v*model.mass).mean()/model.kelvin),
                         structural_loss=float(constraint), parameter_update_l2=float(jnp.linalg.norm(update))))
        write_csv(out / "metrics.csv", rows)
        print(rows[-1], flush=True)
        np.savez_compressed(out / "checkpoint.npz", param=np.asarray(param),
                            x=np.asarray(x), v=np.asarray(v), key=jax.random.key_data(key),
                            completed_updates=iteration+1)
    write_json(out / "settings.json", dict(
        PROTOCOL, updates=args.updates, replicas=args.replicas, seed=args.seed,
        starting_state="included equilibrated 64-replica seed-42 state",
        seconds=time.perf_counter()-started, devices=[str(d) for d in jax.devices()],
        note="Protocol rerun; reduced replica/update counts do not reproduce the full training curve."))


if __name__ == "__main__":
    main()
