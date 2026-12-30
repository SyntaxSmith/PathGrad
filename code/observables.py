"""Original single-origin, all-atom diffusion observable used during training."""
from functools import partial
import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnums=(1, 2))
@partial(jax.vmap, in_axes=(1, None, None))
def diffusion(xs, dt, start):
    drift = ((xs[start:]-xs[0])**2).mean((1, 2)) / 2
    design = jnp.zeros((drift.size, 2)).at[:, 0].set(jnp.arange(drift.size)*dt).at[:, 1].set(1.0)
    coefficients, *_ = jnp.linalg.lstsq(design, drift)
    return coefficients[0] * 1e4  # Å²/fs to 10^-9 m²/s
