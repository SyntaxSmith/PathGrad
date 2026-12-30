"""Paper toy dynamics, extracted from figures/compute_toy_data.py.

The quick example changes only the number of trajectories and time steps.
"""
import jax
import jax.numpy as jnp
from jax import grad, jvp, vmap
from jax.lax import scan, stop_gradient

DT, GAMMA, MASS, TEMP = 5e-3, 0.5, 1.0, 1.0
N_STEPS = 2000
THETA0, EPS_FD = 0.5, 0.02
X0 = jnp.array([0.0, 0.0])
V0 = jnp.array([0.0, 0.0])
NOISE = jnp.sqrt(2.0 * GAMMA * DT * TEMP / MASS)


def potential(x, theta):
    return -(jnp.cos(jnp.pi * x[..., 0]) + jnp.cos(jnp.pi * x[..., 1])) * theta


def simulate(theta, key, use_action=True):
    def step(carry, k):
        x, v = carry
        xi = jax.random.normal(k, x.shape)
        x = x + v * DT
        x_eval = stop_gradient(x) if use_action else x
        force = -grad(potential)(x_eval, theta)
        v = v + (force - GAMMA * v) * DT + NOISE * xi
        return (x, v), x
    return scan(step, (X0, V0), jax.random.split(key, N_STEPS))[1]


def simulate_with_action(theta, key):
    def step(carry, k):
        x, v, action = carry
        xi = jax.random.normal(k, x.shape)
        x = x + v * DT
        force = -grad(potential)(stop_gradient(x), theta)
        v = v + (force - GAMMA * v) * DT + NOISE * xi
        return (x, v, action + jnp.sum(force * xi)), x
    (_, _, action), xs = scan(step, (X0, V0, 0.0), jax.random.split(key, N_STEPS))
    return xs, action


def D_of(xs):
    return jnp.sum((xs[:, -1, :] - X0) ** 2, axis=-1) / (4.0 * N_STEPS * DT)


def batch_data(theta, keys):
    xs, actions = vmap(lambda k: simulate_with_action(theta, k))(keys)
    return xs, actions, D_of(xs)


def batch_direct(theta, keys):
    xs = vmap(lambda k: simulate(theta, k, use_action=False))(keys)
    ds = D_of(xs)
    return jnp.mean(ds), ds


def matched_estimators(keys):
    (_, ds), (daction, _) = jvp(lambda t: batch_data(t, keys)[1:],
                               (THETA0,), (1.0,))
    score = daction * jnp.sqrt(DT / (2.0 * GAMMA * TEMP * MASS))
    path = jnp.mean((ds - ds.mean()) * (score - score.mean()))
    lo = batch_data(THETA0 - EPS_FD, keys)[2].mean()
    hi = batch_data(THETA0 + EPS_FD, keys)[2].mean()
    _, (direct, _) = jvp(lambda t: batch_direct(t, keys), (THETA0,), (1.0,))
    return path, (hi-lo)/(2*EPS_FD), direct
