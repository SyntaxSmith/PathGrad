from jax import jit, random, grad, vmap, tree, vjp, remat
from jax.lax import scan
from jax.numpy import exp, sqrt, add, multiply, zeros

from functools import partial

@partial(jit, static_argnames=("energy_fn", "step", "returns_grad", "returns_path"))
def langevin(energy_fn, param, x, v, key, dt, gamma, T, M, step,
             returns_grad=True, returns_path=True):
    """
    perform langevin dynamcis simulation
    returns samples and the gradient of the probability of each sample
    """

    c0 = exp(-gamma * dt)
    c1 = sqrt(1 - c0**2) * sqrt(T / M)
    c2 = (1 - c0) / (gamma * M)
    c4 = sqrt((1 - c0) / ((1 + c0) * T * M)) / gamma

    @partial(vmap, in_axes=(None, 0, 0), out_axes=(0, -1))
    def F_and_dS(param, x, xi):
        F, F_vjp = vjp(lambda param: - grad(energy_fn, argnums=1)(param, x), param)
        dS, = F_vjp(xi * c4)
        return F, dS

    @remat
    def langevin_step(carry, key):
        x, v, dS = carry
        x += v * dt
        xi = random.normal(key, v.shape)
        F, dS_step = F_and_dS(param, x, xi)
        v = c0 * v + c1 * xi + c2 * F
        dS = tree.map(add, dS, dS_step)
        return (x, v, dS), x

    n_batch = x.shape[0]
    dS = tree.map(lambda x: zeros(x.shape + (n_batch,)), param)
    (x, v, dS), xs = scan(langevin_step, (x, v, dS), random.split(key, step))
    if not returns_grad:
        dS = None
    if not returns_path:
        xs = None
    return x, v, dS, xs
