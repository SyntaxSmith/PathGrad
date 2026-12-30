"""Cu EAM and structural constraint from the c203c2b paper implementation.

Importing this module does not start equilibration or training.
"""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as physics

jax.config.update("jax_enable_x64", True)
kelvin = physics.Boltzmann / physics.electron_volt
mass = 6586
temperature = 1500 * kelvin

copper_param = {
    "F_C": jnp.array(5.21074295), "F_k": jnp.array(1.49145463),
    "psi_C": jnp.array([1.40044683, 502.976326, 11201.8480, 32027.0780]),
    "psi_k": jnp.array([1.62402973, 3.68892832, 4.70932877, 9.11475022]),
    "rho_C": jnp.array([2.36598585]), "rho_k": jnp.array([1.45103549]),
}
_leaves, _tree = jax.tree.flatten(copper_param)
_offsets = np.cumsum([leaf.size for leaf in _leaves])[:-1].tolist()


def unflatten_param(param):
    return jax.tree.unflatten(_tree, jnp.split(param, _offsets))


def fcc(n):
    lattice = jnp.indices((2*n,)*3).reshape(3, -1).T
    return lattice[lattice.sum(axis=-1) % 2 == 0] / (2*n)


constraint_r = fcc(4)
constraint_latvec = 4 * 3.615
bulk_modulus = 140e9 / (physics.electron_volt / physics.angstrom**3)
constraint_k = bulk_modulus * 9 * constraint_latvec


def EAM(param, latvec, r):
    param = unflatten_param(param)
    n = r.shape[0]
    i, j = jnp.triu_indices(n, 1)
    d = jnp.linalg.norm((r[i]-r[j]+0.5) % 1.0-0.5, axis=-1) * abs(latvec)
    def interp(name):
        return jnp.exp(-param[name+"_k"]*d[..., None]) @ param[name+"_C"]
    pair = interp("psi").sum()
    density = interp("rho")
    rho = jnp.zeros(n).at[i].add(density).at[j].add(density)
    embedded = ((jnp.exp(-param["F_k"]*rho)-1)*param["F_C"]).sum()
    return pair + embedded


def structural_constraint(param):
    energy = partial(EAM, param, r=constraint_r)
    force = jax.grad(energy)(constraint_latvec)
    curvature = jax.hessian(energy)(constraint_latvec)
    return (force**2).mean() + (curvature-constraint_k)**2


grad_structural_constraint = jax.jit(jax.value_and_grad(structural_constraint))
