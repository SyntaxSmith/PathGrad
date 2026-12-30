"""Paper 512-molecule NEP water model, with bundled input paths."""
import jax
import jax.numpy as jnp
import scipy.constants as constants

jax.config.update("jax_enable_x64", True)

from nep_jax import load_nep_model
from nep_jax.cells import get_shift
from paths import DATA

ASSETS = DATA / "water"
TEMPERATURE_K, INITIAL_TEMPERATURE_K = 290, 300
kelvin = constants.Boltzmann / constants.electron_volt
temperature = TEMPERATURE_K * kelvin
initial_temperature = INITIAL_TEMPERATURE_K * kelvin


def load():
    param, model = load_nep_model(str(ASSETS / "water.txt"))
    param = {"params": param}
    with jnp.load(ASSETS / "water-300K-0424.npz") as initial:
        box = initial["L"] * 2
    # Original medium.py ordering: each H2O site is replicated eight times.
    species = jnp.zeros((64, 3, 8), int).at[:, 0].set(1).flatten()
    positions = jnp.load(ASSETS / "water-300K-medium-0708.npy")
    atomic_mass = constants.atomic_mass / (constants.electron_volt*constants.femto**2/constants.angstrom**2)
    mass = jnp.array([1.00784, 15.999])[species][:, None]*atomic_mass
    kwargs = dict(n_edges_r=91*1536, n_edges_a=27*1536, n_cell=4, cell_capacity=40,
                  disable_cell=False, shift_cell=get_shift(model.cutoff_radial/box, 4))
    energy = lambda p, x: model.apply(p, x, species, lattice=box, **kwargs)
    return param, positions, mass, species, box, energy


def make_rdf_update(species, box):
    """O–O RDF loss and configurational gradient from per-frame dE/dθ (frame axis last)."""
    with jnp.load(ASSETS / "rdf.npz") as reference:
        radii, target = reference["r"], reference["rdf"]
    oxygen_indices = jnp.where(species == 1)[0]

    def rdf(x):
        x = x[oxygen_indices]
        n = x.shape[0]
        i, j = jnp.triu_indices(n, 1)
        distances = jnp.linalg.norm((x[i]-x[j]+box/2) % box-box/2, axis=-1)
        width = 0.1
        y = jnp.exp(-(distances[..., None]-radii)**2/(2*width*width)).sum(0)/width/jnp.sqrt(2*jnp.pi)
        return 2*y/n/(4*jnp.pi*radii**2)/(n/box**3)

    @jax.jit
    def update(dE, frames):
        values = jax.vmap(rdf)(frames)
        residual = target-values.mean(0)
        centered = ((values-values.mean(0))*residual).mean(-1)
        gradient = jax.tree.map(lambda d: -(d*centered).mean(-1)/temperature, dE)
        return (residual**2).mean(), gradient
    return update
