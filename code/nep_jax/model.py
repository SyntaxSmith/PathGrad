"""
NEP (Neuroevolution Potential) model in JAX/Flax.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Tuple, Dict, Any

from .descriptor import radial_descriptor, angular_descriptor
from .nn import PerSpeciesNN, PerSpeciesNNFunctional
from .cells import neighbors


class NEP(nn.Module):
    """
    NEP4 model in JAX/Flax - faithful to GPUMD CUDA implementation.
    
    This version uses pre-filtered edges for JIT compatibility.
    
    Args:
        n_species: Number of atom types
        n_radial: Number of radial functions
        n_angular: Number of angular functions
        n_basis_radial: Radial Chebyshev basis size
        n_basis_angular: Angular Chebyshev basis size
        l_max: Maximum angular momentum
        cutoff_radial: Radial cutoff
        cutoff_angular: Angular cutoff
        neuron: Hidden layer width
        use_4body: Enable C4B 4-body descriptor
        use_5body: Enable C5B 5-body descriptor
    """
    n_species: int = 3
    n_radial: int = 5
    n_angular: int = 5
    n_basis_radial: int = 9
    n_basis_angular: int = 9
    l_max: int = 4
    cutoff_radial: float = 6.0
    cutoff_angular: float = 4.0
    neuron: int = 30
    use_4body: bool = True
    use_5body: bool = False
    
    def setup(self):
        """Initialize model components."""
        # Calculate descriptor dimension
        num_L = self.l_max
        if self.use_4body:
            num_L += 1
        if self.use_5body:
            num_L += 1
        self.num_L = num_L
        self.n_angular_desc = self.n_angular * num_L
        self.n_descriptors = self.n_radial + self.n_angular_desc
        
        # Per-species neural network
        self.readout = PerSpeciesNN(
            n_input=self.n_descriptors,
            n_hidden=self.neuron,
            n_species=self.n_species,
            name="nn"
        )
    
    @nn.compact
    def __call__(
        self,
        positions: jnp.ndarray,
        species: jnp.ndarray,
        lattice : float,
        n_edges_r : int,
        n_edges_a : int,
        n_cell : int,
        cell_capacity : int,
        shift_cell : jnp.ndarray,
        disable_cell : bool = True
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Forward pass computing energy and forces.
        
        Args:
            positions: (n_atoms, 3) atom positions
            species: (n_atoms,) species indices
            edge_index_radial: (2, n_edges_r) radial edge indices
            edge_index_angular: (2, n_edges_a) angular edge indices
            
        Returns:
            (energy, forces, descriptors) where:
            - energy: scalar total energy
            - forces: (n_atoms, 3) forces
            - descriptors: (n_atoms, n_descriptors) computed descriptors
        """
        n_atoms = positions.shape[0]
        
        # Get parameters
        radial_coeffs = self.param(
            'radial_coeffs',
            nn.initializers.normal(stddev=0.1),
            (self.n_species, self.n_species, self.n_radial, self.n_basis_radial)
        )
        angular_coeffs = self.param(
            'angular_coeffs',
            nn.initializers.normal(stddev=0.1),
            (self.n_species, self.n_species, self.n_angular, self.n_basis_angular)
        )
        q_scaler = self.param('q_scaler', nn.initializers.ones, (self.n_descriptors,))
        
        # Compute radial descriptors

        idx_i, idx_j, _ = neighbors(positions / lattice,
                                    n_cell,
                                    self.cutoff_radial / lattice,
                                    cell_capacity,
                                    n_edges_r,
                                    disable_cell,
                                    shift_cell)

        r_ij = (positions[idx_j] - positions[idx_i] + lattice / 2) % lattice - lattice / 2

        r_ij = self.perturb("r_ij_0", r_ij)

        distances = jnp.sqrt(jnp.sum(r_ij**2, axis=-1) + 1e-12)
        
        q_radial = radial_descriptor(
            distances,
            species[idx_i],
            species[idx_j],
            idx_i,
            n_atoms,
            radial_coeffs,
            self.cutoff_radial,
        )
        
        # Compute angular descriptors

        angular_mask = (distances < self.cutoff_angular) & (idx_i != n_atoms)
        angular_idx = jnp.where(angular_mask, angular_mask.cumsum() - 1, n_edges_a)
        gather_angular = lambda x: jnp.zeros(n_edges_a, dtype=int).at[:].set(n_atoms).at[angular_idx].set(x)
        idx_i, idx_j = map(gather_angular, (idx_i, idx_j))

        r_ij = (positions[idx_j] - positions[idx_i] + lattice / 2) % lattice - lattice / 2

        distances = jnp.sqrt(jnp.sum(r_ij**2, axis=-1) + 1e-12)
        
        # Add epsilon to prevent division by zero in unit vectors
        unit_vectors = r_ij / (distances[:, None] + 1e-12)
        
        q_angular, V = angular_descriptor(
            distances,
            unit_vectors,
            species[idx_i],
            species[idx_j],
            idx_i,
            n_atoms,
            angular_coeffs,
            self.cutoff_angular,
            self.l_max,
            self.use_4body,
            self.use_5body,
        )
        
        # Concatenate descriptors
        descriptors = jnp.concatenate([q_radial, q_angular], axis=-1)
        descriptors_scaled = descriptors * q_scaler
        
        # Compute per-atom energies
        E_atom = self.readout(descriptors_scaled, species)
        energy = jnp.sum(E_atom)
        
        return energy
