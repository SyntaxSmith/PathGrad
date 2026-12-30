"""
Per-species neural network for NEP.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Callable


class PerSpeciesNN(nn.Module):
    """
    NEP per-species neural network readout with q_scaler normalization.
    
    Matches CUDA apply_ann_one_layer exactly:
        hidden = tanh(w0 * q - b0)   # SUBTRACTION
        energy = w1 * hidden - b1    # SUBTRACTION, b1 shared across species
    
    Attributes:
        n_input: Input dimension (number of descriptors)
        n_hidden: Hidden layer dimension (number of neurons)
        n_species: Number of atom species
    """
    n_input: int
    n_hidden: int
    n_species: int
    
    @nn.compact
    def __call__(self, q: jnp.ndarray, species: jnp.ndarray) -> jnp.ndarray:
        """
        Compute per-atom energies.
        
        Args:
            q: (n_atoms, n_input) descriptors (already normalized by q_scaler)
            species: (n_atoms,) species indices
            
        Returns:
            (n_atoms,) per-atom energies
        """
        n_atoms = q.shape[0]
        
        # Initialize parameters
        # w0: (n_species, n_hidden, n_input)
        w0 = self.param('w0', nn.initializers.kaiming_uniform(), 
                        (self.n_species, self.n_hidden, self.n_input))
        
        # b0: (n_species, n_hidden)
        b0 = self.param('b0', nn.initializers.zeros, (self.n_species, self.n_hidden))
        
        # w1: (n_species, n_hidden)
        w1 = self.param('w1', nn.initializers.kaiming_uniform(),
                        (self.n_species, self.n_hidden))
        
        # b1: shared output bias (scalar)
        b1 = self.param('b1', nn.initializers.zeros, ())
        
        # JIT-friendly approach: compute energies for all species, then select
        # hidden_all[sp, n, h] = tanh(q[n] @ w0[sp].T - b0[sp])
        # E_all[sp, n] = hidden_all[sp, n] @ w1[sp] - b1
        
        # Expand q for all species: (n_species, n_atoms, n_input)
        q_expanded = jnp.broadcast_to(q[None, :, :], (self.n_species, n_atoms, self.n_input))
        
        # Compute hidden for all: (n_species, n_atoms, n_hidden)
        hidden_all = jnp.tanh(
            jnp.einsum('sni,shi->snh', q_expanded, w0) - b0[:, None, :]
        )
        
        # Compute energies for all: (n_species, n_atoms)
        energies_all = jnp.einsum('snh,sh->sn', hidden_all, w1) - b1
        
        # Select based on species: (n_atoms,)
        energies = energies_all[species, jnp.arange(n_atoms)]
        
        return energies


class PerSpeciesNNFunctional:
    """
    Functional version of PerSpeciesNN for use with pre-loaded parameters.
    """
    
    def __init__(self, n_input: int, n_hidden: int, n_species: int):
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_species = n_species
    
    def __call__(self, params: dict, q: jnp.ndarray, species: jnp.ndarray) -> jnp.ndarray:
        """
        Compute per-atom energies from pre-loaded parameters.
        
        Args:
            params: Dictionary with keys 'w0', 'b0', 'w1', 'b1', 'q_scaler'
            q: (n_atoms, n_input) raw descriptors
            species: (n_atoms,) species indices
            
        Returns:
            (n_atoms,) per-atom energies
        """
        # Apply q_scaler normalization
        q_scaled = q * params['q_scaler']  # (n_atoms, n_input)
        
        n_atoms = q_scaled.shape[0]
        w0 = params['w0']
        b0 = params['b0']
        w1 = params['w1']
        b1 = params['b1']
        
        # JIT-friendly: compute for all species then select
        # Expand q for all species: (n_species, n_atoms, n_input)
        q_expanded = jnp.broadcast_to(q_scaled[None, :, :], (self.n_species, n_atoms, self.n_input))
        
        # Compute hidden for all: (n_species, n_atoms, n_hidden)
        hidden_all = jnp.tanh(
            jnp.einsum('sni,shi->snh', q_expanded, w0) - b0[:, None, :]
        )
        
        # Compute energies for all: (n_species, n_atoms)
        energies_all = jnp.einsum('snh,sh->sn', hidden_all, w1) - b1
        
        # Select based on species: (n_atoms,)
        energies = energies_all[species, jnp.arange(n_atoms)]
        
        return energies
