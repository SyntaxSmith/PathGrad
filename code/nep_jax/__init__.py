"""
NEP (Neuroevolution Potential) in JAX/Flax.

A faithful reimplementation of GPUMD's NEP4 architecture:
- Chebyshev radial basis with quadratic transform and cosine cutoff
- Spherical harmonic angular density with C3B/C4B/C5B body-order contractions
- Per-species neural network readout with q_scaler normalization

Example usage:
    from nep_jax import load_nep_model
    
    # Load model from NEP file
    model = load_nep_model('nep-water-SCAN.txt')
    
    # Compute energy and forces
    energy, forces = model(positions, species, edge_index, shifts)
"""

from .load import load_nep_model
from .model import NEP

__all__ = ["NEP", "parse_nep_file"]
