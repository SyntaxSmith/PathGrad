"""
Radial and angular descriptors for NEP.
"""
import jax
import jax.numpy as jnp
from jax import vmap
from typing import Tuple

from .basis import chebyshev_basis
from .constants import C3B, C4B, C5B, Z_COEFFICIENT


def compute_z_components(L: int, unit_vectors: jnp.ndarray) -> jnp.ndarray:
    """
    Compute Z-components (spherical harmonic expansion) for given L.
    
    Args:
        L: Angular momentum (1-8)
        unit_vectors: (n_edges, 3) array of unit vectors (x, y, z)
        
    Returns:
        (n_edges, 2*L+1) array of Z-components
    """
    x = unit_vectors[:, 0]
    y = unit_vectors[:, 1]
    z = unit_vectors[:, 2]
    
    # Precompute z powers
    z_pow = [jnp.ones_like(z)]
    for k in range(1, L + 1):
        z_pow.append(z * z_pow[-1])
    
    Z = Z_COEFFICIENT[L]
    
    # Initialize real and imaginary parts for complex multiplication
    real_part = x.copy()
    imag_part = y.copy()
    
    components = []
    for n1 in range(L + 1):
        # Determine starting n2 based on parity
        n2_start = 0 if (L + n1) % 2 == 0 else 1
        
        # Compute z_factor = sum_{n2} Z[n1, n2] * z^{n2}
        z_factor = jnp.zeros_like(x)
        for n2 in range(n2_start, L - n1 + 1, 2):
            z_factor = z_factor + Z[n1, n2] * z_pow[n2]
        
        if n1 == 0:
            components.append(z_factor)
        else:
            components.append(z_factor * real_part)
            components.append(z_factor * imag_part)
            
            # Update (x + iy)^n via complex multiplication
            new_real = x * real_part - y * imag_part
            new_imag = x * imag_part + y * real_part
            real_part, imag_part = new_real, new_imag
    
    return jnp.stack(components, axis=-1)


def radial_descriptor(
    distances: jnp.ndarray,
    species_i: jnp.ndarray,
    species_j: jnp.ndarray,
    edge_to_atom: jnp.ndarray,
    n_atoms: int,
    coefficients: jnp.ndarray,
    cutoff: float,
) -> jnp.ndarray:
    """
    Compute NEP radial descriptors.
    
    q_n = sum_j sum_k c[t_i, t_j, n, k] * fn_k(r_ij)
    
    Args:
        distances: (n_edges,) distances
        species_i: (n_edges,) species of center atoms
        species_j: (n_edges,) species of neighbor atoms
        edge_to_atom: (n_edges,) mapping from edges to center atom indices
        n_atoms: Total number of atoms
        coefficients: (n_species, n_species, n_radial, n_basis) radial coefficients
        cutoff: Radial cutoff
        
    Returns:
        (n_atoms, n_radial) radial descriptors
    """
    n_radial = coefficients.shape[2]
    
    # Compute Chebyshev basis: (n_edges, n_basis)
    basis = chebyshev_basis(distances, coefficients.shape[3], cutoff)
    
    # Get coefficients for each edge: (n_edges, n_radial, n_basis)
    c = coefficients[species_i, species_j]
    
    # Compute gn = sum_k c[n,k] * fn_k: (n_edges, n_radial)
    gn = jnp.einsum('nrb,nb->nr', c, basis)
    
    # Scatter-add to center atoms
    # Initialize zeros
    q_radial = jnp.zeros((n_atoms, n_radial), dtype=distances.dtype)
    
    # Use segment_sum for scatter-add operation
    q_radial = jax.ops.segment_sum(gn, edge_to_atom, n_atoms)
    
    return q_radial


def angular_descriptor(
    distances: jnp.ndarray,
    unit_vectors: jnp.ndarray,
    species_i: jnp.ndarray,
    species_j: jnp.ndarray,
    edge_to_atom: jnp.ndarray,
    n_atoms: int,
    coefficients: jnp.ndarray,
    cutoff: float,
    l_max: int,
    use_4body: bool = True,
    use_5body: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute NEP angular descriptors (C3B, C4B, C5B) and equivariant vectors.
    
    Args:
        distances: (n_edges,) distances
        unit_vectors: (n_edges, 3) unit vectors
        species_i: (n_edges,) species of center atoms
        species_j: (n_edges,) species of neighbor atoms
        edge_to_atom: (n_edges,) mapping from edges to center atom indices
        n_atoms: Total number of atoms
        coefficients: (n_species, n_species, n_angular, n_basis) angular coefficients
        cutoff: Angular cutoff
        l_max: Maximum angular momentum
        use_4body: Whether to include 4-body descriptors
        use_5body: Whether to include 5-body descriptors
        
    Returns:
        (q_angular, V) where:
        - q_angular: (n_atoms, n_angular * num_L) angular descriptors
        - V: (n_atoms, n_angular, 3) equivariant vector features
    """
    n_angular = coefficients.shape[2]
    
    # Compute Chebyshev basis
    basis = chebyshev_basis(distances, coefficients.shape[3], cutoff)
    
    # Get coefficients for each edge
    c = coefficients[species_i, species_j]
    
    # Compute gn = sum_k c[n,k] * fn_k
    gn = jnp.einsum('nab,nb->na', c, basis)
    
    # Compute equivariant vectors V_i^n = sum_j gn(r_ij) * r_hat_ij
    V_contrib = gn[:, :, None] * unit_vectors[:, None, :]  # (n_edges, n_angular, 3)
    V = jax.ops.segment_sum(V_contrib, edge_to_atom, n_atoms)  # (n_atoms, n_angular, 3)
    
    # Compute C3B angular descriptors for each L
    s_by_L = {}
    q_list = []
    
    for L in range(1, l_max + 1):
        # Compute Z-components for this L
        z_comp = compute_z_components(L, unit_vectors)  # (n_edges, 2*L+1)
        
        # Compute s_contrib = gn * z_comp
        s_contrib = gn[:, :, None] * z_comp[:, None, :]  # (n_edges, n_angular, 2*L+1)
        
        # Accumulate s for each center atom
        s = jax.ops.segment_sum(s_contrib, edge_to_atom, n_atoms)  # (n_atoms, n_angular, 2*L+1)
        s_by_L[L] = s
        
        # Compute C3B power spectrum: q_L = sum_k C3B[k] * s_k^2
        base = L * L - 1
        c3b_L = C3B[base:base + 2 * L + 1]
        
        s_sq = s * s  # (n_atoms, n_angular, 2*L+1)
        # q_L = c3b_L[0] * s_sq[..., 0] + 2 * sum_{k>0} c3b_L[k] * s_sq[..., k]
        q_L = c3b_L[0] * s_sq[..., 0] + 2.0 * jnp.sum(c3b_L[1:] * s_sq[..., 1:], axis=-1)
        q_list.append(q_L)
    
    # C4B 4-body descriptor (requires L >= 2)
    if use_4body and l_max >= 2:
        s2 = s_by_L[2]  # (n_atoms, n_angular, 5)
        
        # C4B formula from GPUMD
        # q_4b = C4B[0] * s[0]^3 + C4B[1] * s[0] * (s[1]^2 + s[2]^2)
        #      + C4B[2] * s[0] * (s[3]^2 + s[4]^2)
        #      + C4B[3] * s[3] * (s[2]^2 - s[1]^2)
        #      + C4B[4] * s[1] * s[2] * s[4]
        q_4b = (
            C4B[0] * s2[..., 0] ** 3
            + C4B[1] * s2[..., 0] * (s2[..., 1] ** 2 + s2[..., 2] ** 2)
            + C4B[2] * s2[..., 0] * (s2[..., 3] ** 2 + s2[..., 4] ** 2)
            + C4B[3] * s2[..., 3] * (s2[..., 2] ** 2 - s2[..., 1] ** 2)
            + C4B[4] * s2[..., 1] * s2[..., 2] * s2[..., 4]
        )
        q_list.append(q_4b)
    
    # C5B 5-body descriptor
    if use_5body:
        s1 = s_by_L[1]  # (n_atoms, n_angular, 3)
        
        # C5B formula from GPUMD
        # q_5b = C5B[0] * s[0]^4 + C5B[1] * s[0]^2 * (s[1]^2 + s[2]^2) + C5B[2] * (s[1]^2 + s[2]^2)^2
        s0_sq = s1[..., 0] ** 2
        s12_sq = s1[..., 1] ** 2 + s1[..., 2] ** 2
        q_5b = C5B[0] * s0_sq ** 2 + C5B[1] * s0_sq * s12_sq + C5B[2] * s12_sq ** 2
        q_list.append(q_5b)
    
    q_angular = jnp.concatenate(q_list, axis=-1)  # (n_atoms, n_angular * num_L)
    
    return q_angular, V
