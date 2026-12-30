"""
Chebyshev polynomial radial basis functions for NEP.
"""
import jax
import jax.numpy as jnp
from jax import vmap


def chebyshev_basis(distances: jnp.ndarray, n_basis: int, cutoff: float) -> jnp.ndarray:
    """
    Compute Chebyshev polynomial radial basis functions.
    
    Matches GPUMD's find_fn function exactly:
    - fn[0] = fc(d)
    - fn[k>=1] = (T_k(x) + 1) / 2 * fc(d)
    
    where x = 2*(d/rc - 1)^2 - 1  (quadratic transform)
          fc(d) = 0.5*cos(pi*d/rc) + 0.5
    
    Args:
        distances: (n_edges,) array of distances
        n_basis: Number of basis functions
        cutoff: Cutoff radius
        
    Returns:
        (n_edges, n_basis) array of basis function values
    """
    # Cosine cutoff function
    fc = 0.5 * (1.0 + jnp.cos(jnp.pi * distances / cutoff))
    fc = jnp.where(distances < cutoff, fc, 0.0)
    
    # Quadratic transform
    x = 2.0 * (distances / cutoff - 1.0) ** 2 - 1.0
    
    # Compute Chebyshev polynomials using recurrence
    # T_0(x) = 1, T_1(x) = x, T_k = 2*x*T_{k-1} - T_{k-2}
    half_fc = 0.5 * fc
    
    # Initialize with first basis function
    polys = [fc]  # k=0: just the cutoff function
    
    if n_basis > 1:
        # k=1: (T_1(x) + 1) / 2 * fc = (x + 1) / 2 * fc
        polys.append((x + 1.0) * half_fc)
    
    # Compute higher order polynomials using scan
    def body_fn(carry, _):
        t_prev2, t_prev1 = carry
        t_k = 2.0 * x * t_prev1 - t_prev2
        return (t_prev1, t_k), (t_k + 1.0) * half_fc
    
    if n_basis > 2:
        init = (jnp.ones_like(x), x)  # T_0, T_1
        _, higher_polys = jax.lax.scan(body_fn, init, None, length=n_basis - 2)
        polys.extend([higher_polys[i] for i in range(n_basis - 2)])
    
    return jnp.stack(polys, axis=-1)


def chebyshev_basis_and_derivative(distances: jnp.ndarray, n_basis: int, cutoff: float) -> tuple:
    """
    Compute Chebyshev basis functions and their derivatives w.r.t. distance.
    
    Args:
        distances: (n_edges,) array of distances
        n_basis: Number of basis functions
        cutoff: Cutoff radius
        
    Returns:
        (basis_values, basis_derivatives) where both are (n_edges, n_basis)
    """
    # Cosine cutoff and its derivative
    pi_over_rc = jnp.pi / cutoff
    cos_term = jnp.cos(jnp.pi * distances / cutoff)
    fc = 0.5 * (1.0 + cos_term)
    fcp = -0.5 * jnp.sin(jnp.pi * distances / cutoff) * pi_over_rc
    
    # Apply cutoff mask
    mask = distances < cutoff
    fc = jnp.where(mask, fc, 0.0)
    fcp = jnp.where(mask, fcp, 0.0)
    
    # Quadratic transform
    t = distances / cutoff - 1.0  # t = d/rc - 1
    x = 2.0 * t ** 2 - 1.0
    dx_dd = 4.0 * t / cutoff
    
    # For k=0: fn = fc, fn' = fcp
    fn_vals = [fc]
    fn_derivs = [fcp]
    
    if n_basis > 1:
        # k=1: fn = (x + 1) * fc / 2
        fn_vals.append((x + 1.0) * 0.5 * fc)
        # derivative: d/dx[(x+1)/2] * dx/dd * fc + (x+1)/2 * fcp
        fn_derivs.append(0.5 * dx_dd * fc + (x + 1.0) * 0.5 * fcp)
    
    # Higher orders using recurrence
    if n_basis > 2:
        t_prev2, t_prev1 = jnp.ones_like(x), x
        u_prev2, u_prev1 = jnp.ones_like(x), 2.0 * x  # Derivative polynomials
        
        for k in range(2, n_basis):
            # T_k = 2*x*T_{k-1} - T_{k-2}
            t_k = 2.0 * x * t_prev1 - t_prev2
            # U_{k-1} = 2*x*U_{k-2} - U_{k-3} where U is derivative of T
            u_k = 2.0 * x * u_prev1 - u_prev2
            
            # fn_k = (T_k + 1) * fc / 2
            fn_vals.append((t_k + 1.0) * 0.5 * fc)
            # fn_k' = U_{k-1} * dx/dd * fc + (T_k + 1) * fcp / 2
            fn_derivs.append(u_k * dx_dd * fc + (t_k + 1.0) * 0.5 * fcp)
            
            t_prev2, t_prev1 = t_prev1, t_k
            u_prev2, u_prev1 = u_prev1, u_k
    
    return jnp.stack(fn_vals, axis=-1), jnp.stack(fn_derivs, axis=-1)
