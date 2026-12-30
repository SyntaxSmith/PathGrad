"""
NEP potential file parser.
Parses GPUMD NEP potential files (e.g., nep-water-SCAN.txt).
"""
import numpy as np
from typing import Dict, Any, List


def parse_nep_file(filename: str) -> Dict[str, Any]:
    """
    Parse a NEP potential file and return configuration and parameters.
    
    Args:
        filename: Path to NEP potential file
        
    Returns:
        Dictionary with:
        - version: NEP version (3 or 4)
        - num_types: Number of atom types
        - elements: List of element symbols
        - cutoff_radial: Radial cutoff
        - cutoff_angular: Angular cutoff
        - n_max_radial: Max radial n (n_radial = n_max_radial + 1)
        - n_max_angular: Max angular n (n_angular = n_max_angular + 1)
        - basis_size_radial: Radial basis size
        - basis_size_angular: Angular basis size
        - l_max: Max angular momentum
        - use_4body: Whether to use 4-body descriptors
        - use_5body: Whether to use 5-body descriptors
        - num_neurons1: Number of neurons in hidden layer
        - num_neurons2: Number of neurons in output layer (0 for 1-layer)
        - radial_coeffs: Radial coefficients (n_species, n_species, n_radial, n_basis_radial)
        - angular_coeffs: Angular coefficients (n_species, n_species, n_angular, n_basis_angular)
        - w0: Hidden layer weights (n_species, num_neurons1, n_descriptors)
        - b0: Hidden layer biases (n_species, num_neurons1)
        - w1: Output layer weights (n_species, num_neurons1)
        - b1: Output bias (shared across species) scalar
        - q_scaler: Descriptor scaling factors (n_descriptors,)
    """
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    # Parse header line: "nep4 2 H O" or "nep3 2 H O"
    header = lines[0].strip().split()
    version = int(header[0].replace('nep', ''))
    num_types = int(header[1])
    elements = header[2:2+num_types]
    
    # Parse parameters line by line
    params = {}
    param_idx = 1
    
    # cutoff line: "cutoff 6 4 251 80"
    parts = lines[param_idx].strip().split()
    cutoff_radial = float(parts[1])
    cutoff_angular = float(parts[2])
    param_idx += 1
    
    # n_max line: "n_max 4 4"
    parts = lines[param_idx].strip().split()
    n_max_radial = int(parts[1])
    n_max_angular = int(parts[2])
    n_radial = n_max_radial + 1
    n_angular = n_max_angular + 1
    param_idx += 1
    
    # basis_size line: "basis_size 8 8"
    parts = lines[param_idx].strip().split()
    basis_size_radial = int(parts[1])
    basis_size_angular = int(parts[2])
    n_basis_radial = basis_size_radial + 1
    n_basis_angular = basis_size_angular + 1
    param_idx += 1
    
    # l_max line: "l_max 4 2 0"
    parts = lines[param_idx].strip().split()
    l_max = int(parts[1])
    use_4body = int(parts[2]) > 0
    use_5body = int(parts[3]) > 0
    param_idx += 1
    
    # ANN line: "ANN 30 0"
    parts = lines[param_idx].strip().split()
    num_neurons1 = int(parts[1])
    num_neurons2 = int(parts[2])
    param_idx += 1
    
    # Calculate descriptor dimension
    num_L = l_max
    if use_4body:
        num_L += 1
    if use_5body:
        num_L += 1
    n_angular_desc = n_angular * num_L
    n_descriptors = n_radial + n_angular_desc
    
    # Now read all parameters
    all_params = []
    for line in lines[param_idx:]:
        line = line.strip()
        if line:
            all_params.append(float(line))
    all_params = np.array(all_params, dtype=np.float64)
    
    # Parse parameters according to NEP format
    # IMPORTANT: The NEP file stores parameters in this order (from GPUMD):
    #   1. ANN parameters (w0, b0, w1 for each species, then shared b1)
    #   2. Descriptor coefficients (radial, then angular)
    #   3. q_scaler values
    # This is the reverse of what I originally thought!
    idx = 0
    
    # 1. ANN parameters per species (FIRST in file!)
    w0_list = []
    b0_list = []
    w1_list = []
    
    for sp in range(num_types):
        # w0: (num_neurons1, n_descriptors)
        n_w0 = num_neurons1 * n_descriptors
        w0 = all_params[idx:idx + n_w0].reshape(num_neurons1, n_descriptors)
        idx += n_w0
        w0_list.append(w0)
        
        # b0: (num_neurons1,)
        n_b0 = num_neurons1
        b0 = all_params[idx:idx + n_b0]
        idx += n_b0
        b0_list.append(b0)
        
        # w1: (num_neurons1,) - output weights
        n_w1 = num_neurons1
        w1 = all_params[idx:idx + n_w1]
        idx += n_w1
        w1_list.append(w1)
    
    # b1: shared output bias (scalar)
    b1 = all_params[idx]
    idx += 1
    
    # 2. Descriptor coefficients (SECOND in file!)
    # Stored as (n, k, t1, t2) order, need to transpose to (t1, t2, n, k)
    
    # Radial coefficients: stored as (n_radial, n_basis, num_types, num_types)
    n_radial_coeffs = num_types * num_types * n_radial * n_basis_radial
    radial_coeffs = all_params[idx:idx + n_radial_coeffs].reshape(
        n_radial, n_basis_radial, num_types, num_types
    ).transpose(2, 3, 0, 1)  # -> (num_types, num_types, n_radial, n_basis)
    idx += n_radial_coeffs
    
    # Angular coefficients: stored as (n_angular, n_basis, num_types, num_types)
    n_angular_coeffs = num_types * num_types * n_angular * n_basis_angular
    angular_coeffs = all_params[idx:idx + n_angular_coeffs].reshape(
        n_angular, n_basis_angular, num_types, num_types
    ).transpose(2, 3, 0, 1)  # -> (num_types, num_types, n_angular, n_basis)
    idx += n_angular_coeffs
    
    # 3. q_scaler: (n_descriptors,) - LAST in file!
    q_scaler = all_params[idx:idx + n_descriptors]
    idx += n_descriptors
    
    config = {
        'n_species': num_types,
        'n_radial': n_radial,
        'n_angular': n_angular,
        'n_basis_radial': n_basis_radial,
        'n_basis_angular': n_basis_angular,
        'l_max': l_max,
        'cutoff_radial': cutoff_radial,
        'cutoff_angular': cutoff_angular,
        'neuron': num_neurons1,
        'use_4body': use_4body,
        'use_5body': use_5body,
    }

    params = {
        'radial_coeffs': radial_coeffs,
        'angular_coeffs': angular_coeffs,
        'q_scaler': q_scaler,  # (n_descriptors,)
        'nn': {
            'w0': np.array(w0_list),  # (n_species, num_neurons1, n_descriptors)
            'b0': np.array(b0_list),  # (n_species, num_neurons1)
            'w1': np.array(w1_list),  # (n_species, num_neurons1)
            'b1': b1,  # scalar
        }
    }

    return config, params
