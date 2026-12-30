"""
Utilities for loading NEP models from files.
"""
import jax.numpy as jnp
from typing import Tuple
from .parser import parse_nep_file
from .model import NEP


def load_nep_model(filename: str):
    """
    Load a NEP model from a potential file.
    
    Args:
        filename: Path to NEP potential file (e.g., 'nep-water-SCAN.txt')
        
    Returns:
        NEPFunctional model ready for inference
        
    Example:
        >>> model = load_nep_model('nep-water-SCAN.txt')
        >>> energy, forces = model(positions, species, edge_index)
    """
    config, params = parse_nep_file(filename)
    return params, NEP(**config)
