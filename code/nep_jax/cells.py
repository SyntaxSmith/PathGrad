from jax import ensure_compile_time_eval
from jax.numpy import array, argsort, zeros, arange, indices, ceil, broadcast_to, where, triu_indices
from jax.numpy.linalg import norm

def neighbors(x, n_cell, cutoff, cell_capacity, neighbors_capcity, disable_cell, shift):
    """ x is the position in the unit cell, i.e. 0 <= x[i] < 1 """
    x = x % 1.
    if disable_cell:
        sender, receiver = neighbors_naive(x, cutoff, neighbors_capcity)
        return sender, receiver, None
    n_atom = x.shape[0]
    cell_idx = (x * n_cell).astype(int) 
    cell_stride = n_cell ** arange(3)
    i = cell_idx @ cell_stride
    cell_usage = zeros(n_cell ** 3, int).at[i].add(1).max()
    idx = argsort(i)
    cell_idx = cell_idx[idx]
    i = i[idx]
    j = arange(n_atom) % cell_capacity
    idx_in_cell = zeros((n_cell ** 3, cell_capacity), int).at[:].set(-1).at[i,j].set(idx)
    neighbor_candidate_cell = ((cell_idx[:,None,:] + shift) % n_cell) @ cell_stride
    neighbor_candidate = idx_in_cell[neighbor_candidate_cell]
    host = broadcast_to(idx[:,None,None], neighbor_candidate.shape)
    dist_fn = lambda x, y: norm((x - y + .5) % 1 - .5, axis=-1)
    dist = dist_fn(x[host], x[neighbor_candidate])
    is_neighbor = (dist < cutoff) & (neighbor_candidate >= 0) & (host != neighbor_candidate)
    neighbor_idx = where(is_neighbor,
                         is_neighbor.flatten().cumsum().reshape(is_neighbor.shape) - 1,
                         neighbors_capcity)
    sender = zeros(neighbors_capcity, int).at[:].set(n_atom).at[neighbor_idx].set(host)
    receiver = zeros(neighbors_capcity, int).at[:].set(n_atom).at[neighbor_idx].set(neighbor_candidate)
    return sender, receiver, cell_usage

def neighbors_naive(x, cutoff, length):
    n_atom = x.shape[0]
    i, j = triu_indices(n_atom, 1)
    d = norm((x[i] - x[j] + .5) % 1 - .5, axis=-1)
    mask = d < cutoff
    n = mask.sum()
    idx = where(mask, mask.cumsum() - 1, length)
    def gather(i,j):
        y = (zeros(length, int)
             .at[:].set(n_atom)
             .at[idx].set(i)
             .at[idx + n].set(j))
        return y
    return gather(i, j), gather(j, i)

def get_shift(cutoff, n_cell):
    cutoff_n_cell = ceil(cutoff * n_cell).astype(int)
    shift = indices((1 + 2 * cutoff_n_cell,) * 3).reshape(3, -1).T - cutoff_n_cell
    shift_norm = norm(where(shift == 0, 0, abs(shift) - 1), axis=-1)
    shift = shift[shift_norm <= cutoff * n_cell]
    return shift
