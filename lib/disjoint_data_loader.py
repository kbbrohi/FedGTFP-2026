# -*- coding: utf-8 -*-
"""
lib/disjoint_data_loader.py

Phase 3 disjoint-subgraph data infrastructure for FedGTFP (Paper 2).

In geographic partitioning each federated client owns a *disjoint* set of
sensors (a subgraph). These helpers slice the global .npz sample tensors and the
global adjacency matrix into per-client views, build the Chebyshev polynomials
each client's local ASTGCN needs, enumerate the edges that cross client
boundaries, and assemble a global (all-sensor) loader for centralised
evaluation.

Sensor indexing convention
---------------------------
``partition_assignment`` maps ``client_id -> list[int]`` of *global* sensor
indices (indices into the original adjacency / .npz node axis). For each client
the data and adjacency columns are extracted in the exact order given by that
list, so a client's local index ``i`` corresponds to global index
``sensor_indices[i]``. The mapping is preserved in the returned
``sensor_indices`` field for de-referencing predictions back to global space.

The .npz layout matches prepareData.py / the Phase 1 scripts:
    train_x/val_x/test_x : (B, N, F, T)  -- sliced to F=1 here (channel 0)
    train_target/...     : (B, N, T)
    mean/std             : (1, 1, F, 1)  -- sliced to (1, 1, 1, 1)
"""

import os

import numpy as np
import torch
import torch.utils.data

from .utils import scaled_Laplacian, cheb_polynomial


def _normalize_assignment(partition_assignment):
    """Return the assignment with integer client keys and integer index lists.

    Tolerates assignments loaded from JSON (where keys are strings).

    Args:
        partition_assignment (dict): {client_id: list[int]} (keys may be str).

    Returns:
        dict[int, list[int]]: Normalised assignment.
    """
    return {int(cid): [int(s) for s in idx]
            for cid, idx in partition_assignment.items()}


def _st_calendar_channels(x_sig, timestamp, points_per_day):
    """Append Time-of-Day / Day-of-Week channels recovered from sample indices.

    ``timestamp`` is the per-sample absolute forecast-origin index into the raw
    5-min series (stored by prepareData as np.array([idx])). ToD/DoW are constant
    over sensors and timesteps (forecast-origin encoding) and appended as RAW
    integer channels 1,2 -- never normalised, since the backbone only ever
    consumes channel 0.

    Args:
        x_sig (np.ndarray): (B, N, 1, T) normalised signal (channel 0).
        timestamp (np.ndarray): (B, 1) absolute sample indices.
        points_per_day (int): 5-min slots per day (points_per_hour * 24).

    Returns:
        np.ndarray: (B, N, 3, T) = [signal, time-of-day, day-of-week].
    """
    B, N, _, T = x_sig.shape
    ts = np.asarray(timestamp).reshape(-1)[:B].astype(np.int64)
    tod = (ts % points_per_day).astype(np.float32)
    dow = ((ts // points_per_day) % 7).astype(np.float32)
    tod_ch = np.broadcast_to(tod[:, None, None, None], (B, N, 1, T))
    dow_ch = np.broadcast_to(dow[:, None, None, None], (B, N, 1, T))
    return np.concatenate([x_sig, tod_ch, dow_ch], axis=2)


def _load_npz_single_feature(npz_path, add_st_channels=False, points_per_day=288):
    """Load an .npz and slice every x tensor / stats to a single feature.

    Args:
        npz_path (str): Path to a .npz produced by Phase 1 or prepareData.py.
        add_st_channels (bool): If True, append STID Time-of-Day / Day-of-Week
            channels recovered from the stored ``*_timestamp`` arrays, so x is
            (B, N, 3, T) = [signal, ToD, DoW]. Off by default (bit-identical to
            the pre-STID single-feature path).
        points_per_day (int): Calendar period for ToD (points_per_hour * 24).

    Returns:
        dict: Arrays train_x, train_target, val_x, val_target, test_x,
        test_target, plus mean and std of shape (1, 1, 1, 1). x tensors are
        single-feature (B,N,1,T) unless add_st_channels, then (B,N,3,T).

    Raises:
        FileNotFoundError: If npz_path does not exist.
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError('[_load_npz_single_feature] not found: %s' % npz_path)

    data = np.load(npz_path)
    train_x = data['train_x'][:, :, 0:1, :]   # (B, N, 1, T)
    val_x = data['val_x'][:, :, 0:1, :]
    test_x = data['test_x'][:, :, 0:1, :]

    if add_st_channels:
        train_x = _st_calendar_channels(train_x, data['train_timestamp'], points_per_day)
        val_x = _st_calendar_channels(val_x, data['val_timestamp'], points_per_day)
        test_x = _st_calendar_channels(test_x, data['test_timestamp'], points_per_day)
        print('[_load_npz_single_feature] STID channels ON -> x is (B,N,3,T): '
              '[signal, time-of-day, day-of-week]')

    out = {
        'train_x': train_x,
        'train_target': data['train_target'],       # (B, N, T)
        'val_x': val_x,
        'val_target': data['val_target'],
        'test_x': test_x,
        'test_target': data['test_target'],
        'mean': data['mean'][:, :, 0:1, :],          # (1, 1, 1, 1) -- channel 0
        'std': data['std'][:, :, 0:1, :],
    }
    return out


class _FastTensorLoader:
    """Batch iterator over GPU-resident tensors without per-sample indexing.

    The sample tensors are already moved to ``device`` once, up front. A
    standard ``DataLoader`` over a ``TensorDataset`` would then call
    ``__getitem__`` once *per sample* and re-collate every batch -- tens of
    thousands of tiny GPU ops per epoch, which dominated the round time. This
    loader instead slices whole batches directly: one index-gather (shuffled)
    or one contiguous view (unshuffled) per batch.

    It is a drop-in replacement for the previous ``DataLoader``: it is iterable
    as ``for x, y in loader``, supports ``len(loader)`` (number of batches), and
    exposes ``.dataset`` so existing ``len(loader.dataset)`` calls still report
    the sample count.

    Shuffling uses ``torch.randperm`` on the tensor's device, so it is seeded by
    the global torch/CUDA RNG (``set_seed``) and reproducible. Note the batch
    composition differs from the old CPU-generator DataLoader shuffle, so runs
    are not bit-comparable to pre-change runs.
    """

    def __init__(self, x_tensor, target_tensor, batch_size, shuffle, out_device=None):
        self.x = x_tensor
        self.y = target_tensor
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.n = int(x_tensor.shape[0])
        # When the tensors live on a different device than the compute device
        # (e.g. CPU-resident data trained on GPU to bound GPU memory), each batch
        # is moved on the fly. None / same device => no per-batch copy.
        self.out_device = out_device
        self._move = (out_device is not None
                      and torch.device(out_device) != x_tensor.device)
        # Lightweight handle so callers can still do len(loader.dataset).
        self.dataset = torch.utils.data.TensorDataset(x_tensor, target_tensor)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def _ship(self, xb, yb):
        if self._move:
            return (xb.to(self.out_device, non_blocking=True),
                    yb.to(self.out_device, non_blocking=True))
        return xb, yb

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.n, device=self.x.device)
            for i in range(0, self.n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                yield self._ship(self.x[idx], self.y[idx])
        else:
            for i in range(0, self.n, self.batch_size):
                yield self._ship(self.x[i:i + self.batch_size],
                                 self.y[i:i + self.batch_size])


def _make_loader(x_np, target_np, device, batch_size, shuffle, data_device=None):
    """Build a fast batch loader from numpy x / target arrays.

    The tensors are stored on ``data_device`` (default: ``device``) once here;
    iteration slices whole batches and ships them to ``device`` if the two
    differ (see :class:`_FastTensorLoader`).

    Args:
        x_np (np.ndarray): Input tensor (B, N_k, 1, T).
        target_np (np.ndarray): Target tensor (B, N_k, T).
        device (torch.device or str): Device to place tensors on.
        batch_size (int): Batch size.
        shuffle (bool): Whether to shuffle.

    Returns:
        _FastTensorLoader: The batch loader.
    """
    # `device` is where iteration yields batches (compute device). `data_device`
    # is where the full tensors are stored: default = compute device (fast,
    # GPU-resident); set to 'cpu' for large datasets so only one batch per client
    # lives on the GPU at a time (bounded GPU memory, slightly slower per round).
    storage = data_device if data_device is not None else device
    x_tensor = torch.from_numpy(np.ascontiguousarray(x_np)).type(torch.FloatTensor).to(storage)
    target_tensor = torch.from_numpy(np.ascontiguousarray(target_np)).type(torch.FloatTensor).to(storage)
    return _FastTensorLoader(x_tensor, target_tensor, batch_size, shuffle,
                             out_device=device)


def build_disjoint_client_loaders(npz_path, partition_assignment, batch_size,
                                  device, shuffle=True, data_device=None,
                                  add_st_channels=False, points_per_day=288):
    """Build per-client train/val/test DataLoaders over disjoint sensor sets.

    Each client receives only the columns (sensors) it owns, in the order given
    by its assignment list.

    Args:
        npz_path (str): Path to the .npz sample file (all sensors).
        partition_assignment (dict): {client_id: list[int] global sensor
            indices}. Keys may be int or str.
        batch_size (int): Batch size for all loaders.
        device (torch.device or str): Device to place tensors on.
        shuffle (bool): Shuffle the train loader (val/test always unshuffled).

    Returns:
        tuple:
            client_loaders (dict): {client_id: {'train', 'val', 'test'
                DataLoaders, 'num_sensors' int, 'sensor_indices' list[int]}}.
            mean (np.ndarray): Train mean of shape (1, 1, 1, 1).
            std (np.ndarray): Train std of shape (1, 1, 1, 1).

    Raises:
        FileNotFoundError: If npz_path does not exist.
    """
    assignment = _normalize_assignment(partition_assignment)
    data = _load_npz_single_feature(npz_path, add_st_channels=add_st_channels,
                                    points_per_day=points_per_day)

    client_loaders = {}
    for cid in sorted(assignment.keys()):
        idx = np.asarray(assignment[cid], dtype=int)

        # Slice the sensor axis (axis=1) for inputs and targets.
        cx_train = data['train_x'][:, idx, :, :]
        ct_train = data['train_target'][:, idx, :]
        cx_val = data['val_x'][:, idx, :, :]
        ct_val = data['val_target'][:, idx, :]
        cx_test = data['test_x'][:, idx, :, :]
        ct_test = data['test_target'][:, idx, :]

        client_loaders[cid] = {
            'train': _make_loader(cx_train, ct_train, device, batch_size, shuffle,
                                  data_device=data_device),
            'val': _make_loader(cx_val, ct_val, device, batch_size, False,
                                data_device=data_device),
            'test': _make_loader(cx_test, ct_test, device, batch_size, False,
                                 data_device=data_device),
            'num_sensors': int(idx.shape[0]),
            'sensor_indices': [int(s) for s in idx],
        }
        print('[build_disjoint_client_loaders] client %d: %d sensors, '
              'train=%d val=%d test=%d samples'
              % (cid, idx.shape[0], cx_train.shape[0], cx_val.shape[0], cx_test.shape[0]))

    return client_loaders, data['mean'], data['std']


def build_client_adjacency_matrices(full_adj, partition_assignment):
    """Extract each client's local adjacency submatrix from the global graph.

    Args:
        full_adj (np.ndarray): Global adjacency of shape (N, N).
        partition_assignment (dict): {client_id: list[int] global sensor
            indices}.

    Returns:
        dict[int, np.ndarray]: {client_id: submatrix of shape (N_k, N_k)},
        with rows/cols ordered by the client's sensor_indices list.
    """
    full_adj = np.asarray(full_adj)
    assignment = _normalize_assignment(partition_assignment)
    out = {}
    for cid in sorted(assignment.keys()):
        idx = np.asarray(assignment[cid], dtype=int)
        out[cid] = full_adj[np.ix_(idx, idx)]
    return out


def build_client_chebyshev_polynomials(client_adj_matrices, K, device):
    """Compute per-client Chebyshev polynomials for the local ASTGCN.

    For each client adjacency the scaled Laplacian is computed and the Chebyshev
    polynomials T_0..T_{K-1} are produced and moved to ``device`` as float
    tensors -- identical in format to what model.ASTGCN_r.make_model builds
    internally.

    Args:
        client_adj_matrices (dict): {client_id: np.ndarray (N_k, N_k)}.
        K (int): Maximum Chebyshev order.
        device (torch.device or str): Device for the resulting tensors.

    Returns:
        dict[int, list[torch.Tensor]]: {client_id: list of K float tensors}.

    Raises:
        ValueError: If a client adjacency is too small (< 2 nodes) for the
            scaled Laplacian eigenvalue computation.
    """
    out = {}
    for cid in sorted(client_adj_matrices.keys()):
        adj = np.asarray(client_adj_matrices[cid], dtype=np.float64)
        if adj.shape[0] < 2:
            raise ValueError('[build_client_chebyshev_polynomials] client %d has '
                             '%d sensors; need >= 2 for scaled Laplacian'
                             % (cid, adj.shape[0]))
        L_tilde = scaled_Laplacian(adj)
        polys = [torch.from_numpy(p).type(torch.FloatTensor).to(device)
                 for p in cheb_polynomial(L_tilde, K)]
        out[cid] = polys
    print('[build_client_chebyshev_polynomials] built K=%d polynomials for %d clients'
          % (K, len(out)))
    return out


def compute_cross_client_edges(full_adj, partition_assignment):
    """Enumerate edges that cross client boundaries and the boundary topology.

    Args:
        full_adj (np.ndarray): Global adjacency of shape (N, N).
        partition_assignment (dict): {client_id: list[int] global sensor
            indices}.

    Returns:
        tuple:
            cross_edges (list[tuple]): (global_i, global_j, client_i, client_j)
                for every directed edge whose endpoints belong to different
                clients.
            boundary_sensors (dict[int, set]): {client_id: set of its sensor
                indices having at least one cross-client edge}.
            boundary_adj (dict[int, dict]): {client_id: {sensor_idx: list of
                (neighbor_global_idx, neighbor_client_id)}} -- the cross-client
                neighbourhood of each boundary sensor, used by the Phase 4
                boundary-aware aggregation.
    """
    full_adj = np.asarray(full_adj)
    assignment = _normalize_assignment(partition_assignment)

    # Global sensor -> owning client lookup.
    sensor2client = {}
    for cid, idx in assignment.items():
        for s in idx:
            sensor2client[int(s)] = cid

    cross_edges = []
    boundary_sensors = {cid: set() for cid in assignment}
    boundary_adj = {cid: {} for cid in assignment}

    rows, cols = np.nonzero(full_adj)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i == j:
            continue
        ci = sensor2client.get(i)
        cj = sensor2client.get(j)
        if ci is None or cj is None or ci == cj:
            continue

        cross_edges.append((int(i), int(j), int(ci), int(cj)))
        boundary_sensors[ci].add(int(i))
        boundary_sensors[cj].add(int(j))

        # Record i's cross-client neighbour j (owned by client cj).
        boundary_adj[ci].setdefault(int(i), []).append((int(j), int(cj)))

    print('[compute_cross_client_edges] %d cross-client edges; '
          'boundary sensors per client: %s'
          % (len(cross_edges), {c: len(s) for c, s in boundary_sensors.items()}))
    return cross_edges, boundary_sensors, boundary_adj


def build_extended_client_graphs(full_adj, partition_assignment, cross_client_edges,
                                 include_halo_halo=True):
    """Build HALO-extended per-client graphs (owned + 1-hop external halo nodes).

    For each client c the halo set H_c is the set of external sensors j that have
    a real cross-client edge (i in c, j not in c). The extended adjacency Ā_c is
    (N_c + H_c) square with an OWNED-FIRST node ordering::

        positions [0, N_c)          -> owned sensors (sensor_indices order)
        positions [N_c, N_c + H_c)  -> halo sensors (sorted global-index order)

    Edges kept: owned-owned (the client's own submatrix, identical to
    build_client_adjacency_matrices), owned<->halo (the real cross edges), and
    halo-halo (real edges among halo sensors) when ``include_halo_halo``.

    Args:
        full_adj (np.ndarray): global adjacency (N, N).
        partition_assignment (dict): {client_id: list[int] global sensor idx}.
        cross_client_edges (list[tuple]): (i, j, ci, cj) directed cross edges.
        include_halo_halo (bool): keep edges between two halo sensors.

    Returns:
        dict[int, dict]: per client c ->
            'halo_sensors' : list[int] global halo indices (owned-first tail),
            'ext_adj'      : np.ndarray (N_c+H_c, N_c+H_c),
            'n_owned'      : int N_c,
            'owned_global' : list[int] owned global indices (== sensor_indices),
            'owned_pos'    : dict{global_i -> ext position in [0, N_c)},
            'halo_pos'     : dict{global_j -> ext position in [N_c, N_c+H_c)}.
    """
    full_adj = np.asarray(full_adj)
    assignment = _normalize_assignment(partition_assignment)

    halo = {c: set() for c in assignment}
    for (i, j, ci, cj) in cross_client_edges:
        halo[int(ci)].add(int(j))           # j is external to client ci

    out = {}
    for c in sorted(assignment.keys()):
        owned = [int(s) for s in assignment[c]]
        halo_list = sorted(halo[c])
        nodes = owned + halo_list           # owned-first
        n_owned = len(owned)
        sub = full_adj[np.ix_(nodes, nodes)].astype(np.float64).copy()
        if not include_halo_halo and len(halo_list) > 0:
            sub[n_owned:, n_owned:] = 0.0   # drop halo-halo edges
        out[c] = {
            'halo_sensors': halo_list,
            'ext_adj': sub,
            'n_owned': n_owned,
            'owned_global': owned,
            'owned_pos': {g: p for p, g in enumerate(owned)},
            'halo_pos': {g: n_owned + p for p, g in enumerate(halo_list)},
        }
    total_halo = sum(len(v['halo_sensors']) for v in out.values())
    print('[build_extended_client_graphs] halo nodes per client: %s (total %d), '
          'include_halo_halo=%s'
          % ({c: len(v['halo_sensors']) for c, v in out.items()},
             total_halo, include_halo_halo))
    return out


def build_global_test_data(npz_path, device, batch_size=64):
    """Build global (all-sensor) val/test loaders for centralised evaluation.

    Used by the ``global`` evaluation mode where the boundary-aware aggregated
    parameters are loaded into a full-graph ASTGCN and evaluated on every sensor.

    Args:
        npz_path (str): Path to the .npz sample file (all sensors).
        device (torch.device or str): Device to place tensors on.
        batch_size (int): Batch size for the global loaders.

    Returns:
        dict: With keys
            'val' (DataLoader), 'val_target' (torch.Tensor),
            'test' (DataLoader), 'test_target' (torch.Tensor),
            'mean' (np.ndarray), 'std' (np.ndarray),
            'num_sensors' (int).

    Raises:
        FileNotFoundError: If npz_path does not exist.
    """
    data = _load_npz_single_feature(npz_path)

    val_loader = _make_loader(data['val_x'], data['val_target'], device, batch_size, False)
    test_loader = _make_loader(data['test_x'], data['test_target'], device, batch_size, False)

    val_target_tensor = torch.from_numpy(
        np.ascontiguousarray(data['val_target'])).type(torch.FloatTensor).to(device)
    test_target_tensor = torch.from_numpy(
        np.ascontiguousarray(data['test_target'])).type(torch.FloatTensor).to(device)

    num_sensors = int(data['test_x'].shape[1])
    print('[build_global_test_data] global loaders built: N=%d val=%d test=%d samples'
          % (num_sensors, data['val_x'].shape[0], data['test_x'].shape[0]))

    return {
        'val': val_loader,
        'val_target': val_target_tensor,
        'test': test_loader,
        'test_target': test_target_tensor,
        'mean': data['mean'],
        'std': data['std'],
        'num_sensors': num_sensors,
    }
