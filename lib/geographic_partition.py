# -*- coding: utf-8 -*-
"""
lib/geographic_partition.py

Phase 2 geographic partitioning library for FedGTFP (Paper 2).

Provides the :class:`GeographicPartitioner`, which assigns the sensors of a
traffic network to a fixed number of federated clients such that each client
owns a *disjoint* subgraph. Several strategies are supported:

* ``kmeans``  -- spatial K-means on 2-D coordinates (lat/lng, or a spectral
  graph embedding for datasets without coordinates such as PEMS04/PEMS08).
* ``freeway`` -- group LargeST-SD sensors by their ``Fwy`` attribute, then
  split oversized / merge undersized groups until exactly ``num_clients`` groups
  remain.
* ``county``  -- group LargeST-SD sensors by their ``County`` attribute, then
  balance to ``num_clients`` groups (same merge/split machinery as freeway).

Sensor indexing convention
---------------------------
Every assignment maps ``client_id -> list[int]`` where the integers are indices
into the *original* adjacency matrix / sensor ordering (0-based). A client's
local model later re-indexes these to 0..N_k-1, but this module always works in
and returns global indices, keeping the mapping reproducible (lists are sorted
ascending) for downstream de-referencing.
"""

import os
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans


# Datasets that have no lat/lng metadata and must fall back to a spectral
# embedding of the graph for spatial clustering.
_SPECTRAL_DATASETS = ('PEMS04', 'PEMS08')


def _to_native(obj):
    """Recursively convert numpy scalars/arrays to JSON-serialisable natives.

    Args:
        obj: Any nested structure of dicts/lists/numpy types.

    Returns:
        The same structure with numpy types converted to Python int/float/list.
    """
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _to_native(obj.tolist())
    return obj


class GeographicPartitioner(object):
    """Assign network sensors to federated clients as disjoint subgraphs.

    Args:
        dataset_name (str): One of 'LargeST-SD', 'METR-LA', 'PEMS-BAY',
            'PEMS04', 'PEMS08'.
        num_clients (int): Number of federated clients (groups) to produce.
        strategy (str): Partition sub-strategy: 'kmeans', 'freeway' or
            'county'.
        seed (int): Random seed for all stochastic operations (K-means, splits).
        min_sensors_per_client (int, optional): Minimum sensors each client must
            own. If None, defaults (after metadata load) to
            ``max(20, total_sensors // (num_clients * 3))``.
    """

    def __init__(self, dataset_name, num_clients=10, strategy='kmeans',
                 seed=42, min_sensors_per_client=None):
        self.dataset_name = dataset_name
        self.num_clients = int(num_clients)
        self.strategy = strategy
        self.seed = int(seed)
        self._min_sensors_arg = min_sensors_per_client

        # Populated by load_metadata().
        self.coords = None            # (N, 2) float coordinates / embedding
        self.metadata_df = None       # pandas DataFrame (freeway/county info)
        self.total_sensors = None
        self.full_adj = None          # (N, N) adjacency if adj_path provided
        self.min_sensors_per_client = None
        self.coord_kind = None        # 'latlng' or 'spectral'

        # Populated by a partition_*() call or load_partition().
        self.assignment = None        # {client_id(int): [global sensor idx]}

    # ------------------------------------------------------------------ #
    # Metadata loading                                                    #
    # ------------------------------------------------------------------ #
    def load_metadata(self, metadata_path=None, adj_path=None):
        """Load per-sensor coordinates (and freeway/county attributes).

        For datasets with geographic coordinates the lat/lng columns are read
        from CSV; for PEMS04/PEMS08 a 2-D spectral embedding of the graph is
        computed from the adjacency matrix instead.

        Args:
            metadata_path (str, optional): Path to the metadata CSV. Required
                for coordinate-bearing datasets; ignored for spectral datasets.
            adj_path (str, optional): Path to the adjacency .npy. Required for
                spectral datasets; recommended for all (enables cross-client
                edge statistics).

        Returns:
            GeographicPartitioner: ``self`` (for chaining).

        Raises:
            ValueError: If the dataset is unknown or required inputs are missing.
            FileNotFoundError: If a referenced file does not exist.
        """
        # Eagerly load the full adjacency when available; it defines N and is
        # reused for boundary/cross-client statistics.
        if adj_path is not None:
            if not os.path.exists(adj_path):
                raise FileNotFoundError('[load_metadata] adj not found: %s' % adj_path)
            self.full_adj = np.load(adj_path).astype(np.float32)

        ds = self.dataset_name
        if ds in _SPECTRAL_DATASETS:
            if self.full_adj is None:
                raise ValueError('[load_metadata] %s requires adj_path for spectral embedding' % ds)
            self.coords = self._spectral_embedding(self.full_adj)
            self.coord_kind = 'spectral'

        elif ds == 'LargeST-SD':
            if metadata_path is None:
                raise ValueError('[load_metadata] LargeST-SD requires metadata_path (sd_meta.csv)')
            df = pd.read_csv(metadata_path)

            # Verify sd_meta.csv row order matches sd_his.h5 column order
            # Check requires h5 file path which we derive from adj_path location
            import h5py
            sd_dir = os.path.dirname(adj_path) if adj_path else os.path.dirname(metadata_path)
            h5_candidates = [
                os.path.join(sd_dir, 'sd_his_2019.h5'),
                os.path.join(sd_dir, 'sd_his.h5'),
            ]
            h5_path = next((p for p in h5_candidates if os.path.exists(p)), None)
            if h5_path is not None:
                with h5py.File(h5_path, 'r') as f:
                    root_key = list(f.keys())[0]
                    h5_sensor_ids = f[root_key]['axis0'][:]
                    if h5_sensor_ids.dtype.kind == 'S':
                        h5_sensor_ids = [s.decode('utf-8') for s in h5_sensor_ids]
                    else:
                        h5_sensor_ids = [str(s) for s in h5_sensor_ids]
                meta_sensor_ids = df['ID'].astype(str).tolist()
                if meta_sensor_ids != h5_sensor_ids:
                    print('[load_metadata] WARNING: LargeST-SD metadata row order does not match h5 column order')
                    print('[load_metadata] Reordering metadata to match h5...')
                    id_to_row = {str(row['ID']): i for i, row in df.iterrows()}
                    reorder_indices = [id_to_row[sid] for sid in h5_sensor_ids if sid in id_to_row]
                    df = df.iloc[reorder_indices].reset_index(drop=True)
                    self.metadata_df = df
                    print('[load_metadata] LargeST-SD metadata reordered successfully')
                else:
                    print('[load_metadata] LargeST-SD metadata row order matches h5 order')

            self.metadata_df = df
            self.coords = df[['Lat', 'Lng']].to_numpy(dtype=np.float64)
            self.coord_kind = 'latlng'

        elif ds == 'METR-LA':
            if metadata_path is None:
                raise ValueError('[load_metadata] METR-LA requires metadata_path')
            # Columns: index, sensor_id, latitude, longitude. The 'index' column
            # gives the adjacency-aligned ordering, so we sort by it.
            df = pd.read_csv(metadata_path)
            if 'index' in df.columns:
                df = df.sort_values('index').reset_index(drop=True)
            self.metadata_df = df
            self.coords = df[['latitude', 'longitude']].to_numpy(dtype=np.float64)
            self.coord_kind = 'latlng'

        elif ds == 'PEMS-BAY':
            if metadata_path is None:
                raise ValueError('[load_metadata] PEMS-BAY requires metadata_path')
            # File has no header; columns are sensor_id, latitude, longitude.
            # Row order is assumed to match the adjacency / h5 sensor ordering.
            df = pd.read_csv(metadata_path, header=None,
                             names=['sensor_id', 'latitude', 'longitude'])

            # Verify metadata row order matches adjacency order using the pkl-stored ordering
            import pickle
            adj_pkl_path = os.path.join(os.path.dirname(adj_path), 'adj_mx_bay.pkl') if adj_path else None
            if adj_pkl_path is not None and os.path.exists(adj_pkl_path):
                with open(adj_pkl_path, 'rb') as f:
                    pkl_sensor_ids, _, _ = pickle.load(f, encoding='latin1')
                meta_sensor_ids = [str(int(x)) for x in df['sensor_id'].tolist()]
                pkl_sensor_ids_str = [str(s) for s in pkl_sensor_ids]
                if meta_sensor_ids != pkl_sensor_ids_str:
                    print('[load_metadata] WARNING: PEMS-BAY metadata row order does not match adjacency order')
                    print('[load_metadata] Reordering metadata to match adjacency...')
                    # Reorder df to match pkl_sensor_ids order
                    id_to_row = {str(int(row['sensor_id'])): i for i, row in df.iterrows()}
                    reorder_indices = [id_to_row[str(s)] for s in pkl_sensor_ids_str if str(s) in id_to_row]
                    df = df.iloc[reorder_indices].reset_index(drop=True)
                    self.metadata_df = df
                    print('[load_metadata] PEMS-BAY metadata reordered successfully')
                else:
                    print('[load_metadata] PEMS-BAY metadata row order matches adjacency order')

            self.metadata_df = df
            self.coords = df[['latitude', 'longitude']].to_numpy(dtype=np.float64)
            self.coord_kind = 'latlng'

        else:
            raise ValueError('[load_metadata] unknown dataset: %s' % ds)

        self.total_sensors = int(self.coords.shape[0])

        if self.full_adj is not None and self.full_adj.shape[0] != self.total_sensors:
            raise ValueError('[load_metadata] adjacency N=%d != coords N=%d'
                             % (self.full_adj.shape[0], self.total_sensors))

        # Resolve the minimum-sensors-per-client default now that N is known.
        if self._min_sensors_arg is None:
            self.min_sensors_per_client = max(20, self.total_sensors // (self.num_clients * 3))
        else:
            self.min_sensors_per_client = int(self._min_sensors_arg)

        print('[GeographicPartitioner.load_metadata] dataset=%s N=%d coord_kind=%s min/client=%d'
              % (ds, self.total_sensors, self.coord_kind, self.min_sensors_per_client))
        return self

    def _spectral_embedding(self, adj):
        """Compute a 2-D spectral embedding from a graph adjacency matrix.

        Builds the symmetric normalized Laplacian L = I - D^-1/2 A D^-1/2 as a
        sparse CSR matrix and takes the eigenvectors associated with the 2nd and
        3rd smallest eigenvalues (the 1st is the trivial constant vector). These
        synthetic 2-D coordinates preserve graph structure for K-means.

        Args:
            adj (np.ndarray): Adjacency matrix of shape (N, N).

        Returns:
            np.ndarray: Embedding of shape (N, 2).
        """
        A = np.asarray(adj, dtype=np.float64)
        # Symmetrise so the Laplacian is real-symmetric (eigsh requirement).
        A = np.maximum(A, A.T)
        np.fill_diagonal(A, 0.0)

        deg = A.sum(axis=1)
        # Guard isolated nodes (degree 0) against division by zero.
        d_inv_sqrt = np.zeros_like(deg)
        nz = deg > 0
        d_inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
        D_inv_sqrt = sp.diags(d_inv_sqrt)

        A_sparse = sp.csr_matrix(A)
        N = A.shape[0]
        identity = sp.identity(N, format='csr')
        # Symmetric normalized Laplacian, kept sparse for eigsh.
        L = identity - D_inv_sqrt @ A_sparse @ D_inv_sqrt
        L = sp.csr_matrix(L)

        # Smallest 3 eigenvalues/vectors. which='SM' per the specification.
        # v0 is passed explicitly: without it ARPACK draws a random starting
        # vector, and on PEMS04 -- whose Laplacian is nearly degenerate at the
        # low end -- that is enough to return a different eigenvector pair on
        # every call, which changes the partition. Seeding v0 from self.seed
        # makes the embedding a pure function of (adjacency, seed).
        rng = np.random.default_rng(self.seed)
        v0 = rng.standard_normal(N)
        vals, vecs = eigsh(L, k=3, which='SM', v0=v0, maxiter=20000)
        order = np.argsort(vals)          # ascending eigenvalues
        vecs = vecs[:, order]
        # Skip the trivial first eigenvector; use components 2 and 3.
        embedding = vecs[:, 1:3]
        print('[GeographicPartitioner._spectral_embedding] embedding shape: %s'
              % (embedding.shape,))
        return np.asarray(embedding, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Internal grouping helpers                                           #
    # ------------------------------------------------------------------ #
    def _centroid(self, idx):
        """Return the coordinate centroid of a set of sensor indices."""
        if len(idx) == 0:
            return self.coords.mean(axis=0)
        return self.coords[np.asarray(idx, dtype=int)].mean(axis=0)

    def _kmeans_split(self, idx, k):
        """Split a group of sensor indices into k sub-groups via K-means.

        Args:
            idx (array-like): Global sensor indices to split.
            k (int): Number of sub-groups.

        Returns:
            list[np.ndarray]: Up to k arrays of global indices (empty ones
            dropped).
        """
        idx = np.asarray(idx, dtype=int)
        k = int(max(1, min(k, len(idx))))
        if k == 1:
            return [idx]
        km = KMeans(n_clusters=k, random_state=self.seed, n_init=10)
        labels = km.fit_predict(self.coords[idx])
        groups = [idx[labels == c] for c in range(k)]
        return [g for g in groups if len(g) > 0]

    def _merge_smallest_into_nearest(self, groups):
        """Merge the smallest group into its nearest-centroid neighbour.

        Args:
            groups (list[np.ndarray]): Current groups.

        Returns:
            list[np.ndarray]: Groups list with one fewer element.
        """
        sizes = [len(g) for g in groups]
        s = int(np.argmin(sizes))                 # smallest group index
        s_centroid = self._centroid(groups[s])
        best_j, best_d = None, np.inf
        for j in range(len(groups)):
            if j == s:
                continue
            d = np.linalg.norm(self._centroid(groups[j]) - s_centroid)
            if d < best_d:
                best_d, best_j = d, j
        merged = np.concatenate([groups[best_j], groups[s]])
        new_groups = [g for k, g in enumerate(groups) if k not in (s, best_j)]
        new_groups.append(merged)
        return new_groups

    def _split_largest(self, groups):
        """Split the largest group into two via K-means.

        Args:
            groups (list[np.ndarray]): Current groups.

        Returns:
            list[np.ndarray]: Groups list with one more element.
        """
        sizes = [len(g) for g in groups]
        big = int(np.argmax(sizes))
        sub = self._kmeans_split(groups[big], 2)
        if len(sub) < 2:                          # cannot split (e.g. size 1)
            return groups
        new_groups = [g for k, g in enumerate(groups) if k != big]
        new_groups.extend(sub)
        return new_groups

    def _balance_groups(self, groups):
        """Reshape an arbitrary group list to exactly ``num_clients`` groups.

        Algorithm (used by freeway and county strategies):
          1. Split any oversized group (> 1.5x the target size) into ceil(size /
             target) sub-groups via K-means.
          2. While there are too many groups, merge the smallest into its
             nearest-centroid neighbour (this also absorbs tiny freeways/counties).
          3. While there are too few groups, split the largest in two.

        Args:
            groups (list[np.ndarray]): Initial groups (e.g. one per freeway).

        Returns:
            list[np.ndarray]: Exactly ``num_clients`` groups.
        """
        target = self.total_sensors / float(self.num_clients)

        # Step 1: split oversized groups.
        work = []
        for g in groups:
            if len(g) > target * 1.5 and len(g) > 1:
                n_sub = int(np.ceil(len(g) / target))
                n_sub = max(2, min(n_sub, len(g)))
                work.extend(self._kmeans_split(g, n_sub))
            else:
                work.append(np.asarray(g, dtype=int))
        groups = work

        # Step 2: reduce group count (merge small / nearest).
        guard = 0
        while len(groups) > self.num_clients and guard < 10000:
            groups = self._merge_smallest_into_nearest(groups)
            guard += 1

        # Step 3: increase group count (split largest).
        guard = 0
        while len(groups) < self.num_clients and guard < 10000:
            before = len(groups)
            groups = self._split_largest(groups)
            guard += 1
            if len(groups) == before:             # could not split further
                break

        return groups

    def _rebalance_min_sensors(self, groups):
        """Enforce min_sensors_per_client by transferring from largest groups.

        For each undersized group, repeatedly take a sensor from the currently
        largest group (one that stays above the minimum) -- specifically the
        sensor geographically closest to the undersized group's centroid -- and
        move it across. This keeps transferred sensors spatially coherent.

        Args:
            groups (list[np.ndarray]): Exactly ``num_clients`` groups.

        Returns:
            list[np.ndarray]: Rebalanced groups.
        """
        groups = [np.asarray(g, dtype=int) for g in groups]
        guard = 0
        max_iters = self.total_sensors * 2        # hard stop against livelock
        while guard < max_iters:
            guard += 1
            sizes = [len(g) for g in groups]
            undersized = [i for i, n in enumerate(sizes) if n < self.min_sensors_per_client]
            if not undersized:
                break

            recipient = undersized[0]
            # Choose a donor: the largest group that can spare a sensor.
            donor_order = np.argsort(sizes)[::-1]
            donor = None
            for cand in donor_order:
                if cand != recipient and sizes[cand] > self.min_sensors_per_client:
                    donor = int(cand)
                    break
            if donor is None:
                # No group can spare a sensor; minimum is infeasible. Stop.
                print('[GeographicPartitioner._rebalance_min_sensors] '
                      'cannot satisfy min=%d; leaving group %d at size %d'
                      % (self.min_sensors_per_client, recipient, sizes[recipient]))
                break

            # Move the donor sensor closest to the recipient centroid.
            rc = self._centroid(groups[recipient])
            dists = np.linalg.norm(self.coords[groups[donor]] - rc, axis=1)
            move_local = int(np.argmin(dists))
            move_global = int(groups[donor][move_local])
            groups[donor] = np.delete(groups[donor], move_local)
            groups[recipient] = np.append(groups[recipient], move_global)

        return groups

    def _groups_to_assignment(self, groups):
        """Convert a list of index arrays into a sorted client assignment dict.

        Args:
            groups (list[np.ndarray]): Per-client sensor index arrays.

        Returns:
            dict[int, list[int]]: {client_id: sorted global sensor indices}.
        """
        assignment = {}
        for cid, g in enumerate(groups):
            assignment[cid] = sorted(int(s) for s in g)
        self.assignment = assignment
        return assignment

    # ------------------------------------------------------------------ #
    # Public partition strategies                                         #
    # ------------------------------------------------------------------ #
    def partition_kmeans(self):
        """Partition sensors by spatial K-means on their 2-D coordinates.

        Applies ``min_sensors_per_client`` rebalancing after clustering.

        Returns:
            dict[int, list[int]]: Client assignment.

        Raises:
            RuntimeError: If load_metadata has not been called.
        """
        if self.coords is None:
            raise RuntimeError('[partition_kmeans] call load_metadata() first')

        km = KMeans(n_clusters=self.num_clients, random_state=self.seed, n_init=10)
        labels = km.fit_predict(self.coords)
        groups = [np.where(labels == c)[0] for c in range(self.num_clients)]
        groups = self._rebalance_min_sensors(groups)
        print('[partition_kmeans] sizes:', [len(g) for g in groups])
        return self._groups_to_assignment(groups)

    def partition_freeway(self):
        """Partition LargeST-SD sensors by freeway, balanced to num_clients.

        Groups by the unique ``Fwy`` values, then splits oversized freeways and
        merges undersized ones via :meth:`_balance_groups`, finally enforcing
        the per-client minimum.

        Returns:
            dict[int, list[int]]: Client assignment.

        Raises:
            RuntimeError: If load_metadata has not been called.
            ValueError: If the dataset lacks a 'Fwy' column.
        """
        if self.coords is None:
            raise RuntimeError('[partition_freeway] call load_metadata() first')
        if self.metadata_df is None or 'Fwy' not in self.metadata_df.columns:
            raise ValueError('[partition_freeway] freeway strategy requires a "Fwy" column (LargeST-SD only)')

        groups = []
        for fwy in self.metadata_df['Fwy'].unique():
            idx = np.where(self.metadata_df['Fwy'].to_numpy() == fwy)[0]
            groups.append(idx.astype(int))
        print('[partition_freeway] initial freeway groups: %d' % len(groups))

        groups = self._balance_groups(groups)
        groups = self._rebalance_min_sensors(groups)
        print('[partition_freeway] sizes:', [len(g) for g in groups])
        return self._groups_to_assignment(groups)

    def partition_county(self):
        """Partition LargeST-SD sensors by county, balanced to num_clients.

        Groups by the unique ``County`` values, then applies the same balancing
        and minimum-size rebalancing as the freeway strategy.

        Returns:
            dict[int, list[int]]: Client assignment.

        Raises:
            RuntimeError: If load_metadata has not been called.
            ValueError: If the dataset lacks a 'County' column.
        """
        if self.coords is None:
            raise RuntimeError('[partition_county] call load_metadata() first')
        if self.metadata_df is None or 'County' not in self.metadata_df.columns:
            raise ValueError('[partition_county] county strategy requires a "County" column (LargeST-SD only)')

        groups = []
        for county in self.metadata_df['County'].unique():
            idx = np.where(self.metadata_df['County'].to_numpy() == county)[0]
            groups.append(idx.astype(int))
        print('[partition_county] initial county groups: %d' % len(groups))

        groups = self._balance_groups(groups)
        groups = self._rebalance_min_sensors(groups)
        print('[partition_county] sizes:', [len(g) for g in groups])
        return self._groups_to_assignment(groups)

    def partition(self):
        """Dispatch to the partition method matching ``self.strategy``.

        Returns:
            dict[int, list[int]]: Client assignment.

        Raises:
            ValueError: If the strategy is unknown.
        """
        # Frozen client assignments (KBS revision). When FEDGTFP_PARTITION_DIR
        # is set and holds <DATASET>_<strategy>_c<K>.json, that file is loaded
        # instead of recomputing the partition. Every method (FedGTFP and all
        # baseline adapters) goes through this call, so one environment
        # variable pins the SAME client assignment for every method and seed,
        # on every machine. This matters for PEMS04/PEMS08, whose spectral
        # embedding comes from an ARPACK eigensolver whose output can differ
        # between library builds.
        frozen = self.frozen_partition_path()
        if frozen is not None:
            assignment = self.load_partition(frozen)
            n_loaded = sum(len(v) for v in assignment.values())
            if self.total_sensors is not None and n_loaded != int(self.total_sensors):
                raise ValueError('[partition] frozen file %s covers %d sensors, dataset has %s'
                                 % (frozen, n_loaded, self.total_sensors))
            if len(assignment) != self.num_clients:
                raise ValueError('[partition] frozen file %s has %d clients, run asks for %d'
                                 % (frozen, len(assignment), self.num_clients))
            print('[partition] FROZEN assignment loaded: %s (sizes %s)'
                  % (frozen, [len(assignment[c]) for c in sorted(assignment)]))
            return assignment
        if self.strategy == 'kmeans':
            return self.partition_kmeans()
        if self.strategy == 'freeway':
            return self.partition_freeway()
        if self.strategy == 'county':
            return self.partition_county()
        raise ValueError('[partition] unknown strategy: %s' % self.strategy)

    def frozen_partition_path(self):
        """Return the frozen-partition JSON for this run, or None.

        Looks for ``$FEDGTFP_PARTITION_DIR/<DATASET>_<strategy>_c<K>.json``.
        Unset variable or missing file -> None (partition is computed).
        """
        root = os.environ.get('FEDGTFP_PARTITION_DIR', '').strip()
        if not root:
            return None
        name = '%s_%s_c%d.json' % (self.dataset_name, self.strategy, self.num_clients)
        path = os.path.join(root, name)
        if os.path.exists(path):
            return path
        print('[partition] FEDGTFP_PARTITION_DIR set but %s not found; computing'
              % path)
        return None

    # ------------------------------------------------------------------ #
    # Accessors / derived structures                                      #
    # ------------------------------------------------------------------ #
    def get_client_sensors(self):
        """Return the current assignment mapping.

        Returns:
            dict[int, list[int]]: {client_id: global sensor indices}.

        Raises:
            RuntimeError: If no partition has been computed/loaded yet.
        """
        if self.assignment is None:
            raise RuntimeError('[get_client_sensors] no assignment; run a partition_*() first')
        return self.assignment

    def get_client_adjacency(self, full_adj_matrix):
        """Extract each client's local adjacency submatrix.

        Args:
            full_adj_matrix (np.ndarray): Global adjacency of shape (N, N).

        Returns:
            dict[int, np.ndarray]: {client_id: submatrix of shape (N_k, N_k)}.
        """
        full_adj_matrix = np.asarray(full_adj_matrix)
        out = {}
        for cid, idx in self.get_client_sensors().items():
            idx = np.asarray(idx, dtype=int)
            out[cid] = full_adj_matrix[np.ix_(idx, idx)]
        return out

    def get_cross_client_edges(self, full_adj_matrix):
        """Identify edges that cross client boundaries.

        Args:
            full_adj_matrix (np.ndarray): Global adjacency of shape (N, N).

        Returns:
            tuple:
                cross_edges (list[tuple]): (i_global, j_global, client_i,
                    client_j) for every directed edge whose endpoints belong to
                    different clients.
                boundary_sensors (dict[int, set]): {client_id: set of its sensor
                    indices that have at least one cross-client edge}.
        """
        full_adj_matrix = np.asarray(full_adj_matrix)
        assignment = self.get_client_sensors()

        # Build a global sensor -> client lookup.
        sensor2client = {}
        for cid, idx in assignment.items():
            for s in idx:
                sensor2client[int(s)] = cid

        cross_edges = []
        boundary_sensors = {cid: set() for cid in assignment}

        rows, cols = np.nonzero(full_adj_matrix)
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

        return cross_edges, boundary_sensors

    # ------------------------------------------------------------------ #
    # Statistics                                                          #
    # ------------------------------------------------------------------ #
    def compute_statistics(self):
        """Compute heterogeneity and boundary statistics for the partition.

        Returns:
            dict: With keys:
                sensors_per_client (list[int]),
                min_count, max_count, mean_count, std_count,
                heterogeneity_ratio (max/min),
                geographic_spread_per_client (list[float], mean coord std),
                total_cross_client_edges (int),
                cross_client_edge_ratio (float),
                boundary_sensors_per_client (list[int]).
            Edge-related fields are None/0 when no adjacency is available.

        Raises:
            RuntimeError: If no partition has been computed/loaded yet.
        """
        assignment = self.get_client_sensors()
        client_ids = sorted(assignment.keys())

        counts = [len(assignment[c]) for c in client_ids]
        min_count = int(min(counts)) if counts else 0
        max_count = int(max(counts)) if counts else 0

        # Per-client geographic spread = mean of the per-axis coordinate std.
        spread = []
        for c in client_ids:
            idx = np.asarray(assignment[c], dtype=int)
            if len(idx) > 1 and self.coords is not None:
                spread.append(float(np.mean(np.std(self.coords[idx], axis=0))))
            else:
                spread.append(0.0)

        stats = {
            'sensors_per_client': [int(n) for n in counts],
            'min_count': min_count,
            'max_count': max_count,
            'mean_count': float(np.mean(counts)) if counts else 0.0,
            'std_count': float(np.std(counts)) if counts else 0.0,
            'heterogeneity_ratio': float(max_count / min_count) if min_count > 0 else float('inf'),
            'geographic_spread_per_client': spread,
            'total_cross_client_edges': None,
            'cross_client_edge_ratio': None,
            'boundary_sensors_per_client': None,
        }

        if self.full_adj is not None:
            cross_edges, boundary_sensors = self.get_cross_client_edges(self.full_adj)
            total_edges = int(np.count_nonzero(self.full_adj) - np.count_nonzero(np.diag(self.full_adj)))
            stats['total_cross_client_edges'] = int(len(cross_edges))
            stats['cross_client_edge_ratio'] = (
                float(len(cross_edges) / total_edges) if total_edges > 0 else 0.0)
            stats['boundary_sensors_per_client'] = [len(boundary_sensors[c]) for c in client_ids]

        return stats

    # ------------------------------------------------------------------ #
    # Persistence                                                         #
    # ------------------------------------------------------------------ #
    def save_partition(self, output_path):
        """Save the partition assignment and metadata to JSON.

        Args:
            output_path (str): Destination .json path. Parent directories are
                created if necessary.

        Raises:
            RuntimeError: If no partition has been computed yet.
        """
        assignment = self.get_client_sensors()
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        payload = {
            'dataset_name': self.dataset_name,
            'strategy': self.strategy,
            'num_clients': self.num_clients,
            'seed': self.seed,
            'min_sensors_per_client': self.min_sensors_per_client,
            'total_sensors': self.total_sensors,
            'assignment': {str(cid): list(map(int, idx)) for cid, idx in assignment.items()},
            'statistics': _to_native(self.compute_statistics()),
        }
        with open(output_path, 'w') as f:
            json.dump(payload, f, indent=2)
        print('[GeographicPartitioner.save_partition] saved:', output_path)

    def load_partition(self, input_path):
        """Load a previously saved partition from JSON.

        Restores ``self.assignment`` (with integer client keys) plus the
        recorded dataset/strategy/num_clients/seed metadata.

        Args:
            input_path (str): Path to a JSON file written by save_partition.

        Returns:
            dict[int, list[int]]: The restored assignment.

        Raises:
            FileNotFoundError: If input_path does not exist.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError('[load_partition] not found: %s' % input_path)
        with open(input_path, 'r') as f:
            payload = json.load(f)

        self.dataset_name = payload.get('dataset_name', self.dataset_name)
        self.strategy = payload.get('strategy', self.strategy)
        self.num_clients = int(payload.get('num_clients', self.num_clients))
        self.seed = int(payload.get('seed', self.seed))
        self.total_sensors = payload.get('total_sensors', self.total_sensors)
        if payload.get('min_sensors_per_client') is not None:
            self.min_sensors_per_client = int(payload['min_sensors_per_client'])

        self.assignment = {int(cid): list(map(int, idx))
                           for cid, idx in payload['assignment'].items()}
        print('[GeographicPartitioner.load_partition] loaded %d clients from %s'
              % (len(self.assignment), input_path))
        return self.assignment
