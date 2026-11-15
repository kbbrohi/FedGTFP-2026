"""Self-Supervised Boundary Attention Completion (SBAC) -- FedGTFP v2, C1.

At server aggregation the node-dependent spatial-attention matrices (SAt.bs,
SAt.Vs) are reconstructed block-diagonally from disjoint clients; the CROSS-client
off-diagonal entries that correspond to real cut edges have no owner and were
previously filled by a hand-rolled heuristic ((term1+term2)/2 boundary
averaging). SBAC replaces that heuristic with a small learned regressor that is
fit *self-supervisedly* each round on the OBSERVED intra-client entries (where a
true value exists) and then queried on the cross-client edges.

Design decisions (documented, where the spec was open):
  * Node roles. The model builds its adaptive adjacency as
    ``softmax(relu(node_emb1 @ node_emb2.T))`` -- node_emb1 is the *source* and
    node_emb2 the *target* embedding. SBAC mirrors this: for entry (i, j) it uses
    ``e_i = node_emb1[i]`` and ``e_j = node_emb2[j]``.
  * Feature vector per (i, j):  ``[e_i , e_j , e_i * e_j , edge_feats(i, j)]``
    with ``edge_feats = [A[i, j], deg_norm[i], deg_norm[j]]`` (adjacency weight of
    the edge and normalised degrees of the two endpoints). Minimal, per spec.
  * One MLP head per node-matrix parameter key (e.g. BlockList.0.SAt.bs,
    BlockList.0.SAt.Vs, BlockList.1.SAt.bs, ...): distinguishes bs vs Vs and
    block automatically, and generalises to any number of blocks.
  * Parameters persist across rounds (warm start); a single shared Adam optimiser
    covers all heads.

The module is deliberately self-contained (no import from fedgtfp) so it can be
unit-tested in isolation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe(key: str) -> str:
    """ModuleDict keys may not contain '.' -- sanitise a state_dict key."""
    return key.replace('.', '_')


class _EntryMLP(nn.Module):
    """2-hidden-layer MLP mapping a per-edge feature vector to a scalar entry."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):                      # (M, in_dim) -> (M,)
        return self.net(x).squeeze(-1)


class SBACompleter:
    """Self-supervised regressor that completes cross-client bs/Vs entries.

    Typical use (once per round, at the server, after node embeddings have been
    reconstructed)::

        sbac.fit_round(observed, E1, E2)            # self-supervised fit
        est = sbac.predict(key, i_idx, j_idx, E1, E2)   # cross-edge estimates
    """

    def __init__(self, node_matrix_keys, emb_dim, device,
                 hidden=64, n_edge_feats=3, lr=1e-3, huber_delta=1.0,
                 steps=100, max_pairs=20000, holdout_frac=0.1, seed=0):
        self.keys = list(node_matrix_keys)
        self.emb_dim = int(emb_dim)
        self.device = device
        self.n_edge_feats = int(n_edge_feats)
        self.steps = int(steps)
        self.max_pairs = int(max_pairs)
        self.holdout_frac = float(holdout_frac)
        self.huber_delta = float(huber_delta)

        in_dim = 3 * self.emb_dim + self.n_edge_feats
        self.heads = nn.ModuleDict({
            _safe(k): _EntryMLP(in_dim, hidden) for k in self.keys}).to(device)
        params = [p for h in self.heads.values() for p in h.parameters()]
        self.opt = torch.optim.Adam(params, lr=lr)
        self._rng = np.random.RandomState(seed)

        # Edge-feature scaffolding (filled by set_adjacency).
        self._adj = None            # dense (N, N) float tensor
        self._deg_norm = None       # (N,) normalised degree

    # ------------------------------------------------------------------ #
    def set_adjacency(self, adj_mx):
        """Cache dense adjacency + normalised degrees for edge features.

        Args:
            adj_mx (np.ndarray): (N, N) global adjacency (weights >= 0).
        """
        A = torch.as_tensor(np.asarray(adj_mx), dtype=torch.float32, device=self.device)
        self._adj = A
        deg = A.sum(dim=1)
        self._deg_norm = deg / deg.max().clamp(min=1e-8)

    def _edge_feats(self, i_idx, j_idx):
        """(M, n_edge_feats): [A[i,j], deg_norm[i], deg_norm[j]]."""
        aij = self._adj[i_idx, j_idx]
        return torch.stack([aij, self._deg_norm[i_idx], self._deg_norm[j_idx]], dim=1)

    def _features(self, i_idx, j_idx, E1, E2):
        """(M, 3*emb + edge) feature matrix for the given index pairs."""
        e_i = E1[i_idx]
        e_j = E2[j_idx]
        return torch.cat([e_i, e_j, e_i * e_j, self._edge_feats(i_idx, j_idx)], dim=1)

    # ------------------------------------------------------------------ #
    def fit_round(self, observed, E1, E2):
        """Fit heads for one round on observed intra-client entries.

        Args:
            observed (dict): key -> (i_idx LongTensor, j_idx LongTensor,
                targets FloatTensor) of OBSERVED intra-client entries (same
                order of i/j across keys is not required).
            E1, E2 (torch.Tensor): reconstructed global node embeddings
                (N, emb_dim) -- node_emb1 / node_emb2.

        Returns:
            dict: key -> {'train_loss', 'holdout_loss', 'n_pairs', 'n_holdout'}.
        """
        E1 = E1.detach().to(self.device).float()
        E2 = E2.detach().to(self.device).float()

        # Build train/holdout feature tensors per key (subsample to max_pairs).
        prepared = {}
        for k in self.keys:
            if k not in observed:
                continue
            i_idx, j_idx, tgt = observed[k]
            i_idx = i_idx.to(self.device).long()
            j_idx = j_idx.to(self.device).long()
            tgt = tgt.to(self.device).float()
            n = i_idx.numel()
            if n == 0:
                continue
            if n > self.max_pairs:
                sel = torch.as_tensor(
                    self._rng.choice(n, self.max_pairs, replace=False),
                    device=self.device, dtype=torch.long)
                i_idx, j_idx, tgt = i_idx[sel], j_idx[sel], tgt[sel]
                n = self.max_pairs
            # Deterministic 90/10 split (shuffle with the module RNG).
            perm = torch.as_tensor(self._rng.permutation(n), device=self.device,
                                   dtype=torch.long)
            n_hold = max(1, int(round(self.holdout_frac * n))) if n > 1 else 0
            hold_idx, tr_idx = perm[:n_hold], perm[n_hold:]
            feats = self._features(i_idx, j_idx, E1, E2)
            prepared[k] = {
                'x_tr': feats[tr_idx], 'y_tr': tgt[tr_idx],
                'x_ho': feats[hold_idx], 'y_ho': tgt[hold_idx],
            }

        if not prepared:
            return {}

        # A few gradient steps on the pooled Huber loss over all heads.
        last_tr = {}
        for _ in range(self.steps):
            self.opt.zero_grad(set_to_none=True)
            total = None
            for k, d in prepared.items():
                if d['x_tr'].shape[0] == 0:
                    continue
                pred = self.heads[_safe(k)](d['x_tr'])
                loss = F.huber_loss(pred, d['y_tr'], delta=self.huber_delta)
                total = loss if total is None else total + loss
                last_tr[k] = float(loss.detach())
            if total is None:
                break
            total.backward()
            self.opt.step()

        # Held-out diagnostics (paper figure: completion quality).
        diag = {}
        with torch.no_grad():
            for k, d in prepared.items():
                ho_loss = float('nan')
                if d['x_ho'].shape[0] > 0:
                    pred_ho = self.heads[_safe(k)](d['x_ho'])
                    ho_loss = float(F.huber_loss(pred_ho, d['y_ho'],
                                                 delta=self.huber_delta))
                diag[k] = {
                    'train_loss': last_tr.get(k, float('nan')),
                    'holdout_loss': ho_loss,
                    'n_pairs': int(d['x_tr'].shape[0]),
                    'n_holdout': int(d['x_ho'].shape[0]),
                }
        return diag

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, key, i_idx, j_idx, E1, E2):
        """Predict entries for the given (i, j) pairs under one head.

        Returns:
            torch.Tensor: (M,) predicted scalar entries (detached).
        """
        if _safe(key) not in self.heads:
            raise KeyError(f"SBAC has no head for key '{key}'")
        E1 = E1.detach().to(self.device).float()
        E2 = E2.detach().to(self.device).float()
        i_idx = i_idx.to(self.device).long()
        j_idx = j_idx.to(self.device).long()
        if i_idx.numel() == 0:
            return torch.zeros(0, device=self.device)
        feats = self._features(i_idx, j_idx, E1, E2)
        return self.heads[_safe(key)](feats)
