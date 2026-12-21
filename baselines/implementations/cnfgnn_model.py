# -*- coding: utf-8 -*-
"""CNFGNN backbone (streamlined) for the FedGTFP head-to-head.

CNFGNN (Meng et al., KDD 2021) = federated per-node temporal model + a SERVER
GNN over the graph that captures cross-node spatial dependency, injected back
into each node's prediction. Original (baselines/repositories/CNFGNN) uses a
GRU seq2seq + a torch_geometric GraphNet with alternating client/server training.

Streamlined adaptation (no torch_geometric dependency; consistent with the other
FedGTFP adapters):
  * node model = per-node GRU encoder + linear head over [temporal, spatial]
    (FedAvg'd across clients),
  * server model = a 2-layer DENSE GCN over the GLOBAL normalized adjacency
    (we already have adj_mx) producing a per-node spatial embedding,
  * joint per-batch forward: every client's encodings are gathered onto the
    global graph, the GCN propagates, and each client decodes with its slice.
Drops: the torch_geometric GraphNet, the autoregressive seq2seq decoder, and
strict alternating training (we train encoders + GCN jointly, FedAvg the node
model each round; the GCN is the shared server model).
"""
import numpy as np
import torch
import torch.nn as nn


def normalize_adj(adj):
    """Symmetric-normalized adjacency with self-loops: D^-1/2 (A+I) D^-1/2.

    Args:
        adj (np.ndarray): (N, N) adjacency (weighted or binary).
    Returns:
        torch.FloatTensor: (N, N) normalized adjacency.
    """
    A = (np.asarray(adj, dtype=np.float64) != 0).astype(np.float64)
    np.fill_diagonal(A, 1.0)
    d = A.sum(1)
    dinv = np.zeros_like(d)
    nz = d > 0
    dinv[nz] = np.power(d[nz], -0.5)
    Ahat = (A * dinv[:, None]) * dinv[None, :]
    return torch.tensor(Ahat, dtype=torch.float32)


class NodeModel(nn.Module):
    """Per-node temporal encoder (GRU) + prediction head over [temporal, spatial]."""

    def __init__(self, in_dim=1, hidden=64, layers=2, horizon=12, dropout=0.2):
        super().__init__()
        self.hidden = hidden
        self.encoder = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(2 * hidden, horizon)

    def encode(self, x):
        """(B, N, F, T) -> last-hidden (B, N, hidden)."""
        B, N, F, T = x.shape
        xr = x.permute(0, 1, 3, 2).reshape(B * N, T, F)
        out, _ = self.encoder(xr)
        return out[:, -1, :].reshape(B, N, self.hidden)

    def predict(self, h, s):
        """[temporal h, spatial s] (B, N, hidden) each -> (B, N, horizon)."""
        return self.head(torch.cat([h, s], dim=-1))


class DenseGCN(nn.Module):
    """2-layer dense graph conv over a fixed normalized adjacency (server model)."""

    def __init__(self, hidden=64, dropout=0.0):
        super().__init__()
        self.w1 = nn.Linear(hidden, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, H, Ahat):
        """H (B, N, hidden), Ahat (N, N) -> (B, N, hidden)."""
        x = torch.relu(self.w1(torch.einsum('nm,bmh->bnh', Ahat, H)))
        x = self.drop(x)
        x = self.w2(torch.einsum('nm,bmh->bnh', Ahat, x))
        return x


def joint_forward(nodes, gcn, xs, global_idx, n_total, Ahat, device):
    """Encode all clients, gather onto the global graph, GCN, decode per client.

    Args:
        nodes (list[NodeModel]): per-client node models.
        gcn (DenseGCN): shared server GNN.
        xs (list[Tensor]): per-client input (B, N_c, F, T) on device.
        global_idx (list[LongTensor]): per-client global sensor indices.
        n_total (int): total number of sensors (global graph size).
        Ahat (Tensor): (n_total, n_total) normalized adjacency on device.
    Returns:
        list[Tensor]: per-client prediction (B, N_c, horizon).
    """
    B = xs[0].shape[0]
    hidden = nodes[0].hidden
    hs = [nodes[c].encode(xs[c]) for c in range(len(nodes))]   # (B, N_c, hidden)
    H = torch.zeros(B, n_total, hidden, device=device)
    for c in range(len(nodes)):
        H = H.index_copy(1, global_idx[c], hs[c])
    S = gcn(H, Ahat)                                            # (B, n_total, hidden)
    return [nodes[c].predict(hs[c], S.index_select(1, global_idx[c]))
            for c in range(len(nodes))]


def fedavg_nodes(nodes):
    """Average node-model params across clients (the server GCN is not averaged)."""
    keys = list(nodes[0].state_dict().keys())
    means = {k: sum(n.state_dict()[k] for n in nodes) / len(nodes) for k in keys}
    for n in nodes:
        n.load_state_dict(means)
