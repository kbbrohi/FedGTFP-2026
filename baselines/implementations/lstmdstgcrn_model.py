# -*- coding: utf-8 -*-
"""LSTM-DSTGCRN model — simplified static-embedding variant for FedGTFP pipeline.

Adapted from 'Federated Dynamic Modeling and Learning for Spatiotemporal Data
Forecasting' (Pham et al., 2025). Keeps the AVWDCRNN backbone (AGCRN-family with
hyperGNN node-adaptive adjacency) with static per-node embeddings
(dynamic_embed=False, TNE=False). The socket-based FL communication and
module-wise/attentive aggregation schemes are stripped; use plain FedAvg via
fedavg_all(). The model code is adapted from the original repo's
MODELS/LSTM_DSTGCRN/LSTM_DSTGCRN.py.

Forward I/O:
    input  : (B, T, N, F)   — permute from our (B, N, F, T) in the adapter
    output : (B, T_out, N, 1) → adapter squeezes and permutes to (B, N, T_out)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class AVWGCN(nn.Module):
    """Adaptive-view graph convolution with learnable node embeddings (static path)."""
    def __init__(self, num_nodes, dim_in, dim_out, cheb_k, embed_dim, hgnn_dim1, hgnn_dim2):
        super().__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(
            torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
        self.fc = nn.Sequential(OrderedDict([
            ('fc1', nn.Linear(dim_in, hgnn_dim1)),
            ('sig1', nn.Sigmoid()),
            ('fc2', nn.Linear(hgnn_dim1, hgnn_dim2)),
            ('sig2', nn.Sigmoid()),
            ('fc3', nn.Linear(hgnn_dim2, embed_dim)),
        ]))
        nn.init.xavier_uniform_(self.weights_pool.data)
        nn.init.zeros_(self.bias_pool.data)
        # Identity is fixed by the client's node count: register it once instead
        # of calling torch.eye() on every timestep (this forward runs T x 2 times
        # per batch). persistent=False keeps it out of state_dict / FedAvg.
        self.register_buffer('I', torch.eye(num_nodes), persistent=False)

    @staticmethod
    def _laplacian(graph, I):
        # D^{-1/2} (graph + I) D^{-1/2}. Computed by row/column scaling rather
        # than diag_embed() + two (B,N,N)@(B,N,N) matmuls: mathematically the
        # same (d_i * g_ij * d_j) but far fewer kernels and no B*N*N temporary.
        g = graph + I
        d = g.sum(-1).pow(-0.5)
        return g * d.unsqueeze(-1) * d.unsqueeze(-2)

    def forward(self, x, node_embeddings):
        # x: (B, N, dim_in),  node_embeddings: (1, N, embed_dim) -> squeezed to (N, embed_dim)
        emb = node_embeddings.squeeze(0)          # (N, embed_dim)

        filt = self.fc(x)                                         # (B, N, embed_dim)
        nodevec = torch.tanh(emb.unsqueeze(0) * filt)             # (B, N, embed_dim)

        adj = F.relu(nodevec @ nodevec.transpose(-1, -2))         # (B, N, N)
        s2 = self._laplacian(adj, self.I)                         # (B, N, N)
        s3 = self._laplacian(adj, s2)                             # (B, N, N)

        # The first Chebyshev term is I @ x, which equals x exactly; the
        # identity einsum is skipped (bit-exact, one fewer kernel per call).
        xg2 = torch.einsum('bnm,bmc->bnc', s2, x)
        xg3 = torch.einsum('bnm,bmc->bnc', s3, x)
        xg = torch.stack([x, xg2, xg3], dim=1).permute(0, 2, 1, 3)  # (B, N, 3, dim_in)

        weights = torch.einsum('nd,dkio->nkio', emb, self.weights_pool)  # (N, 3, in, out)
        bias = emb @ self.bias_pool                                        # (N, dim_out)
        out = torch.einsum('bnki,nkio->bno', xg, weights) + bias          # (B, N, dim_out)
        return out, s2


class AGCRNCell(nn.Module):
    def __init__(self, num_nodes, dim_in, dim_out, cheb_k, embed_dim, hgnn_dim1, hgnn_dim2):
        super().__init__()
        self.hidden_dim = dim_out
        self.gate = AVWGCN(num_nodes, dim_in + dim_out, 2 * dim_out, cheb_k,
                           embed_dim, hgnn_dim1, hgnn_dim2)
        self.update = AVWGCN(num_nodes, dim_in + dim_out, dim_out, cheb_k,
                             embed_dim, hgnn_dim1, hgnn_dim2)
        self.num_nodes = num_nodes

    def forward(self, x, state, node_embeddings):
        # x: (B, N, dim_in), state: (B, N, hidden). `state` is already on x's
        # device (see LSTMDSTGCRNLite.forward), so the per-step .to() calls that
        # used to run 3x per timestep are gone.
        inp = torch.cat([x, state], dim=-1)
        zr, adj = self.gate(inp, node_embeddings)
        zr = torch.sigmoid(zr)
        z, r = zr.split(self.hidden_dim, dim=-1)
        cand, _ = self.update(torch.cat([x, z * state], dim=-1), node_embeddings)
        h = r * state + (1 - r) * torch.tanh(cand)
        return h, adj

    def init_hidden(self, batch_size, device=None, dtype=None):
        return torch.zeros(batch_size, self.num_nodes, self.hidden_dim,
                           device=device, dtype=dtype)


class AVWDCRNN(nn.Module):
    def __init__(self, num_nodes, dim_in, dim_out, cheb_k, embed_dim,
                 hgnn_dim1, hgnn_dim2, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.cells = nn.ModuleList()
        self.cells.append(AGCRNCell(num_nodes, dim_in, dim_out, cheb_k,
                                    embed_dim, hgnn_dim1, hgnn_dim2))
        for _ in range(1, num_layers):
            self.cells.append(AGCRNCell(num_nodes, dim_out, dim_out, cheb_k,
                                        embed_dim, hgnn_dim1, hgnn_dim2))

    def forward(self, x, init_state, node_embeddings):
        # x: (B, T, N, dim_in)
        T = x.shape[1]
        cur = x
        adjs = []
        for i, cell in enumerate(self.cells):
            state = init_state[i]
            steps = []
            for t in range(T):
                state, adj = cell(cur[:, t], state, node_embeddings)
                steps.append(state)
                if i == self.num_layers - 1:
                    adjs.append(adj)
            cur = torch.stack(steps, dim=1)   # (B, T, N, dim_out)
        return cur, adjs

    def init_hidden(self, batch_size, device=None, dtype=None):
        return torch.stack([c.init_hidden(batch_size, device, dtype)
                            for c in self.cells])


class LSTMDSTGCRNLite(nn.Module):
    """
    Static-embedding variant of LSTM-DSTGCRN for the FedGTFP baseline pipeline.

    Input : (B, T_in, N, input_dim)
    Output: (B, T_out, N, output_dim)  [adapter squeezes dim=-1 and permutes to (B,N,T_out)]
    """
    def __init__(self, num_nodes, input_dim=1, rnn_units=64, output_dim=1,
                 horizon=12, num_layers=1, embed_dim=10, cheb_k=3,
                 hgnn_dim1=20, hgnn_dim2=40):
        super().__init__()
        self.num_nodes = num_nodes
        self.horizon = horizon
        self.node_embeddings = nn.Parameter(
            torch.randn(1, num_nodes, embed_dim) * 0.01)
        self.encoder = AVWDCRNN(num_nodes, input_dim, rnn_units, cheb_k,
                                embed_dim, hgnn_dim1, hgnn_dim2, num_layers)
        self.end_conv = nn.Conv2d(1, horizon * output_dim,
                                  kernel_size=(1, rnn_units), bias=True)
        self.output_dim = output_dim
        self.rnn_units = rnn_units

    def forward(self, x):
        # x: (B, T, N, F)
        # Allocate the initial hidden state directly on the compute device: the
        # old path built it on CPU and copied host->device on EVERY batch.
        init = self.encoder.init_hidden(x.shape[0], x.device, x.dtype)
        enc_out, adjs = self.encoder(x, init, self.node_embeddings)  # (B, T, N, rnn)
        last = enc_out[:, -1:, :, :]                                  # (B, 1, N, rnn)
        pred = self.end_conv(last)                                    # (B, horizon*out, N, 1)
        pred = pred.squeeze(-1).reshape(-1, self.horizon, self.output_dim, self.num_nodes)
        pred = pred.permute(0, 1, 3, 2)                               # (B, horizon, N, out_dim)
        return pred, adjs


# --------------------------------------------------------------------------- #
# Federation helper                                                            #
# --------------------------------------------------------------------------- #

def _base(module):
    """Underlying module, unwrapping torch.compile if present.

    A compiled module stores the original under ``_orig_mod`` and prefixes its
    state_dict keys with ``_orig_mod.``. Aggregation must go through the base so
    key names stay identical whether or not --compile is used.
    """
    return getattr(module, '_orig_mod', module)


def fedavg_all(clients):
    bases = [_base(cl) for cl in clients]
    n = len(bases)
    keys = list(bases[0].state_dict().keys())
    ref_shapes = {k: v.shape for k, v in bases[0].state_dict().items()}
    shareable = [k for k in keys
                 if all(b.state_dict()[k].shape == ref_shapes[k] for b in bases)]

    global_sd = {k: sum(b.state_dict()[k].float().cpu() for b in bases) / n
                 for k in shareable}
    for b in bases:
        sd = b.state_dict()
        b.load_state_dict({k: global_sd[k].to(sd[k].device).to(sd[k].dtype)
                           for k in shareable}, strict=False)
