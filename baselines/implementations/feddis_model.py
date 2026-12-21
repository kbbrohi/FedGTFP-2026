# -*- coding: utf-8 -*-
"""FedDis backbone (streamlined) for the FedGTFP head-to-head.

FedDis (Federated Disentangled Spatio-Temporal Learning) splits each client's
representation into a PERSONAL (local) and a GLOBAL (shared/federated) component
via two AGCRN encoders, and minimizes the mutual information between them with a
CLUB estimator (the "disentanglement"). The global encoder is federated (FedAvg
of its node-independent weights); the personal encoder + node embeddings stay
local. Prediction sums a personal head and a global head.

Streamlined (per the chosen scope): keeps dual AGCRN + CLUB + federate-global;
drops the original's global pattern-memory, personal pattern-bank, and the
attention-personalized aggregation (plain FedAvg instead). Runs on our z-score
pipeline. AGCRN here is the standard node-adaptive graph conv (softmax(EE^T)
adjacency), the same backbone family as FedGTP minus the inter-client polynomial.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Standard AGCRN (node-adaptive graph conv)                                   #
# --------------------------------------------------------------------------- #
class AVWGCN(nn.Module):
    """Node-adaptive graph conv: adjacency = softmax(relu(E E^T)), Chebyshev K.

    The node embeddings are constant within a forward, so the adaptive weights/bias
    are precomputed once (`precompute`) and the (shared) Chebyshev supports are
    computed once at the encoder level; only the cheap x-dependent op runs per
    timestep (`conv`). This avoids recomputing softmax(EE^T) and the weight einsum
    at every timestep (the original AGCRN's launch-bound bottleneck).
    """

    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        super().__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.empty(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.empty(embed_dim, dim_out))
        nn.init.xavier_uniform_(self.weights_pool)
        nn.init.xavier_uniform_(self.bias_pool)

    def precompute(self, E):
        weights = torch.einsum('nd,dkio->nkio', E, self.weights_pool)   # (N, cheb_k, in, out)
        bias = torch.matmul(E, self.bias_pool)                          # (N, out)
        return weights, bias

    @staticmethod
    def conv(x, supports, weights, bias):
        # x: (B, N, in); supports: (cheb_k, N, N); weights: (N, cheb_k, in, out)
        x_g = torch.einsum('knm,bmc->bknc', supports, x)                # (B, cheb_k, N, in)
        return torch.einsum('bkni,nkio->bno', x_g, weights) + bias      # (B, N, out)


def _cheb_supports(E, cheb_k):
    """Shared Chebyshev support set from node embeddings (computed once/forward)."""
    N = E.shape[0]
    A = F.softmax(F.relu(torch.mm(E, E.t())), dim=1)
    support_set = [torch.eye(N, device=E.device), A]
    for _ in range(2, cheb_k):
        support_set.append(torch.matmul(2 * A, support_set[-1]) - support_set[-2])
    return torch.stack(support_set, dim=0)                              # (cheb_k, N, N)


class AGCRNCell(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AVWGCN(dim_in + dim_out, 2 * dim_out, cheb_k, embed_dim)
        self.update = AVWGCN(dim_in + dim_out, dim_out, cheb_k, embed_dim)

    def step(self, x, state, supports, gw, gb, uw, ub):
        combined = torch.cat((x, state), dim=-1)
        z_r = torch.sigmoid(AVWGCN.conv(combined, supports, gw, gb))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(AVWGCN.conv(candidate, supports, uw, ub))
        return r * state + (1 - r) * hc

    def init_hidden(self, B, device):
        return torch.zeros(B, self.node_num, self.hidden_dim, device=device)


class AGCRNEncoder(nn.Module):
    """Stacked AGCRN cells; returns the last-timestep hidden (B, N, d_model)."""

    def __init__(self, num_nodes, dim_in, d_model, embed_dim, cheb_k=2, layers=2):
        super().__init__()
        self.num_nodes = num_nodes
        self.layers = layers
        self.cheb_k = cheb_k
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.cells = nn.ModuleList([AGCRNCell(num_nodes, dim_in, d_model, cheb_k, embed_dim)])
        for _ in range(1, layers):
            self.cells.append(AGCRNCell(num_nodes, d_model, d_model, cheb_k, embed_dim))

    def forward(self, x):
        # x: (B, T, N, dim_in) -> (B, N, d_model)
        E = self.node_embeddings
        supports = _cheb_supports(E, self.cheb_k)            # once per forward
        cur = x
        for cell in self.cells:
            gw, gb = cell.gate.precompute(E)                 # once per forward
            uw, ub = cell.update.precompute(E)
            h = cell.init_hidden(x.shape[0], x.device)
            inner = []
            for t in range(cur.shape[1]):
                h = cell.step(cur[:, t], h, supports, gw, gb, uw, ub)
                inner.append(h)
            cur = torch.stack(inner, dim=1)                  # (B, T, N, d_model)
        return cur[:, -1]                                    # (B, N, d_model)


# --------------------------------------------------------------------------- #
# CLUB mutual-information upper-bound estimator (from FedDis)                  #
# --------------------------------------------------------------------------- #
class CLUB(nn.Module):
    def __init__(self, x_dim, y_dim, hidden):
        super().__init__()
        self.p_mu = nn.Sequential(nn.Linear(x_dim, hidden // 2), nn.ReLU(),
                                  nn.Linear(hidden // 2, hidden // 2), nn.ReLU(),
                                  nn.Linear(hidden // 2, y_dim))
        self.p_logvar = nn.Sequential(nn.Linear(x_dim, hidden // 2), nn.ReLU(),
                                      nn.Linear(hidden // 2, hidden // 2), nn.ReLU(),
                                      nn.Linear(hidden // 2, y_dim), nn.Tanh())

    def get_mu_logvar(self, x):
        return self.p_mu(x), self.p_logvar(x)

    def forward(self, x, y):
        mu, logvar = self.get_mu_logvar(x)
        idx = torch.randperm(x.shape[0], device=x.device)
        positive = -(mu - y) ** 2 / logvar.exp()
        negative = -(mu - y[idx]) ** 2 / logvar.exp()
        return (positive.sum(-1) - negative.sum(-1)).mean() / 2.0

    def learning_loss(self, x, y):
        mu, logvar = self.get_mu_logvar(x)
        return -(-(mu - y) ** 2 / logvar.exp() - logvar).sum(1).mean(0)


# --------------------------------------------------------------------------- #
# DisST (streamlined): dual encoders + heads + CLUB                           #
# --------------------------------------------------------------------------- #
class DisSTLite(nn.Module):
    def __init__(self, num_nodes, dim_in=1, d_model=64, embed_dim=10, cheb_k=2,
                 layers=2, horizon=12, out_dim=1):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.personal_encoder = AGCRNEncoder(num_nodes, dim_in, d_model, embed_dim, cheb_k, layers)
        self.global_encoder = AGCRNEncoder(num_nodes, dim_in, d_model, embed_dim, cheb_k, layers)
        self.personal_head = nn.Linear(d_model, horizon * out_dim)
        self.global_head = nn.Linear(d_model, horizon * out_dim)
        self.club = CLUB(d_model, d_model, d_model)

    def forward(self, x):
        """x: (B, T, N, dim_in) -> Y (B, N, horizon), S (B,N,d), D (B,N,d)."""
        D = self.personal_encoder(x)                 # personal rep
        S = self.global_encoder(x)                   # global rep
        Yp = self.personal_head(D)                   # (B, N, horizon*out)
        Yu = self.global_head(S)
        Y = Yp + Yu
        if self.out_dim == 1:
            return Y, S, D
        return Y.reshape(Y.shape[0], Y.shape[1], self.horizon, self.out_dim), S, D


# Params that are GLOBAL (federated): the global encoder's node-INDEPENDENT
# weights + the global head. node_embeddings and all personal/CLUB params stay local.
def global_param_keys(model):
    keys = []
    for k in model.state_dict():
        if k.startswith('global_head'):
            keys.append(k)
        elif k.startswith('global_encoder') and 'node_embeddings' not in k:
            keys.append(k)
    return keys


def fedavg_global(models):
    """FedAvg only the global (shared) params across clients; personal stay local."""
    keys = global_param_keys(models[0])
    means = {k: sum(m.state_dict()[k] for m in models) / len(models) for k in keys}
    for m in models:
        sd = m.state_dict()
        for k in keys:
            sd[k] = means[k].clone()
        m.load_state_dict(sd)
