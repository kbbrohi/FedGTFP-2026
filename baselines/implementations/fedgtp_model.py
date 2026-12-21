# -*- coding: utf-8 -*-
"""Single-process, faithful re-implementation of FedGTP (KDD 2024) for the
FedGTFP head-to-head.

Original: baselines/repositories/FedGTP (AGCRN backbone + adaptive-polynomial
inter-client mechanism `adptpolu`, run as a socket-distributed server + N
clients). We reproduce the SAME math in a single process so it can use FedGTFP's
geographic partition, disjoint per-client loaders (identical 12-step splits),
local evaluation, and the standardized 5-artifact output.

Faithfulness notes (vs the original `model/`):
  * AVWGCN (adptpolu): each client compresses its hidden state into embedding-
    weighted summaries EH[k] = transform_k(E)^T @ H of shape (B, d^k, C) -- the
    `d^k` axis is independent of node count, so it carries no raw per-node data.
    The original sums these over clients via the server socket; here we sum them
    directly across the in-process clients (identical result). Each client then
    injects Z = H + sum_k P_k * (transform_k(E) @ sum_EH[k]).
  * transform_k(E): the k-th tensor-power features of the node embeddings,
    built by the same cartesian-product recursion as InterAGCN.transform.
  * FedAvg: weights_pool, bias_pool, poly_coefficients and end_conv are averaged
    across clients each round; node_embeddings stay per-client. (Matches
    AGCRN.fedavg / AVWGCN.fedavg in the original.)
"""
import copy

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


# --------------------------------------------------------------------------- #
# Polynomial embedding features (InterAGCN.transform, socket-free)            #
# --------------------------------------------------------------------------- #
def _cartesian_prod(A, B):
    """Row-wise outer product, flattened: (N, a) x (N, b) -> (N, a*b).

    Vectorized equivalent of the original per-row torch.cartesian_prod map (which
    was a severe launch-bound bottleneck). Element [n, i*b+j] = A[n,i] * B[n,j].
    """
    N, a = A.shape
    b = B.shape[1]
    return (A.unsqueeze(2) * B.unsqueeze(1)).reshape(N, a * b)


def transform_k(k, E):
    """k-th tensor-power features of E: (N, d) -> (N, d**k).

    Mirrors InterAGCN.AVWGCN.transform (binary-exponentiation of the row-wise
    cartesian product). k=0 -> ones(N,1).
    """
    transformed = torch.ones(E.shape[0], 1, device=E.device, dtype=E.dtype)
    cur_pow = _cartesian_prod(transformed, E)
    while k > 0:
        if k % 2 == 1:
            transformed = _cartesian_prod(transformed, cur_pow)
        cur_pow = _cartesian_prod(cur_pow, cur_pow)
        k //= 2
    return transformed


# --------------------------------------------------------------------------- #
# Adaptive graph conv with adptpolu inter-client exchange                     #
# --------------------------------------------------------------------------- #
class AVWGCN(nn.Module):
    """Node-adaptive graph conv with the FedGTP adptpolu inter-client term.

    Shared (FedAvg-averaged) params: weights_pool, bias_pool. The inter-client
    sum is provided by the caller (the joint forward) so this module stays a
    drop-in per-client unit.
    """

    def __init__(self, dim_in, dim_out, embed_dim, act_k):
        super().__init__()
        self.act_k = act_k
        self.weights_pool = nn.Parameter(torch.empty(embed_dim, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.empty(embed_dim, dim_out))
        nn.init.xavier_uniform_(self.weights_pool)
        nn.init.uniform_(self.bias_pool)

    def compute_EH(self, x, transformed_E):
        """Per-client upload EH[k] = transformed_E[k]^T @ x -> (B, d^k, C).

        ``transformed_E`` is precomputed once per forward (node embeddings are
        constant within a forward and shared across all cells/gates), so the
        expensive polynomial features are not rebuilt at every graph-conv call.
        """
        return [torch.einsum('dn,bnc->bdc', e.transpose(0, 1), x) for e in transformed_E]

    def recv_forward(self, x, node_embeddings, transformed_E, sum_EH, poly):
        """Inject the cross-client sum and apply the node-adaptive linear map.

        Args:
            x (Tensor): (B, N, dim_in) this client's GCN input H.
            node_embeddings (Tensor): (N, d).
            transformed_E (list[Tensor]): per-k (N, d^k) from gen_EH.
            sum_EH (list[Tensor]): per-k (B, d^k, dim_in) summed over clients.
            poly (Tensor): (1, act_k+1) polynomial coefficients.
        """
        Z = torch.stack([torch.einsum('nd,bdc->bnc', transformed_E[i], sum_EH[i])
                         for i in range(self.act_k + 1)])          # (K+1, B, N, C)
        Z = torch.einsum('ak,kbnc->abnc', poly, Z)[0]              # (B, N, C)
        Z = x + Z

        weights = torch.einsum('nd,dio->nio', node_embeddings, self.weights_pool)
        bias = torch.matmul(node_embeddings, self.bias_pool)
        x_g = torch.einsum('bni,nio->bno', Z, weights) + bias
        return x_g


class AGCRNCell(nn.Module):
    """GRU cell with two AVWGCN gates (gate -> z,r ; update -> candidate)."""

    def __init__(self, node_num, dim_in, dim_out, embed_dim, act_k):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AVWGCN(dim_in + dim_out, 2 * dim_out, embed_dim, act_k)
        self.update = AVWGCN(dim_in + dim_out, dim_out, embed_dim, act_k)

    def init_hidden_state(self, batch_size, device):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim, device=device)


class AVWDCRNN(nn.Module):
    """Stacked AGCRN cells (encoder)."""

    def __init__(self, node_num, dim_in, dim_out, embed_dim, num_layers, act_k):
        super().__init__()
        self.num_layers = num_layers
        self.cells = nn.ModuleList([AGCRNCell(node_num, dim_in, dim_out, embed_dim, act_k)])
        for _ in range(1, num_layers):
            self.cells.append(AGCRNCell(node_num, dim_out, dim_out, embed_dim, act_k))

    def init_hidden(self, batch_size, device):
        return [c.init_hidden_state(batch_size, device) for c in self.cells]


class FedGTPClient(nn.Module):
    """One client's AGCRN (encoder + end_conv + per-client node embeddings).

    The forward is NOT run standalone -- the joint trainer drives all clients in
    lockstep so the adptpolu EH-sum can be exchanged. This module just holds the
    parameters and the per-call helpers.
    """

    def __init__(self, num_nodes, input_dim, rnn_units, output_dim, horizon,
                 num_layers, embed_dim, act_k):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = rnn_units
        self.output_dim = output_dim
        self.horizon = horizon
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.act_k = act_k

        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.poly_coefficients = nn.Parameter(torch.randn(1, act_k + 1))
        self.encoder = AVWDCRNN(num_nodes, input_dim, rnn_units, embed_dim,
                                num_layers, act_k)
        self.end_conv = nn.Conv2d(1, horizon * output_dim, kernel_size=(1, rnn_units),
                                  bias=True)


# --------------------------------------------------------------------------- #
# Joint (lockstep) forward over all clients with the adptpolu exchange        #
# --------------------------------------------------------------------------- #
def _gconv_joint(gcn_list, xs, Es, transformed_Es, polys):
    """Run one AVWGCN across all clients with the cross-client EH-sum.

    Args:
        gcn_list (list[AVWGCN]): one per client (same sub-module position).
        xs (list[Tensor]): per-client (B, N_c, dim_in).
        Es (list[Tensor]): per-client node embeddings (N_c, d).
        transformed_Es (list[list[Tensor]]): per-client, per-k polynomial features
            (precomputed once per forward).
        polys (list[Tensor]): per-client (1, act_k+1).

    Returns:
        list[Tensor]: per-client (B, N_c, dim_out).
    """
    act_k = gcn_list[0].act_k
    C = len(gcn_list)
    EHs = [gcn_list[c].compute_EH(xs[c], transformed_Es[c]) for c in range(C)]
    # sum_EH[k] = sum over clients of EH_c[k]  -> (B, d^k, dim_in)
    sum_EH = [sum(EHs[c][k] for c in range(C)) for k in range(act_k + 1)]
    return [gcn_list[c].recv_forward(xs[c], Es[c], transformed_Es[c], sum_EH, polys[c])
            for c in range(C)]


def joint_forward_ref(clients, sources):
    """Reference (per-client Python loop) lockstep forward. Correct but slow --
    kept for equivalence testing against the vectorized `joint_forward`.

    Args:
        clients (list[FedGTPClient]): the per-client models.
        sources (list[Tensor]): per-client input (B, T_in, N_c, input_dim).

    Returns:
        list[Tensor]: per-client prediction (B, horizon, N_c, output_dim).
    """
    C = len(clients)
    device = sources[0].device
    B = sources[0].shape[0]
    seq_len = sources[0].shape[1]
    Es = [cl.node_embeddings for cl in clients]
    polys = [cl.poly_coefficients for cl in clients]
    # Polynomial embedding features: constant within a forward and shared across
    # all cells/gates of a client, so compute ONCE here (not per gconv call).
    transformed_Es = [[transform_k(k, cl.node_embeddings) for k in range(cl.act_k + 1)]
                      for cl in clients]

    # Per-client encoder hidden states, one entry per layer.
    states = [cl.encoder.init_hidden(B, device) for cl in clients]
    current = [sources[c] for c in range(C)]  # (B, T, N_c, dim)

    num_layers = clients[0].num_layers
    for layer in range(num_layers):
        inner = [[] for _ in range(C)]
        h = [states[c][layer] for c in range(C)]
        for t in range(seq_len):
            xt = [current[c][:, t, :, :] for c in range(C)]               # (B, N_c, dim_in)
            inp = [torch.cat([xt[c], h[c]], dim=-1) for c in range(C)]    # (B, N_c, dim_in+hid)
            gate_gcns = [clients[c].encoder.cells[layer].gate for c in range(C)]
            upd_gcns = [clients[c].encoder.cells[layer].update for c in range(C)]
            z_r = _gconv_joint(gate_gcns, inp, Es, transformed_Es, polys)
            new_h = []
            cand_in = []
            zr_split = []
            for c in range(C):
                z, r = torch.split(torch.sigmoid(z_r[c]), clients[c].hidden_dim, dim=-1)
                zr_split.append((z, r))
                cand_in.append(torch.cat([xt[c], z * h[c]], dim=-1))
            cand = _gconv_joint(upd_gcns, cand_in, Es, transformed_Es, polys)
            for c in range(C):
                z, r = zr_split[c]
                hc = torch.tanh(cand[c])
                new_h.append(r * h[c] + (1 - r) * hc)
            h = new_h
            for c in range(C):
                inner[c].append(h[c])
        current = [torch.stack(inner[c], dim=1) for c in range(C)]        # (B, T, N_c, hid)

    # end_conv predictor per client, on the last timestep.
    preds = []
    for c in range(C):
        out = current[c][:, -1:, :, :]                                    # (B, 1, N_c, hid)
        out = clients[c].end_conv(out)                                    # (B, horizon*out, N_c, 1)
        out = out.squeeze(-1).reshape(-1, clients[c].horizon,
                                      clients[c].output_dim, clients[c].num_nodes)
        preds.append(out.permute(0, 1, 3, 2))                             # (B, horizon, N_c, out)
    return preds


# --------------------------------------------------------------------------- #
# Vectorized joint forward (clients batched on a leading axis)                 #
# --------------------------------------------------------------------------- #
def _gconv_batched(x, E_pad, tE_pad, Wp, Bp, poly, act_k):
    """One AVWGCN for all clients at once (adptpolu), clients on axis 0.

    Args:
        x (Tensor): (C, B, N, dim_in).
        E_pad (Tensor): (C, N, d) node embeddings (padded rows = 0).
        tE_pad (list[Tensor]): per-k (C, N, d^k) polynomial features.
        Wp (Tensor): (C, d, dim_in, dim_out) stacked weights_pool.
        Bp (Tensor): (C, d, dim_out) stacked bias_pool.
        poly (Tensor): (C, act_k+1) polynomial coefficients.
    Returns:
        Tensor: (C, B, N, dim_out).
    """
    # EH[k] = sum_n tE[k] * x  -> (C, B, d^k, dim_in); summed over clients -> (B, d^k, dim_in)
    sum_EH = [torch.einsum('cnk,cbni->cbki', tE_pad[k], x).sum(0)
              for k in range(act_k + 1)]
    Zstack = torch.stack([torch.einsum('cnk,bki->cbni', tE_pad[k], sum_EH[k])
                          for k in range(act_k + 1)])              # (K+1, C, B, N, din)
    Z = x + torch.einsum('ck,kcbni->cbni', poly, Zstack)          # (C, B, N, din)
    weights = torch.einsum('cnd,cdio->cnio', E_pad, Wp)           # (C, N, din, dout)
    bias = torch.einsum('cnd,cdo->cno', E_pad, Bp)                # (C, N, dout)
    return torch.einsum('cbni,cnio->cbno', Z, weights) + bias.unsqueeze(1)


def joint_forward(clients, sources):
    """Vectorized lockstep forward of all clients with the adptpolu exchange.

    Clients are padded to a common node count and processed on a leading axis, so
    the only Python loops are the (unavoidable) recurrence over layers/timesteps.
    Padded nodes have zero input/embedding -> they contribute 0 to the cross-client
    EH-sum and are sliced off the output, so results are identical (to fp tol) to
    `joint_forward_ref`.

    Args:
        clients (list[FedGTPClient]): per-client models.
        sources (list[Tensor]): per-client input (B, T_in, N_c, input_dim).

    Returns:
        list[Tensor]: per-client prediction (B, horizon, N_c, output_dim).
    """
    C = len(clients)
    device = sources[0].device
    B, T = sources[0].shape[0], sources[0].shape[1]
    din = clients[0].input_dim
    d = clients[0].embed_dim
    act_k = clients[0].act_k
    hidden = clients[0].hidden_dim
    num_layers = clients[0].num_layers
    N_list = [cl.num_nodes for cl in clients]
    N_max = max(N_list)

    # Pad inputs and embeddings to N_max (padding = 0).
    current = torch.zeros(C, B, T, N_max, din, device=device)
    E_pad = torch.zeros(C, N_max, d, device=device)
    for c in range(C):
        current[c, :, :, :N_list[c], :] = sources[c]
        E_pad[c, :N_list[c], :] = clients[c].node_embeddings
    tE_pad = [transform_k(k, E_pad.reshape(C * N_max, d)).reshape(C, N_max, -1)
              for k in range(act_k + 1)]
    poly = torch.cat([cl.poly_coefficients for cl in clients], dim=0)   # (C, act_k+1)

    def _stack(getter):
        return torch.stack([getter(cl) for cl in clients])

    # Gradient checkpointing on each timestep: when building the backward graph,
    # holding all clients' (padded) per-timestep activations across T steps blows
    # GPU memory for unbalanced/large partitions (e.g. PEMS04 N_max=115, LargeST
    # N_max~107). Checkpointing recomputes them in backward instead -- exact, ~1.3x
    # compute. No effect under no_grad (eval).
    use_ckpt = torch.is_grad_enabled()

    # Per-layer weights are passed as ARGUMENTS (not captured) so checkpoint's
    # deferred backward recompute binds the correct layer's weights -- capturing
    # by closure would late-bind to the final layer. E_pad/tE_pad/poly are
    # forward-constant (shared across layers), so closure capture is fine.
    def _cell_step(h, xt, Wg, Bg, Wu, Bu):
        inp = torch.cat([xt, h], dim=-1)
        z_r = torch.sigmoid(_gconv_batched(inp, E_pad, tE_pad, Wg, Bg, poly, act_k))
        z, r = torch.split(z_r, hidden, dim=-1)
        cand_in = torch.cat([xt, z * h], dim=-1)
        hc = torch.tanh(_gconv_batched(cand_in, E_pad, tE_pad, Wu, Bu, poly, act_k))
        return r * h + (1 - r) * hc

    for layer in range(num_layers):
        h = torch.zeros(C, B, N_max, hidden, device=device)  # fresh per layer (matches ref)
        Wg = _stack(lambda cl: cl.encoder.cells[layer].gate.weights_pool)
        Bg = _stack(lambda cl: cl.encoder.cells[layer].gate.bias_pool)
        Wu = _stack(lambda cl: cl.encoder.cells[layer].update.weights_pool)
        Bu = _stack(lambda cl: cl.encoder.cells[layer].update.bias_pool)
        inner = []
        for t in range(T):
            xt = current[:, :, t, :, :]                              # (C, B, N, din_cell)
            if use_ckpt:
                h = checkpoint(_cell_step, h, xt, Wg, Bg, Wu, Bu, use_reentrant=False)
            else:
                h = _cell_step(h, xt, Wg, Bg, Wu, Bu)
            inner.append(h)
        current = torch.stack(inner, dim=2)                          # (C, B, T, N, hidden)

    # end_conv (per-node linear hidden -> horizon*output), batched over clients.
    last = current[:, :, -1, :, :]                                   # (C, B, N, hidden)
    Wc = _stack(lambda cl: cl.end_conv.weight.squeeze(1).squeeze(1))  # (C, ho, hidden)
    bc = _stack(lambda cl: cl.end_conv.bias)                          # (C, ho)
    out = torch.einsum('cbnh,coh->cbno', last, Wc) + bc[:, None, None, :]
    horizon = clients[0].horizon
    out_dim = clients[0].output_dim
    out = out.reshape(C, B, N_max, horizon, out_dim)
    return [out[c, :, :N_list[c]].permute(0, 2, 1, 3).contiguous() for c in range(C)]


# --------------------------------------------------------------------------- #
# FedAvg of the shared parameters across clients                              #
# --------------------------------------------------------------------------- #
# Shared (averaged) submodule attributes; node_embeddings is intentionally absent.
_SHARED_PREFIXES = ('encoder.', 'end_conv.', 'poly_coefficients')


def fedavg_shared(clients):
    """Average the shared params (encoder weights/bias_pool, end_conv, poly) across
    clients, in place. node_embeddings are left per-client."""
    C = len(clients)
    ref = clients[0].state_dict()
    shared_keys = [k for k in ref
                   if k.startswith(_SHARED_PREFIXES) and not k.endswith('node_embeddings')]
    means = {k: sum(cl.state_dict()[k] for cl in clients) / C for k in shared_keys}
    for cl in clients:
        sd = cl.state_dict()
        for k in shared_keys:
            sd[k] = means[k].clone()
        cl.load_state_dict(sd)
