"""AGCRN backbone (Bai et al., NeurIPS 2020) adapted to the FedGTFP interface.

Why: the ASTGCN backbone (2019, attention + Chebyshev) is the weak link -- it is
matched by a plain GRU on speed data and beaten by AGCRN on the PEMS flow
benchmarks. AGCRN is the recurrent, node-adaptive backbone used by four of the
project's baselines (FedGTP/FedDis/AutoFed/LSTM-DSTGCRN).

Federation mapping (the reason this drops into the existing consensus cleanly):
    * ``node_embeddings`` (N, embed_dim) -- the ONLY node-dependent parameter;
      it is per-sensor and must be reconstructed/kept per client, exactly like
      ASTGCN's node_emb1/node_emb2. `_categorize_keys` routes it to node_vec.
    * weights_pool / bias_pool / end_conv / STID tables -- node-INDEPENDENT
      (shared across sensors) -> federated-averaged by the existing consensus.

Interface parity with ASTGCN_submodule:
    * forward(x, halo_inputs=None, halo_scatter=None, halo_emb=None) -> (B, N, T_out)
      (the boundary args are accepted and ignored in this Phase-1 backbone; the
      boundary contribution is wired onto the adaptive adjacency in Phase 2).
    * Optional persistence residual head (zero-init predictor -> starts at
      persistence), and optional STID calendar channels are peeled off the input
      so the encoder always runs on the raw signal (input_dim == 1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AVWGCN(nn.Module):
    """Adaptive vertex-wise graph convolution (canonical AGCRN)."""

    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        super(AVWGCN, self).__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))

    def forward(self, x, node_embeddings):
        # x: (B, N, dim_in);  node_embeddings: (N, embed_dim)
        node_num = node_embeddings.shape[0]
        supports = F.softmax(F.relu(torch.mm(node_embeddings, node_embeddings.transpose(0, 1))), dim=1)
        support_set = [torch.eye(node_num).to(supports.device), supports]
        for k in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        supports = torch.stack(support_set, dim=0)                       # (cheb_k, N, N)
        weights = torch.einsum('nd,dkio->nkio', node_embeddings, self.weights_pool)  # (N,cheb_k,in,out)
        bias = torch.matmul(node_embeddings, self.bias_pool)             # (N, dim_out)
        x_g = torch.einsum("knm,bmc->bknc", supports, x)                 # (B, cheb_k, N, in)
        x_g = x_g.permute(0, 2, 1, 3)                                    # (B, N, cheb_k, in)
        x_gconv = torch.einsum('bnki,nkio->bno', x_g, weights) + bias    # (B, N, dim_out)
        return x_gconv


class AGCRNCell(nn.Module):
    """GRU cell whose linear maps are replaced by adaptive graph convolutions."""

    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim):
        super(AGCRNCell, self).__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AVWGCN(dim_in + dim_out, 2 * dim_out, cheb_k, embed_dim)
        self.update = AVWGCN(dim_in + dim_out, dim_out, cheb_k, embed_dim)

    def forward(self, x, state, node_embeddings):
        state = state.to(x.device)
        input_and_state = torch.cat((x, state), dim=-1)
        z_r = torch.sigmoid(self.gate(input_and_state, node_embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(self.update(candidate, node_embeddings))
        h = r * state + (1 - r) * hc
        return h

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim)


class AVWDCRNN(nn.Module):
    """Stacked adaptive GCRN encoder, unrolled over the time axis."""

    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim, num_layers):
        super(AVWDCRNN, self).__init__()
        assert num_layers >= 1
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.cells = nn.ModuleList([AGCRNCell(node_num, dim_in, dim_out, cheb_k, embed_dim)])
        for _ in range(1, num_layers):
            self.cells.append(AGCRNCell(node_num, dim_out, dim_out, cheb_k, embed_dim))

    def forward(self, x, init_state, node_embeddings):
        # x: (B, T, N, dim_in)
        seq_length = x.shape[1]
        current_inputs = x
        for i in range(self.num_layers):
            state = init_state[i]
            inner_states = []
            for t in range(seq_length):
                state = self.cells[i](current_inputs[:, t, :, :], state, node_embeddings)
                inner_states.append(state)
            current_inputs = torch.stack(inner_states, dim=1)            # (B, T, N, hidden)
        return current_inputs

    def init_hidden(self, batch_size):
        return torch.stack([c.init_hidden_state(batch_size) for c in self.cells], dim=0)


class AGCRNBackbone(nn.Module):
    """AGCRN encoder + one-shot predictor, FedGTFP-interface compatible."""

    def __init__(self, num_of_vertices, in_channels, num_for_predict, len_input,
                 rnn_units=64, embed_dim=10, cheb_k=2, num_layers=2,
                 use_residual=False, use_st_embed=False, st_emb_dim=16,
                 points_per_day=288):
        super(AGCRNBackbone, self).__init__()
        self.num_of_vertices = num_of_vertices
        self.in_channels = in_channels           # raw signal channels the encoder sees (==1)
        self.num_for_predict = num_for_predict
        self.len_input = len_input
        self.rnn_units = rnn_units
        self.embed_dim = embed_dim

        # The single node-dependent parameter (per-sensor). Named 'node_embeddings'
        # so _categorize_keys routes it to the node-dependent (reconstructed) group.
        self.node_embeddings = nn.Parameter(torch.randn(num_of_vertices, embed_dim))

        self.encoder = AVWDCRNN(num_of_vertices, in_channels, rnn_units, cheb_k, embed_dim, num_layers)

        # STID calendar embeddings (node-independent), added to the last hidden
        # state before the predictor.
        self.use_st_embed = use_st_embed
        self.st_emb_dim = int(st_emb_dim)
        self.points_per_day = int(points_per_day)
        pred_in = rnn_units
        if use_st_embed:
            self.tod_embedding = nn.Embedding(self.points_per_day, self.st_emb_dim)
            self.dow_embedding = nn.Embedding(7, self.st_emb_dim)
            pred_in = rnn_units + 2 * self.st_emb_dim

        # One-shot predictor: last hidden state -> all horizons (AGCRN's end_conv).
        self.end_conv = nn.Conv2d(1, num_for_predict * 1, kernel_size=(1, pred_in), bias=True)

        # Persistence residual head (parity with ASTGCN recipe).
        self.use_residual = use_residual
        self.register_buffer('scaler_mean', torch.zeros(1), persistent=False)
        self.register_buffer('scaler_std', torch.ones(1), persistent=False)

    def forward(self, x, halo_inputs=None, halo_scatter=None, halo_emb=None):
        # x: (B, N, F_in, T). Peel STID calendar channels if present; the encoder
        # always runs on channel 0 (raw signal), exactly like the ASTGCN path.
        tod_idx = dow_idx = None
        if self.use_st_embed and x.shape[2] >= 3:
            tod_idx = x[:, 0, 1, -1].long().clamp_(0, self.points_per_day - 1)
            dow_idx = x[:, 0, 2, -1].long().clamp_(0, 6)
        signal = x[:, :, 0:1, :]                                         # (B, N, 1, T)

        persist = None
        if self.use_residual:
            persist = signal[:, :, 0, -1] * self.scaler_std + self.scaler_mean  # (B, N)

        # (B, N, 1, T) -> (B, T, N, 1) for the recurrent encoder.
        enc_in = signal.permute(0, 3, 1, 2)                             # (B, T, N, 1)
        init_state = self.encoder.init_hidden(enc_in.shape[0]).to(enc_in.device)
        enc_out = self.encoder(enc_in, init_state, self.node_embeddings)  # (B, T, N, hidden)
        last = enc_out[:, -1:, :, :]                                    # (B, 1, N, hidden)

        if self.use_st_embed and tod_idx is not None:
            B, _, N, H = last.shape
            te = self.tod_embedding(tod_idx).view(B, 1, 1, self.st_emb_dim).expand(B, 1, N, self.st_emb_dim)
            de = self.dow_embedding(dow_idx).view(B, 1, 1, self.st_emb_dim).expand(B, 1, N, self.st_emb_dim)
            last = torch.cat([last, te, de], dim=-1)                    # (B,1,N,hidden+2d)

        out = self.end_conv(last)                                       # (B, T_out, N, 1)
        out = out.squeeze(-1).permute(0, 2, 1)                          # (B, N, T_out)

        if persist is not None:
            out = out + persist.unsqueeze(-1)                           # broadcast over horizons
        return out


def make_agcrn(num_of_vertices, in_channels, num_for_predict, len_input,
               rnn_units=64, embed_dim=10, cheb_k=2, num_layers=2,
               use_residual=False, use_st_embed=False, st_emb_dim=16,
               points_per_day=288, device='cpu'):
    """Build + initialise an AGCRN backbone (zeroes the predictor for the
    persistence-residual start, mirroring the ASTGCN make_model contract)."""
    model = AGCRNBackbone(num_of_vertices, in_channels, num_for_predict, len_input,
                          rnn_units=rnn_units, embed_dim=embed_dim, cheb_k=cheb_k,
                          num_layers=num_layers, use_residual=use_residual,
                          use_st_embed=use_st_embed, st_emb_dim=st_emb_dim,
                          points_per_day=points_per_day)
    # Canonical AGCRN init (matches FedGTP/FedDis client.py): xavier_uniform for
    # every >1-D parameter INCLUDING node_embeddings, uniform for 1-D. Using a
    # tiny normal on node_embeddings (an earlier mistake) crushes the adaptive
    # graph (softmax(relu(E@E^T)) -> uniform) and the node-adaptive weights
    # (einsum(E, weights_pool) -> ~0), so keep the canonical xavier here.
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    # STID calendar tables are additive feature embeddings -> small-normal init
    # (they are not the node-adaptive graph embeddings and should start near 0).
    if use_st_embed:
        nn.init.normal_(model.tod_embedding.weight, std=0.02)
        nn.init.normal_(model.dow_embedding.weight, std=0.02)
    if use_residual:
        with torch.no_grad():
            nn.init.zeros_(model.end_conv.weight)
            nn.init.zeros_(model.end_conv.bias)
    return model.to(device)
