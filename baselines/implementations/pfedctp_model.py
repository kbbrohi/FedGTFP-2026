# -*- coding: utf-8 -*-
"""pFedCTP model — streamlined, no torch_geometric dependency.

Adapted from 'Personalized Federated Learning for Cross-city Traffic Prediction'.
Architecture keeps the GRU + node-wise self-attention temporal block (GLOBAL,
federated with cosine-sim adaptive aggregation) and replaces the GCN/GAT spatial
model (which requires torch_geometric) with a lightweight per-node learnable
embedding + linear projection (LOCAL, stays per-client). The prediction head is
also local.

Key FL mechanism (preserved): cosine-similarity adaptive aggregation on temporal
params only. After server averages temporal params across clients, each client
blends in the global temporal params proportional to how similar they already are:
    p_local += sim(p_local, p_global) * (p_global - p_local)
Spatial embedding + head are never sent to the server.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    """GRU(in->1) + project(T->d) + node-wise self-attention (from pFedCTP TemporalModel)."""
    def __init__(self, in_dim, d_model, seq_len, num_heads=4):
        super().__init__()
        self.gru = nn.GRU(in_dim, 1, batch_first=True)
        self.proj = nn.Linear(seq_len, d_model)
        h = num_heads
        while d_model % h != 0 and h > 1:
            h -= 1
        self.attn = nn.MultiheadAttention(d_model, num_heads=h, batch_first=True)

    def forward(self, x):
        # x: (B, N, T, F)
        B, N, T, F_in = x.shape
        h, _ = self.gru(x.reshape(B * N, T, F_in))    # (B*N, T, 1)
        h = self.proj(h.squeeze(-1)).reshape(B, N, -1)  # (B, N, d)
        h_a, _ = self.attn(h, h, h)
        return h + h_a                                  # (B, N, d)


class pFedCTPLite(nn.Module):
    """
    Streamlined pFedCTP.

    Modules and their federation role:
      temporal   — GRU + node-wise self-attention   [GLOBAL: cosine-sim adaptive FedAvg]
      node_emb   — per-node learnable embedding     [LOCAL: never shared]
      spat_proj  — linear on node_emb              [LOCAL: never shared]
      head       — final horizon predictor          [LOCAL: never shared]
    """
    def __init__(self, num_nodes, in_dim, d_model, embed_dim, seq_len, horizon):
        super().__init__()
        self.temporal = TemporalBlock(in_dim, d_model, seq_len)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.01)
        self.spat_proj = nn.Linear(embed_dim, d_model)
        self.head = nn.Linear(d_model * 2, horizon)

    def forward(self, x):
        # x: (B, N, F, T) — standard loader format
        B, N, F_in, T = x.shape
        x_t = x.permute(0, 1, 3, 2)                              # (B, N, T, F)
        temp = self.temporal(x_t)                                 # (B, N, d)
        spat = self.spat_proj(self.node_emb)                      # (N, d)
        spat = spat.unsqueeze(0).expand(B, -1, -1)                # (B, N, d)
        return self.head(torch.cat([temp, spat], dim=-1))         # (B, N, horizon)


# --------------------------------------------------------------------------- #
# Federation helpers                                                           #
# --------------------------------------------------------------------------- #

def temporal_param_keys(state_dict):
    return [k for k in state_dict if k.startswith('temporal.')]


def fedavg_temporal(clients):
    """Average temporal params across all clients; return as a CPU float dict."""
    keys = temporal_param_keys(clients[0].state_dict())
    n = len(clients)
    return {k: sum(cl.state_dict()[k].float().cpu() for cl in clients) / n
            for k in keys}


def cosine_sim_adaptive_update(client, global_temporal):
    """
    pFedCTP personalised aggregation: blend global temporal params into each
    client's temporal params weighted by cosine similarity.
        p_local += sim(p_local, p_global) * (p_global - p_local)
    Spatial embedding and head are untouched.
    """
    sd = client.state_dict()
    new_sd = {k: v.clone() for k, v in sd.items()}
    with torch.no_grad():
        for k, g in global_temporal.items():
            local = sd[k].float()
            g_f = g.float().to(local.device)
            # Flatten to 2-D for cosine_similarity; handle 0-D/1-D scalars too.
            lf = local.reshape(max(local.shape[0], 1), -1)
            gf = g_f.reshape(max(g_f.shape[0], 1), -1)
            sim = float(torch.mean(F.cosine_similarity(lf, gf, dim=1)).clamp(0.0, 1.0))
            new_sd[k] = (local + sim * (g_f - local)).to(sd[k].dtype)
    client.load_state_dict(new_sd)
