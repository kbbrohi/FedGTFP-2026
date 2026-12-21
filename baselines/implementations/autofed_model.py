# -*- coding: utf-8 -*-
"""AutoFed backbone (streamlined) for the FedGTFP head-to-head.

AutoFed ("Manual-Free Federated Traffic Prediction via Personalized Prompt")
pairs a personalized per-client AGCRN with an AUTOENCODER that extracts
transferable low-frequency patterns; federation aggregates ONLY the autoencoder
(pattern-MLP) parameters, while the AGCRN + adaptive adjacency (the personalized
"prompt") stay local. See baselines/repositories/AutoFed (model.py, server.py).

Streamlined adaptation (consistent with the other FedGTFP adapters):
  * per-client AGCRN encoder over the input + a second AGCRN encoder over the
    AE-encoded low-frequency patterns, fused [temporal, low-freq] for prediction,
  * federate ONLY the pattern-MLP (autoencoder + pattern projector); keep the
    encoders + node embeddings (prompt) local,
  * reuses the precompute-optimized AGCRNEncoder from feddis_model (fast),
  * loss = prediction MAE + adaptive AE-reconstruction loss (as in AutoFed).
Drops AutoFed's autoregressive seq2seq decoder in favor of a linear head.
"""
import torch
import torch.nn as nn

from feddis_model import AGCRNEncoder   # precompute-optimized standard AGCRN


class MLP(nn.Module):
    """Simple MLP (LeakyReLU), used for the autoencoder + pattern projector."""

    def __init__(self, sizes):
        super().__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.LeakyReLU(0.01, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class AutoFedLite(nn.Module):
    """Personalized AGCRN + federated autoencoder low-frequency pattern extractor."""

    def __init__(self, num_nodes, dim_in=1, d_model=64, embed_dim=10, cheb_k=2,
                 layers=2, history=36, horizon=12):
        super().__init__()
        self.history = history
        self.dim_in = dim_in
        self.d_model = d_model
        self.num_nodes = num_nodes

        # --- Autoencoder (FEDERATED): extracts transferable low-freq patterns ---
        self.pattern_mlp_e = MLP([dim_in * history, d_model * history])
        self.pattern_mlp_d = MLP([d_model * history, dim_in * history])
        self.pattern_mlp = MLP([d_model, d_model, d_model])

        # --- Personalized AGCRN encoders + linear head (LOCAL / "prompt") ---
        self.encoder = AGCRNEncoder(num_nodes, dim_in, d_model, embed_dim, cheb_k, layers)
        self.encoder_low = AGCRNEncoder(num_nodes, d_model, d_model, embed_dim, cheb_k, layers)
        self.head = nn.Linear(2 * d_model, horizon)

    def forward(self, x):
        """x: (B, T, N, dim_in) -> Y (B, N, horizon), loss_ae (scalar)."""
        B, T, N, C = x.shape
        # Autoencoder filter over each node's time series.
        x_flat = x.permute(0, 2, 1, 3).reshape(B, N, T * C)        # (B, N, T*C)
        x_low_e = self.pattern_mlp_e(x_flat)                        # (B, N, T*d_model)
        x_rec = self.pattern_mlp_d(x_low_e)                         # (B, N, T*C)
        loss_ae = torch.mean(torch.abs(x_rec - x_flat))

        # Low-frequency pattern -> second encoder -> pattern projector.
        x_low = x_low_e.reshape(B, N, T, self.d_model).permute(0, 2, 1, 3)  # (B, T, N, d_model)
        h_low = self.encoder_low(x_low)                            # (B, N, d_model)
        h_low = self.pattern_mlp(h_low.reshape(-1, self.d_model)).reshape(B, N, self.d_model)

        # Temporal encoder + fusion.
        h = self.encoder(x)                                        # (B, N, d_model)
        fused = torch.cat([h, h_low], dim=-1)                      # (B, N, 2*d_model)
        Y = self.head(fused)                                       # (B, N, horizon)
        return Y, loss_ae


# Federated params: ONLY the autoencoder / pattern-MLP (transferable low-freq
# patterns). The AGCRN encoders + node embeddings (the personalized prompt) stay
# local, matching AutoFed's server.aggregate (aggregates "pattern_mlp" only).
def global_param_keys(model):
    return [k for k in model.state_dict() if k.startswith('pattern_mlp')]


def fedavg_global(models, weights=None):
    """FedAvg the autoencoder/pattern-MLP params across clients (num_nodes-weighted
    if `weights` given, else uniform); everything else stays local."""
    keys = global_param_keys(models[0])
    if weights is None:
        weights = [1.0] * len(models)
    wsum = float(sum(weights))
    means = {k: sum(models[i].state_dict()[k] * weights[i] for i in range(len(models))) / wsum
             for k in keys}
    for m in models:
        sd = m.state_dict()
        for k in keys:
            sd[k] = means[k].clone()
        m.load_state_dict(sd)
