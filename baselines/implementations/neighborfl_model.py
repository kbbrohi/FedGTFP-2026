# -*- coding: utf-8 -*-
"""NeighborFL backbone (streamlined) for the FedGTFP head-to-head.

NeighborFL (Lu et al., ACM JATS 2026) uses a per-device 2-layer LSTM. The
original repo (baselines/repositories/NeighborFL, TensorFlow) ends with a
Dense+sigmoid and trains on MinMax[0,1] data; the streamlined adaptation drops
the sigmoid/MinMax and uses a linear head on our z-score pipeline (consistent
with the FedGRU/FedGTP adapters). The LSTM is applied per node independently, so
the model is node-count-agnostic (params are shared across nodes).
"""
import torch
import torch.nn as nn


class NeighborFLNet(nn.Module):
    """Per-node 2-layer LSTM + linear projection to the prediction horizon.

    Args:
        num_features (int): input feature dim F (default 1).
        hidden_size (int): LSTM hidden size (default 64).
        num_layers (int): stacked LSTM layers (default 2).
        num_for_predict (int): horizon T_out (default 12).
        dropout (float): inter-layer dropout (default 0.2, as in the repo).
    """

    def __init__(self, num_features=1, hidden_size=64, num_layers=2,
                 num_for_predict=12, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=num_features, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.projection = nn.Linear(hidden_size, num_for_predict)

    def forward(self, x):
        """(B, N, F, T) -> (B, N, num_for_predict)."""
        B, N, F, T = x.shape
        x = x.permute(0, 1, 3, 2).reshape(B * N, T, F)   # (B*N, T, F)
        out, _ = self.lstm(x)
        last = out[:, -1, :]                              # (B*N, hidden)
        pred = self.projection(last)                      # (B*N, horizon)
        return pred.reshape(B, N, -1)
