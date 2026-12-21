# -*- coding: utf-8 -*-
"""
baselines/implementations/fedgru.py

FedGRU model for federated traffic flow prediction.

Reference: Liu et al. 2020, "Privacy-Preserving Traffic Flow Prediction: A
Federated Learning Approach", IEEE Internet of Things Journal.

Since no standalone FedGRU repository was vendored under
baselines/repositories/, this lightweight implementation is provided directly.
The architecture is a shared 2-layer GRU applied per node followed by a linear
projection to the prediction horizon; federated training reuses standard FedAvg
(see baselines/adapters/run_fedgru.py).
"""

import torch
import torch.nn as nn


class FedGRU(nn.Module):
    """FedGRU model: GRU-based traffic flow prediction for federated learning.

    Reference: Liu et al. 2020, IEEE IoT Journal.
    Architecture: 2-layer GRU with hidden size 64, followed by linear projection.

    Args:
        num_nodes (int): Number of sensors/nodes N.
        num_features (int): Input feature dimension F (default 1).
        hidden_size (int): GRU hidden size (default 64).
        num_layers (int): Number of stacked GRU layers (default 2).
        num_for_predict (int): Prediction horizon T_out (default 12).
        dropout (float): Inter-layer dropout (applied when num_layers > 1).
    """

    def __init__(self, num_nodes, num_features=1, hidden_size=64, num_layers=2,
                 num_for_predict=12, dropout=0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_for_predict = num_for_predict

        # One GRU per node would be heavy; use shared GRU across nodes
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.projection = nn.Linear(hidden_size, num_for_predict)

    def forward(self, x):
        """
        Args:
            x: (B, N, F, T) tensor where N=num_nodes, F=num_features, T=input_length
        Returns:
            (B, N, num_for_predict) prediction tensor
        """
        B, N, F, T = x.shape
        # Reshape to process each node independently: (B*N, T, F)
        x = x.permute(0, 1, 3, 2).reshape(B * N, T, F)

        # GRU forward
        out, _ = self.gru(x)  # (B*N, T, hidden_size)
        last_hidden = out[:, -1, :]  # (B*N, hidden_size)

        # Project to prediction horizon
        pred = self.projection(last_hidden)  # (B*N, num_for_predict)

        # Reshape back to (B, N, num_for_predict)
        pred = pred.reshape(B, N, self.num_for_predict)
        return pred
