# -*- coding: utf-8 -*-
"""
baselines/implementations/bfrt.py

BFRT forecasting model for federated traffic flow prediction.

Reference: Hua et al. 2022, "BFRT: Blockchained Federated Learning for Real-time
Traffic Flow Prediction", IEEE/ACM CCGrid.

BFRT's defining contribution is its blockchain + real-time federated
infrastructure; its forecasting model is a plain stacked RNN. The original repo
(baselines/repositories/BFRT, TensorFlow/Keras) builds a 2-layer LSTM (or GRU)
with 50 hidden units, dropout 0.2, and a Dense head (see build_lstm.py). Here we
provide a faithful PyTorch port of that LSTM, following the same convention as
the other streamlined RNN baselines (FedGRU, NeighborFL): a shared RNN applied
per node, a linear projection to the horizon, and z-score-space training (the
original sigmoid + min-max head is replaced by a linear head so the data
pipeline matches every other method). The blockchain layer is orthogonal to
forecasting accuracy and is dropped, exactly as privacy add-ons are dropped from
the other baselines. Federated training uses standard FedAvg
(see baselines/adapters/run_bfrt.py).
"""

import torch
import torch.nn as nn


class BFRT(nn.Module):
    """BFRT model: stacked-LSTM traffic flow prediction for federated learning.

    Architecture (from the BFRT paper / build_lstm.py): two stacked LSTM layers
    with 50 hidden units and dropout 0.2, followed by a linear projection.

    Args:
        num_nodes (int): Number of sensors/nodes N.
        num_features (int): Input feature dimension F (default 1).
        hidden_size (int): LSTM hidden size (default 50, BFRT's value).
        num_layers (int): Number of stacked LSTM layers (default 2).
        num_for_predict (int): Prediction horizon T_out (default 12).
        dropout (float): Dropout rate (default 0.2, BFRT's value).
    """

    def __init__(self, num_nodes, num_features=1, hidden_size=50, num_layers=2,
                 num_for_predict=12, dropout=0.2):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_for_predict = num_for_predict

        # Shared LSTM across nodes (one LSTM per node would be prohibitive).
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)        # BFRT's explicit Dropout(0.2)
        self.projection = nn.Linear(hidden_size, num_for_predict)

    def forward(self, x):
        """
        Args:
            x: (B, N, F, T) tensor; N=num_nodes, F=num_features, T=input_length.
        Returns:
            (B, N, num_for_predict) prediction tensor.
        """
        B, N, F, T = x.shape
        x = x.permute(0, 1, 3, 2).reshape(B * N, T, F)   # process each node: (B*N, T, F)
        out, _ = self.lstm(x)                            # (B*N, T, hidden)
        last_hidden = self.dropout(out[:, -1, :])        # (B*N, hidden)
        pred = self.projection(last_hidden)              # (B*N, T_out)
        return pred.reshape(B, N, self.num_for_predict)
