# -*- coding: utf-8 -*-
"""Self-contained ASTGCN model for FedGTFP baseline pipeline.

Adapted from 'Attention Based Spatial-Temporal Graph Convolutional Networks
for Traffic Flow Forecasting' (Guo et al., AAAI 2019).

Source: baselines/repositories/ASTGCN.  Copied here to avoid sys.path
conflicts between the ASTGCN repo's lib/ and FedGTFP's lib/.

Forward I/O:
    input  : (B, N, F_in, T)
    output : (B, N, T_out)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse.linalg import eigs


# --------------------------------------------------------------------------- #
# Graph utilities (from ASTGCN repo lib/utils.py)                             #
# --------------------------------------------------------------------------- #
def scaled_Laplacian(W):
    """Compute scaled Laplacian L_tilde from adjacency matrix W."""
    assert W.shape[0] == W.shape[1]
    D = np.diag(np.sum(W, axis=1))
    L = D - W
    lambda_max = eigs(L, k=1, which='LR')[0].real
    return (2 * L) / lambda_max - np.identity(W.shape[0])


def cheb_polynomial(L_tilde, K):
    """Compute Chebyshev polynomials T_0 ... T_{K-1} from scaled Laplacian."""
    N = L_tilde.shape[0]
    polys = [np.identity(N), L_tilde.copy()]
    for i in range(2, K):
        polys.append(2 * L_tilde * polys[i - 1] - polys[i - 2])
    return polys[:K]


def build_cheb_polynomials(adj_mx, K, device):
    """adj_mx: (N,N) numpy float32 → list of K tensors on device."""
    # Guard: ensure adj has no isolated nodes (avoid zero-row Laplacian)
    if adj_mx.sum() == 0:
        adj_mx = adj_mx + np.eye(adj_mx.shape[0], dtype=np.float32) * 1e-3
    L_tilde = scaled_Laplacian(adj_mx.astype(np.float64))
    return [torch.from_numpy(p).float().to(device) for p in cheb_polynomial(L_tilde, K)]


def load_adj(adj_path, num_of_vertices, id_filename=None):
    """Load adjacency matrix from .npy or .csv file."""
    if adj_path.endswith('.npy'):
        return np.load(adj_path).astype(np.float32)
    import csv
    A = np.zeros((num_of_vertices, num_of_vertices), dtype=np.float32)
    if id_filename:
        with open(id_filename, 'r') as f:
            id_dict = {int(i): idx for idx, i in enumerate(f.read().strip().split('\n'))}
        with open(adj_path, 'r') as f:
            f.readline()
            for row in csv.reader(f):
                if len(row) != 3:
                    continue
                i, j = int(row[0]), int(row[1])
                A[id_dict[i], id_dict[j]] = 1
    else:
        with open(adj_path, 'r') as f:
            f.readline()
            for row in csv.reader(f):
                if len(row) != 3:
                    continue
                A[int(row[0]), int(row[1])] = 1
    return A


# --------------------------------------------------------------------------- #
# ASTGCN model (from ASTGCN repo model/ASTGCN_r.py)                          #
# --------------------------------------------------------------------------- #
class Spatial_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super().__init__()
        self.W1 = nn.Parameter(torch.FloatTensor(num_of_timesteps).to(DEVICE))
        self.W2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_timesteps).to(DEVICE))
        self.W3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.bs = nn.Parameter(torch.FloatTensor(1, num_of_vertices, num_of_vertices).to(DEVICE))
        self.Vs = nn.Parameter(torch.FloatTensor(num_of_vertices, num_of_vertices).to(DEVICE))

    def forward(self, x):
        # x: (B, N, F_in, T)
        lhs = torch.matmul(torch.matmul(x, self.W1), self.W2)      # (B, N, T)
        rhs = torch.matmul(self.W3, x).transpose(-1, -2)            # (B, T, N)
        S = torch.matmul(self.Vs, torch.sigmoid(torch.matmul(lhs, rhs) + self.bs))
        return F.softmax(S, dim=1)                                   # (B, N, N)


class cheb_conv_withSAt(nn.Module):
    def __init__(self, K, cheb_polynomials, in_channels, out_channels):
        super().__init__()
        self.K = K
        self.cheb_polynomials = cheb_polynomials
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = cheb_polynomials[0].device
        self.Theta = nn.ParameterList(
            [nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(self.DEVICE))
             for _ in range(K)])

    def forward(self, x, spatial_attention):
        # x: (B, N, F_in, T), spatial_attention: (B, N, N)
        B, N, F_in, T = x.shape
        outputs = []
        for t in range(T):
            gs = x[:, :, :, t]                          # (B, N, F_in)
            out = torch.zeros(B, N, self.out_channels).to(self.DEVICE)
            for k in range(self.K):
                Tk_at = self.cheb_polynomials[k].mul(spatial_attention)    # (B, N, N)
                rhs = Tk_at.permute(0, 2, 1).matmul(gs)                   # (B, N, F_in)
                out = out + rhs.matmul(self.Theta[k])
            outputs.append(out.unsqueeze(-1))
        return F.relu(torch.cat(outputs, dim=-1))                          # (B, N, F_out, T)


class Temporal_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super().__init__()
        self.U1 = nn.Parameter(torch.FloatTensor(num_of_vertices).to(DEVICE))
        self.U2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_vertices).to(DEVICE))
        self.U3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.be = nn.Parameter(torch.FloatTensor(1, num_of_timesteps, num_of_timesteps).to(DEVICE))
        self.Ve = nn.Parameter(torch.FloatTensor(num_of_timesteps, num_of_timesteps).to(DEVICE))

    def forward(self, x):
        # x: (B, N, F_in, T)
        _, N, F, T = x.shape
        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 2, 1), self.U1), self.U2)  # (B, T, N)
        rhs = torch.matmul(self.U3, x)                                               # (B, N, T)
        E = torch.matmul(self.Ve, torch.sigmoid(torch.matmul(lhs, rhs) + self.be))  # (B, T, T)
        return F.softmax(E, dim=1)                                                   # (B, T, T)


class ASTGCN_block(nn.Module):
    def __init__(self, DEVICE, in_channels, K, nb_chev_filter, nb_time_filter,
                 time_strides, cheb_polynomials, num_of_vertices, num_of_timesteps):
        super().__init__()
        self.TAt = Temporal_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.SAt = Spatial_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.cheb_conv_SAt = cheb_conv_withSAt(K, cheb_polynomials, in_channels, nb_chev_filter)
        self.time_conv = nn.Conv2d(nb_chev_filter, nb_time_filter,
                                   kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1))
        self.residual_conv = nn.Conv2d(in_channels, nb_time_filter,
                                       kernel_size=(1, 1), stride=(1, time_strides))
        self.ln = nn.LayerNorm(nb_time_filter)

    def forward(self, x):
        # x: (B, N, F_in, T)
        B, N, F, T = x.shape
        temporal_At = self.TAt(x)                                                    # (B, T, T)
        x_TAt = torch.matmul(x.reshape(B, -1, T), temporal_At).reshape(B, N, F, T)
        spatial_At = self.SAt(x_TAt)                                                 # (B, N, N)
        spatial_gcn = self.cheb_conv_SAt(x, spatial_At)                             # (B, N, F, T)
        time_out = self.time_conv(spatial_gcn.permute(0, 2, 1, 3))                  # (B, F, N, T')
        x_res = self.residual_conv(x.permute(0, 2, 1, 3))                           # (B, F, N, T')
        out = self.ln(F.relu(x_res + time_out).permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
        return out                                                                   # (B, N, F, T')


class ASTGCN_submodule(nn.Module):
    def __init__(self, DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
                 time_strides, cheb_polynomials, num_for_predict, len_input, num_of_vertices):
        super().__init__()
        self.BlockList = nn.ModuleList([
            ASTGCN_block(DEVICE, in_channels, K, nb_chev_filter, nb_time_filter,
                         time_strides, cheb_polynomials, num_of_vertices, len_input)])
        reduced_len = len_input // time_strides
        self.BlockList.extend([
            ASTGCN_block(DEVICE, nb_time_filter, K, nb_chev_filter, nb_time_filter,
                         1, cheb_polynomials, num_of_vertices, reduced_len)
            for _ in range(nb_block - 1)])
        self.final_conv = nn.Conv2d(reduced_len, num_for_predict,
                                    kernel_size=(1, nb_time_filter))
        self.DEVICE = DEVICE
        self.to(DEVICE)

    def forward(self, x):
        # x: (B, N, F_in, T)
        for block in self.BlockList:
            x = block(x)
        # (B, N, F, T') -> (B, T', N, F) -> conv -> (B, T_out, N, 1) -> (B, N, T_out)
        return self.final_conv(x.permute(0, 3, 1, 2))[:, :, :, -1].permute(0, 2, 1)


def make_astgcn(device, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
                time_strides, adj_mx, num_for_predict, len_input, num_of_vertices):
    """Build and initialise an ASTGCN_submodule."""
    cheb_polys = build_cheb_polynomials(adj_mx, K, device)
    model = ASTGCN_submodule(device, nb_block, in_channels, K, nb_chev_filter,
                             nb_time_filter, time_strides, cheb_polys,
                             num_for_predict, len_input, num_of_vertices)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    return model
