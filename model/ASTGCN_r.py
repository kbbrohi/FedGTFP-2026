# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from lib.utils import scaled_Laplacian, cheb_polynomial


class GatedDilatedTimeConv(nn.Module):
    """
    Gated dilated temporal convolution (inspired by FedAGAT's TimeBlock).
    3 layers with dilations [1, 2, 4], kernel_size=2, receptive field=7.
    Each layer: tanh(conv) * sigmoid(gate) + (1-sigmoid(gate)) * residual
    Drop-in replacement for Conv2d(F_in, F_out, (1, 3)).
    """

    def __init__(self, in_channels, out_channels, kernel_size=2, num_layers=3):
        super(GatedDilatedTimeConv, self).__init__()
        self.num_layers = num_layers
        dilations = [2 ** i for i in range(num_layers)]

        # Skip connection from input
        self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.main_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            d = dilations[i]
            c_in = in_channels if i == 0 else out_channels
            # Causal padding: pad left side only
            self.main_convs.append(nn.Conv2d(c_in, out_channels, (1, kernel_size), dilation=(1, d)))
            self.gate_convs.append(nn.Conv2d(c_in, out_channels, (1, kernel_size), dilation=(1, d)))
            self.residual_convs.append(nn.Conv2d(c_in, out_channels, kernel_size=1) if c_in != out_channels else nn.Identity())
            self.norms.append(nn.BatchNorm2d(out_channels))

        self._dilations = dilations
        self._kernel_size = kernel_size

    def forward(self, x):
        """
        :param x: (B, F, N, T)
        :return: (B, F_out, N, T)
        """
        skip = self.skip_conv(x)
        out = x

        for i in range(self.num_layers):
            d = self._dilations[i]
            pad = (self._kernel_size - 1) * d
            # Causal pad: only left side in temporal dimension
            padded = F.pad(out, (pad, 0))  # pad last dim (T) on left

            main = torch.tanh(self.main_convs[i](padded))
            gate = torch.sigmoid(self.gate_convs[i](padded))
            res = self.residual_convs[i](out)

            out = gate * main + (1 - gate) * res
            out = self.norms[i](out)

        return F.relu(out + skip)


class PredictionHead(nn.Module):
    """
    Multi-layer prediction head with GELU activation and weight normalization.
    Replaces single Conv2d for better multi-step forecasting.
    """

    def __init__(self, in_features, hidden_features, num_for_predict):
        super(PredictionHead, self).__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Linear(in_features, hidden_features)),
            nn.GELU(),
            weight_norm(nn.Linear(hidden_features, hidden_features)),
            nn.GELU(),
            weight_norm(nn.Linear(hidden_features, num_for_predict)),
        )

    def forward(self, x):
        """
        :param x: (B, N, F)
        :return: (B, N, T_out)
        """
        return self.net(x)


class MultiStepDecoder(nn.Module):
    """Horizon-query temporal-attention decoder for multi-step forecasting.

    The default readout (``PredictionHead`` on ``x[:, :, :, -1]``) collapses the
    whole temporal representation to the LAST frame, then expands one frame into
    all H forecast steps -- fine at 5 min, useless at 60 min. The per-horizon
    error breakdown showed this: short horizons already hit target while long
    horizons blow up (2.3x on speed data), which is 100% of the target gap.

    This decoder instead gives EACH of the H output horizons its own learnable
    query that attends over ALL T temporal frames, so far horizons can draw on
    different parts of the trajectory than near ones. All parameters are
    node-INDEPENDENT (shared across sensors) -> federated-averaged by
    _categorize_keys, consistent with the rest of the model.

    Args:
        n_feat (int): Per-frame feature dim F (== nb_time_filter).
        hidden (int): Attention hidden dim.
        num_for_predict (int): Forecast horizons H.
        st_dim (int): Extra per-frame STID feature width (2*st_emb_dim), or 0.
    """

    def __init__(self, n_feat, hidden, num_for_predict, st_dim=0):
        super(MultiStepDecoder, self).__init__()
        self.st_dim = int(st_dim)
        self.frame_proj = nn.Linear(n_feat + self.st_dim, hidden)
        self.horizon_query = nn.Parameter(torch.randn(num_for_predict, hidden))
        self.scale = hidden ** -0.5
        self.out = nn.Linear(hidden, 1)

    def forward(self, h, st=None):
        """
        :param h: (B, N, F, T) last-block temporal representation.
        :param st: (B, st_dim) STID calendar embedding, broadcast over N,T, or None.
        :return: (B, N, H) forecast.
        """
        B, N, F, T = h.shape
        h = h.permute(0, 1, 3, 2)                             # (B,N,T,F)
        if self.st_dim and st is not None:
            st_e = st.view(B, 1, 1, self.st_dim).expand(B, N, T, self.st_dim)
            h = torch.cat([h, st_e], dim=-1)                 # (B,N,T,F+st)
        K = self.frame_proj(h)                                # (B,N,T,hidden)
        # each horizon query attends over the T frames
        attn = torch.einsum('ph,bnth->bnpt', self.horizon_query, K) * self.scale
        attn = torch.softmax(attn, dim=-1)                   # (B,N,H,T)
        ctx = torch.einsum('bnpt,bnth->bnph', attn, K)        # (B,N,H,hidden)
        return self.out(ctx).squeeze(-1)                      # (B,N,H)


class Spatial_Attention_layer(nn.Module):
    '''
    compute spatial attention scores
    '''
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super(Spatial_Attention_layer, self).__init__()
        self.W1 = nn.Parameter(torch.FloatTensor(num_of_timesteps).to(DEVICE))
        self.W2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_timesteps).to(DEVICE))
        self.W3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.bs = nn.Parameter(torch.FloatTensor(1, num_of_vertices, num_of_vertices).to(DEVICE))
        self.Vs = nn.Parameter(torch.FloatTensor(num_of_vertices, num_of_vertices).to(DEVICE))


    def forward(self, x):
        '''
        :param x: (batch_size, N, F_in, T)
        :return: (B,N,N)
        '''

        lhs = torch.matmul(torch.matmul(x, self.W1), self.W2)  # (b,N,F,T)(T)->(b,N,F)(F,T)->(b,N,T)

        rhs = torch.matmul(self.W3, x).transpose(-1, -2)  # (F)(b,N,F,T)->(b,N,T)->(b,T,N)

        product = torch.matmul(lhs, rhs)  # (b,N,T)(b,T,N) -> (B, N, N)

        S = torch.matmul(self.Vs, torch.sigmoid(product + self.bs))  # (N,N)(B, N, N)->(B,N,N)

        S_normalized = F.softmax(S, dim=1)

        return S_normalized


class cheb_conv_withSAt(nn.Module):
    '''
    K-order chebyshev graph convolution
    '''

    def __init__(self, K, cheb_polynomials, in_channels, out_channels):
        '''
        :param K: int
        :param in_channles: int, num of channels in the input sequence
        :param out_channels: int, num of channels in the output sequence
        '''
        super(cheb_conv_withSAt, self).__init__()
        self.K = K
        self.cheb_polynomials = cheb_polynomials
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = cheb_polynomials[0].device
        self.Theta = nn.ParameterList([nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(self.DEVICE)) for _ in range(K)])

    def forward(self, x, spatial_attention):
        '''
        Chebyshev graph convolution operation
        :param x: (batch_size, N, F_in, T)
        :return: (batch_size, N, F_out, T)
        '''

        batch_size, num_of_vertices, in_channels, num_of_timesteps = x.shape

        # Vectorized over the time axis. Mathematically identical to the original
        # per-timestep double loop, but applies each Chebyshev order to all T
        # timesteps in a single bmm instead of T separate ones -- ~T fewer kernel
        # launches, which dominated runtime on small (subgraph) node counts.
        output = x.new_zeros(batch_size, num_of_vertices, self.out_channels, num_of_timesteps)

        for k in range(self.K):
            T_k = self.cheb_polynomials[k]               # (N, N)
            T_k_with_at = T_k.mul(spatial_attention)     # (N,N)*(b,N,N) -> (b, N, N)
            A = T_k_with_at.transpose(-1, -2)            # (b, N, N)

            # Propagate every timestep at once: (b,N,N) x (b,N,F_in*T) -> (b,N,F_in*T)
            rhs = torch.bmm(A, x.reshape(batch_size, num_of_vertices, in_channels * num_of_timesteps))
            rhs = rhs.reshape(batch_size, num_of_vertices, in_channels, num_of_timesteps)

            # Channel mix with Theta_k: (b,N,T,F_in) x (F_in,F_out) -> (b,N,T,F_out)
            contrib = rhs.permute(0, 1, 3, 2).matmul(self.Theta[k]).permute(0, 1, 3, 2)
            output = output + contrib                    # (b, N, F_out, T)

        return F.relu(output)  # (b, N, F_out, T)


class Temporal_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super(Temporal_Attention_layer, self).__init__()
        self.U1 = nn.Parameter(torch.FloatTensor(num_of_vertices).to(DEVICE))
        self.U2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_vertices).to(DEVICE))
        self.U3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.be = nn.Parameter(torch.FloatTensor(1, num_of_timesteps, num_of_timesteps).to(DEVICE))
        self.Ve = nn.Parameter(torch.FloatTensor(num_of_timesteps, num_of_timesteps).to(DEVICE))

    def forward(self, x):
        '''
        :param x: (batch_size, N, F_in, T)
        :return: (B, T, T)
        '''
        _, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 2, 1), self.U1), self.U2)
        # x:(B, N, F_in, T) -> (B, T, F_in, N)
        # (B, T, F_in, N)(N) -> (B,T,F_in)
        # (B,T,F_in)(F_in,N)->(B,T,N)

        rhs = torch.matmul(self.U3, x)  # (F)(B,N,F,T)->(B, N, T)

        product = torch.matmul(lhs, rhs)  # (B,T,N)(B,N,T)->(B,T,T)

        E = torch.matmul(self.Ve, torch.sigmoid(product + self.be))  # (B, T, T)

        E_normalized = F.softmax(E, dim=1)

        return E_normalized


class cheb_conv(nn.Module):
    '''
    K-order chebyshev graph convolution
    '''

    def __init__(self, K, cheb_polynomials, in_channels, out_channels):
        '''
        :param K: int
        :param in_channles: int, num of channels in the input sequence
        :param out_channels: int, num of channels in the output sequence
        '''
        super(cheb_conv, self).__init__()
        self.K = K
        self.cheb_polynomials = cheb_polynomials
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = cheb_polynomials[0].device
        self.Theta = nn.ParameterList([nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(self.DEVICE)) for _ in range(K)])

    def forward(self, x):
        '''
        Chebyshev graph convolution operation
        :param x: (batch_size, N, F_in, T)
        :return: (batch_size, N, F_out, T)
        '''

        batch_size, num_of_vertices, in_channels, num_of_timesteps = x.shape

        outputs = []

        for time_step in range(num_of_timesteps):

            graph_signal = x[:, :, :, time_step]  # (b, N, F_in)

            output = torch.zeros(batch_size, num_of_vertices, self.out_channels).to(self.DEVICE)  # (b, N, F_out)

            for k in range(self.K):

                T_k = self.cheb_polynomials[k]  # (N,N)

                theta_k = self.Theta[k]  # (in_channel, out_channel)

                rhs = graph_signal.permute(0, 2, 1).matmul(T_k).permute(0, 2, 1)

                output = output + rhs.matmul(theta_k)

            outputs.append(output.unsqueeze(-1))

        return F.relu(torch.cat(outputs, dim=-1))


class ASTGCN_block(nn.Module):

    def __init__(self, DEVICE, in_channels, K, nb_chev_filter, nb_time_filter,
                 time_strides, cheb_polynomials, num_of_vertices, num_of_timesteps,
                 dropout=0.0, use_adaptive=False):
        super(ASTGCN_block, self).__init__()
        self.TAt = Temporal_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.SAt = Spatial_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.cheb_conv_SAt = cheb_conv_withSAt(K, cheb_polynomials, in_channels, nb_chev_filter)
        self.time_conv = GatedDilatedTimeConv(nb_chev_filter, nb_time_filter)
        self.time_stride = time_strides
        if time_strides > 1:
            self.time_pool = nn.AvgPool2d(kernel_size=(1, time_strides), stride=(1, time_strides))
        self.residual_conv = nn.Conv2d(in_channels, nb_time_filter, kernel_size=(1, 1), stride=(1, time_strides))
        self.ln = nn.LayerNorm(nb_time_filter)

        # Adaptive graph convolution: learns spatial dependencies beyond fixed adjacency
        self.use_adaptive = use_adaptive
        if use_adaptive:
            self.adaptive_theta = nn.Parameter(
                torch.FloatTensor(in_channels, nb_chev_filter).to(DEVICE))

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x, adaptive_adj=None, halo=None):
        '''
        :param x: (batch_size, N, F_in, T)
        :param adaptive_adj: (N, N) learned adjacency or None
        :param halo: (1, N, nb_chev_filter, 1) BHMP cross-client residual or None
        :return: (batch_size, N, nb_time_filter, T)
        '''
        batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        # TAt
        temporal_At = self.TAt(x)  # (b, T, T)

        x_TAt = torch.matmul(x.reshape(batch_size, -1, num_of_timesteps), temporal_At).reshape(batch_size, num_of_vertices, num_of_features, num_of_timesteps)

        # SAt
        spatial_At = self.SAt(x_TAt)

        # cheb gcn
        spatial_gcn = self.cheb_conv_SAt(x, spatial_At)  # (b,N,F,T)

        # Adaptive graph convolution path (learns what fixed adjacency misses).
        # Vectorized over time: identical to the original per-timestep loop.
        if self.use_adaptive and adaptive_adj is not None:
            # (N,N) x (B,N,F_in*T) -> (B,N,F_in*T): propagate every timestep at once
            agg = torch.matmul(
                adaptive_adj,
                x.reshape(batch_size, num_of_vertices, num_of_features * num_of_timesteps)
            ).reshape(batch_size, num_of_vertices, num_of_features, num_of_timesteps)
            # Channel mix: (B,N,T,F_in) x (F_in,F_out) -> (B,N,F_out,T)
            adaptive_gcn = F.relu(
                agg.permute(0, 1, 3, 2).matmul(self.adaptive_theta).permute(0, 1, 3, 2))
            spatial_gcn = spatial_gcn + adaptive_gcn

        # BHMP: inject the cross-client boundary-halo residual at the spatial
        # representation. `halo` is (1, N, nb_chev_filter, 1), broadcast over
        # batch and time. Zero at init (W_halo zero-initialised) -> no-op until
        # the mechanism learns.
        if halo is not None:
            spatial_gcn = spatial_gcn + halo

        # convolution along the time axis
        time_conv_output = self.time_conv(spatial_gcn.permute(0, 2, 1, 3))  # (b,F,N,T)
        if self.time_stride > 1:
            time_conv_output = self.time_pool(time_conv_output)

        # residual shortcut
        x_residual = self.residual_conv(x.permute(0, 2, 1, 3))  # (b,F,N,T)

        x_residual = self.ln(F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
        # (b,F,N,T)->(b,T,N,F) -ln-> (b,T,N,F)->(b,N,F,T)

        if self.dropout is not None:
            x_residual = self.dropout(x_residual)

        return x_residual


class ASTGCN_submodule(nn.Module):

    def __init__(self, DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
                 time_strides, cheb_polynomials, num_for_predict, len_input, num_of_vertices,
                 dropout=0.0, use_adaptive=False, node_emb_dim=10,
                 use_bhmp=False, bhmp_dim=16,
                 use_halo=False, n_halo=0, halo_hidden=64,
                 use_residual=False,
                 use_st_embed=False, st_emb_dim=16, points_per_day=288,
                 use_ms_decoder=False, ms_hidden=128):
        '''
        :param nb_block:
        :param in_channels:
        :param K:
        :param nb_chev_filter:
        :param nb_time_filter:
        :param time_strides:
        :param cheb_polynomials:
        :param nb_predict_step:
        '''

        super(ASTGCN_submodule, self).__init__()

        # Input-window geometry, needed by the HALO generator to reshape the
        # synthesised halo-node signal back to (in_channels, len_input).
        self.in_channels = in_channels
        self.len_input = len_input

        # Boundary Halo Message Passing (BHMP): shared, node-independent
        # cross-client message modules. g encodes a neighbour's aggregated
        # boundary input window into a message; W_halo projects it into the
        # block-1 spatial-feature space. W_halo is zero-initialised in make_model
        # so BHMP is an exact no-op at init and only departs as it learns.
        self.use_bhmp = use_bhmp
        if use_bhmp:
            self.bhmp_g = nn.Linear(in_channels * len_input, bhmp_dim).to(DEVICE)
            self.bhmp_proj = nn.Linear(bhmp_dim, nb_chev_filter).to(DEVICE)

        # HALO (FedGTFP v2, C2): embedding-conditioned halo nodes. The extended
        # client graph appends H external ("halo") sensors; their input windows
        # are synthesised each forward from the server-broadcast federated node
        # embeddings by this shared, node-INDEPENDENT MLP (so it is federated-
        # averaged automatically via the node-independent consensus). num_of_
        # vertices already includes the H halo nodes when use_halo is set.
        self.use_halo = use_halo
        self.n_halo = int(n_halo)
        if use_halo:
            self.halo_gen = nn.Sequential(
                nn.Linear(node_emb_dim, halo_hidden),
                nn.ReLU(),
                nn.Linear(halo_hidden, in_channels * len_input),
            ).to(DEVICE)

        # Node embeddings for adaptive adjacency learning
        self.use_adaptive = use_adaptive
        if use_adaptive:
            self.node_emb1 = nn.Parameter(torch.randn(num_of_vertices, node_emb_dim).to(DEVICE))
            self.node_emb2 = nn.Parameter(torch.randn(num_of_vertices, node_emb_dim).to(DEVICE))
            # Learnable blend: alpha * learned_adj + (1-alpha) * identity
            self.alpha_blend = nn.Parameter(torch.tensor(0.3).to(DEVICE))

        self.BlockList = nn.ModuleList([ASTGCN_block(
            DEVICE, in_channels, K, nb_chev_filter, nb_time_filter, time_strides,
            cheb_polynomials, num_of_vertices, len_input,
            dropout=dropout, use_adaptive=use_adaptive)])

        self.BlockList.extend([ASTGCN_block(
            DEVICE, nb_time_filter, K, nb_chev_filter, nb_time_filter, 1,
            cheb_polynomials, num_of_vertices, len_input//time_strides,
            dropout=dropout, use_adaptive=use_adaptive)
            for _ in range(nb_block-1)])

        # Spatio-Temporal Identity Embedding (STID, Shao et al. CIKM'22): the
        # traffic signal alone (in_channels=1) misses the dominant daily/weekly
        # commute cycle -- the reason plain temporal models beat STGNNs on speed
        # data. Inject a Time-of-Day (points_per_day slots) and Day-of-Week (7)
        # embedding at the readout. Both tables are node-INDEPENDENT (shape
        # (288/7, d), no num_of_vertices axis) so _categorize_keys puts them in
        # the federated-averaged consensus -> shared calendars across clients.
        self.use_st_embed = use_st_embed
        self.st_emb_dim = int(st_emb_dim)
        self.points_per_day = int(points_per_day)
        st_dim = 2 * self.st_emb_dim if use_st_embed else 0
        if use_st_embed:
            self.tod_embedding = nn.Embedding(self.points_per_day, self.st_emb_dim)
            self.dow_embedding = nn.Embedding(7, self.st_emb_dim)

        # Multi-step decoder (the fix for the long-horizon leak). When on, the
        # attention decoder consumes the FULL temporal representation instead of
        # only the last frame; when off, fall back to the last-frame MLP head
        # (bit-identical to the pre-decoder path). horizon_decay makes the
        # persistence residual horizon-aware: init 1.0 (== old broadcast) so the
        # residual start is preserved, learnable so far horizons can down-weight
        # the stale last-observed anchor.
        self.use_ms_decoder = use_ms_decoder
        if use_ms_decoder:
            self.ms_decoder = MultiStepDecoder(nb_time_filter, ms_hidden,
                                               num_for_predict, st_dim=st_dim)
            self.horizon_decay = nn.Parameter(torch.ones(num_for_predict))
        else:
            head_in = nb_time_filter + st_dim
            self.prediction_head = PredictionHead(head_in, 256, num_for_predict)

        # Persistence residual head: predict the DELTA from the current observed
        # value instead of the absolute trajectory. The model input is normalised
        # but the target is raw, so the last observed value must be denormalised
        # (x_last * std + mean) before it is added -- scaler buffers are set by
        # the trainer after construction. Non-persistent so they never enter the
        # federated state_dict / aggregation. Default (0, 1) is a safe no-op.
        self.use_residual = use_residual
        self.register_buffer('scaler_mean', torch.zeros(1), persistent=False)
        self.register_buffer('scaler_std', torch.ones(1), persistent=False)

        self.DEVICE = DEVICE

        self.to(DEVICE)

    def forward(self, x, halo_inputs=None, halo_scatter=None, halo_emb=None):
        '''
        :param x: (B, N_owned, F_in, T_in). With HALO the H halo rows are
            appended internally (owned-first), so callers pass owned data only.
        :param halo_inputs: (H_bhmp, in_channels*len_input) neighbour boundary
            input summaries, or None (BHMP only).
        :param halo_scatter: (N_owned, H_bhmp) {0,1} routing matrix, or None.
        :param halo_emb: (H, node_emb_dim) server-broadcast federated node
            embeddings of this client's halo sensors, or None. Only used when
            use_halo is set; drives the synthesised halo-node input windows.
        :return: (B, N_nodes, T_out) where N_nodes == N_owned (+ H under HALO).
        '''
        # STID: peel the Time-of-Day / Day-of-Week channels off the input BEFORE
        # anything else, so the entire spatial/temporal backbone (and HALO/BHMP)
        # runs on the 1-channel signal exactly as before -- zero behavioural
        # change when st_embed is off. The calendar channels are constant over N
        # and T (forecast-origin encoding); read them at the last input step.
        tod_idx = dow_idx = None
        if self.use_st_embed and x.shape[2] >= 3:
            tod_idx = x[:, 0, 1, -1].long().clamp_(0, self.points_per_day - 1)  # (B,)
            dow_idx = x[:, 0, 2, -1].long().clamp_(0, 6)                        # (B,)
            x = x[:, :, 0:1, :].contiguous()

        # HALO: synthesise the halo-node input windows from broadcast embeddings
        # and append them as extra nodes (owned-first ordering). num_of_vertices
        # was built to include these H nodes, so all downstream layers match.
        if self.use_halo and halo_emb is not None and halo_emb.shape[0] > 0:
            H = halo_emb.shape[0]
            sig = self.halo_gen(halo_emb)                          # (H, in_ch*T)
            sig = sig.view(H, self.in_channels, self.len_input)    # (H, F, T)
            sig = sig.unsqueeze(0).expand(x.shape[0], -1, -1, -1)  # (B, H, F, T)
            x = torch.cat([x, sig], dim=1)                         # (B, N_owned+H, F, T)

        # Persistence residual: capture the RAW last observed value now, before
        # the blocks transform x. Feature 0 is the (normalised) flow; denormalise
        # to raw scale to match the raw target. (B, N) -> broadcast over horizons.
        persist = None
        if self.use_residual:
            persist = x[:, :, 0, -1] * self.scaler_std + self.scaler_mean  # (B, N)

        # Compute adaptive adjacency from node embeddings
        adaptive_adj = None
        if self.use_adaptive:
            learned_adj = F.softmax(F.relu(torch.mm(self.node_emb1, self.node_emb2.T)), dim=1)
            # Blend learned adjacency with identity (preserves self-information)
            alpha = torch.sigmoid(self.alpha_blend)
            identity = torch.eye(learned_adj.size(0), device=learned_adj.device)
            adaptive_adj = alpha * learned_adj + (1 - alpha) * identity

        # BHMP: build the per-sensor cross-client residual (block-1 only).
        halo = None
        if self.use_bhmp and halo_inputs is not None:
            msg = self.bhmp_g(halo_inputs)                  # (H, bhmp_dim)
            proj = self.bhmp_proj(F.relu(msg))              # (H, nb_chev_filter)
            per_sensor = torch.matmul(halo_scatter, proj)   # (N_owned, nb_chev_filter)
            # Under HALO the graph has extra halo nodes; pad BHMP injection with
            # zeros for them (halo nodes receive no BHMP residual).
            n_total = x.shape[1]
            if per_sensor.shape[0] < n_total:
                pad = per_sensor.new_zeros(n_total - per_sensor.shape[0],
                                           per_sensor.shape[1])
                per_sensor = torch.cat([per_sensor, pad], dim=0)
            halo = per_sensor.unsqueeze(0).unsqueeze(-1)    # (1, N, nb_chev_filter, 1)

        for i, block in enumerate(self.BlockList):
            x = block(x, adaptive_adj, halo if i == 0 else None)

        # STID calendar embedding (B, st_dim), shared over nodes/time; built once
        # and consumed by whichever readout is active.
        st = None
        if self.use_st_embed and tod_idx is not None:
            st = torch.cat([self.tod_embedding(tod_idx),
                            self.dow_embedding(dow_idx)], dim=-1)  # (B, 2d)

        if self.use_ms_decoder:
            # Multi-step attention decoder: consumes the FULL (B,N,F,T) temporal
            # representation, per-horizon queries attend over all T frames.
            output = self.ms_decoder(x, st)                        # (B, N, T_out)
        else:
            # Last-frame MLP head (original path).
            feat = x[:, :, :, -1]                                  # (B, N, F)
            if st is not None:
                Nn = feat.shape[1]
                st_e = st.unsqueeze(1).expand(-1, Nn, -1)          # (B, N, 2d)
                feat = torch.cat([feat, st_e], dim=-1)             # (B, N, F+2d)
            output = self.prediction_head(feat)

        # Add the persistence prior. The final readout layer is zero-initialised
        # in make_model, so at init output == last-observed-value; the network
        # then learns the residual on top. With the multi-step decoder the anchor
        # is horizon-weighted (horizon_decay, init 1.0) so far horizons can
        # down-weight the stale last-observed value.
        if persist is not None:
            if self.use_ms_decoder:
                output = output + persist.unsqueeze(-1) * self.horizon_decay  # (B,N,T_out)
            else:
                output = output + persist.unsqueeze(-1)            # (B, N, T_out)

        return output


def make_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
               time_strides, adj_mx, num_for_predict, len_input, num_of_vertices,
               dropout=0.0, use_adaptive=False, node_emb_dim=10,
               use_bhmp=False, bhmp_dim=16,
               use_halo=False, n_halo=0, halo_hidden=64,
               use_residual=False,
               use_st_embed=False, st_emb_dim=16, points_per_day=288,
               use_ms_decoder=False, ms_hidden=128):
    '''

    :param DEVICE:
    :param nb_block:
    :param in_channels:
    :param K:
    :param nb_chev_filter:
    :param nb_time_filter:
    :param time_strides:
    :param cheb_polynomials:
    :param nb_predict_step:
    :param len_input
    :return:
    '''
    L_tilde = scaled_Laplacian(adj_mx)
    cheb_polynomials = [torch.from_numpy(i).type(torch.FloatTensor).to(DEVICE) for i in cheb_polynomial(L_tilde, K)]
    model = ASTGCN_submodule(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
                              time_strides, cheb_polynomials, num_for_predict, len_input, num_of_vertices,
                              dropout=dropout, use_adaptive=use_adaptive, node_emb_dim=node_emb_dim,
                              use_bhmp=use_bhmp, bhmp_dim=bhmp_dim,
                              use_halo=use_halo, n_halo=n_halo, halo_hidden=halo_hidden,
                              use_residual=use_residual,
                              use_st_embed=use_st_embed, st_emb_dim=st_emb_dim,
                              points_per_day=points_per_day,
                              use_ms_decoder=use_ms_decoder, ms_hidden=ms_hidden)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)

    # STID: re-initialise the calendar tables to small Normal AFTER the blanket
    # Xavier/uniform loop (uniform_ on an embedding table is a poor prior). The
    # residual head's final layer is zeroed below, so these still contribute
    # nothing at init and only unblock as the head learns off zero.
    if use_st_embed:
        nn.init.normal_(model.tod_embedding.weight, std=0.02)
        nn.init.normal_(model.dow_embedding.weight, std=0.02)

    # BHMP: zero-initialise W_halo AFTER the Xavier loop so the cross-client
    # residual starts at exactly zero (BHMP == baseline at init, then learns).
    if use_bhmp:
        nn.init.zeros_(model.bhmp_proj.weight)
        nn.init.zeros_(model.bhmp_proj.bias)

    # Residual head: zero the FINAL readout layer so it outputs 0 at init and the
    # model starts exactly at persistence (output == last observed value), then
    # learns the residual. Only the last layer, so earlier layers unblock as it
    # moves off zero.
    if use_residual:
        with torch.no_grad():
            if use_ms_decoder:
                # Multi-step decoder's output is a plain Linear -> zero directly.
                nn.init.zeros_(model.ms_decoder.out.weight)
                nn.init.zeros_(model.ms_decoder.out.bias)
                # Reset horizon_decay to 1.0 (the blanket uniform_ init above
                # clobbered it): out==0 and decay==1 => init output == persistence
                # at every horizon, matching the residual-head contract.
                model.horizon_decay.data.fill_(1.0)
            else:
                last = model.prediction_head.net[-1]
                # PredictionHead wraps its Linears in weight_norm, so the effective
                # weight is reconstructed from a magnitude (g) and direction (v).
                # Zero the magnitude to force weight == 0 (plain .weight would be
                # overwritten on the next forward). Handle both the new
                # parametrizations API and the legacy weight_g attribute.
                if getattr(last, 'parametrizations', None) is not None and \
                        'weight' in last.parametrizations:
                    last.parametrizations.weight.original0.zero_()   # g (magnitude)
                elif hasattr(last, 'weight_g'):
                    last.weight_g.zero_()
                else:
                    last.weight.zero_()
                last.bias.zero_()

    return model
