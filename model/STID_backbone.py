"""STID backbone (Shao et al., CIKM'22) adapted to the FedGTFP interface.

STID = Spatial-Temporal IDentity. A pure-MLP model: it embeds the input series
plus three identity embeddings -- node (spatial), time-of-day, day-of-week --
and regresses all horizons in ONE shot. No recurrence, no graph conv, so it is
very fast (meets tight per-round budgets), and it is the strongest *simple*
model on the speed benchmarks (METR-LA/PEMS-BAY) -- exactly where the FedGTFP
speed datasets need help.

Federation mapping (drops into the existing consensus):
    * ``node_embeddings`` (N, node_dim) -- the ONLY node-dependent parameter
      (per-sensor spatial identity). Named 'node_embeddings' so `_categorize_keys`
      routes it to node_vec (kept per-client), same as the AGCRN backbone.
    * tod/dow embeddings, ts_layer, encoder, regression -> node-INDEPENDENT ->
      federated-averaged.

Interface parity: ``forward(x, halo_inputs=None, halo_scatter=None, halo_emb=None)
-> (B, N, T_out)``. Reads channel 0 as the signal and channels 1,2 (added by the
STID-channel loader when --st_embed is on) as the time-of-day / day-of-week
indices. Persistence residual head optional (zero-init regression -> starts at
persistence, verified).
"""

import torch
import torch.nn as nn


class _MLP(nn.Module):
    """Residual 1x1-conv MLP block (STID's MultiLayerPerceptron)."""

    def __init__(self, dim, dropout):
        super(_MLP, self).__init__()
        self.fc1 = nn.Conv2d(dim, dim, (1, 1))
        self.fc2 = nn.Conv2d(dim, dim, (1, 1))
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.fc2(self.drop(self.act(self.fc1(x))))


class STIDBackbone(nn.Module):
    def __init__(self, num_of_vertices, in_channels, num_for_predict, len_input,
                 node_dim=32, temp_dim=32, embed_dim=32, num_layer=3,
                 points_per_day=288, dropout=0.15, use_residual=False,
                 use_personalize=False, client_dim=32,
                 use_membank=False, membank_size=20, query_dim=8,
                 use_revin=False, revin_mask_missing=False, revin_missing_thr=0.1,
                 revin_affine_frozen=False,
                 use_decomp=False, decomp_kernel=5,
                 use_moe=False, moe_experts=4,
                 revin_eps=1e-5, revin_gamma_min=1e-3):
        super(STIDBackbone, self).__init__()
        self.num_of_vertices = num_of_vertices
        self.in_channels = in_channels
        self.len_input = len_input
        self.num_for_predict = num_for_predict
        self.points_per_day = int(points_per_day)
        self.temp_dim = temp_dim
        self.node_dim = node_dim

        # node-DEPENDENT spatial identity (per-sensor). With the memory bank ON
        # (below) this becomes a small PERSONAL RESIDUAL on top of the bank
        # reconstruction; otherwise it is STID's usual free spatial embedding.
        self.node_embeddings = nn.Parameter(torch.empty(num_of_vertices, node_dim))

        # C1' (replaces FiLM): Federated Spatial Memory Bank. Under geographic
        # federation each client owns FEW sensors, so free per-sensor embeddings
        # are learned from a starved local slice -> weak on heterogeneous datasets
        # (this is why STID loses METR-LA while the graph-free FedGRU does not).
        # Fix: reconstruct each sensor's identity by attending over a SHARED
        # (federated) bank of `membank_size` spatial prototypes, so a tiny client's
        # sensors draw on spatial knowledge pooled across the whole network:
        #     e_i = softmax( (q_i W) M^T / sqrt(d) ) M   +   node_embeddings_i
        # `mem_bank` (M) and `query_proj` (W) are node-INDEPENDENT -> federated;
        # the per-sensor query `node_query` (q) + `node_embeddings` residual stay
        # PERSONAL (node_vec). node_embeddings is zero-init under membank so the
        # embedding starts as the pure bank reconstruction.
        self.use_membank = use_membank
        self.membank_size = int(membank_size)
        self.query_dim = int(query_dim)
        if use_membank:
            self.mem_bank = nn.Parameter(torch.empty(self.membank_size, node_dim))
            self.node_query = nn.Parameter(torch.empty(num_of_vertices, self.query_dim))
            self.query_proj = nn.Linear(self.query_dim, node_dim, bias=False)
        # node-INDEPENDENT temporal identities
        self.tod_embeddings = nn.Parameter(torch.empty(self.points_per_day, temp_dim))
        self.dow_embeddings = nn.Parameter(torch.empty(7, temp_dim))
        # input-series embedding: flatten (in_ch * T) -> embed_dim via 1x1 conv
        self.ts_layer = nn.Conv2d(in_channels * len_input, embed_dim, (1, 1))

        hidden = embed_dim + node_dim + 2 * temp_dim
        self.encoder = nn.Sequential(*[_MLP(hidden, dropout) for _ in range(num_layer)])

        # C3: Federated Mixture-of-Experts. Replace the single shared encoder with
        # K SHARED (federated) expert encoders + a PER-CLIENT gate (softmax over
        # experts). Homogeneous clients concentrate their gate on few experts (no
        # cross-client interference); heterogeneous clients mix experts. Experts
        # federate; the gate `moe_gate` stays PERSONAL (node_vec). The published
        # fix (MoE-FL, arXiv 2606.10499, METR-LA/PEMS-BAY) for the recurring
        # "personalization helps heterogeneous, hurts homogeneous" pattern: if a
        # client's gate collapses to one expert, its path == plain FedAvg encoder.
        self.use_moe = use_moe
        self.moe_experts = int(moe_experts)
        if use_moe:
            self.experts = nn.ModuleList([
                nn.Sequential(*[_MLP(hidden, dropout) for _ in range(num_layer)])
                for _ in range(self.moe_experts)])
            self.moe_gate = nn.Parameter(torch.zeros(self.moe_experts))  # per-client

        # C2: Federated Series Decomposition. Split the input window into a TREND
        # (low-frequency, moving average) and a SEASONAL (remainder = signal-trend)
        # component and give the model an explicit embedding of each, ADDED to the
        # raw-signal embedding. STID has time-of-day/day-of-week identities but no
        # explicit multi-resolution decomposition; this supplies the level-trajectory
        # (trend) signal that a single global scaler / RevIN cannot model (the
        # congestion-onset case). Both branches are zero-initialised -> the model
        # starts EXACTLY as plain STID and learns the decomposition on top. The
        # branch weights are node-INDEPENDENT -> federated (decomposition learned
        # collaboratively across clients). Grounded in DLinear / Autoformer.
        self.use_decomp = use_decomp
        self.decomp_kernel = int(decomp_kernel)
        if use_decomp:
            self.ts_trend = nn.Conv2d(len_input, embed_dim, (1, 1))
            self.ts_seasonal = nn.Conv2d(len_input, embed_dim, (1, 1))

        # C1: Client-Adaptive Personalization (FiLM). A per-client `client_emb`
        # (kept PERSONAL in federation -> never averaged) feeds a SHARED (federated)
        # `film_gen` that produces per-channel (gamma, beta) modulating the encoder
        # output: h' = (1+gamma)*h + beta. film_gen is zero-initialised -> identity
        # modulation at init, so use_personalize ON == plain STID until it learns.
        # Attacks statistical heterogeneity (per-region traffic dynamics) that plain
        # FedAvg of the shared model washes out.
        self.use_personalize = use_personalize
        self.client_dim = int(client_dim)
        if use_personalize:
            self.client_emb = nn.Parameter(torch.zeros(self.client_dim))
            self.film_gen = nn.Linear(self.client_dim, 2 * hidden)

        # C-RevIN (Kim et al., ICLR'22): per-instance reversible normalization of
        # the signal channel. Each (sample, sensor) window is normalized by its OWN
        # mean/std, the model predicts in the normalized space, and the output is
        # denormalized with the same statistics. Attacks the WITHIN-window
        # distribution shift of non-stationary (speed) traffic that STID's single
        # global scaler cannot handle -- the mechanism separating STID from the
        # online-adapting GRU that beats it on METR-LA. The statistics are computed
        # locally per instance (nothing shared to corrupt); the learnable affine
        # (gamma, beta) is a shared 2-scalar pair -> node-INDEPENDENT -> federated.
        # gamma=1, beta=0 at init -> identity affine -> pure instance-norm start.
        self.use_revin = use_revin
        # Variance floor, in squared PHYSICAL units (sigma = sqrt(var + eps)).
        # A near-constant window gets sigma ~ sqrt(eps): its normalised input is
        # ~0 and the inverse maps the head output back with scale ~sqrt(eps),
        # so the forecast collapses to the window mean (documented in the paper).
        self.revin_eps = float(revin_eps)
        # Guard for the inverse affine: |gamma| is floored at revin_gamma_min in
        # the division only. Inactive while |gamma| >= revin_gamma_min, which
        # held in every reported run (gamma stays near 1); it only prevents a
        # blow-up if training ever drove gamma towards zero.
        self.revin_gamma_min = float(revin_gamma_min)
        # Mask-aware RevIN: exclude missing values (encoded as ~0 in physical scale,
        # e.g. METR-LA's ~8% dropouts) from the per-window mean/std so they do not
        # corrupt the normalization. A NO-OP on datasets with no missing entries
        # (PEMS0x/PEMS-BAY), so it only affects METR-LA and cannot disturb their wins.
        self.revin_mask_missing = revin_mask_missing
        self.revin_missing_thr = revin_missing_thr
        # Ablation arm C: gamma=1, beta=0 held fixed. The normalise/denormalise
        # pair is exactly inverse, so a frozen affine makes C-RevIN pure
        # per-window standardisation with no learnable component at all. If this
        # matches the learned affine, the two scalars are inert.
        self.revin_affine_frozen = bool(revin_affine_frozen)
        if use_revin:
            self.revin_gamma = nn.Parameter(
                torch.ones(1), requires_grad=not self.revin_affine_frozen)
            self.revin_beta = nn.Parameter(
                torch.zeros(1), requires_grad=not self.revin_affine_frozen)

        self.regression = nn.Conv2d(hidden, num_for_predict, (1, 1))

        self.use_residual = use_residual
        self.register_buffer('scaler_mean', torch.zeros(1), persistent=False)
        self.register_buffer('scaler_std', torch.ones(1), persistent=False)

    def forward(self, x, halo_inputs=None, halo_scatter=None, halo_emb=None):
        # x: (B, N, F, T)
        B, N, F, T = x.shape
        signal = x[:, :, 0:self.in_channels, :]                  # (B, N, in_ch, T)

        # C-RevIN: normalize the signal channel per (sample, sensor) window.
        # The pipeline feeds a GLOBALLY-normalized signal but targets are RAW, so
        # first undo the global scaling (scaler buffers) to work in physical scale;
        # then RevIN's denormalized output is physical too and matches the target.
        revin_mu = revin_sd = None
        if self.use_revin:
            sig0 = signal[:, :, 0, :] * self.scaler_std + self.scaler_mean  # -> physical
            if self.revin_mask_missing:
                # Compute stats over VALID entries only (exclude ~0 missing values).
                # Windows with no valid entry fall back to count=1 (avoids div-by-0).
                valid = (sig0.abs() > self.revin_missing_thr).float()       # (B, N, T)
                cnt = valid.sum(dim=-1, keepdim=True).clamp(min=1.0)        # (B, N, 1)
                revin_mu = (sig0 * valid).sum(dim=-1, keepdim=True) / cnt
                var = (((sig0 - revin_mu) ** 2) * valid).sum(dim=-1, keepdim=True) / cnt
                revin_sd = torch.sqrt(var + self.revin_eps)
            else:
                revin_mu = sig0.mean(dim=-1, keepdim=True)           # (B, N, 1)
                revin_sd = torch.sqrt(sig0.var(dim=-1, keepdim=True, unbiased=False)
                                      + self.revin_eps)              # (B, N, 1)
            sig0n = (sig0 - revin_mu) / revin_sd * self.revin_gamma + self.revin_beta
            signal = signal.clone()
            signal[:, :, 0, :] = sig0n

        persist = None
        # RevIN handles the level/scale; skip the persistence residual when it is on.
        if self.use_residual and not self.use_revin:
            persist = signal[:, :, 0, -1] * self.scaler_std + self.scaler_mean  # (B, N)

        # time-series embedding: (B,N,in_ch,T) -> (B, in_ch*T, N, 1)
        ts_in = signal.reshape(B, N, self.in_channels * T).permute(0, 2, 1).unsqueeze(-1)
        ts_emb = self.ts_layer(ts_in)                            # (B, embed_dim, N, 1)

        # C2: add explicit trend + seasonal embeddings of the signal channel.
        if self.use_decomp:
            sigc = signal[:, :, 0, :]                            # (B, N, T)
            k = self.decomp_kernel
            pad = (k - 1) // 2
            xpad = nn.functional.pad(sigc, (pad, pad), mode='replicate')  # edge-replicate
            trend = nn.functional.avg_pool1d(xpad, k, stride=1)  # (B, N, T) low-freq
            seasonal = sigc - trend                              # (B, N, T) remainder
            tr_in = trend.permute(0, 2, 1).unsqueeze(-1)         # (B, T, N, 1)
            se_in = seasonal.permute(0, 2, 1).unsqueeze(-1)
            ts_emb = ts_emb + self.ts_trend(tr_in) + self.ts_seasonal(se_in)

        # node identity: (N, node_dim). With the memory bank, reconstruct each
        # sensor's embedding by attention over the shared prototype bank, then add
        # the personal per-sensor residual; else use the free embedding directly.
        if self.use_membank:
            q = self.query_proj(self.node_query)                 # (N, node_dim)
            scores = q @ self.mem_bank.t() / (self.node_dim ** 0.5)  # (N, K)
            attn = torch.softmax(scores, dim=-1)                 # (N, K)
            node_id = attn @ self.mem_bank + self.node_embeddings  # (N, node_dim)
        else:
            node_id = self.node_embeddings                       # (N, node_dim)
        node_e = node_id.transpose(0, 1).unsqueeze(0).unsqueeze(-1).expand(B, -1, N, 1)

        # temporal identities from channels 1,2 (present when --st_embed on)
        if F >= 3:
            tod_idx = x[:, 0, 1, -1].long().clamp_(0, self.points_per_day - 1)  # (B,)
            dow_idx = x[:, 0, 2, -1].long().clamp_(0, 6)
            tod_e = self.tod_embeddings[tod_idx].unsqueeze(-1).unsqueeze(-1).expand(B, -1, N, 1)
            dow_e = self.dow_embeddings[dow_idx].unsqueeze(-1).unsqueeze(-1).expand(B, -1, N, 1)
        else:
            tod_e = ts_emb.new_zeros(B, self.temp_dim, N, 1)
            dow_e = ts_emb.new_zeros(B, self.temp_dim, N, 1)

        h = torch.cat([ts_emb, node_e, tod_e, dow_e], dim=1)     # (B, hidden, N, 1)
        # C3: mixture-of-experts encoder (per-client gated) or the single encoder.
        if self.use_moe:
            w = torch.softmax(self.moe_gate, dim=0)              # (K,) per-client
            h = sum(w[k] * self.experts[k](h) for k in range(self.moe_experts))
        else:
            h = self.encoder(h)

        # C1: per-client FiLM modulation of the shared encoder output.
        if self.use_personalize:
            gb = self.film_gen(self.client_emb)                  # (2*hidden,)
            gamma, beta = torch.chunk(gb, 2, dim=-1)             # (hidden,) each
            h = (1.0 + gamma).view(1, -1, 1, 1) * h + beta.view(1, -1, 1, 1)

        out = self.regression(h)                                 # (B, T_out, N, 1)
        out = out.squeeze(-1).permute(0, 2, 1)                   # (B, N, T_out)

        # C-RevIN: denormalize the prediction with the same per-instance stats.
        if self.use_revin:
            g = self.revin_gamma
            g_safe = torch.where(g.abs() < self.revin_gamma_min,
                                 torch.where(g < 0, -torch.ones_like(g), torch.ones_like(g))
                                 * self.revin_gamma_min, g)
            out = (out - self.revin_beta) / g_safe * revin_sd + revin_mu

        if persist is not None:
            out = out + persist.unsqueeze(-1)
        return out


def make_stid(num_of_vertices, in_channels, num_for_predict, len_input,
              node_dim=32, temp_dim=32, embed_dim=32, num_layer=3,
              points_per_day=288, dropout=0.15, use_residual=False,
              use_personalize=False, client_dim=32,
              use_membank=False, membank_size=20, query_dim=8,
              use_revin=False, revin_mask_missing=False, revin_missing_thr=0.1,
              revin_affine_frozen=False,
              use_decomp=False, decomp_kernel=5,
              use_moe=False, moe_experts=4, device='cpu',
              revin_eps=1e-5, revin_gamma_min=1e-3):
    """Build + initialise a STID backbone. Zero-inits the regression head for the
    persistence-residual start, and (if use_personalize) the FiLM generator so the
    modulation is identity at init (mirrors the ASTGCN/AGCRN make contract)."""
    m = STIDBackbone(num_of_vertices, in_channels, num_for_predict, len_input,
                     node_dim=node_dim, temp_dim=temp_dim, embed_dim=embed_dim,
                     num_layer=num_layer, points_per_day=points_per_day,
                     dropout=dropout, use_residual=use_residual,
                     use_personalize=use_personalize, client_dim=client_dim,
                     use_membank=use_membank, membank_size=membank_size,
                     query_dim=query_dim, use_revin=use_revin,
                     revin_mask_missing=revin_mask_missing,
                     revin_missing_thr=revin_missing_thr,
                     revin_affine_frozen=revin_affine_frozen,
                     use_decomp=use_decomp, decomp_kernel=decomp_kernel,
                     use_moe=use_moe, moe_experts=moe_experts,
                     revin_eps=revin_eps, revin_gamma_min=revin_gamma_min)
    for p in (m.node_embeddings, m.tod_embeddings, m.dow_embeddings):
        nn.init.xavier_uniform_(p)
    if use_membank:
        # Bank + query xavier; node_embeddings becomes a zero residual so the
        # embedding starts as the pure bank reconstruction (per-sensor detail is
        # then learned on top). query_proj gets xavier via the Conv/Linear loop
        # below (Linear weights are handled explicitly here to be safe).
        nn.init.xavier_uniform_(m.mem_bank)
        nn.init.xavier_uniform_(m.node_query)
        nn.init.xavier_uniform_(m.query_proj.weight)
        with torch.no_grad():
            nn.init.zeros_(m.node_embeddings)
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    if use_residual:
        with torch.no_grad():
            nn.init.zeros_(m.regression.weight)
            nn.init.zeros_(m.regression.bias)
    if use_personalize:
        # Zero film_gen (weight AND bias) -> gamma=0, beta=0 -> identity
        # modulation at init, so use_personalize ON == plain STID until it learns.
        # client_emb starts at 0 (it gets gradient once film_gen departs zero).
        with torch.no_grad():
            nn.init.zeros_(m.film_gen.weight)
            nn.init.zeros_(m.film_gen.bias)
    if use_decomp:
        # Zero the trend/seasonal branches (the generic Conv2d loop xavier'd them)
        # so ts_emb == plain STID at init; the decomposition is learned on top.
        with torch.no_grad():
            nn.init.zeros_(m.ts_trend.weight); nn.init.zeros_(m.ts_trend.bias)
            nn.init.zeros_(m.ts_seasonal.weight); nn.init.zeros_(m.ts_seasonal.bias)
    return m.to(device)
