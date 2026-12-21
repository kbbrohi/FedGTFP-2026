#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FedGTFP: Federated Geographic Traffic Forecasting with Boundary-Aware Aggregation

Paper 2 of the federated traffic forecasting thesis. Extends Paper 1 (Fed-ASTGCN
with statistical Non-IID partitioning) to *geographic* partitioning, where every
client owns a disjoint subgraph of sensors and no client observes the full
network. The core contribution is Boundary-Aware Federated Aggregation, which
reconstructs a global model from per-client models whose node-dependent
parameters have heterogeneous shapes and which never observed cross-client edges.

Two partitioning regimes share this file:
  * partition_strategy == 'statistical'  -> Paper 1 behaviour, preserved exactly
    (IID / Dirichlet Non-IID split of samples over a single shared-shape model).
  * partition_strategy starts with 'geographic_' -> Paper 2 behaviour
    (disjoint subgraphs, per-client models, boundary-aware aggregation).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import copy
import time
import argparse
import configparser
import random
import json
import os
import math
import logging
import gc
from scipy import stats

# Import ASTGCN modules
from lib.utils import load_graphdata_channel1, get_adjacency_matrix, scaled_Laplacian, cheb_polynomial
from model.ASTGCN_r import make_model
from model.AGCRN_backbone import make_agcrn
from model.STID_backbone import make_stid

# Paper 2 (geographic) infrastructure
from lib.geographic_partition import GeographicPartitioner
from lib.disjoint_data_loader import (
    build_disjoint_client_loaders,
    build_client_adjacency_matrices,
    build_client_chebyshev_polynomials,
    compute_cross_client_edges,
    build_extended_client_graphs,
)
from lib import results_io
from lib import scoring
from lib.boundary_completion import SBACompleter
from lib.boundary_fusion import AGFuser

# Version compatibility check (informational, not blocking)
# torch.compile's shape specialiser emits one "xindex is not in var_ranges"
# warning per generated kernel during the round-1 warmup (dozens of lines, and
# purely informational). Silence it so the training log stays readable.
logging.getLogger('torch.fx.experimental.symbolic_shapes').setLevel(logging.ERROR)

EXPECTED_TORCH_VERSION = "2.4"
if not torch.__version__.startswith(EXPECTED_TORCH_VERSION):
    print(f"[fedgtfp] WARNING: Expected torch {EXPECTED_TORCH_VERSION}.x, got {torch.__version__}")
    print(f"[fedgtfp] Tested on torch 2.4.1; behavior on other versions not validated.")


def set_seed(seed, fast_mode=False):
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value
        fast_mode: If True, enable cuDNN benchmark for speedup at cost of strict reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if fast_mode:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class FederatedGTFP:
    """
    Federated GTFP trainer supporting statistical (Paper 1) and geographic
    (Paper 2) partitioning with Boundary-Aware Aggregation.
    """

    def __init__(self, config_file, num_clients=5, data_split='iid', alpha=0.5,
                 aggregation='attention', fedprox_mu=0.01, use_graph_reg=True,
                 local_epochs=5, server_momentum=0,
                 dropout=0.1, use_adaptive=True, node_emb_dim=16,
                 loss_type='huber', warmup_rounds=0, personalization_epochs=0,
                 partition_strategy='statistical', metadata_path=None,
                 partition_save_path=None, evaluation_mode='global',
                 num_seeds=5, seed=42, partition_seed=42,
                 min_sensors_per_client=None, eval_every=1, compile_models=False,
                 compile_mode='reduce-overhead', graph_reg_schedule='ramp',
                 graph_reg_value=0.01, inter_client='none', bhmp_dim=16,
                 lr_override=0.0, lr_decay_rounds=0,
                 lr_schedule='cosine', lr_patience=5, lr_factor=0.5,
                 batch_size_override=0, data_device=None,
                 aggregation_mode='boundary_aware',
                 disable_boundary_fill=False, disable_block_diagonal=False,
                 disable_node_vector_recon=False,
                 disable_sbac=False, sbac_steps=100, sbac_max_pairs=20000,
                 sbac_hidden=64, sbac_lr=1e-3,
                 disable_halo=False, halo_halo=True, halo_hidden=64,
                 disable_agf=False, agf_t0=5, agf_ramp=20,
                 agf_tau=1e-3, agf_eta=10.0, agf_eps=1.0,
                 max_batches_per_round=None, run_tag='', verbose=False,
                 diag_edges=0, nb_block_override=0,
                 nb_chev_filter_override=0, nb_time_filter_override=0,
                 use_residual=False, agf_wfloor=0.0,
                 use_st_embed=False, st_emb_dim=16,
                 use_ms_decoder=False, ms_hidden=128,
                 backbone='astgcn', agcrn_rnn_units=64, agcrn_embed_dim=10,
                 agcrn_cheb_k=2, agcrn_layers=2,
                 stid_node_dim=32, stid_temp_dim=32, stid_embed_dim=32, stid_layers=3,
                 stid_personalize=False, stid_client_dim=32,
                 stid_cluster_agg=False, stid_cluster_tau=0.5,
                 stid_membank=False, stid_membank_size=20, stid_query_dim=8,
                 stid_revin=False, stid_revin_mask=False, stid_revin_thr=0.1,
                 revin_affine_local=False, revin_affine_frozen=False,
                 stid_decomp=False, stid_decomp_kernel=5,
                 stid_moe=False, stid_moe_experts=4,
                 stid_revin_eps=1e-5, revin_gamma_min=1e-3,
                 eval_model='broadcast', masked_loss=False, loss_mask_thr=0.1,
                 eval_mask_thr=0.1, select_masked=False):
        """
        Args:
            config_file: Configuration file path
            num_clients: Number of federated clients
            data_split: 'iid' or 'noniid' data partitioning (statistical only)
            alpha: Dirichlet concentration parameter for Non-IID
            aggregation: 'attention' (component-specific) or 'standard' (FedAvg)
            fedprox_mu: FedProx regularization strength (0 to disable)
            use_graph_reg: Use graph Laplacian smoothness regularization
            local_epochs: Number of local training epochs per round
            server_momentum: Server-side momentum (FedAvgM). 0 to disable.
            dropout: Dropout rate in ASTGCN blocks (0 to disable)
            use_adaptive: Use adaptive graph learning with node embeddings
            node_emb_dim: Dimension of node embeddings for adaptive adjacency
            loss_type: 'huber', 'mae', or 'mse'
            warmup_rounds: Number of linear LR warmup rounds
            personalization_epochs: Local fine-tuning epochs after aggregation
            partition_strategy: 'statistical' or 'geographic_{freeway,kmeans,county}'
            metadata_path: Path to sensor metadata CSV (geographic only)
            partition_save_path: Where to save the partition assignment JSON
            evaluation_mode: 'global', 'local' or 'both' (geographic eval scope)
            num_seeds: Number of seeds for the surrounding multi-run experiment
            seed: This run's model-initialisation seed
            partition_seed: Seed used for the geographic partition (kept fixed
                across model seeds so the partition is identical -- see the
                statistical-testing requirement)
            min_sensors_per_client: Minimum sensors per client (geographic);
                None auto-computes inside the partitioner
        """
        self.config_file = config_file
        self.num_clients = num_clients
        self.data_split = data_split
        self.alpha = alpha
        self.aggregation = aggregation
        self.fedprox_mu = fedprox_mu
        self.use_graph_reg = use_graph_reg
        self.local_epochs = local_epochs
        self.server_momentum = server_momentum
        self.dropout = dropout
        self.use_adaptive = use_adaptive
        self.node_emb_dim = node_emb_dim
        self.loss_type = loss_type
        self.warmup_rounds = warmup_rounds
        self.personalization_epochs = personalization_epochs

        # Paper 2 (geographic) configuration
        self.partition_strategy = partition_strategy
        self.metadata_path = metadata_path
        self.partition_save_path = partition_save_path
        self.evaluation_mode = evaluation_mode
        # Where per-client data tensors live: None = compute device (GPU-resident,
        # fast); 'cpu' = CPU RAM with per-batch transfer (bounded GPU memory, for
        # large graphs like LargeST-SD).
        self.data_device = data_device
        self.num_seeds = num_seeds
        self.seed = seed
        self.partition_seed = partition_seed
        self.min_sensors_per_client = min_sensors_per_client
        # Geographic-only: evaluate every `eval_every` rounds (plus always the
        # final round). Default 1 preserves per-round evaluation exactly.
        self.eval_every = max(1, int(eval_every))
        # Wrap client models with torch.compile to fuse the launch-bound forward.
        # Off by default; when enabled results are numerically equivalent.
        # mode 'reduce-overhead' uses CUDA graphs (best for our many-small-kernels
        # forward); 'default' is the safer fallback if CUDA graphs misbehave.
        self.compile_models = bool(compile_models)
        self.compile_mode = compile_mode
        # Inter-client spatial mechanism: 'none' (current boundary-aware-only
        # behaviour) or 'bhmp' (Boundary Halo Message Passing). Off by default.
        self.inter_client = inter_client
        self.bhmp_dim = bhmp_dim
        # Aggregation mode (Paper 2 ablation, audit Item 4). 'boundary_aware'
        # (default) is the proposed model and uses the exact original code path.
        # 'fedbn'/'fedrep'/'fedavg' are aggregation-strategy baselines on the
        # SAME ASTGCN backbone, selected only when overridden.
        self.aggregation_mode = aggregation_mode
        # Boundary-aware sub-mechanism switches (audit Item 5). All default False
        # -> every sub-mechanism active -> behaviour identical to the original.
        #   disable_boundary_fill      : skip cross-client halo on bs/Vs off-diagonals
        #   disable_block_diagonal     : skip per-client block-diagonal recon of bs/Vs
        #   disable_node_vector_recon  : skip per-sensor recon of U1/U2/node_emb*
        self.disable_boundary_fill = bool(disable_boundary_fill)
        self.disable_block_diagonal = bool(disable_block_diagonal)
        self.disable_node_vector_recon = bool(disable_node_vector_recon)
        # FedGTFP v2 -- C1 SBAC (Self-Supervised Boundary Attention Completion).
        #   disable_sbac : when True the cross-client bs/Vs fill reverts to the
        #   frozen (term1+term2)/2 heuristic (this is the "BHMP-base" ablation).
        self.disable_sbac = bool(disable_sbac)
        self.sbac_steps = int(sbac_steps)
        self.sbac_max_pairs = int(sbac_max_pairs)
        self.sbac_hidden = int(sbac_hidden)
        self.sbac_lr = float(sbac_lr)
        self._sbac = None          # lazily built once the partition is known
        self._sbac_pair_groups = None
        self._round_idx = 0        # set each round by _train_geographic
        # FedGTFP v2 -- C2 HALO (Embedding-Conditioned Halo Nodes).
        #   disable_halo : when True client models are built at exactly N_c
        #   (no extension) and the pipeline is bit-identical to the C1 path.
        self.disable_halo = bool(disable_halo)
        self._halo_enabled = not self.disable_halo
        self.halo_halo = bool(halo_halo)       # keep halo-halo edges in Ā_c
        self.halo_hidden = int(halo_hidden)
        self._ext_graphs = None                # per-client extended-graph info
        self._halo_cross = {}                  # key -> (sA, sB) for Phase-3 fusion
        self._global_node_emb1 = None          # broadcast source for halo signals
        # FedGTFP v2 -- C3 AGF (Agreement-Gated Progressive Fusion).
        #   disable_agf : fused entry = plain mean of available estimates (no
        #   agreement weight, no progressive gate). With SBAC+HALO also disabled
        #   the cross fill reduces exactly to the frozen heuristic.
        self.disable_agf = bool(disable_agf)
        self._agf = AGFuser(t0=agf_t0, t_ramp=agf_ramp, tau=agf_tau,
                            eps=agf_eps, eta=agf_eta, w_floor=agf_wfloor)
        self._consensus_drift = 0.0            # rho_t input (updated each round)
        # Throughput cap: train on at most N randomly-sampled batches per client
        # per round (the loader reshuffles on every __iter__, so the subset is a
        # fresh random sample each round). None = full pass = original behaviour,
        # so the flag is purely additive.
        self.max_batches_per_round = (None if max_batches_per_round in (None, 0)
                                      else int(max_batches_per_round))
        # Variant tag folded into every artifact filename so experiment-plan
        # cells that share dataset+seed (ablation blocks, aggregation cells,
        # partition-seed and gate cells) never overwrite one another.
        self.run_tag = str(run_tag or '')
        self.diag_edges = int(diag_edges or 0)   # --diag_edges: wiring diagnostic
        self._diag_rows = []
        self._diag_key = None
        # Persistence residual head (predict delta from the last observed value).
        self.use_residual = bool(use_residual)
        # STID: Time-of-Day + Day-of-Week identity embeddings. points_per_day is
        # finalised from the config below (points_per_hour * 24).
        self.use_st_embed = bool(use_st_embed)
        self.st_emb_dim = int(st_emb_dim)
        self.points_per_day = 288
        # Multi-step attention decoder (long-horizon leak fix).
        self.use_ms_decoder = bool(use_ms_decoder)
        self.ms_hidden = int(ms_hidden)
        # Backbone selector: 'astgcn' (default, original) or 'agcrn' (recurrent,
        # node-adaptive; the stronger encoder used by the AGCRN-family baselines).
        self.backbone = str(backbone).lower()
        self.agcrn_rnn_units = int(agcrn_rnn_units)
        self.agcrn_embed_dim = int(agcrn_embed_dim)
        self.agcrn_cheb_k = int(agcrn_cheb_k)
        self.agcrn_layers = int(agcrn_layers)
        # STID backbone (fast MLP + spatial/temporal identity embeddings).
        self.stid_node_dim = int(stid_node_dim)
        self.stid_temp_dim = int(stid_temp_dim)
        self.stid_embed_dim = int(stid_embed_dim)
        self.stid_layers = int(stid_layers)
        # C1: Client-Adaptive Personalization (FiLM). client_emb kept per-client.
        self.stid_personalize = bool(stid_personalize)
        self.stid_client_dim = int(stid_client_dim)
        # C2: Similarity-Clustered Aggregation. Instead of broadcasting ONE global
        # consensus of the shared params to every client, each client receives a
        # similarity-weighted aggregate (clients with similar post-training params
        # contribute more). At stid_cluster_tau -> inf it recovers data-weighted
        # FedAvg exactly (safe OFF-equivalent); smaller tau -> sharper clustering.
        self.stid_cluster_agg = bool(stid_cluster_agg)
        self.stid_cluster_tau = float(stid_cluster_tau)
        self._stid_cluster_state = None  # {cid: {k: personalized broadcast tensor}}
        # C1' (replaces C1/FiLM): Federated Spatial Memory Bank. Shared prototype
        # bank + per-sensor query reconstruct starved per-client node embeddings.
        self.stid_membank = bool(stid_membank)
        self.stid_membank_size = int(stid_membank_size)
        self.stid_query_dim = int(stid_query_dim)
        # C-RevIN: per-instance reversible normalization (distribution-shift fix).
        self.stid_revin = bool(stid_revin)
        self.stid_revin_mask = bool(stid_revin_mask)   # mask ~0 missing in RevIN stats
        self.stid_revin_thr = float(stid_revin_thr)
        # Ablation of C-RevIN's shared affine. Arm B keeps gamma,beta per-client
        # (see _categorize_keys); arm C freezes them at the identity. Default off,
        # so every existing run tag reproduces unchanged.
        self.revin_affine_local = bool(revin_affine_local)
        self.revin_affine_frozen = bool(revin_affine_frozen)
        # C2: Federated Series Decomposition (trend + seasonal branches).
        self.stid_decomp = bool(stid_decomp)
        self.stid_decomp_kernel = int(stid_decomp_kernel)
        # C3: Federated Mixture-of-Experts (shared experts + per-client gate).
        self.stid_moe = bool(stid_moe)
        self.stid_moe_experts = int(stid_moe_experts)
        # KBS revision options (defaults documented in the argparse help).
        self.stid_revin_eps = float(stid_revin_eps)
        self.revin_gamma_min = float(revin_gamma_min)
        self.eval_model = str(eval_model)          # 'broadcast' | 'post_local'
        self.masked_loss = bool(masked_loss)       # drop |y|<=thr targets from the loss
        self.loss_mask_thr = float(loss_mask_thr)
        self.eval_mask_thr = float(eval_mask_thr)  # validity mask of the headline score
        # KBS revision (17 Dec): monitor the pooled masked validation MAE (the
        # headline rule) instead of the client-averaged unmasked one, for the
        # best checkpoint and the plateau LR schedule (geographic/local mode).
        self.select_masked = bool(select_masked)
        # Console verbosity. The per-round SBAC / AGF / FEEDBACK diagnostics are
        # ALWAYS recorded into round_history (and therefore into the results
        # artifact, which is what the paper figures read); --verbose additionally
        # echoes them to stdout. Default off keeps the training log to one line
        # per round, matching the baseline logs.
        self.verbose = bool(verbose)
        self._sbac_last_diag = {}
        self._agf_last = {}
        self._feedback_last = 0
        # Convergence controls (geographic loop): optional LR override and a
        # cosine decay horizon decoupled from the total round count.
        self.lr_override = lr_override
        self.lr_decay_rounds = lr_decay_rounds
        # 'cosine' (decay over lr_decay_rounds) or 'plateau' (adaptive
        # ReduceLROnPlateau: drop LR x lr_factor after lr_patience stalled rounds).
        self.lr_schedule = lr_schedule
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        # Handle "auto" sentinel from config files
        if isinstance(self.min_sensors_per_client, str):
            if self.min_sensors_per_client.lower() == 'auto':
                self.min_sensors_per_client = None
            else:
                self.min_sensors_per_client = int(self.min_sensors_per_client)
        self.is_geographic = partition_strategy.startswith('geographic_')

        # Graph reg scheduling. 'ramp' = original 0.01 -> 0.2 over training;
        # 'constant' = fixed self.graph_reg_value every round (use to test
        # whether the increasing ramp drives the late-round divergence).
        self.graph_reg_schedule = graph_reg_schedule
        self.graph_reg_value = graph_reg_value
        self.graph_reg_weight = (graph_reg_value if graph_reg_schedule == 'constant'
                                 else 0.01)

        # Communication cost tracking
        self.total_comm_rounds = 0
        self.total_params_communicated = 0
        self.model_size_mb = 0

        # Load configuration
        config = configparser.ConfigParser()
        config.read(config_file)

        # ----- PROTOCOL parameters (REQUIRED; read from the shared protocol config) -----
        # These define the task and MUST be identical for every method/baseline.
        self.num_of_vertices = config.getint('Data', 'num_of_vertices')
        self.points_per_hour = config.getint('Data', 'points_per_hour')
        self.points_per_day = self.points_per_hour * 24  # STID calendar period
        self.num_for_predict = config.getint('Data', 'num_for_predict')
        self.len_input = config.getint('Data', 'len_input')
        self.dataset_name = config.get('Data', 'dataset_name')

        # Geographic sensor-coordinate metadata path: the CLI --metadata_path wins,
        # otherwise fall back to [Geographic] metadata_path in the config. METR-LA /
        # PEMS-BAY / LargeST-SD geographic partitioning REQUIRE this; PEMS04/08 don't
        # define it and correctly stay None.
        if not self.metadata_path:
            self.metadata_path = config.get('Geographic', 'metadata_path', fallback=None)

        # ----- FedGTFP MODEL-SPECIFIC hyperparameters (defaults live here) -----
        # Moved out of the shared protocol config so every baseline can reuse that
        # config unchanged. Each value falls back to the default below; a
        # [Training] entry in the config still overrides it if present.
        # CLI --batch_size (batch_size_override > 0) wins over the config, so
        # throughput can be tuned without editing per-dataset configs.
        self.batch_size = (batch_size_override if batch_size_override
                           else config.getint('Training', 'batch_size', fallback=64))
        self.epochs = config.getint('Training', 'epochs', fallback=100)
        self.lr = config.getfloat('Training', 'learning_rate', fallback=0.001)
        if self.lr_override and self.lr_override > 0:
            self.lr = self.lr_override  # CLI --lr overrides config/default
        # Backbone capacity: config value unless a CLI override (>0) is given.
        # Used for the capacity search; the selected config is applied uniformly
        # to all datasets (one architecture), never tuned per dataset.
        self.nb_block = (nb_block_override if nb_block_override
                         else config.getint('Training', 'nb_block', fallback=2))
        self.K = config.getint('Training', 'K', fallback=3)
        self.nb_chev_filter = (nb_chev_filter_override if nb_chev_filter_override
                               else config.getint('Training', 'nb_chev_filter', fallback=64))
        self.nb_time_filter = (nb_time_filter_override if nb_time_filter_override
                               else config.getint('Training', 'nb_time_filter', fallback=64))
        self.in_channels = config.getint('Training', 'in_channels', fallback=1)
        self.num_of_hours = config.getint('Training', 'num_of_hours', fallback=1)
        self.num_of_days = config.getint('Training', 'num_of_days', fallback=1)
        self.num_of_weeks = config.getint('Training', 'num_of_weeks', fallback=1)

        # Best-model checkpoint. The name carries the run tag, the seed and a
        # random token, so runs that share a disk at the same time (several
        # lanes on one server, or jobs in separate containers) never overwrite
        # each other's file; the old fixed name did. Deleted after the final
        # test evaluation. Directory: $FEDGTFP_CKPT_DIR, default checkpoints/.
        import uuid
        _ckpt_dir = os.environ.get('FEDGTFP_CKPT_DIR', '').strip() or 'checkpoints'
        os.makedirs(_ckpt_dir, exist_ok=True)
        self.checkpoint_path = os.path.join(
            _ckpt_dir,
            f'fedgtfp_best_{self.dataset_name}_{self.partition_strategy}_c{num_clients}'
            f'_e{local_epochs}_{self.run_tag or "untagged"}_s{self.seed}'
            f'_{uuid.uuid4().hex[:10]}.pkl')

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[FederatedGTFP] Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
            print(f"[FederatedGTFP] CUDA version: {torch.version.cuda}")
        else:
            print(f"[FederatedGTFP] WARNING: Using CPU (no GPU detected)")

        # Load adjacency matrix (full global graph)
        adj_filename = config['Data']['adj_filename']
        self.adj_filename = adj_filename
        self.graph_signal_matrix_filename = config['Data']['graph_signal_matrix_filename']
        self.adj_mx, _ = get_adjacency_matrix(adj_filename, self.num_of_vertices)

        # Precompute normalized Laplacian for graph regularization (global model).
        # For geographic mode, per-client local Laplacians are computed in
        # split_clients_geographic and swapped into self.laplacian_tensor during
        # each client's local update.
        if self.use_graph_reg:
            self.laplacian = self._compute_normalized_laplacian(self.adj_mx)
            self.laplacian_tensor = torch.from_numpy(self.laplacian).float().to(self.device)

        # Load dataset. The GLOBAL loaders (full graph, every sample pushed to the
        # GPU) are ONLY consumed by global-eval test()/evaluate(); the geographic
        # path otherwise builds disjoint per-client loaders in
        # split_clients_geographic. In geographic + local-eval mode the global
        # loaders are never read, so skip them -- loading the entire dataset onto
        # the GPU here (on top of the per-client loaders) is pure waste and, for a
        # large graph like LargeST-SD (716 sensors x a full year), exceeds GPU/host
        # memory and stalls before training even starts.
        if self.is_geographic and self.evaluation_mode == 'local':
            self.train_loader = self.val_loader = self.test_loader = None
            self.train_target_tensor = None
            self.val_target_tensor = self.test_target_tensor = None
            self.mean = self.std = None
            print("[load_data] geographic + local eval: skipping global loaders; "
                  "per-client loaders only.")
        else:
            self.load_data()

        if self.is_geographic:
            # --- Paper 2: geographic disjoint-subgraph partitioning ---
            print(f"Using GEOGRAPHIC data split (strategy={self.partition_strategy})")
            self.split_clients_geographic(self.partition_strategy, self.metadata_path)
        else:
            # --- Paper 1: statistical sample partitioning (preserved) ---
            if self.data_split == 'iid':
                print(f"Using I.I.D data split")
                self.split_clients_iid()
            elif self.data_split == 'noniid':
                print(f"Using Non-I.I.D data split (alpha={self.alpha})")
                self.split_clients_noniid()
            else:
                raise ValueError(f"Unknown data_split: {self.data_split}")

            # Store client data sizes for proper FedAvg weighting
            self.client_data_sizes = [len(self.client_datasets[i].dataset) for i in range(num_clients)]
            self.total_data_size = sum(self.client_data_sizes)

            print(f"\nClient data distribution:")
            for i, size in enumerate(self.client_data_sizes):
                weight = size / self.total_data_size
                print(f"  Client {i}: {size} samples, weight={weight:.4f}")

        # In geographic mode, personalization is not wired in, so mark it as such
        # to avoid implying a setting is active when it is ignored.
        geo = self.is_geographic
        pers = "n/a (geographic)" if geo else self.personalization_epochs
        greg = (f"{self.use_graph_reg} (schedule={self.graph_reg_schedule}"
                + (f", value={self.graph_reg_value}" if self.graph_reg_schedule == 'constant' else "")
                + ")")
        print(f"\nOptimization settings:")
        print(f"  FedProx mu: {self.fedprox_mu}")
        print(f"  Graph regularization: {greg}")
        print(f"  Local epochs: {self.local_epochs}")
        print(f"  Server momentum (FedAvgM): {self.server_momentum}")
        print(f"  Dropout: {self.dropout}")
        print(f"  Adaptive graph: {self.use_adaptive} (emb_dim={self.node_emb_dim})")
        print(f"  Loss: {self.loss_type}")
        print(f"  Warmup rounds: {self.warmup_rounds}")
        print(f"  Personalization epochs: {pers}")
        if geo:
            print(f"  Evaluation mode: {self.evaluation_mode}")

    def _compute_normalized_laplacian(self, adj_mx):
        """Compute symmetric normalized Laplacian: L = I - D_hat^(-1/2) A_hat D_hat^(-1/2)
        where A_hat = A + I (self-loops ensure isolated nodes have degree 1,
        so they contribute 0 to smoothness loss instead of being wrongly penalized)."""
        adj = adj_mx.copy()
        adj = adj + np.eye(adj.shape[0])
        d = np.sum(adj, axis=1)
        d_inv_sqrt = np.power(d, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        D_inv_sqrt = np.diag(d_inv_sqrt)
        norm_adj = D_inv_sqrt @ adj @ D_inv_sqrt
        L = np.eye(adj.shape[0]) - norm_adj
        return L.astype(np.float32)

    def _npz_path(self):
        """Reconstruct the actual .npz sample-file path from the config base.

        Mirrors lib.utils.load_graphdata_channel1's filename convention:
        ``{base}_r{hours}_d{days}_w{weeks}_astcgn.npz``.

        Returns:
            str: Absolute-or-relative path to the .npz sample file.
        """
        base = self.graph_signal_matrix_filename
        file = os.path.basename(base).split('.')[0]
        dirpath = os.path.dirname(base)
        # Horizon suffix, matching prepareData.py. Empty at the standard 12-step
        # horizon so existing archives resolve unchanged; at longer horizons it
        # keeps each horizon in its own file, so a p48 run cannot silently load
        # the p12 archive.
        _hsuf = ('' if int(self.num_for_predict) == 12
                 else '_p%d' % int(self.num_for_predict))
        return os.path.join(
            dirpath,
            file + '_r' + str(self.num_of_hours) + '_d' + str(self.num_of_days)
            + '_w' + str(self.num_of_weeks)) + '_astcgn' + _hsuf + '.npz'

    def load_data(self):
        """Load and prepare dataset"""
        config = configparser.ConfigParser()
        config.read(self.config_file)

        (self.train_loader, self.train_target_tensor,
         self.val_loader, self.val_target_tensor,
         self.test_loader, self.test_target_tensor,
         self.mean, self.std) = load_graphdata_channel1(
            config['Data']['graph_signal_matrix_filename'],
            self.num_of_hours,
            self.num_of_days,
            self.num_of_weeks,
            self.device,
            self.batch_size,
            add_st_channels=self.use_st_embed,
            points_per_day=self.points_per_day,
        )

    def split_clients_iid(self):
        """Split training data across clients (I.I.D)"""
        train_dataset = self.train_loader.dataset
        n_samples = len(train_dataset)

        indices = np.random.permutation(n_samples)
        samples_per_client = n_samples // self.num_clients

        self.client_datasets = []
        for i in range(self.num_clients):
            start_idx = i * samples_per_client
            end_idx = start_idx + samples_per_client if i < self.num_clients - 1 else n_samples
            client_indices = indices[start_idx:end_idx]

            client_dataset = Subset(train_dataset, client_indices)
            client_loader = DataLoader(client_dataset, batch_size=self.batch_size, shuffle=True)
            self.client_datasets.append(client_loader)

            print(f"Client {i}: {len(client_indices)} samples")

    def split_clients_noniid(self):
        """Split training data across clients (Non-I.I.D using Dirichlet)"""
        train_dataset = self.train_loader.dataset
        n_samples = len(train_dataset)
        min_samples = 100

        proportions = np.random.dirichlet(np.repeat(self.alpha, self.num_clients))
        samples_per_client = (proportions * n_samples).astype(int)

        while np.min(samples_per_client) < min_samples:
            max_idx = np.argmax(samples_per_client)
            min_idx = np.argmin(samples_per_client)
            transfer = min(samples_per_client[max_idx] - min_samples,
                          min_samples - samples_per_client[min_idx])
            if transfer <= 0:
                break
            samples_per_client[max_idx] -= transfer
            samples_per_client[min_idx] += transfer

        samples_per_client[-1] = n_samples - samples_per_client[:-1].sum()
        indices = np.random.permutation(n_samples)

        self.client_datasets = []
        start_idx = 0

        for i in range(self.num_clients):
            end_idx = start_idx + samples_per_client[i]
            client_indices = indices[start_idx:end_idx]

            client_dataset = Subset(train_dataset, client_indices)
            client_loader = DataLoader(client_dataset, batch_size=self.batch_size, shuffle=True)
            self.client_datasets.append(client_loader)

            percentage = (len(client_indices) / n_samples) * 100
            print(f"Client {i}: {len(client_indices)} samples ({percentage:.1f}%)")

            start_idx = end_idx

        sample_counts = [len(self.client_datasets[i].dataset) for i in range(self.num_clients)]
        print(f"\nNon-IID Statistics (alpha={self.alpha}):")
        print(f"  Min samples: {np.min(sample_counts)}")
        print(f"  Max samples: {np.max(sample_counts)}")
        print(f"  Heterogeneity ratio: {np.max(sample_counts)/np.min(sample_counts):.2f}x")

    def split_clients_geographic(self, strategy, metadata_path):
        """Partition sensors into disjoint subgraphs and build client data.

        Builds all per-client structures used by the geographic training loop:
        data loaders, adjacency submatrices, Chebyshev polynomials, local
        Laplacians (for graph regularization), and the cross-client / boundary
        topology consumed by the boundary-aware aggregation.

        Args:
            strategy (str): A 'geographic_{freeway,kmeans,county}' strategy.
            metadata_path (str): Path to the dataset's sensor metadata CSV
                (ignored for spectral-embedding datasets PEMS04/PEMS08).

        Raises:
            ValueError: If the strategy is not a geographic strategy.
        """
        if not strategy.startswith('geographic_'):
            raise ValueError(f"[split_clients_geographic] not a geographic strategy: {strategy}")
        sub_strategy = strategy[len('geographic_'):]  # freeway / kmeans / county

        # 1) Partition. partition_seed is fixed across model seeds so the
        #    partition structure is identical for paired statistical testing.
        partitioner = GeographicPartitioner(
            self.dataset_name, num_clients=self.num_clients,
            strategy=sub_strategy, seed=self.partition_seed,
            min_sensors_per_client=self.min_sensors_per_client)
        partitioner.load_metadata(metadata_path=metadata_path, adj_path=self.adj_filename)
        assignment = partitioner.partition()

        if self.partition_save_path:
            partitioner.save_partition(self.partition_save_path)
        self.partition_stats = partitioner.compute_statistics()

        # 2) Per-client data loaders over disjoint sensor columns.
        npz_path = self._npz_path()
        self.client_datasets, self.geo_mean, self.geo_std = build_disjoint_client_loaders(
            npz_path, assignment, self.batch_size, self.device, shuffle=True,
            data_device=self.data_device,
            add_st_channels=self.use_st_embed, points_per_day=self.points_per_day)
        if self.data_device == 'cpu':
            print("[data] per-client tensors kept in CPU RAM; batches shipped to "
                  f"{self.device} on the fly (bounded GPU memory).")

        # 3) Per-client structural derivatives.
        self.client_num_sensors = {cid: self.client_datasets[cid]['num_sensors']
                                   for cid in self.client_datasets}
        self.client_sensor_indices = {cid: self.client_datasets[cid]['sensor_indices']
                                      for cid in self.client_datasets}
        self.client_adj_matrices = build_client_adjacency_matrices(self.adj_mx, assignment)
        # Chebyshev polynomials are only used by a graph-convolutional backbone.
        # STID is graph-free -- it holds no reference to them -- and the builder
        # rejects any client with fewer than two sensors, which a K=20 k-means
        # split of PEMS04 does produce. Building them for STID therefore crashes
        # the run on a quantity the model never reads.
        if self.backbone in ('astgcn',):
            self.client_cheb_polys = build_client_chebyshev_polynomials(
                self.client_adj_matrices, self.K, self.device)
        else:
            self.client_cheb_polys = None

        # 4) Cross-client / boundary topology for boundary-aware aggregation.
        (self.cross_client_edges, self.boundary_sensors,
         self.boundary_adj) = compute_cross_client_edges(self.adj_mx, assignment)

        # 5) Per-client local Laplacians for graph regularization (reminder #2).
        self.client_laplacians = {}
        for cid in self.client_adj_matrices:
            lap = self._compute_normalized_laplacian(self.client_adj_matrices[cid])
            self.client_laplacians[cid] = torch.from_numpy(lap).float().to(self.device)

        # 6) Index maps used by the aggregation (built once; partition is fixed).
        self._build_index_maps(assignment)
        if self.inter_client == 'bhmp':
            self._build_halo_topology()
            self._build_bhmp_tensors()
        # 6b) SBAC (C1): observed intra-client edge index groups (built once;
        #     partition + adjacency are fixed, only target values change/round).
        if not self.disable_sbac:
            self._build_sbac_pairs()
        # 6c) HALO (C2): extended per-client graphs (owned + 1-hop halo nodes).
        #     HALO requires node embeddings (generator input); disable if the
        #     backbone runs without the adaptive graph.
        if self._halo_enabled and not self.use_adaptive:
            print("[HALO] use_adaptive=False -> no node embeddings; HALO disabled.")
            self._halo_enabled = False
        if self._halo_enabled:
            self._build_halo_graphs(assignment)

        # 7) Per-client sample counts (for data-proportional aggregation weights).
        self.client_data_sizes = [len(self.client_datasets[cid]['train'].dataset)
                                  for cid in sorted(self.client_datasets.keys())]
        self.total_data_size = max(1, sum(self.client_data_sizes))

        print(f"\nGeographic client distribution:")
        for cid in sorted(self.client_datasets.keys()):
            print(f"  Client {cid}: {self.client_num_sensors[cid]} sensors, "
                  f"{self.client_data_sizes[cid]} train samples")
        print(f"  Cross-client edges: {len(self.cross_client_edges)}")
        print(f"  Heterogeneity ratio: {self.partition_stats['heterogeneity_ratio']:.2f}x")

        # 8) Persist the boundary topology so the boundary-vs-interior sensor
        #    analysis (audit Item 12) can be produced post-hoc. Depends only on
        #    (dataset, strategy, num_clients, partition_seed) -- identical across
        #    model seeds -- so it is written once per partition. Never fatal.
        try:
            bpath = results_io.write_boundary_topology(
                'fedgtfp', self.dataset_name, self.partition_strategy,
                self.num_clients, self.client_sensor_indices,
                self.boundary_sensors, self.cross_client_edges,
                is_baseline=False,
                run_tag=self.run_tag,
                extra={'partition_seed': self.partition_seed,
                       'heterogeneity_ratio': self.partition_stats.get('heterogeneity_ratio'),
                       'cross_client_edge_ratio': self.partition_stats.get('cross_client_edge_ratio')})
            print(f"  [artifacts] boundary topology -> {bpath}")
        except Exception as e:
            print(f"  [artifacts] boundary topology write failed: {e}")

    def _build_index_maps(self, assignment):
        """Precompute global<->local index maps and boundary local indices.

        Args:
            assignment (dict): {client_id: list[int] global sensor indices}.
        """
        assignment = {int(c): list(map(int, idx)) for c, idx in assignment.items()}

        # global sensor -> (client_id, local position)
        self._sensor_map = {}
        # client_id -> {global sensor -> local position}
        self._local_index = {c: {} for c in assignment}
        for cid, idx in assignment.items():
            for local_pos, g in enumerate(idx):
                self._sensor_map[g] = (cid, local_pos)
                self._local_index[cid][g] = local_pos

        # client_id -> {other_client_id -> LongTensor of local positions of this
        # client's boundary sensors that have a cross-client edge to the other}.
        bt = {c: {} for c in assignment}
        for (i, j, ci, cj) in self.cross_client_edges:
            bt[ci].setdefault(cj, set()).add(self._local_index[ci][i])
            # (j, i) symmetric edges also appear in the directed list, so cj's
            # side is recorded when that edge is iterated; no manual add needed.
        self._boundary_to_client = {}
        for c in assignment:
            self._boundary_to_client[c] = {
                other: torch.as_tensor(sorted(s), dtype=torch.long, device=self.device)
                for other, s in bt[c].items()}

    def _build_sbac_pairs(self):
        """Precompute OBSERVED intra-client edge index groups for SBAC (C1).

        For every client c, collect the local (row, col) positions of all
        same-client sensor pairs (i, j) with a real edge (adj_mx[i, j] > 0);
        these are the entries whose bs/Vs values are *observed* (owned by a
        single client) and therefore usable as self-supervised targets. The
        pair set is fixed by the partition + adjacency, so it is built once;
        only the target values are gathered per round.

        Sets:
            self._sbac_pair_groups : list[(cid, li LongTensor, lj LongTensor)]
            self._sbac_gi, self._sbac_gj : global row/col indices, concatenated
                in the same order the groups are gathered (for edge features).
        """
        groups = []
        gi_all, gj_all = [], []
        for cid in sorted(self.client_sensor_indices.keys()):
            idx = np.asarray(self.client_sensor_indices[cid], dtype=np.int64)
            sub = np.asarray(self.adj_mx)[np.ix_(idx, idx)]
            li, lj = np.nonzero(sub > 0)
            if li.size == 0:
                continue
            groups.append((cid,
                           torch.as_tensor(li, dtype=torch.long, device=self.device),
                           torch.as_tensor(lj, dtype=torch.long, device=self.device)))
            gi_all.append(idx[li])
            gj_all.append(idx[lj])
        self._sbac_pair_groups = groups
        if gi_all:
            self._sbac_gi = torch.as_tensor(np.concatenate(gi_all), dtype=torch.long,
                                            device=self.device)
            self._sbac_gj = torch.as_tensor(np.concatenate(gj_all), dtype=torch.long,
                                            device=self.device)
        else:
            self._sbac_gi = torch.zeros(0, dtype=torch.long, device=self.device)
            self._sbac_gj = torch.zeros(0, dtype=torch.long, device=self.device)
        n_obs = int(self._sbac_gi.numel())
        print(f"[SBAC] observed intra-client entries: {n_obs} "
              f"across {len(groups)} clients")

    def _build_halo_graphs(self, assignment):
        """Precompute HALO (C2) extended per-client graphs and index maps.

        Builds, per client c: the halo sensor set H_c, extended adjacency Ā_c
        (owned-first), owned/halo extended positions, and a LongTensor of halo
        global sensor indices used to gather broadcast embeddings each round.

        Sets self._ext_graphs, self._client_ext_adj, self._halo_sensors_t,
        self._halo_pos, self._owned_local_pos, self._client_num_owned.
        """
        self._ext_graphs = build_extended_client_graphs(
            self.adj_mx, assignment, self.cross_client_edges,
            include_halo_halo=self.halo_halo)
        self._client_ext_adj = {}
        self._halo_sensors_t = {}   # cid -> LongTensor of halo global sensors
        self._halo_pos = {}         # cid -> {global_j -> ext position}
        self._owned_local_pos = {}  # cid -> LongTensor arange(N_c) (owned-first)
        self._client_num_owned = {}
        for cid, info in self._ext_graphs.items():
            self._client_ext_adj[cid] = info['ext_adj']
            self._halo_pos[cid] = info['halo_pos']
            self._client_num_owned[cid] = info['n_owned']
            self._owned_local_pos[cid] = torch.arange(
                info['n_owned'], dtype=torch.long, device=self.device)
            self._halo_sensors_t[cid] = torch.as_tensor(
                info['halo_sensors'], dtype=torch.long, device=self.device)

    def _halo_emb_for(self, cid):
        """(H_c, emb) broadcast global node embeddings for cid's halo sensors.

        These drive the synthesised halo-node input windows (frozen within the
        round). Returns None when the client has no halo nodes.
        """
        idx = self._halo_sensors_t.get(cid)
        if idx is None or idx.numel() == 0 or self._global_node_emb1 is None:
            return None
        return self._global_node_emb1[idx].to(self.device).float()

    def _build_halo_topology(self):
        """Precompute the Boundary Halo Message Passing (BHMP) routing structure.

        For each client A, list every neighbouring client B it shares a
        cross-client edge with, together with:
          - my_locals  : A's boundary sensors (local positions) bordering B --
                         the sites where B's halo message is injected.
          - nbr_locals : B's boundary sensors (local positions) bordering A --
                         the sensors B aggregates into its message to A.
        Both come from self._boundary_to_client (partition is fixed, so this is
        computed once). Only index maps are referenced here -- no raw signals.

        Returns:
            dict[int, list[tuple[int, LongTensor, LongTensor]]]: the topology,
            also stored on self._halo_topology.
        """
        topo = {}
        for A in sorted(self._boundary_to_client.keys()):
            entries = []
            for B, my_locals in self._boundary_to_client[A].items():
                nbr_locals = self._boundary_to_client.get(B, {}).get(A)
                if my_locals is None or my_locals.numel() == 0:
                    continue
                if nbr_locals is None or nbr_locals.numel() == 0:
                    continue
                entries.append((int(B), my_locals, nbr_locals))
            topo[int(A)] = entries
        self._halo_topology = topo
        total = sum(len(v) for v in topo.values())
        print(f"[BHMP] halo topology built: {total} directed client-client halos "
              f"across {len(topo)} clients")
        return topo

    def _build_bhmp_tensors(self):
        """Precompute per-client BHMP halo inputs and routing matrices (once).

        For each client A with incoming halos from neighbours B:
          - halo_inputs[A]  : (H_A, in_channels*len_input) -- row h is the mean
            input window over B's boundary-to-A sensors and over B's training
            samples (an aggregated statistic, privacy-safe), flattened.
          - halo_scatter[A] : (N_A, H_A) {0,1} -- routes halo h to A's boundary
            sensors that border the corresponding neighbour (injection sites).
        Clients with no incoming halo get None (forward then skips injection).
        """
        self._bhmp_halo_inputs = {}
        self._bhmp_halo_scatter = {}
        for A, entries in self._halo_topology.items():
            N_A = self.client_num_sensors[A]
            H = len(entries)
            if H == 0:
                self._bhmp_halo_inputs[A] = None
                self._bhmp_halo_scatter[A] = None
                continue
            rows = []
            scatter = torch.zeros(N_A, H, device=self.device)
            for h, (B, my_locals, nbr_locals) in enumerate(entries):
                xB = self.client_datasets[B]['train'].x  # (samples, N_B, in_ch, T)
                # xB may be CPU-resident (--data_device cpu); index on its own
                # device, then move the small aggregated result to the compute
                # device (where halo_inputs are consumed during the forward pass).
                # Channel 0 only: BHMP messages are built from the traffic SIGNAL;
                # any STID calendar channels (1,2) must be excluded so the message
                # width stays in_channels*T (== 1*T), matching bhmp_g.
                mean_win = xB[:, nbr_locals.to(xB.device), 0:1, :].mean(dim=(0, 1))
                rows.append(mean_win.reshape(-1).to(self.device))    # (in_ch*T,)
                scatter[my_locals, h] = 1.0
            self._bhmp_halo_inputs[A] = torch.stack(rows, dim=0)     # (H, in_ch*T)
            self._bhmp_halo_scatter[A] = scatter                     # (N_A, H)
        n_with = sum(1 for v in self._bhmp_halo_inputs.values() if v is not None)
        print(f"[BHMP] halo tensors built: {n_with}/{len(self._bhmp_halo_inputs)} "
              f"clients receive halo messages")

    def _set_scaler(self, model):
        """Load train mean/std into a model's residual-head scaler buffers.

        The input feature is normalised but the target is raw, so the
        persistence residual denormalises the last observed value with these.
        No-op when the residual head is off. ``self.geo_mean/geo_std`` are the
        (1,1,1,1) train stats returned by build_disjoint_client_loaders.
        """
        if not (self.use_residual or getattr(self, 'stid_revin', False)):
            return
        base = self._base(model)
        if not (getattr(base, 'use_residual', False) or getattr(base, 'use_revin', False)):
            return
        # geo_mean/geo_std exist only on the geographic path
        # (build_disjoint_client_loaders). The statistical path holds the same
        # train-split statistics as self.mean/self.std, set in load_data().
        # Without this fallback every C-RevIN run under
        # --partition_strategy statistical dies here with an AttributeError,
        # which is what happened to all four SWEEP_STAT_REVIN cells.
        src_mean = getattr(self, 'geo_mean', None)
        src_std = getattr(self, 'geo_std', None)
        if src_mean is None or src_std is None:
            src_mean = getattr(self, 'mean', None)
            src_std = getattr(self, 'std', None)
        if src_mean is None or src_std is None:
            raise RuntimeError(
                'C-RevIN needs the training-split scaler to work in physical '
                'units, but neither geo_mean/geo_std nor mean/std is set on '
                'this trainer. Check that load_data() ran for this partition '
                'strategy.')
        mean = float(np.asarray(src_mean).reshape(-1)[0])
        std = float(np.asarray(src_std).reshape(-1)[0])
        with torch.no_grad():
            base.scaler_mean.fill_(mean)
            base.scaler_std.fill_(std)

    def _make_agcrn(self, num_of_vertices):
        """Build an AGCRN backbone for `num_of_vertices` sensors (global or client)."""
        m = make_agcrn(
            num_of_vertices, self.in_channels, self.num_for_predict, self.len_input,
            rnn_units=self.agcrn_rnn_units, embed_dim=self.agcrn_embed_dim,
            cheb_k=self.agcrn_cheb_k, num_layers=self.agcrn_layers,
            use_residual=self.use_residual, use_st_embed=self.use_st_embed,
            st_emb_dim=self.st_emb_dim, points_per_day=self.points_per_day,
            device=self.device)
        self._set_scaler(m)
        return m

    def _make_stid(self, num_of_vertices):
        """Build a STID backbone for `num_of_vertices` sensors (global or client)."""
        m = make_stid(
            num_of_vertices, self.in_channels, self.num_for_predict, self.len_input,
            node_dim=self.stid_node_dim, temp_dim=self.stid_temp_dim,
            embed_dim=self.stid_embed_dim, num_layer=self.stid_layers,
            points_per_day=self.points_per_day, dropout=self.dropout,
            use_residual=self.use_residual, use_personalize=self.stid_personalize,
            client_dim=self.stid_client_dim,
            use_membank=self.stid_membank, membank_size=self.stid_membank_size,
            query_dim=self.stid_query_dim, use_revin=self.stid_revin,
            revin_mask_missing=self.stid_revin_mask, revin_missing_thr=self.stid_revin_thr,
            revin_affine_frozen=self.revin_affine_frozen,
            use_decomp=self.stid_decomp, decomp_kernel=self.stid_decomp_kernel,
            use_moe=self.stid_moe, moe_experts=self.stid_moe_experts,
            device=self.device,
            revin_eps=getattr(self, 'stid_revin_eps', 1e-5),
            revin_gamma_min=getattr(self, 'revin_gamma_min', 1e-3))
        self._set_scaler(m)
        return m

    def create_model(self):
        """Initialize the global (full-graph) model for the chosen backbone."""
        if self.backbone in ('agcrn', 'stid'):
            model = (self._make_agcrn if self.backbone == 'agcrn'
                     else self._make_stid)(self.num_of_vertices)
            if self.model_size_mb == 0:
                total = sum(p.numel() for p in model.parameters())
                self.model_size_mb = total * 4 / (1024 ** 2)
                print(f"[{self.backbone}] global model params: {total:,}, {self.model_size_mb:.2f} MB")
            return model

        num_components = (self.num_of_hours > 0) + (self.num_of_days > 0) + (self.num_of_weeks > 0)
        time_strides = max(1, num_components)

        model = make_model(
            self.device,
            self.nb_block,
            self.in_channels,
            self.K,
            self.nb_chev_filter,
            self.nb_time_filter,
            time_strides,
            self.adj_mx,
            self.num_for_predict,
            self.len_input,
            self.num_of_vertices,
            dropout=self.dropout,
            use_adaptive=self.use_adaptive,
            node_emb_dim=self.node_emb_dim,
            use_bhmp=(self.inter_client == 'bhmp'),
            bhmp_dim=self.bhmp_dim,
            # Global/eval model spans all N sensors: no halo nodes (n_halo=0),
            # but it still carries the node-independent halo generator so the
            # consensus keys line up. Its forward is fed halo_emb=None -> no-op.
            use_halo=self._halo_enabled, n_halo=0, halo_hidden=self.halo_hidden,
            use_residual=self.use_residual,
            use_st_embed=self.use_st_embed, st_emb_dim=self.st_emb_dim,
            points_per_day=self.points_per_day,
            use_ms_decoder=self.use_ms_decoder, ms_hidden=self.ms_hidden,
        )
        self._set_scaler(model)

        if self.model_size_mb == 0:
            total_params = sum(p.numel() for p in model.parameters())
            self.model_size_mb = total_params * 4 / (1024 ** 2)
            print(f"Model parameters: {total_params:,}, Size: {self.model_size_mb:.2f} MB")

        return model

    def create_client_models(self):
        """Create one ASTGCN model per client sized to that client's subgraph.

        Each client model is built with its own ``N_k`` sensors and local
        adjacency, so its node-dependent parameters (U1, U2, bs, Vs, node_emb*)
        have client-specific shapes. Node-independent parameters share the global
        shape and are synchronised during training.

        Returns:
            list[torch.nn.Module]: Models indexed by client id (0..num_clients-1).
        """
        # AGCRN / STID backbones: plain per-client build (no HALO/BHMP graph
        # extension in Phase 1). Node-dependent 'node_embeddings' stays per-client;
        # the shared weights federate.
        if self.backbone in ('agcrn', 'stid'):
            builder = self._make_agcrn if self.backbone == 'agcrn' else self._make_stid
            models, sizes = [], []
            for cid in sorted(self.client_num_sensors.keys()):
                m = builder(self.client_num_sensors[cid])
                if self.compile_models:
                    m = torch.compile(m, mode=self.compile_mode)
                models.append(m)
                sizes.append(sum(p.numel() for p in self._base(m).parameters()) * 4 / (1024 ** 2))
            self.client_models = models
            self.client_model_sizes = sizes
            self.total_client_model_mb = float(sum(sizes))
            print(f"[create_client_models] {self.backbone}: built {len(models)} client "
                  f"models, total {self.total_client_model_mb:.2f} MB")
            return models

        num_components = (self.num_of_hours > 0) + (self.num_of_days > 0) + (self.num_of_weeks > 0)
        time_strides = max(1, num_components)

        models = []
        sizes = []
        sizes_owned = []       # HALO cost analysis: size the model WOULD be at N_c
        for cid in sorted(self.client_num_sensors.keys()):
            n_owned = self.client_num_sensors[cid]
            # HALO: build on the extended graph Ā_c (owned + halo nodes). When
            # disabled, fall back to the client's own N_c graph -- bit-identical
            # to the pre-HALO path.
            if self._halo_enabled:
                adj = self._client_ext_adj[cid]
                n_vert = self._ext_graphs[cid]['n_owned'] + len(
                    self._ext_graphs[cid]['halo_sensors'])
                n_halo = len(self._ext_graphs[cid]['halo_sensors'])
            else:
                adj = self.client_adj_matrices[cid]
                n_vert = n_owned
                n_halo = 0
            m = make_model(
                self.device, self.nb_block, self.in_channels, self.K,
                self.nb_chev_filter, self.nb_time_filter, time_strides,
                adj, self.num_for_predict, self.len_input, n_vert,
                dropout=self.dropout, use_adaptive=self.use_adaptive,
                node_emb_dim=self.node_emb_dim,
                use_bhmp=(self.inter_client == 'bhmp'), bhmp_dim=self.bhmp_dim,
                use_halo=self._halo_enabled, n_halo=n_halo,
                halo_hidden=self.halo_hidden, use_residual=self.use_residual,
                use_st_embed=self.use_st_embed, st_emb_dim=self.st_emb_dim,
                points_per_day=self.points_per_day,
                use_ms_decoder=self.use_ms_decoder, ms_hidden=self.ms_hidden)
            self._set_scaler(m)
            m = m.to(self.device)
            # Size computed before compile so it reflects the real parameters.
            sizes.append(sum(p.numel() for p in m.parameters()) * 4 / (1024 ** 2))
            sizes_owned.append(n_owned)
            if self.compile_models:
                # reduce-overhead engages CUDA graphs to batch the forward's many
                # tiny kernels into one launch (the documented cure for a
                # launch-bound forward). Falls back per-shape automatically for
                # the smaller final batch / differing client sizes.
                m = torch.compile(m, mode=self.compile_mode)
            models.append(m)

        self.client_models = models
        self.client_model_sizes = sizes
        self.total_client_model_mb = float(sum(sizes))
        msg = (f"[create_client_models] built {len(models)} client models, "
               f"total size {self.total_client_model_mb:.2f} MB"
               + (f"  [torch.compile ON, mode={self.compile_mode}]"
                  if self.compile_models else ""))
        if self._halo_enabled:
            n_halo_tot = sum(len(self._ext_graphs[c]['halo_sensors'])
                             for c in self._ext_graphs)
            n_owned_tot = sum(sizes_owned)
            # Honest cost reporting: model-size increase from the halo nodes.
            base_mb = self._estimate_owned_only_mb(time_strides)
            self.halo_model_mb_delta = self.total_client_model_mb - base_mb
            msg += (f"\n[HALO cost] halo nodes total={n_halo_tot} "
                    f"(owned={n_owned_tot}, +{100.0*n_halo_tot/max(1,n_owned_tot):.1f}% nodes); "
                    f"model size {base_mb:.2f} -> {self.total_client_model_mb:.2f} MB "
                    f"(+{self.halo_model_mb_delta:.2f} MB, "
                    f"+{100.0*self.halo_model_mb_delta/max(1e-9,base_mb):.1f}%)")
        print(msg)
        return models

    def _estimate_owned_only_mb(self, time_strides):
        """Total client-model MB with HALO fully OFF (N_c graph, no generator).

        This is the honest on-vs-off baseline: it excludes both the extra halo
        nodes AND the node-independent halo generator, so the reported delta is
        the full cost of turning HALO on.
        """
        total = 0.0
        for cid in sorted(self.client_num_sensors.keys()):
            m = make_model(
                self.device, self.nb_block, self.in_channels, self.K,
                self.nb_chev_filter, self.nb_time_filter, time_strides,
                self.client_adj_matrices[cid], self.num_for_predict, self.len_input,
                self.client_num_sensors[cid],
                dropout=self.dropout, use_adaptive=self.use_adaptive,
                node_emb_dim=self.node_emb_dim,
                use_bhmp=(self.inter_client == 'bhmp'), bhmp_dim=self.bhmp_dim,
                use_halo=False, n_halo=0, halo_hidden=self.halo_hidden,
                use_st_embed=self.use_st_embed, st_emb_dim=self.st_emb_dim,
                points_per_day=self.points_per_day,
                use_ms_decoder=self.use_ms_decoder, ms_hidden=self.ms_hidden)
            total += sum(p.numel() for p in m.parameters()) * 4 / (1024 ** 2)
            del m
        return total

    @staticmethod
    def _base(module):
        """Return the underlying module (unwrapping torch.compile if present).

        A torch.compile'd module stores the original under ``_orig_mod`` and its
        ``state_dict`` keys carry an ``_orig_mod.`` prefix. All weight save/load
        and aggregation must use this base so key names stay consistent with the
        global reference model; only the forward pass uses the compiled wrapper.
        """
        return getattr(module, '_orig_mod', module)

    def track_communication(self, round_idx):
        """Track communication cost"""
        self.total_comm_rounds += 1
        self.total_params_communicated += self.model_size_mb * self.num_clients * 2

    def compute_graph_reg_loss(self, predictions, targets):
        """
        Compute graph Laplacian smoothness loss on prediction RESIDUALS (Rayleigh quotient).
        L_smooth = sum(r * L r) / sum(r * r)   (bounded in [0, 2])

        Uses self.laplacian_tensor, which is the GLOBAL Laplacian in statistical
        mode and the CURRENT CLIENT's LOCAL Laplacian in geographic mode (swapped
        in before each client's local update).
        """
        residuals = predictions - targets
        B, N, T = residuals.shape
        r = residuals.permute(0, 2, 1).reshape(-1, N)
        Lr = torch.mm(r, self.laplacian_tensor)
        numerator = (r * Lr).sum()
        denominator = (r * r).sum().clamp(min=1e-8)
        smooth_loss = numerator / denominator
        return smooth_loss

    def _get_criterion(self, reduction='mean'):
        """Get loss function based on loss_type.

        Huber here is torch's SmoothL1Loss with its default beta = 1.0, applied
        in physical units (vehicles per 5 min, or mph).
        """
        if self.loss_type == 'mae':
            return nn.L1Loss(reduction=reduction)
        elif self.loss_type == 'mse':
            return nn.MSELoss(reduction=reduction)
        else:  # huber
            return nn.SmoothL1Loss(reduction=reduction)

    def _task_loss(self, criterion, criterion_none, outputs, labels):
        """Task loss; with --masked_loss, targets with |y| <= loss_mask_thr
        (missing-value sentinels) are excluded and the mean is taken over the
        valid entries only. A batch with no valid target contributes zero."""
        if not getattr(self, 'masked_loss', False):
            return criterion(outputs, labels)
        valid = (labels.abs() > self.loss_mask_thr).to(outputs.dtype)
        per = criterion_none(outputs, labels)
        return (per * valid).sum() / valid.sum().clamp(min=1.0)

    def client_update(self, model, client_loader, global_weights, current_lr,
                      halo_inputs=None, halo_scatter=None,
                      halo_emb=None, n_owned=None):
        """
        Train model on client data with:
        - Configurable loss function
        - FedProx regularization (anchored to the supplied global_weights, which
          in geographic mode are the client's own broadcast weights of matching
          shape, so the proximal term stays well-defined on the local subgraph)
        - Graph Laplacian smoothness loss (uses self.laplacian_tensor = the
          client's LOCAL Laplacian in geographic mode)
        - Gradient clipping
        - Weight decay

        HALO (C2): when ``halo_emb`` is supplied the model forward extends the
        graph with halo nodes; the task/graph losses are computed on OWNED
        sensors only (outputs[:, :n_owned]) so halo nodes never enter the loss.
        """
        model.train()

        # `model` may be a torch.compile wrapper; the forward uses it directly,
        # but parameters / state_dict must come from the underlying base module
        # so key names match the global reference (see _base).
        base = self._base(model)

        optimizer = optim.Adam(base.parameters(), lr=current_lr, weight_decay=1e-5)
        criterion = self._get_criterion()
        criterion_none = self._get_criterion(reduction='none')

        # Store global weights for FedProx
        if self.fedprox_mu > 0:
            global_params = {name: global_weights[name].clone().detach()
                           for name in dict(base.named_parameters())
                           if name in global_weights}

        # Accumulate the task loss on-device and sync to host once per epoch,
        # rather than calling .item() every batch (each .item() forces a
        # GPU->CPU stall that serialises the otherwise-async training loop).
        # The returned value preserves the original semantics: the mean
        # per-batch task loss of the FINAL local epoch.
        epoch_loss_mean = float('inf')
        # Throughput cap (--max_batches_per_round). The loader draws a fresh
        # permutation on every __iter__, so truncating the iteration to the first
        # `max_b` batches yields a RANDOM subset that is reshuffled each round
        # (and each local epoch). None => full pass, i.e. unchanged behaviour.
        max_b = getattr(self, 'max_batches_per_round', None)
        for epoch in range(self.local_epochs):
            loss_sum = torch.zeros((), device=self.device)
            n_batches = 0
            for batch_idx, (inputs, labels) in enumerate(client_loader):
                if max_b is not None and batch_idx >= max_b:
                    break
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(inputs, halo_inputs, halo_scatter, halo_emb)
                # HALO: mask halo-node outputs -- loss on owned sensors only.
                if n_owned is not None and outputs.shape[1] > n_owned:
                    outputs = outputs[:, :n_owned]
                task_loss = self._task_loss(criterion, criterion_none, outputs, labels)
                loss = task_loss

                if self.use_graph_reg:
                    graph_loss = self.compute_graph_reg_loss(outputs, labels)
                    loss = loss + self.graph_reg_weight * graph_loss

                if self.fedprox_mu > 0:
                    proximal_term = 0.0
                    for name, param in base.named_parameters():
                        if name in global_params:
                            proximal_term += ((param - global_params[name]) ** 2).sum()
                    loss = loss + (self.fedprox_mu / 2) * proximal_term

                loss.backward()
                torch.nn.utils.clip_grad_norm_(base.parameters(), max_norm=3.0)
                optimizer.step()

                loss_sum = loss_sum + task_loss.detach()
                n_batches += 1

            if n_batches > 0:
                epoch_loss_mean = (loss_sum / n_batches).item()

        return base.state_dict(), epoch_loss_mean

    def personalize(self, model, rounds_lr):
        """
        Post-aggregation personalization: fine-tune global model on ALL training data
        with a small learning rate for a few epochs. This adapts the global model
        to the local data distribution before evaluation.
        """
        if self.personalization_epochs <= 0:
            return

        model.train()
        finetune_lr = rounds_lr * 0.1  # 10x smaller LR for fine-tuning
        optimizer = optim.Adam(model.parameters(), lr=finetune_lr, weight_decay=1e-5)
        criterion = self._get_criterion()

        for epoch in range(self.personalization_epochs):
            for batch_idx, (inputs, labels) in enumerate(self.train_loader):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                optimizer.step()

    def fedavg_aggregate(self, client_weights, client_performance=None):
        """
        Component-Specific Aggregation (Paper 1 Main Contribution)

        Spatial attention + adaptive graph params: Performance-weighted
        Temporal + other params: Data-proportional FedAvg
        """
        avg_weights = {}
        num_clients = len(client_weights)

        # Data-proportional weights
        data_weights = np.array(self.client_data_sizes) / self.total_data_size

        if self.aggregation == 'standard':
            for key in client_weights[0].keys():
                weighted_sum = sum(
                    data_weights[i] * client_weights[i][key].float()
                    for i in range(num_clients)
                )
                avg_weights[key] = weighted_sum

        else:  # self.aggregation == 'attention'
            if client_performance is not None:
                perf_array = np.array(client_performance)

                temperature = 2.0
                perf_weights = np.exp(-(perf_array - perf_array.min()) / temperature)
                perf_weights = perf_weights / perf_weights.sum()
                max_ratio = 5.0
                min_allowed = perf_weights.max() / max_ratio
                perf_weights = np.maximum(perf_weights, min_allowed)
                perf_weights = perf_weights / perf_weights.sum()

                print(f"  Client train loss: {[f'{x:.4f}' for x in client_performance]}")
                print(f"  Perf weights:      {[f'{x:.4f}' for x in perf_weights]}")
            else:
                perf_weights = data_weights

            # Spatial attention params + adaptive graph params (node embeddings, adaptive_theta)
            spatial_params = ['W1', 'W2', 'W3', 'bs', 'Vs', 'node_emb', 'adaptive_theta', 'alpha_blend']

            spatial_count = 0
            other_count = 0

            for key in client_weights[0].keys():
                is_spatial = any(sp in key for sp in spatial_params)

                if is_spatial:
                    avg_weights[key] = sum(
                        perf_weights[i] * client_weights[i][key].float()
                        for i in range(num_clients)
                    )
                    spatial_count += 1
                else:
                    avg_weights[key] = sum(
                        data_weights[i] * client_weights[i][key].float()
                        for i in range(num_clients)
                    )
                    other_count += 1

            if not hasattr(self, '_logged_params'):
                print(f"  Param groups: {spatial_count} spatial+adaptive (perf-weighted), "
                      f"{other_count} other (data-weighted)")
                self._logged_params = True

        return avg_weights

    # ================================================================== #
    # Paper 2: Boundary-Aware Aggregation                                 #
    # ================================================================== #
    def _categorize_keys(self, keys):
        """Split state_dict keys into the three boundary-aware categories.

        Args:
            keys (iterable[str]): Global model state_dict keys.

        Returns:
            tuple[list, list, list]: (node_independent, node_dependent_vector,
            node_dependent_matrix) key lists.
        """
        node_vec, node_mat, node_indep = [], [], []
        for k in keys:
            if k.endswith('SAt.bs') or k.endswith('SAt.Vs'):
                node_mat.append(k)               # (1,N,N) / (N,N)
            elif (k.endswith('TAt.U1') or k.endswith('TAt.U2')
                  or k.endswith('node_emb1') or k.endswith('node_emb2')
                  or k == 'node_embeddings' or k.endswith('.node_embeddings')
                  or k == 'client_emb' or k.endswith('.client_emb')
                  or k == 'node_query' or k.endswith('.node_query')
                  or k == 'moe_gate' or k.endswith('.moe_gate')):
                node_vec.append(k)               # depend on N along one axis
                # C3: 'moe_gate' (per-client expert-mixing weights) is PERSONAL --
                # kept per-client so each client's routing stays its own; the K
                # expert encoders are node_indep and federate normally.
                # C1' memory bank: 'node_query' (N, query_dim) is per-sensor ->
                # PERSONAL (kept per-client, like node_embeddings). The shared bank
                # 'mem_bank' (K, node_dim) and 'query_proj' are node-INDEPENDENT ->
                # they fall through to node_indep below and federate normally.
                # C1: 'client_emb' (per-client FiLM code) is PERSONAL -- routed
                # here so it is kept per-client (never broadcast/averaged), else
                # FedAvg would wash out the personalization. film_gen (the shared
                # generator) stays node_indep and federates normally.
                # AGCRN backbone: 'node_embeddings' (N, embed_dim) is the sole
                # node-dependent param -- kept per-client (never broadcast), like
                # ASTGCN's node_emb1/2. Run with --disable_node_vector_recon in
                # Phase 1 (boundary off); Phase 2 wires cross-client recon here.
            elif (getattr(self, 'revin_affine_local', False)
                  and (k.endswith('revin_gamma') or k.endswith('revin_beta'))):
                # Ablation arm B: keep C-RevIN's affine per-client instead of
                # federating it. node_vec is the "personal" bucket -- kept local,
                # never broadcast, never averaged. Default off: without the flag
                # these two keys fall through to node_indep and federate, which
                # is the behaviour the paper reports.
                node_vec.append(k)
            else:
                node_indep.append(k)
        return node_indep, node_vec, node_mat

    def _compute_perf_weights(self, client_losses, active):
        """Performance weights (softmax-temperature) over active clients.

        Args:
            client_losses (list[float]): Per-client train losses.
            active (list[int]): Indices of clients that trained this round.

        Returns:
            np.ndarray: Length-num_clients array; zero for inactive clients,
            normalised to sum to 1 over the active ones.
        """
        w = np.zeros(len(client_losses))
        perf = np.array([client_losses[i] for i in active], dtype=float)
        temperature = 2.0
        pw = np.exp(-(perf - perf.min()) / temperature)
        pw = pw / pw.sum()
        max_ratio = 5.0
        min_allowed = pw.max() / max_ratio
        pw = np.maximum(pw, min_allowed)
        pw = pw / pw.sum()
        for idx, i in enumerate(active):
            w[i] = pw[idx]
        return w

    def _component_specific_aggregate(self, keys, client_weights,
                                      perf_weights, data_weights, active):
        """Aggregate node-independent keys with Paper 1's component-specific rule.

        Spatial-group params (W1, W2, W3, adaptive_theta, alpha_blend) use
        performance weights; everything else uses data-proportional weights.

        Args:
            keys (list[str]): Node-independent keys to aggregate.
            client_weights (list[dict]): Per-client state_dicts.
            perf_weights (np.ndarray): Performance weights (len num_clients).
            data_weights (np.ndarray): Data-proportional weights (len num_clients).
            active (list[int]): Active client indices.

        Returns:
            dict[str, torch.Tensor]: Aggregated node-independent tensors.
        """
        spatial_params = ['W1', 'W2', 'W3', 'adaptive_theta', 'alpha_blend']
        out = {}
        for key in keys:
            is_spatial = any(sp in key for sp in spatial_params)
            w = perf_weights if is_spatial else data_weights
            acc = None
            for i in active:
                term = w[i] * client_weights[i][key].float()
                acc = term if acc is None else acc + term
            out[key] = acc
        return out

    def _aggregate_node_vector(self, key, client_weights, global_shape):
        """Reconstruct a node-dependent vector parameter at global scale.

        Each sensor's slice is copied from its owning client (sensors are
        disjoint, so exactly one client contributes each slice).

        Args:
            key (str): Parameter key (U1, U2, node_emb1 or node_emb2).
            client_weights (list[dict]): Per-client state_dicts.
            global_shape (torch.Size): Target shape in the global model.

        Returns:
            torch.Tensor: The reconstructed global parameter.
        """
        out = torch.zeros(global_shape, device=self.device)
        if key.endswith('U1'):                    # (N,)
            for s, (c, lp) in self._sensor_map.items():
                out[s] = client_weights[c][key][lp]
        elif key.endswith('U2'):                  # (F, N) -> N on axis 1
            for s, (c, lp) in self._sensor_map.items():
                out[:, s] = client_weights[c][key][:, lp]
        else:                                     # node_emb1 / node_emb2: (N, emb)
            for s, (c, lp) in self._sensor_map.items():
                out[s, :] = client_weights[c][key][lp, :]
        return out

    def _aggregate_node_matrix(self, key, client_weights, global_shape,
                               boundary_fill=None, sbac_estimates=None,
                               halo_sA=None, halo_sB=None, agf_gate=1.0,
                               disable_agf=False, fuse_on=False):
        """Reconstruct a node-dependent matrix parameter (bs or Vs) at global scale.

        Same-client (diagonal) blocks are copied directly from the owning client.
        Cross-client (off-diagonal) entries that correspond to a real edge in the
        global adjacency are filled by the boundary-aware mechanism (submechanism
        a): the average of client A's spatial-attention magnitudes from sensor i
        toward A's boundary-to-B sensors, plus client B's magnitudes from B's
        boundary-to-A sensors toward sensor j. Cross-client pairs with no edge
        remain zero (the original adjacency is zero there). Direct cross edges are
        0 hops apart, so the 1/(1+k) boundary-distance weight is 1.

        Args:
            key (str): 'SAt.bs' (1,N,N) or 'SAt.Vs' (N,N) suffixed key.
            client_weights (list[dict]): Per-client state_dicts.
            global_shape (torch.Size): Target shape in the global model.

        Returns:
            torch.Tensor: The reconstructed global parameter.
        """
        is_bs = key.endswith('bs')
        # Ablation switches (audit Item 5); default False -> original behaviour.
        disable_block_diagonal = getattr(self, 'disable_block_diagonal', False)
        # boundary_fill override: None -> use the instance ablation flag (default
        # path, unchanged); explicit True/False -> caller forces it (baselines
        # pass False to get plain block-diagonal recon with no halo).
        if boundary_fill is None:
            disable_boundary_fill = getattr(self, 'disable_boundary_fill', False)
        else:
            disable_boundary_fill = not boundary_fill

        if disable_block_diagonal:
            # Sub-mechanism OFF: do not reconstruct per-client diagonal blocks;
            # keep the previous global reference value for bs/Vs instead.
            G = self._global_ref_state[key].float().to(self.device).clone()
        else:
            G = torch.zeros(global_shape, device=self.device)

            # --- Diagonal blocks: copy each client's OWNED (N_k, N_k) block in
            # place. Under HALO the client matrix is (N_k+H_k) square, so the
            # owned sub-block is sliced out via explicit owned positions (no
            # assumption beyond the owned-first construction we control). With
            # HALO off this is a whole-matrix identity slice -> bit-identical.
            for cid, idx in self.client_sensor_indices.items():
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                block = client_weights[cid][key].float()
                if is_bs:
                    block = block[0]
                if getattr(self, '_halo_enabled', False):
                    op = self._owned_local_pos[cid]
                    block = block[op][:, op]
                rows = idx_t.unsqueeze(1)
                cols = idx_t.unsqueeze(0)
                if is_bs:
                    G[0][rows, cols] = block
                else:
                    G[rows, cols] = block

        if disable_boundary_fill:
            # Sub-mechanism OFF: leave cross-client off-diagonal entries as-is
            # (zero in the default block-diagonal G) -- no boundary halo estimate.
            return G

        # --- Cross-client entries: boundary-aware estimate for real edges only.
        for eidx, (i, j, A, B) in enumerate(self.cross_client_edges):
            li = self._local_index[A][i]
            lj = self._local_index[B][j]
            bA = self._boundary_to_client[A].get(B)   # A's boundary-to-B locals
            bB = self._boundary_to_client[B].get(A)   # B's boundary-to-A locals
            pA = client_weights[A][key].float()
            pB = client_weights[B][key].float()

            if is_bs:
                rowA = pA[0][li]
                colB = pB[0][:, lj]
            else:
                rowA = pA[li]
                colB = pB[:, lj]

            term1 = rowA[bA].mean() if (bA is not None and bA.numel() > 0) else 0.0
            term2 = colB[bB].mean() if (bB is not None and bB.numel() > 0) else 0.0
            # Average the two terms rather than summing.
            # term1 contributes A's view; term2 contributes B's view.
            # Each is already a mean over boundary sensors, so averaging keeps the
            # result in the same magnitude range as typical bs/Vs entries.
            if (bA is not None and bA.numel() > 0) and (bB is not None and bB.numel() > 0):
                val = (term1 + term2) / 2.0
            elif (bA is not None and bA.numel() > 0):
                val = term1
            elif (bB is not None and bB.numel() > 0):
                val = term2
            else:
                val = 0.0

            # C3 AGF: fuse the available estimates for this cross edge. `val`
            # (heuristic) is estimate s1 and is always present. s4=SBAC,
            # s2/s3=halo views (A/B) are appended when available. When no
            # mechanism is active (fuse_on False) the heuristic passes through
            # unchanged -> all-disabled path bit-identical to the frozen recon.
            if fuse_on:
                heur = val                       # keep s1 for the wiring diagnostic
                avail = [val]
                if sbac_estimates is not None:
                    avail.append(sbac_estimates[eidx])
                if halo_sA is not None and bool(torch.isfinite(halo_sA[eidx])):
                    avail.append(halo_sA[eidx])
                if halo_sB is not None and bool(torch.isfinite(halo_sB[eidx])):
                    avail.append(halo_sB[eidx])
                val = self._agf.fuse_scalar(avail, agf_gate, disable_agf)

                # --diag_edges N: record the per-estimate breakdown for the first
                # N cut edges of ONE key, so we can see whether SBAC/HALO actually
                # contribute anything distinct from the heuristic or are inert.
                nd = getattr(self, 'diag_edges', 0)
                if nd and eidx < nd and key == getattr(self, '_diag_key', None):
                    g = lambda t: (None if t is None else float(t[eidx]))
                    self._diag_rows.append({
                        'i': int(i), 'j': int(j), 'A': int(A), 'B': int(B),
                        's1_heur': float(heur),
                        's4_sbac': g(sbac_estimates),
                        's2_haloA': g(halo_sA), 's3_haloB': g(halo_sB),
                        'fused': float(val), 'gate': float(agf_gate),
                    })

            if is_bs:
                G[0, i, j] = val
            else:
                G[i, j] = val

        return G

    def aggregate_boundary_aware(self, client_models, client_weights, client_losses):
        """
        Boundary-Aware Federated Aggregation for Disjoint Subgraph Traffic Forecasting.

        Handles three parameter categories:
        1. Node-independent parameters: aggregated using component-specific
           strategy from Paper 1 (performance-weighted for spatial group keys,
           data-proportional for others).
        2. Node-dependent vector parameters (U1, U2, node_emb1, node_emb2):
           sensor-level aggregation where each sensor's parameters come only from
           its owning client.
        3. Node-dependent matrix parameters (bs, Vs):
           block-diagonal aggregation where same-client blocks come from client
           contributions; cross-client off-diagonal entries that correspond to a
           real global edge are computed via the boundary-aware mechanism.

        Args:
            client_models (list[torch.nn.Module]): Per-client models (unused for
                the math, accepted for interface symmetry / future use).
            client_weights (list[dict]): Per-client state_dicts after local update.
            client_losses (list[float]): Per-client train losses (perf weights).

        Returns:
            dict[str, torch.Tensor]: Aggregated parameters keyed by the GLOBAL
            model's state_dict keys, ready for build_global_model_for_evaluation.
        """
        keys = list(self._global_ref_state.keys())
        node_indep, node_vec, node_mat = self._categorize_keys(keys)

        # Weights over clients. Clients with zero training samples are dropped
        # from the node-independent weighting (reminder #7); their node-dependent
        # slices are still copied (those parameters are simply unchanged).
        sizes = np.array(self.client_data_sizes, dtype=float)
        active = [i for i in range(len(client_weights)) if sizes[i] > 0]
        if len(active) == 0:
            active = list(range(len(client_weights)))
            sizes = np.ones_like(sizes)

        data_weights = np.zeros(len(client_weights))
        tot = sizes[active].sum()
        for i in active:
            data_weights[i] = sizes[i] / tot if tot > 0 else 1.0 / len(active)

        if self.aggregation == 'attention':
            perf_weights = self._compute_perf_weights(client_losses, active)
        else:
            perf_weights = data_weights

        aggregated = {}
        # 1) node-independent (component-specific)
        aggregated.update(self._component_specific_aggregate(
            node_indep, client_weights, perf_weights, data_weights, active))
        # 2) node-dependent vectors (per-sensor copy)
        disable_node_vector_recon = getattr(self, 'disable_node_vector_recon', False)
        for key in node_vec:
            if disable_node_vector_recon:
                # Sub-mechanism OFF (audit Item 5): skip per-sensor reconstruction
                # of U1/U2/node_emb*; keep the previous global reference value.
                aggregated[key] = self._global_ref_state[key].float().to(self.device).clone()
            else:
                aggregated[key] = self._aggregate_node_vector(
                    key, client_weights, self._global_ref_state[key].shape)
        # 2b) C1 SBAC: fit on observed intra-client entries (embeddings just
        #     reconstructed above), predict cross-client edges. Empty dict when
        #     disabled -> node-matrix recon falls back to the frozen heuristic.
        sbac_cross = {}
        if not self.disable_sbac:
            sbac_cross = self._sbac_estimate_cross(node_mat, client_weights, aggregated)

        # 2c) C2 HALO: extract clients' locally-learned halo cross-edge estimates
        #     (stashed on self._halo_cross as (sA, sB) per key, NaN where absent).
        halo_on = getattr(self, '_halo_enabled', False)
        self._halo_cross = {}
        if halo_on:
            self._halo_estimate_cross(node_mat, client_weights)

        # 2d) C3 AGF: per-round progressive gate lambda_t * rho_t. Fusion runs
        #     whenever any boundary mechanism is active; when SBAC + HALO + AGF
        #     are all disabled the fill stays the frozen heuristic (bit-identical).
        disable_agf = getattr(self, 'disable_agf', False)
        fuse_on = (not self.disable_sbac) or halo_on or (not disable_agf)
        agf_gate = 1.0
        if fuse_on:
            agf_gate, lam, rho = self._agf.gate(
                getattr(self, '_round_idx', 0), getattr(self, '_consensus_drift', 0.0))
            drift = float(getattr(self, '_consensus_drift', 0.0))
            # Always recorded (round_history -> artifact); printed only if verbose.
            self._agf_last = {'lambda': float(lam), 'rho': float(rho),
                              'gate': float(agf_gate), 'drift': drift}
            if not disable_agf and getattr(self, 'verbose', False):
                print(f"[AGF r{getattr(self, '_round_idx', 0)}] lambda={lam:.3f} "
                      f"rho={rho:.3f} gate=lambda*rho={agf_gate:.3f} drift={drift:.4g}")
        # Boundary-feedback gate: the fused global cross entry already equals
        # fb_gate * fused_ungated (agf_gate when AGF on; plain mean when AGF off,
        # for which fb_gate == 1). Used by _apply_boundary_feedback to blend the
        # fused value back into clients: new = fused + (1 - fb_gate) * local.
        self._fb_gate = 1.0 if disable_agf else agf_gate

        # Wiring diagnostic (--diag_edges N): capture one key's cut-edge breakdown.
        if getattr(self, 'diag_edges', 0):
            self._diag_rows = []
            self._diag_key = node_mat[0] if node_mat else None

        # 3) node-dependent matrices (block-diagonal + agreement-gated fusion)
        for key in node_mat:
            sA, sB = self._halo_cross.get(key, (None, None))
            aggregated[key] = self._aggregate_node_matrix(
                key, client_weights, self._global_ref_state[key].shape,
                sbac_estimates=sbac_cross.get(key),
                halo_sA=sA, halo_sB=sB, agf_gate=agf_gate,
                disable_agf=disable_agf, fuse_on=fuse_on)

        if getattr(self, 'diag_edges', 0):
            self._print_wiring_diag()

        return aggregated

    def _print_wiring_diag(self):
        """Print the per-estimate breakdown for a few cut edges (--diag_edges N).

        Answers the question the ablation raises: are SBAC / HALO producing
        estimates that actually DIFFER from the heuristic, or are they wired but
        inert? Also reports how much each estimate moves the fused value and how
        much of it survives the AGF gate.
        """
        rows = getattr(self, '_diag_rows', [])
        if not rows:
            return
        r0 = self._round_idx
        key = getattr(self, '_diag_key', '?')
        print(f"\n[WIRING r{r0}] key={key}  gate={rows[0]['gate']:.4f}")
        print(f"  {'edge':>11} {'s1_heur':>10} {'s4_sbac':>10} {'s2_haloA':>10} "
              f"{'s3_haloB':>10} {'fused':>10} {'|sbac-s1|':>10}")
        fmt = lambda v: '     --   ' if v is None else f'{v:10.5f}'
        d_sbac, d_halo, spread = [], [], []
        for r in rows:
            ds = None if r['s4_sbac'] is None else abs(r['s4_sbac'] - r['s1_heur'])
            if ds is not None:
                d_sbac.append(ds)
            for h in (r['s2_haloA'], r['s3_haloB']):
                if h is not None:
                    d_halo.append(abs(h - r['s1_heur']))
            vals = [v for v in (r['s1_heur'], r['s4_sbac'], r['s2_haloA'], r['s3_haloB'])
                    if v is not None]
            spread.append(max(vals) - min(vals))
            print(f"  {r['i']:>4}->{r['j']:<5} {fmt(r['s1_heur'])} {fmt(r['s4_sbac'])} "
                  f"{fmt(r['s2_haloA'])} {fmt(r['s3_haloB'])} {fmt(r['fused'])} "
                  f"{'    --   ' if ds is None else f'{ds:10.5f}'}")
        import statistics as _st
        m = lambda a: (_st.mean(a) if a else float('nan'))
        print(f"  mean |SBAC - heuristic| = {m(d_sbac):.6f}   "
              f"mean |HALO - heuristic| = {m(d_halo):.6f}   "
              f"mean estimate spread = {m(spread):.6f}")
        print("  (SBAC diff ~0 => SBAC is wired but contributes nothing new)\n",
              flush=True)

    def _halo_estimate_cross(self, node_mat, client_weights):
        """Extract clients' locally-learned halo cross-edge bs/Vs estimates (C2).

        For cross edge (i in A, j in B):
          sA = A's entry at (owned_i, halo_j)   -- A's halo-node view of j,
          sB = B's entry at (halo_i, owned_j)   -- B's halo-node view of i.
        Both (sA, sB) are stashed per key on ``self._halo_cross`` for the C3 AGF
        fusion (aligned to ``self.cross_client_edges`` order). Missing views are
        NaN so the fuser can treat them as unavailable per edge.
        """
        self._halo_cross = {}
        E = self.cross_client_edges
        m = len(E)
        nan = float('nan')
        for key in node_mat:
            is_bs = key.endswith('bs')
            sA = torch.full((m,), nan, device=self.device)
            sB = torch.full((m,), nan, device=self.device)
            for eidx, (i, j, A, B) in enumerate(E):
                pA = client_weights[A][key].float()
                pB = client_weights[B][key].float()
                if is_bs:
                    pA, pB = pA[0], pB[0]
                li = self._local_index[A][i]
                lj = self._local_index[B][j]
                hjA = self._halo_pos[A].get(j)   # j's halo position inside A
                hiB = self._halo_pos[B].get(i)   # i's halo position inside B
                if hjA is not None:
                    sA[eidx] = pA[li, hjA]
                if hiB is not None:
                    sB[eidx] = pB[hiB, lj]
            self._halo_cross[key] = (sA, sB)

    @staticmethod
    def _global_rel_drift(prev, curr, keys):
        """GLOBAL relative-L2 drift of a param set between two states.

        drift = ||concat(curr - prev)||_2 / (||concat(prev)||_2 + 1e-8), a single
        flattened norm ratio (NOT a per-parameter mean, which explodes on
        near-zero-norm params). Clamped to 10 for stability.
        """
        diff_sq, old_sq = 0.0, 0.0
        for k in keys:
            old = prev[k].float().reshape(-1)
            new = curr[k].float().reshape(-1)
            diff_sq += float(((new - old) ** 2).sum())
            old_sq += float((old ** 2).sum())
        drift = math.sqrt(diff_sq) / (math.sqrt(old_sq) + 1e-8)
        return min(drift, 10.0)

    def _sbac_holdout_mean(self):
        """Mean SBAC held-out Huber across heads this round (None if no fit)."""
        d = getattr(self, '_sbac_last_diag', None)
        if not d:
            return None
        vals = [v['holdout_loss'] for v in d.values()
                if v.get('holdout_loss') == v.get('holdout_loss')]   # drop NaN
        return float(sum(vals) / len(vals)) if vals else None

    def _apply_boundary_feedback(self, node_mat):
        """Write the previous round's AGF-fused cross values into client halo slots.

        For every directed cross edge (i in A, j in B), the fused global entry
        ``G[i,j]`` (from self._last_aggregated) is blended into BOTH halo-bearing
        positions that represent that directed edge:
          * client A's (owned_i, halo_j)   -- A's halo view of j,
          * client B's (halo_i, owned_j)   -- B's halo view of i,
        using ``new = fused + (1 - fb_gate) * local`` (equivalently
        ``fb_gate * fused_ungated + (1 - fb_gate) * local``). At fb_gate == 0
        (early rounds) no feedback occurs -- entries stay locally learned. This
        is what makes SBAC/AGF affect LOCAL metrics, not just the global model.
        """
        gate = float(getattr(self, '_fb_gate', 0.0))
        if gate <= 1e-12:
            self._feedback_last = 0
            if getattr(self, 'verbose', False):
                print(f"[FEEDBACK r{getattr(self, '_round_idx', 0)}] gate=0 -> "
                      f"0 entries written (boundary values left as locally learned)")
            return
        agg = self._last_aggregated
        bases = [self._base(cm) for cm in self.client_models]
        sds = [b.state_dict() for b in bases]
        written = 0
        with torch.no_grad():
            for key in node_mat:
                if key not in agg:
                    continue
                is_bs = key.endswith('bs')
                Gv = agg[key][0] if is_bs else agg[key]
                for (i, j, A, B) in self.cross_client_edges:
                    fused = Gv[i, j]
                    hjA = self._halo_pos[A].get(j)
                    if hjA is not None:
                        li = self._local_index[A][i]
                        M = sds[A][key]
                        Mv = M[0] if is_bs else M
                        Mv[li, hjA] = fused + (1.0 - gate) * Mv[li, hjA]
                        written += 1
                    hiB = self._halo_pos[B].get(i)
                    if hiB is not None:
                        lj = self._local_index[B][j]
                        M = sds[B][key]
                        Mv = M[0] if is_bs else M
                        Mv[hiB, lj] = fused + (1.0 - gate) * Mv[hiB, lj]
                        written += 1
            for b, sd in zip(bases, sds):
                b.load_state_dict(sd)
        self._feedback_last = written
        if getattr(self, 'verbose', False):
            print(f"[FEEDBACK r{getattr(self, '_round_idx', 0)}] wrote {written} "
                  f"boundary entries into client bs/Vs halo slots (gate={gate:.3f})")

    def _sbac_estimate_cross(self, node_mat, client_weights, aggregated):
        """Fit SBAC (C1) and return per-key cross-edge estimates.

        Returns:
            dict: key -> 1-D tensor of estimates aligned to
            ``self.cross_client_edges`` order. Returns ``{}`` (heuristic
            fallback) when node embeddings are absent (use_adaptive False),
            there are no observed pairs, or there are no cross edges.
        """
        e1_key = next((k for k in aggregated if k.endswith('node_emb1')), None)
        e2_key = next((k for k in aggregated if k.endswith('node_emb2')), None)
        if e1_key is None or e2_key is None:
            return {}
        if not self._sbac_pair_groups or self._sbac_gi.numel() == 0:
            return {}
        if len(self.cross_client_edges) == 0:
            return {}
        E1, E2 = aggregated[e1_key], aggregated[e2_key]

        # Lazy-build once; heads + optimiser persist (warm start across rounds).
        if self._sbac is None:
            self._sbac = SBACompleter(
                node_matrix_keys=node_mat, emb_dim=E1.shape[1], device=self.device,
                hidden=self.sbac_hidden, lr=self.sbac_lr, steps=self.sbac_steps,
                max_pairs=self.sbac_max_pairs)
            self._sbac.set_adjacency(self.adj_mx)

        # Observed targets per key, gathered in the fixed gi/gj order.
        observed = {}
        for key in node_mat:
            is_bs = key.endswith('bs')
            parts = []
            for (cid, li, lj) in self._sbac_pair_groups:
                w = client_weights[cid][key].float()
                if is_bs:
                    w = w[0]
                parts.append(w[li, lj])
            observed[key] = (self._sbac_gi, self._sbac_gj, torch.cat(parts))

        diag = self._sbac.fit_round(observed, E1, E2)
        self._log_sbac_diag(diag)

        ci = torch.as_tensor([e[0] for e in self.cross_client_edges],
                             dtype=torch.long, device=self.device)
        cj = torch.as_tensor([e[1] for e in self.cross_client_edges],
                             dtype=torch.long, device=self.device)
        out = {}
        for key in node_mat:
            out[key] = self._sbac.predict(key, ci, cj, E1, E2)
        return out

    def _log_sbac_diag(self, diag):
        """Record per-round SBAC completion diagnostics (paper figure source).

        Always stored on self (and folded into round_history -> results
        artifact); only echoed to stdout under --verbose so the training log
        stays one line per round.
        """
        if not diag:
            return
        self._sbac_last_diag = diag
        if not getattr(self, 'verbose', False):
            return
        parts = []
        for k in sorted(diag):
            d = diag[k]
            short = '.'.join(k.split('.')[-3:])
            parts.append(f"{short} tr={d['train_loss']:.4g} ho={d['holdout_loss']:.4g}")
        print(f"[SBAC r{self._round_idx}] " + " | ".join(parts) + " (fit/holdout Huber)")

    # ================================================================== #
    # Paper 2: aggregation-mode dispatch + baselines (audit Item 4)       #
    # ================================================================== #
    @staticmethod
    def _is_norm_key(k):
        """Normalisation-layer parameters (BatchNorm/LayerNorm) -- FedBN target."""
        return ('.norms.' in k) or ('.ln.' in k) or ('.bn.' in k) or k.endswith('.bn')

    @staticmethod
    def _is_head_key(k):
        """Readout/prediction-head parameters -- FedRep keeps these personal.

        Covers both readouts: the last-frame MLP (prediction_head.*) and the
        multi-step attention decoder (ms_decoder.* plus the top-level
        horizon_decay), so --aggregation_mode fedrep withholds whichever head is
        active rather than silently federating the decoder.
        """
        return (k.startswith('prediction_head.') or ('.prediction_head.' in k)
                or k.startswith('ms_decoder.') or ('.ms_decoder.' in k)
                or k == 'horizon_decay' or k.endswith('.horizon_decay'))

    def _broadcast_keys_for(self, node_indep):
        """Node-independent keys to broadcast each round, by aggregation mode.

        Default ('boundary_aware'/'fedavg') broadcasts ALL node-independent keys
        -- identical to the original. 'fedbn' withholds normalisation params and
        'fedrep' withholds head params so each client keeps its own (personal).
        """
        mode = getattr(self, 'aggregation_mode', 'boundary_aware')
        if mode == 'none':
            # Local-only lower bound: nothing is broadcast, so no client ever
            # receives another client's parameters. The server still forms an
            # aggregate for the global evaluation model, but it is never sent
            # back, which is what makes this an isolation control rather than
            # a federation.
            return []
        if mode == 'fedbn':
            return [k for k in node_indep if not self._is_norm_key(k)]
        if mode == 'fedrep':
            return [k for k in node_indep if not self._is_head_key(k)]
        return list(node_indep)

    def _aggregate_strategy(self, client_models, client_weights, client_losses):
        """Aggregation dispatcher. Default path is bit-identical to the original.

        'boundary_aware' (default) -> the proposed model's aggregation, untouched.
        'fedavg'/'fedbn'/'fedrep'  -> aggregation-strategy baselines on the SAME
        ASTGCN backbone (plain data-weighted FedAvg over shared params; the
        broadcast set differs -- see _broadcast_keys_for).
        """
        mode = getattr(self, 'aggregation_mode', 'boundary_aware')
        if mode == 'boundary_aware':
            return self.aggregate_boundary_aware(
                client_models, client_weights, client_losses)
        if mode in ('fedavg', 'fedbn', 'fedrep', 'none'):
            # 'none' still averages, so the global evaluation model is defined,
            # but _broadcast_keys_for() returns [] and the result is never sent
            # to any client. Local metrics therefore score isolated models.
            return self._aggregate_baseline(client_weights)
        raise ValueError(f"unknown aggregation_mode: {mode}")

    def _stid_cluster_broadcast(self, client_weights, broadcast_keys):
        """C2: build a per-client similarity-weighted aggregate of the shared params.

        Each client A receives ``agg_A[k] = sum_B W[A,B] * theta_B[k]`` for the
        broadcast (node-independent) keys, where

            W[A,B] = softmax_B( log n_B + cos(theta_A, theta_B) / tau ).

        The data-size term keeps large clients weighted as in FedAvg; the cosine
        term up-weights clients whose post-training shared params point the same
        way (a data-driven soft clustering). As tau -> inf the cosine term
        vanishes and W[A,B] -> n_B / sum n, i.e. exactly the data-weighted FedAvg
        that the standard broadcast uses -- so C2 can only *depart* from FedAvg,
        never silently corrupt it, and at round 0 (all clients identical after the
        broadcast) every cosine is 1 so it starts at FedAvg regardless of tau.

        Returns ``{cid: {k: tensor}}`` for every client, or ``None`` if there are
        fewer than two active clients (nothing to cluster).
        """
        sizes = np.array(self.client_data_sizes, dtype=float)
        active = [i for i in range(len(client_weights)) if sizes[i] > 0]
        if len(active) < 2:
            return None

        dev = self.device
        # Flatten each active client's broadcast params into one vector (shared
        # shapes across clients, so directly comparable).
        vecs = {}
        for i in active:
            parts = [client_weights[i][k].reshape(-1).float() for k in broadcast_keys]
            vecs[i] = torch.cat(parts).to(dev)
        M = torch.stack([vecs[i] for i in active], dim=0)          # (A, D)
        Mn = torch.nn.functional.normalize(M, dim=1)
        sim = Mn @ Mn.t()                                          # (A, A) cosine in [-1,1]

        log_n = torch.tensor([np.log(max(sizes[i], 1.0)) for i in active],
                             dtype=torch.float32, device=dev)      # (A,)
        tau = max(self.stid_cluster_tau, 1e-6)
        logits = sim / tau + log_n.unsqueeze(0)                    # broadcast over rows
        W = torch.softmax(logits, dim=1)                           # (A, A), rows sum to 1

        out = {}
        for ai, a in enumerate(active):
            wa = W[ai]                                             # (A,)
            agg = {}
            for k in broadcast_keys:
                stack = torch.stack([client_weights[b][k].float().to(dev) for b in active], dim=0)
                shp = (-1,) + (1,) * (stack.dim() - 1)
                agg[k] = (wa.view(shp) * stack).sum(dim=0)
            out[a] = agg
        # Inactive clients (no samples) fall back to plain consensus at broadcast.
        return out

    def _aggregate_baseline(self, client_weights):
        """Plain FedAvg aggregation on the disjoint-subgraph backbone.

        Node-independent params: data-weighted average (no perf weighting, no
        component-specific split). Node-dependent params: per-sensor / plain
        block-diagonal reconstruction with NO boundary halo (the boundary-aware
        fill is the proposed model's contribution, excluded from baselines).
        Shared by fedavg/fedbn/fedrep; the FedBN/FedRep personalisation is
        realised by withholding keys from the broadcast (see _broadcast_keys_for),
        not by changing the values used to build the global evaluation model.
        """
        keys = list(self._global_ref_state.keys())
        node_indep, node_vec, node_mat = self._categorize_keys(keys)

        sizes = np.array(self.client_data_sizes, dtype=float)
        active = [i for i in range(len(client_weights)) if sizes[i] > 0]
        if len(active) == 0:
            active = list(range(len(client_weights)))
            sizes = np.ones_like(sizes)
        data_weights = np.zeros(len(client_weights))
        tot = sizes[active].sum()
        for i in active:
            data_weights[i] = sizes[i] / tot if tot > 0 else 1.0 / len(active)

        aggregated = {}
        # node-independent: plain data-weighted FedAvg (perf==data -> no perf bias)
        aggregated.update(self._component_specific_aggregate(
            node_indep, client_weights, data_weights, data_weights, active))
        # node-dependent vectors: per-sensor copy (only valid recon for disjoint)
        for key in node_vec:
            aggregated[key] = self._aggregate_node_vector(
                key, client_weights, self._global_ref_state[key].shape)
        # node-dependent matrices: block-diagonal only, NO boundary fill
        for key in node_mat:
            aggregated[key] = self._aggregate_node_matrix(
                key, client_weights, self._global_ref_state[key].shape,
                boundary_fill=False)
        return aggregated

    def build_global_model_for_evaluation(self, aggregated_params):
        """Build a full-graph ASTGCN and load the aggregated parameters into it.

        Parameters present with matching shape are copied; anything missing or
        shape-mismatched keeps the model's Xavier-initialised value (should not
        occur if aggregation is correct).

        Args:
            aggregated_params (dict): Output of aggregate_boundary_aware.

        Returns:
            torch.nn.Module: The global evaluation model.
        """
        # The full-graph model architecture is fixed across rounds, so build it
        # once (Xavier init + scaled-Laplacian eigendecomposition + Cheb polys)
        # and reuse it -- only the aggregated weights change each round.
        if getattr(self, '_eval_model', None) is None:
            self._eval_model = self.create_model()
        model = self._eval_model
        ref = model.state_dict()
        new_state = {}
        copied, skipped = 0, 0
        for k, v in ref.items():
            if k in aggregated_params and tuple(aggregated_params[k].shape) == tuple(v.shape):
                new_state[k] = aggregated_params[k].to(v.device).type(v.dtype)
                copied += 1
            else:
                new_state[k] = v
                skipped += 1
        model.load_state_dict(new_state)
        return model

    def evaluate(self, model):
        """Evaluate model on (global) validation set"""
        model.eval()
        predictions = []
        labels = []

        with torch.no_grad():
            for batch_idx, (inputs, target) in enumerate(self.val_loader):
                inputs = inputs.to(self.device)
                target = target.to(self.device)

                output = model(inputs)
                predictions.append(output.cpu().numpy())
                labels.append(target.cpu().numpy())

        predictions = np.concatenate(predictions, axis=0)
        labels = np.concatenate(labels, axis=0)

        mae = np.mean(np.abs(predictions - labels))
        rmse = np.sqrt(np.mean((predictions - labels) ** 2))

        mask = labels > 10.0
        if mask.sum() > 0:
            mape = np.mean(np.abs((predictions[mask] - labels[mask]) / labels[mask])) * 100
        else:
            mape = 0.0

        return mae, rmse, mape

    @staticmethod
    def _horizon_metrics(predictions, labels, mask_thresh=10.0):
        """Overall + per-horizon MAE/RMSE/MAPE.

        Args:
            predictions, labels (np.ndarray): shape (B, N, T).
            mask_thresh (float): MAPE ignores ground-truth values <= this.

        Returns:
            dict: {'avg': [mae, rmse, mape],
                   'per_horizon': [[mae, rmse, mape], ... length T]}.
        """
        def _m(p, l):
            mae = float(np.mean(np.abs(p - l)))
            rmse = float(np.sqrt(np.mean((p - l) ** 2)))
            mask = l > mask_thresh
            mape = (float(np.mean(np.abs((p[mask] - l[mask]) / l[mask])) * 100)
                    if mask.sum() > 0 else 0.0)
            return [mae, rmse, mape]
        T = predictions.shape[-1]
        return {'avg': _m(predictions, labels),
                'per_horizon': [_m(predictions[..., t], labels[..., t]) for t in range(T)]}

    def test(self, model):
        """Test on the (global) test set; report overall + per-horizon metrics.

        Returns the averaged (mae, rmse, mape) for interface compatibility, and
        stores the full per-horizon breakdown on ``self.last_test_horizon``.
        """
        model.eval()
        predictions = []
        labels = []

        with torch.no_grad():
            for batch_idx, (inputs, target) in enumerate(self.test_loader):
                inputs = inputs.to(self.device)
                target = target.to(self.device)

                output = model(inputs)
                predictions.append(output.cpu().numpy())
                labels.append(target.cpu().numpy())

        predictions = np.concatenate(predictions, axis=0)
        labels = np.concatenate(labels, axis=0)

        hm = self._horizon_metrics(predictions, labels)
        self.last_test_horizon = hm

        # Stash global predictions for the prediction artifact. Global eval has no
        # per-client ownership, so client_of_node is -1 and sensor ids are the
        # natural global ordering.
        N = predictions.shape[1]
        self.last_test_pred = {
            'y_true': labels,
            'y_pred': predictions,
            'client_of_node': np.full(N, -1, dtype=np.int64),
            'sensor_ids': np.arange(N, dtype=np.int64),
        }

        # Per-horizon table: one row per future step, plus the average.
        print("\nPer-horizon test metrics (step = points_per_hour/12 -> 5 min each):")
        print(f"  {'horizon':>7} | {'MAE':>9} {'RMSE':>9} {'MAPE%':>8}")
        for t, (mae, rmse, mape) in enumerate(hm['per_horizon']):
            print(f"  {t + 1:>7} | {mae:>9.4f} {rmse:>9.4f} {mape:>8.2f}")
        a_mae, a_rmse, a_mape = hm['avg']
        print(f"  {'avg':>7} | {a_mae:>9.4f} {a_rmse:>9.4f} {a_mape:>8.2f}")

        return a_mae, a_rmse, a_mape

    def evaluate_clients(self, loader_key, collect_predictions=False):
        """Evaluate each client model on its own local split (geographic mode).

        Args:
            loader_key (str): 'val' or 'test'.
            collect_predictions (bool): if True, stash the concatenated (over
                clients, original-scale) y_true/y_pred plus the node->client and
                node->global-sensor maps on ``self.last_local_pred`` for the
                prediction artifact. Off by default (per-round val eval).

        Returns:
            dict: mae_mean/std, rmse_mean/std, mape_mean/std, per_client metrics,
            the cross-client-averaged per_horizon, and per_client_horizon keyed
            by client id.
        """
        maes, rmses, mapes = [], [], []
        per_client = {}
        per_client_horizon = []  # each: list[[mae,rmse,mape]] over horizons
        per_client_horizon_map = {}  # cid -> per_horizon list
        pred_blocks, true_blocks, node_client, node_sensor = [], [], [], []
        pm_abs, pm_cnt = 0.0, 0   # pooled masked MAE over all clients' entries
        for cid, cm in enumerate(self.client_models):
            cm.eval()
            # HALO: feed the broadcast halo embeddings and evaluate on owned
            # sensors only (halo machinery is train-time context, never scored).
            halo_emb = self._halo_emb_for(cid) if self._halo_enabled else None
            n_owned = self._client_num_owned[cid] if self._halo_enabled else None
            preds, labs = [], []
            with torch.no_grad():
                for inputs, target in self.client_datasets[cid][loader_key]:
                    inputs = inputs.to(self.device)
                    target = target.to(self.device)
                    out = cm(inputs, None, None, halo_emb)
                    if n_owned is not None and out.shape[1] > n_owned:
                        out = out[:, :n_owned]
                    preds.append(out.cpu().numpy())
                    labs.append(target.cpu().numpy())
            preds = np.concatenate(preds, axis=0)
            labs = np.concatenate(labs, axis=0)

            hm = self._horizon_metrics(preds, labs)  # avg + per_horizon
            mae, rmse, mape = hm['avg']
            _valid = np.abs(labs) > self.eval_mask_thr
            pm_abs += float(np.abs(preds - labs)[_valid].sum())
            pm_cnt += int(_valid.sum())
            per_client[int(cid)] = {'mae': mae, 'rmse': rmse, 'mape': mape}
            per_client_horizon.append(hm['per_horizon'])
            per_client_horizon_map[int(cid)] = hm['per_horizon']
            maes.append(mae); rmses.append(rmse); mapes.append(mape)

            if collect_predictions:
                pred_blocks.append(preds)
                true_blocks.append(labs)
                sensors = self.client_sensor_indices[cid]
                node_client.extend([int(cid)] * len(sensors))
                node_sensor.extend([int(s) for s in sensors])

        # Per-horizon averaged across clients (each client predicts its sensors).
        horizon = []
        if per_client_horizon:
            T = len(per_client_horizon[0])
            for t in range(T):
                horizon.append([
                    float(np.mean([ph[t][0] for ph in per_client_horizon])),
                    float(np.mean([ph[t][1] for ph in per_client_horizon])),
                    float(np.mean([ph[t][2] for ph in per_client_horizon])),
                ])

        if collect_predictions and pred_blocks:
            # Concatenate over the node axis (clients own disjoint sensors). The
            # sample count and horizon length match across clients.
            self.last_local_pred = {
                'y_true': np.concatenate(true_blocks, axis=1),
                'y_pred': np.concatenate(pred_blocks, axis=1),
                'client_of_node': np.asarray(node_client, dtype=np.int64),
                'sensor_ids': np.asarray(node_sensor, dtype=np.int64),
            }

        return {
            'mae_mean': float(np.mean(maes)), 'mae_std': float(np.std(maes)),
            'rmse_mean': float(np.mean(rmses)), 'rmse_std': float(np.std(rmses)),
            'mape_mean': float(np.mean(mapes)), 'mape_std': float(np.std(mapes)),
            'pooled_masked_mae': (pm_abs / pm_cnt) if pm_cnt > 0 else float('nan'),
            'per_client': per_client,
            'per_horizon': horizon,
            'per_client_horizon': per_client_horizon_map,
        }

    def train(self, rounds=100):
        """Dispatch to the statistical (Paper 1) or geographic (Paper 2) loop.

        Args:
            rounds (int): Number of federated rounds.

        Returns:
            tuple: (best_val_mae, test_mae, test_rmse, test_mape) -- the headline
            metrics (global for evaluation_mode in {'global','both'}, local for
            'local').
        """
        if self.is_geographic:
            return self._train_geographic(rounds)
        return self._train_statistical(rounds)

    def _train_statistical(self, rounds=100):
        """Federated training with warmup + cosine LR schedule + personalization
        (Paper 1, preserved verbatim)."""
        global_model = self.create_model()
        global_model = global_model.to(self.device)

        best_val_mae = float('inf')
        best_round = 0

        # Server-side momentum buffer (FedAvgM)
        momentum_buffer = {} if self.server_momentum > 0 else None

        # Learning rate schedule
        initial_lr = self.lr
        min_lr = initial_lr * 0.01

        for round_idx in range(rounds):
            round_start = time.time()
            print(f"\n=== Round {round_idx}/{rounds} ===")

            # LR with warmup + cosine annealing
            if round_idx < self.warmup_rounds:
                current_lr = initial_lr * (round_idx + 1) / self.warmup_rounds
            else:
                progress = (round_idx - self.warmup_rounds) / max(1, rounds - self.warmup_rounds)
                current_lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + math.cos(math.pi * progress))

            # Schedule graph reg weight.
            if self.use_graph_reg:
                if self.graph_reg_schedule == 'constant':
                    self.graph_reg_weight = self.graph_reg_value
                else:  # 'ramp' 0.01 -> 0.2 over training
                    progress = round_idx / max(1, rounds - 1)
                    self.graph_reg_weight = 0.01 + 0.19 * progress

            if round_idx % 10 == 0:
                print(f"  Learning rate: {current_lr:.6f}")

            client_weights = []
            client_losses = []

            global_weights_dict = global_model.state_dict()

            for client_id in range(self.num_clients):
                print(f"Training client {client_id}...", end=" ")

                client_model = copy.deepcopy(global_model)

                weights, train_loss = self.client_update(
                    client_model,
                    self.client_datasets[client_id],
                    global_weights_dict,
                    current_lr
                )

                client_losses.append(train_loss)
                print(f"loss={train_loss:.4f}")

                client_weights.append(weights)

            # Aggregate
            global_weights = self.fedavg_aggregate(client_weights, client_losses)

            # Apply server-side momentum (FedAvgM)
            if self.server_momentum > 0:
                for key in global_weights:
                    delta = global_weights[key] - global_weights_dict[key]
                    if key not in momentum_buffer:
                        momentum_buffer[key] = delta.clone()
                    else:
                        momentum_buffer[key] = self.server_momentum * momentum_buffer[key] + delta
                    global_weights[key] = global_weights_dict[key] + momentum_buffer[key]

            global_model.load_state_dict(global_weights)

            # Post-aggregation personalization
            self.personalize(global_model, current_lr)

            self.track_communication(round_idx)

            # Evaluate global model
            val_mae, val_rmse, val_mape = self.evaluate(global_model)

            round_end = time.time()
            print(f"Round {round_idx} - Time: {round_end - round_start:.2f}s")
            print(f"  Valid MAE: {val_mae:.4f}, RMSE: {val_rmse:.4f}, MAPE: {val_mape:.2f}%")

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_round = round_idx
                torch.save(global_model.state_dict(), self.checkpoint_path)
                print(f"  *** New best MAE: {best_val_mae:.4f} ***")

        print(f"\n=== Training Complete ===")
        print(f"Best validation MAE: {best_val_mae:.4f} (round {best_round})")

        print(f"\n=== Final Test Evaluation ===")
        global_model.load_state_dict(torch.load(self.checkpoint_path, weights_only=True))
        try:
            os.remove(self.checkpoint_path)
        except OSError:
            pass
        test_mae, test_rmse, test_mape = self.test(global_model)
        print(f"Test MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}, MAPE: {test_mape:.2f}%")

        print(f"\n=== Communication Cost ===")
        print(f"Model size: {self.model_size_mb:.2f} MB")
        print(f"Total rounds: {self.total_comm_rounds}")
        print(f"Total data communicated: {self.total_params_communicated:.2f} MB")

        return best_val_mae, test_mae, test_rmse, test_mape

    def _train_geographic(self, rounds=100):
        """Federated training over disjoint subgraphs with boundary-aware aggregation.

        Per round: broadcast the node-independent consensus to every client,
        locally update each client model on its own subgraph (with its local
        Laplacian), aggregate via aggregate_boundary_aware, rebuild a global
        evaluation model, and evaluate per evaluation_mode.

        Args:
            rounds (int): Number of federated rounds.

        Returns:
            tuple: (best_val_mae, test_mae, test_rmse, test_mape) headline metrics.
        """
        # Verify client IDs are 0..num_clients-1 to match enumerate(client_models) indexing
        expected_ids = list(range(self.num_clients))
        actual_ids = sorted(self.client_datasets.keys())
        assert expected_ids == actual_ids, \
            f"[_train_geographic] client IDs must be 0..{self.num_clients-1}, got {actual_ids}"

        self.create_client_models()

        # Global reference (shapes/keys for aggregation, and node-independent
        # consensus initial values).
        ref_model = self.create_model()
        self._global_ref_state = ref_model.state_dict()
        node_indep, node_vec, node_mat = self._categorize_keys(list(self._global_ref_state.keys()))
        node_indep_state = {k: self._global_ref_state[k].clone() for k in node_indep}
        # HALO: global node_emb1 is the broadcast source for halo-node input
        # signals. Seed it from the reference model; refresh each round from the
        # reconstructed aggregate (see after aggregation below).
        if self._halo_enabled and 'node_emb1' in self._global_ref_state:
            self._global_node_emb1 = self._global_ref_state['node_emb1'].clone()
        # Keys broadcast to clients each round. Default == all node-independent
        # keys (identical to the original); fedbn/fedrep withhold norm/head keys.
        broadcast_keys = self._broadcast_keys_for(node_indep)

        best_val_mae = float('inf')
        best_round = 0
        self._best_global_state = copy.deepcopy(self._global_ref_state)
        self._best_client_states = [copy.deepcopy(self._base(cm).state_dict())
                                    for cm in self.client_models]

        # Per-round history + timing for the standardized log/results artifacts.
        self.round_history = []
        self.total_train_time = 0.0
        self.total_round_time = 0.0

        # Server-side momentum (FedAvgM) buffer for the node-independent consensus.
        # Only the shared (node-independent) parameters have a consensus to which
        # momentum applies; node-dependent params are reconstructed per-round.
        momentum_buffer = {} if self.server_momentum > 0 else None

        initial_lr = self.lr
        min_lr = initial_lr * 0.01
        # ReduceLROnPlateau state (used when lr_schedule == 'plateau'): LR is
        # multiplied by lr_factor after lr_patience eval rounds with no
        # validation improvement -- adapts the decay to each run automatically.
        plateau_lr = initial_lr
        plateau_bad = 0

        if self.max_batches_per_round is not None:
            print(f"[throughput] --max_batches_per_round={self.max_batches_per_round}: "
                  f"each client trains on {self.max_batches_per_round} randomly-sampled "
                  f"batches per round (reshuffled every round).", flush=True)

        if self.compile_models:
            print(f"  [compile] Round 1 compiles all {self.num_clients} client "
                  f"train graphs + eval graphs (mode={self.compile_mode}). This is "
                  f"a one-time ~10-15 min step with NO output -- it is NOT hung. "
                  f"Subsequent rounds are fast.", flush=True)

        for round_idx in range(rounds):
            round_start = time.time()
            self._round_idx = round_idx      # visible to SBAC/AGF at aggregation

            # LR schedule.
            #  'cosine'  : cosine decay over `lr_decay_rounds` (or all `rounds`),
            #              then hold the floor.
            #  'plateau' : adaptive -- hold LR, drop it (x lr_factor) whenever
            #              validation stalls for lr_patience eval rounds.
            decay_horizon = self.lr_decay_rounds if self.lr_decay_rounds > 0 else rounds
            if round_idx < self.warmup_rounds:
                current_lr = initial_lr * (round_idx + 1) / self.warmup_rounds
            elif self.lr_schedule == 'plateau':
                current_lr = plateau_lr
            elif round_idx >= decay_horizon:
                current_lr = min_lr
            else:
                progress = (round_idx - self.warmup_rounds) / max(1, decay_horizon - self.warmup_rounds)
                current_lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + math.cos(math.pi * progress))

            # Schedule graph reg weight (honors --graph_reg_schedule).
            if self.use_graph_reg:
                if self.graph_reg_schedule == 'constant':
                    self.graph_reg_weight = self.graph_reg_value
                else:  # 'ramp' 0.01 -> 0.2 over training
                    progress = round_idx / max(1, rounds - 1)
                    self.graph_reg_weight = 0.01 + 0.19 * progress

            # Broadcast node-independent params into every client model. C2
            # (stid_cluster_agg) sends a per-client similarity-weighted aggregate
            # computed from the PREVIOUS round's client updates; falls back to the
            # shared consensus at round 0 and for any client without a personalized
            # entry, so it is a no-op until clustering has something to act on.
            cluster_bc = self._stid_cluster_state if self.stid_cluster_agg else None
            for cid, cm in enumerate(self.client_models):
                base = self._base(cm)
                st = base.state_dict()
                src = cluster_bc.get(cid) if cluster_bc is not None else None
                for k in broadcast_keys:
                    val = src[k] if (src is not None and k in src) else node_indep_state[k]
                    st[k] = val.to(st[k].device).type(st[k].dtype).clone()
                base.load_state_dict(st)

            # Boundary feedback (C2+C3): push the previous round's AGF-fused
            # cross-edge values back into each client's bs/Vs halo positions so
            # the fused boundary structure actually influences LOCAL training/eval
            # (not just the global eval model). Needs halo rows (HALO on) and a
            # prior aggregate; a no-op at round 0 and when HALO is disabled.
            if self._halo_enabled and getattr(self, '_last_aggregated', None) is not None:
                self._apply_boundary_feedback(node_mat)

            # CUDA-synchronized phase timer: GPU work is async, so wall-clock
            # around a phase is only meaningful after a device sync.
            def _synced_now():
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                return time.time()

            t_train_start = _synced_now()
            client_weights = []
            client_losses = []
            for cid, cm in enumerate(self.client_models):
                # Use this client's LOCAL Laplacian for graph regularization.
                if self.use_graph_reg:
                    self.laplacian_tensor = self.client_laplacians[cid]

                # FedProx anchor = the client's own broadcast weights (matching shapes).
                anchor = {k: v.clone().detach() for k, v in self._base(cm).state_dict().items()}

                if self.client_data_sizes[cid] == 0:
                    # No samples this round: keep current weights, skip update.
                    client_weights.append(self._base(cm).state_dict())
                    client_losses.append(float('inf'))
                    continue

                halo_in = self._bhmp_halo_inputs.get(cid) if self.inter_client == 'bhmp' else None
                halo_sc = self._bhmp_halo_scatter.get(cid) if self.inter_client == 'bhmp' else None
                halo_emb = self._halo_emb_for(cid) if self._halo_enabled else None
                n_owned = self._client_num_owned[cid] if self._halo_enabled else None
                weights, train_loss = self.client_update(
                    cm, self.client_datasets[cid]['train'], anchor, current_lr,
                    halo_in, halo_sc, halo_emb, n_owned)
                client_weights.append(weights)
                client_losses.append(train_loss)

            t_agg_start = _synced_now()
            train_time = t_agg_start - t_train_start

            # Aggregation (default: boundary-aware; baselines via aggregation_mode).
            aggregated = self._aggregate_strategy(
                self.client_models, client_weights, client_losses)

            # HALO: refresh the broadcast node-embedding source for next round's
            # halo-node input signals from the reconstructed global embeddings.
            if self._halo_enabled and 'node_emb1' in aggregated:
                self._global_node_emb1 = aggregated['node_emb1'].detach()

            # Cache the fused aggregate (holds the gated cross-edge bs/Vs) so the
            # next round's broadcast can feed the boundary values back to clients.
            if self._halo_enabled:
                self._last_aggregated = {k: aggregated[k].detach()
                                         for k in aggregated
                                         if k.endswith('bs') or k.endswith('Vs')}

            # C2: build NEXT round's per-client similarity-weighted broadcast from
            # this round's raw client updates. Independent of the consensus/eval
            # path above (that still uses the standard aggregate for the global
            # eval model). No-op unless --stid_cluster_agg is set.
            if self.stid_cluster_agg:
                self._stid_cluster_state = self._stid_cluster_broadcast(
                    client_weights, broadcast_keys)

            # AGF: GLOBAL relative-L2 drift of the node-independent consensus vs
            # the raw aggregate (measured BEFORE the consensus is overwritten
            # below). Consumed as rho_t = exp(-eta*drift) by the NEXT round's
            # fusion, so rounds with large consensus movement suppress boundary
            # injection.
            self._consensus_drift = self._global_rel_drift(
                node_indep_state, aggregated, broadcast_keys)

            # Update the node-independent consensus for the next round's broadcast.
            # With FedAvgM (server_momentum > 0) the consensus moves by an
            # accumulated, momentum-smoothed server delta instead of jumping to
            # the raw aggregate -- this damps the round-to-round oscillation.
            # `aggregated[k]` is also overwritten so the eval model built below
            # uses the same momentum-adjusted consensus that gets broadcast next.
            # Only broadcast keys form the consensus; withheld fedbn/fedrep keys
            # keep their aggregated value for the eval model but stay personal.
            for k in broadcast_keys:
                if self.server_momentum > 0:
                    delta = aggregated[k] - node_indep_state[k]
                    if k not in momentum_buffer:
                        momentum_buffer[k] = delta.clone()
                    else:
                        momentum_buffer[k] = self.server_momentum * momentum_buffer[k] + delta
                    node_indep_state[k] = node_indep_state[k] + momentum_buffer[k]
                    aggregated[k] = node_indep_state[k]
                else:
                    node_indep_state[k] = aggregated[k]

            t_eval_start = _synced_now()
            agg_time = t_eval_start - t_agg_start

            # Communication cost per round:
            #   Upload: each client sends its full state to server (sum of all client sizes)
            #   Download: server sends only node-independent parameters to each client
            #             (node-dependent params persist on the client)
            self.total_comm_rounds += 1
            if not hasattr(self, '_node_indep_size_per_client'):
                # Compute node-independent parameter size once per client.
                # The first client is representative for the per-client overhead since
                # node-independent params have the same shape across clients.
                sample_state = self._base(self.client_models[0]).state_dict()
                node_indep_keys, _, _ = self._categorize_keys(list(sample_state.keys()))
                bytes_node_indep = sum(sample_state[k].numel() * 4 for k in node_indep_keys)
                self._node_indep_size_per_client_mb = bytes_node_indep / (1024 ** 2)
                self._node_indep_size_per_client = True

            upload_mb = self.total_client_model_mb
            download_mb = self._node_indep_size_per_client_mb * self.num_clients
            self.total_params_communicated += upload_mb + download_mb

            # Evaluation frequency: every self.eval_every rounds, plus always at
            # the final round. eval_every == 1 (default) evaluates every round.
            should_evaluate = (round_idx % self.eval_every == 0) or (round_idx == rounds - 1)

            # KBS revision: evaluate the model each client DEPLOYS after this
            # round, i.e. the server consensus for the shared (node-independent)
            # keys plus the client's own node-specific parameters. This is the
            # same state the next round's broadcast loads, so training is
            # unchanged; only what is scored changes. The submitted version
            # scored the client model straight after local training
            # (--eval_model post_local), unlike every baseline adapter, which
            # scores after its aggregation step.
            if should_evaluate and getattr(self, 'eval_model', 'broadcast') == 'broadcast':
                _cbc = (self._stid_cluster_state
                        if (self.stid_cluster_agg and self._stid_cluster_state) else None)
                for cid, cm in enumerate(self.client_models):
                    base = self._base(cm)
                    st = base.state_dict()
                    src = _cbc.get(cid) if _cbc is not None else None
                    for k in broadcast_keys:
                        val = src[k] if (src is not None and k in src) else node_indep_state[k]
                        st[k] = val.to(st[k].device).type(st[k].dtype).clone()
                    base.load_state_dict(st)

            if should_evaluate:
                # Build the global evaluation model from the aggregated parameters.
                global_model = self.build_global_model_for_evaluation(aggregated)

                # Evaluation per mode.
                val_mae = val_rmse = val_mape = None
                local_val = None
                if self.evaluation_mode in ('global', 'both'):
                    val_mae, val_rmse, val_mape = self.evaluate(global_model)
                if self.evaluation_mode in ('local', 'both'):
                    local_val = self.evaluate_clients('val')
            else:
                # Skip evaluation this round to save time.
                global_model = None
                val_mae = val_rmse = val_mape = None
                local_val = None

            eval_time = _synced_now() - t_eval_start
            round_time = time.time() - round_start

            self.total_train_time += train_time
            self.total_round_time += round_time

            if should_evaluate:
                # Monitored metric for checkpointing.
                monitor = local_val['mae_mean'] if self.evaluation_mode == 'local' else val_mae
                if self.select_masked and local_val is not None and self.evaluation_mode == 'local':
                    monitor = local_val['pooled_masked_mae']

                prev_best = best_val_mae
                is_best = monitor < best_val_mae
                if is_best:
                    best_val_mae = monitor
                    best_round = round_idx
                    self._best_global_state = copy.deepcopy(global_model.state_dict())
                    self._best_client_states = [copy.deepcopy(self._base(cm).state_dict())
                                                for cm in self.client_models]

                # ReduceLROnPlateau: drop LR after lr_patience eval rounds with no
                # improvement (only after warmup). Reuses the is_best decision.
                if self.lr_schedule == 'plateau' and round_idx >= self.warmup_rounds:
                    if is_best:
                        plateau_bad = 0
                    else:
                        plateau_bad += 1
                        if plateau_bad >= self.lr_patience:
                            new_lr = max(plateau_lr * self.lr_factor, min_lr)
                            if new_lr < plateau_lr:
                                print(f"  [plateau] no improvement for {self.lr_patience} rounds: "
                                      f"LR {plateau_lr:.2e} -> {new_lr:.2e}")
                            plateau_lr = new_lr
                            plateau_bad = 0

                parts = []
                if val_mae is not None:
                    parts.append(f"global MAE {val_mae:8.4f} RMSE {val_rmse:8.4f} MAPE {val_mape:6.2f}%")
                if local_val is not None:
                    parts.append(f"local MAE {local_val['mae_mean']:8.4f} RMSE {local_val['rmse_mean']:8.4f} "
                                 f"MAPE {local_val['mape_mean']:6.2f}%")
                    if self.select_masked:
                        parts.append(f"pooled masked MAE {local_val['pooled_masked_mae']:8.4f}")
                metrics = "  |  ".join(parts)

                print(f"Round {round_idx + 1:>3}/{rounds} | {round_time:6.1f}s "
                      f"(train {train_time:5.1f}s, eval {eval_time:4.1f}s) | {metrics}"
                      + ("   <- best" if is_best else ""))

                # Per-round record for the standardized log. Columns track the
                # monitored (headline) mode: local-averaged for 'local', else global.
                if self.evaluation_mode == 'local':
                    r_mae, r_rmse, r_mape = (local_val['mae_mean'],
                                             local_val['rmse_mean'],
                                             local_val['mape_mean'])
                else:
                    r_mae, r_rmse, r_mape = val_mae, val_rmse, val_mape
                self.round_history.append({
                    'round': round_idx + 1,
                    'mae': float(r_mae), 'rmse': float(r_rmse), 'mape': float(r_mape),
                    'time_s': float(round_time),
                    'train_time_s': float(train_time), 'eval_time_s': float(eval_time),
                    'dmae': (None if prev_best == float('inf')
                             else float(prev_best - monitor)),
                    'is_best': bool(is_best),
                    # C1/C2/C3 per-round diagnostics. Recorded here (not printed)
                    # so the training log stays clean while the paper figures --
                    # SBAC completion quality, AGF gate schedule, boundary
                    # feedback volume -- can be plotted from the artifact.
                    'sbac_holdout': self._sbac_holdout_mean(),
                    'agf_lambda': self._agf_last.get('lambda'),
                    'agf_rho': self._agf_last.get('rho'),
                    'agf_gate': self._agf_last.get('gate'),
                    'consensus_drift': self._agf_last.get('drift'),
                    'feedback_entries': int(getattr(self, '_feedback_last', 0)),
                })
            else:
                print(f"Round {round_idx + 1:>3}/{rounds} | {round_time:6.1f}s "
                      f"(train {train_time:5.1f}s) | eval skipped")

        print(f"\n=== Training Complete ===")
        print(f"Best validation MAE: {best_val_mae:.4f} (round {best_round + 1})")
        self.best_val_mae = float(best_val_mae)
        self.best_round = int(best_round + 1)

        print(f"\n=== Final Test Evaluation ===")
        # Restore best client models (for local metrics).
        for cid, cm in enumerate(self.client_models):
            self._base(cm).load_state_dict(self._best_client_states[cid])

        global_test = (None, None, None)
        local_test = None
        if self.evaluation_mode in ('global', 'both'):
            best_global = self.create_model()
            best_global.load_state_dict(self._best_global_state)
            global_test = self.test(best_global)
            print(f"[global] Test MAE: {global_test[0]:.4f}, RMSE: {global_test[1]:.4f}, MAPE: {global_test[2]:.2f}%")
        if self.evaluation_mode in ('local', 'both'):
            local_test = self.evaluate_clients('test', collect_predictions=True)
            print(f"[local]  Test MAE: {local_test['mae_mean']:.4f} +/- {local_test['mae_std']:.4f}, "
                  f"RMSE: {local_test['rmse_mean']:.4f}, MAPE: {local_test['mape_mean']:.2f}%")
            if local_test.get('per_horizon'):
                print("Per-horizon LOCAL test metrics (avg across clients):")
                print(f"  {'horizon':>7} | {'MAE':>9} {'RMSE':>9} {'MAPE%':>8}")
                for t, (mae, rmse, mape) in enumerate(local_test['per_horizon']):
                    print(f"  {t + 1:>7} | {mae:>9.4f} {rmse:>9.4f} {mape:>8.2f}")

        self.last_local_test = local_test
        self.last_global_test = {'test_mae': global_test[0], 'test_rmse': global_test[1],
                                 'test_mape': global_test[2]} if global_test[0] is not None else None

        print(f"\n=== Communication Cost ===")
        print(f"Total client model size: {self.total_client_model_mb:.2f} MB")
        print(f"Total rounds: {self.total_comm_rounds}")
        print(f"Total data communicated: {self.total_params_communicated:.2f} MB")

        # Headline metrics follow the evaluation mode.
        if self.evaluation_mode == 'local':
            return (best_val_mae, local_test['mae_mean'],
                    local_test['rmse_mean'], local_test['mape_mean'])
        return (best_val_mae, global_test[0], global_test[1], global_test[2])


# ====================================================================== #
# Experiment orchestration helpers                                        #
# ====================================================================== #
def _ci95(values):
    """Return the 95% t-confidence interval for a list of values.

    Args:
        values (list[float]): Sample values.

    Returns:
        list[float]: [lower, upper]; [mean, mean] when n < 2.
    """
    n = len(values)
    if n > 1:
        lo, hi = stats.t.interval(0.95, n - 1, loc=np.mean(values), scale=stats.sem(values))
        return [float(lo), float(hi)]
    return [float(np.mean(values)), float(np.mean(values))]


def _build_trainer(args, strategy, seed):
    """Construct a FederatedGTFP for a given strategy and seed.

    Args:
        args: Parsed CLI args.
        strategy (str): 'statistical' or 'geographic_*'.
        seed (int): Model-initialisation seed.

    Returns:
        FederatedGTFP: The constructed trainer.
    """
    data_split = 'noniid' if strategy == 'statistical' else args.data_split
    return FederatedGTFP(
        args.config,
        num_clients=args.num_clients,
        data_split=data_split,
        alpha=args.alpha,
        aggregation=args.aggregation,
        fedprox_mu=args.fedprox_mu,
        use_graph_reg=args.use_graph_reg,
        local_epochs=args.local_epochs,
        server_momentum=args.server_momentum,
        dropout=args.dropout,
        use_adaptive=args.use_adaptive,
        node_emb_dim=args.node_emb_dim,
        loss_type=args.loss_type,
        warmup_rounds=args.warmup_rounds,
        personalization_epochs=args.personalization_epochs,
        partition_strategy=strategy,
        metadata_path=args.metadata_path,
        partition_save_path=args.partition_save_path,
        evaluation_mode=args.evaluation_mode,
        num_seeds=len(args.seeds) if args.seeds else args.num_seeds,
        seed=seed,
        partition_seed=args.partition_seed,
        min_sensors_per_client=args.min_sensors_per_client,
        eval_every=getattr(args, 'eval_every', 1),
        compile_models=getattr(args, 'compile_models', False),
        compile_mode=getattr(args, 'compile_mode', 'reduce-overhead'),
        graph_reg_schedule=getattr(args, 'graph_reg_schedule', 'ramp'),
        graph_reg_value=getattr(args, 'graph_reg_value', 0.01),
        inter_client=getattr(args, 'inter_client', 'none'),
        bhmp_dim=getattr(args, 'bhmp_dim', 16),
        lr_override=getattr(args, 'lr_override', 0.0),
        lr_decay_rounds=getattr(args, 'lr_decay_rounds', 0),
        lr_schedule=getattr(args, 'lr_schedule', 'cosine'),
        lr_patience=getattr(args, 'lr_patience', 5),
        lr_factor=getattr(args, 'lr_factor', 0.5),
        batch_size_override=getattr(args, 'batch_size', 0),
        data_device=(None if getattr(args, 'data_device', 'auto') == 'auto'
                     else args.data_device),
        aggregation_mode=getattr(args, 'aggregation_mode', 'boundary_aware'),
        disable_boundary_fill=getattr(args, 'disable_boundary_fill', False),
        disable_block_diagonal=getattr(args, 'disable_block_diagonal', False),
        disable_node_vector_recon=getattr(args, 'disable_node_vector_recon', False),
        disable_sbac=getattr(args, 'disable_sbac', False),
        sbac_steps=getattr(args, 'sbac_steps', 100),
        sbac_max_pairs=getattr(args, 'sbac_max_pairs', 20000),
        sbac_hidden=getattr(args, 'sbac_hidden', 64),
        sbac_lr=getattr(args, 'sbac_lr', 1e-3),
        disable_halo=getattr(args, 'disable_halo', False),
        halo_halo=getattr(args, 'halo_halo', True),
        halo_hidden=getattr(args, 'halo_hidden', 64),
        disable_agf=getattr(args, 'disable_agf', False),
        agf_t0=getattr(args, 'agf_t0', 5),
        agf_ramp=getattr(args, 'agf_ramp', 20),
        agf_tau=getattr(args, 'agf_tau', 1e-3),
        agf_eta=getattr(args, 'agf_eta', 10.0),
        agf_eps=getattr(args, 'agf_eps', 1.0),
        max_batches_per_round=getattr(args, 'max_batches_per_round', None),
        run_tag=getattr(args, 'run_tag', ''),
        verbose=getattr(args, 'verbose', False),
        diag_edges=getattr(args, 'diag_edges', 0),
        nb_block_override=getattr(args, 'nb_block_override', 0),
        nb_chev_filter_override=getattr(args, 'nb_chev_filter_override', 0),
        nb_time_filter_override=getattr(args, 'nb_time_filter_override', 0),
        use_residual=getattr(args, 'use_residual', False),
        agf_wfloor=getattr(args, 'agf_wfloor', 0.0),
        use_st_embed=getattr(args, 'use_st_embed', False),
        st_emb_dim=getattr(args, 'st_emb_dim', 16),
        use_ms_decoder=getattr(args, 'use_ms_decoder', False),
        ms_hidden=getattr(args, 'ms_hidden', 128),
        backbone=getattr(args, 'backbone', 'astgcn'),
        agcrn_rnn_units=getattr(args, 'agcrn_rnn_units', 64),
        agcrn_embed_dim=getattr(args, 'agcrn_embed_dim', 10),
        agcrn_cheb_k=getattr(args, 'agcrn_cheb_k', 2),
        agcrn_layers=getattr(args, 'agcrn_layers', 2),
        stid_node_dim=getattr(args, 'stid_node_dim', 32),
        stid_temp_dim=getattr(args, 'stid_temp_dim', 32),
        stid_embed_dim=getattr(args, 'stid_embed_dim', 32),
        stid_layers=getattr(args, 'stid_layers', 3),
        stid_personalize=getattr(args, 'stid_personalize', False),
        stid_client_dim=getattr(args, 'stid_client_dim', 32),
        stid_cluster_agg=getattr(args, 'stid_cluster_agg', False),
        stid_cluster_tau=getattr(args, 'stid_cluster_tau', 0.5),
        stid_membank=getattr(args, 'stid_membank', False),
        stid_membank_size=getattr(args, 'stid_membank_size', 20),
        stid_query_dim=getattr(args, 'stid_query_dim', 8),
        stid_revin=getattr(args, 'stid_revin', False),
        stid_revin_mask=getattr(args, 'stid_revin_mask', False),
        stid_revin_thr=getattr(args, 'stid_revin_thr', 0.1),
        revin_affine_local=getattr(args, 'revin_affine_local', False),
        revin_affine_frozen=getattr(args, 'revin_affine_frozen', False),
        stid_decomp=getattr(args, 'stid_decomp', False),
        stid_decomp_kernel=getattr(args, 'stid_decomp_kernel', 5),
        stid_moe=getattr(args, 'stid_moe', False),
        stid_moe_experts=getattr(args, 'stid_moe_experts', 4),
        stid_revin_eps=getattr(args, 'stid_revin_eps', 1e-5),
        revin_gamma_min=getattr(args, 'revin_gamma_min', 1e-3),
        eval_model=getattr(args, 'eval_model', 'broadcast'),
        masked_loss=getattr(args, 'masked_loss', False),
        loss_mask_thr=getattr(args, 'loss_mask_thr', 0.1),
        eval_mask_thr=getattr(args, 'eval_mask_thr', 0.1),
        select_masked=getattr(args, 'select_masked', False),
    )


def run_multi_seed(args, strategy, seeds):
    """Run one strategy across multiple seeds, collecting per-seed test metrics.

    After each seed the five standardized artifacts are written immediately
    (crash-safe per seed) and the combined '<N>seeds' artifacts are rebuilt from
    whatever per-seed files exist on disk.

    Args:
        args: Parsed CLI args.
        strategy (str): Strategy to run.
        seeds (list[int]): Seeds to iterate.

    Returns:
        tuple: (per_seed_results list, partition_statistics dict-or-None,
                seed_artifacts list).
    """
    per_seed = []
    seed_artifacts = []
    partition_stats = None
    for run_idx, seed in enumerate(seeds):
        print(f"\n{'='*60}\nRUN {run_idx + 1}/{len(seeds)}  strategy={strategy}  seed={seed}\n{'='*60}")
        set_seed(seed, fast_mode=getattr(args, 'fast_mode', False))
        trainer = _build_trainer(args, strategy, seed)
        best_val, test_mae, test_rmse, test_mape = trainer.train(rounds=args.rounds)

        eval_mode = getattr(trainer, 'evaluation_mode', 'global')
        # Per-horizon breakdown matching the headline metric: global per-horizon
        # for global/both modes, local (per-client averaged) per-horizon for local.
        if eval_mode == 'local':
            lt = getattr(trainer, 'last_local_test', None)
            horizon = ({'per_horizon': lt['per_horizon']}
                       if lt and lt.get('per_horizon') else None)
        else:
            horizon = getattr(trainer, 'last_test_horizon', None)

        per_seed.append({
            'seed': int(seed),
            'val_mae': float(best_val),
            'test_mae': float(test_mae),
            'test_rmse': float(test_rmse),
            'test_mape': float(test_mape),
            'comm_cost_mb': float(trainer.total_params_communicated),
            'horizon': horizon,
        })
        if getattr(trainer, 'partition_stats', None) is not None:
            partition_stats = trainer.partition_stats

        # ---- Standardized artifact bundle for this seed -------------------- #
        # Prediction arrays + per-client per-horizon follow the headline mode.
        if eval_mode == 'local':
            pred = getattr(trainer, 'last_local_pred', None)
            lt = getattr(trainer, 'last_local_test', None)
            per_client_horizon = lt.get('per_client_horizon') if lt else None
        else:
            pred = getattr(trainer, 'last_test_pred', None)
            per_client_horizon = None
        if pred is None:
            # Statistical partitioning always scores the global model (there is
            # no sensor ownership), even when --evaluation_mode local is passed;
            # fall back to its predictions so they are saved and scored too.
            pred = getattr(trainer, 'last_test_pred', None)
        per_horizon = horizon['per_horizon'] if horizon else None
        pph = getattr(trainer, 'points_per_hour', 12)

        # KBS revision: the four scoring rules from the SAME prediction array
        # (lib/scoring.py); the revised paper reports 'pooled_masked'.
        scores = None
        if pred is not None:
            try:
                scores = scoring.score_all(pred['y_pred'], pred['y_true'],
                                           pred.get('client_of_node'),
                                           thr=getattr(args, 'eval_mask_thr', 0.1))
                pm = scores['pooled_masked']
                ca = scores['clientavg_unmasked']
                print(f"[scores] pooled-masked MAE {pm['mae']:.4f} RMSE {pm['rmse']:.4f} "
                      f"MAPE {pm['mape']:.2f}% | client-avg-unmasked MAE {ca['mae']:.4f}")
            except Exception as e:
                print(f"[scores] failed: {e}")
        # Learned C-RevIN affine (gamma, beta), read from client 0's deployed
        # model; reported for the revision's numerical-safety statement.
        revin_affine = None
        try:
            b0 = trainer._base(trainer.client_models[0]) if getattr(trainer, 'client_models', None) \
                else None
            if b0 is not None and getattr(b0, 'use_revin', False):
                revin_affine = {'gamma': float(b0.revin_gamma.detach().cpu().item()),
                                'beta': float(b0.revin_beta.detach().cpu().item())}
        except Exception:
            revin_affine = None
        n_rounds = len(getattr(trainer, 'round_history', []))
        total_train = getattr(trainer, 'total_train_time', 0.0)
        total_round = getattr(trainer, 'total_round_time', 0.0)

        seed_artifacts.append({
            'seed': int(seed),
            'points_per_hour': pph,
            'header': {
                'model': 'fedgtfp', 'dataset': args.config_dataset,
                'seed': int(seed), 'partition_strategy': strategy,
                'inter_client': getattr(args, 'inter_client', 'none'),
                'disable_sbac': getattr(args, 'disable_sbac', False),
                'disable_halo': getattr(args, 'disable_halo', False),
                'disable_agf': getattr(args, 'disable_agf', False),
                'evaluation_mode': eval_mode, 'num_clients': args.num_clients,
                'rounds': args.rounds,
            },
            'rounds': getattr(trainer, 'round_history', []),
            'footer': {
                'best_val_mae': round(getattr(trainer, 'best_val_mae', best_val), 4),
                'best_round': getattr(trainer, 'best_round', None),
                'test_mae': round(float(test_mae), 4),
                'test_rmse': round(float(test_rmse), 4),
                'test_mape': round(float(test_mape), 4),
                'total_train_time_sec': round(total_train, 2),
                'total_round_time_sec': round(total_round, 2),
                'avg_round_time_sec': round(total_round / max(1, n_rounds), 2),
                'comm_cost_mb': round(float(trainer.total_params_communicated), 2),
            },
            'result': {
                'val_mae': float(best_val),
                'test_mae': float(test_mae),
                'test_rmse': float(test_rmse),
                'test_mape': float(test_mape),
                'comm_cost_mb': float(trainer.total_params_communicated),
                'total_train_time_sec': round(total_train, 2),
                'total_round_time_sec': round(total_round, 2),
                'avg_round_time_sec': round(total_round / max(1, n_rounds), 2),
                'points_per_hour': pph,
                'scores': scores,
                'revin_affine': revin_affine,
                'eval_model': getattr(args, 'eval_model', 'broadcast'),
                'best_round': getattr(trainer, 'best_round', None),
            },
            'pred': pred,
            'horizon': per_horizon,
            'per_client_horizon': per_client_horizon,
        })

        # Standardized artifacts: write THIS seed's five artifacts immediately
        # (crash-safe per seed) and rebuild the combined '<N>seeds' artifacts from
        # whatever per-seed files exist on disk. Idempotent + order-independent,
        # so it works for in-process multi-seed and one-seed-per-process runs.
        experiment_meta = {
            'dataset': args.config_dataset,
            'partition_strategy': strategy,
            'num_clients': args.num_clients,
            'evaluation_mode': eval_mode,
            'rounds': args.rounds,
            'inter_client': getattr(args, 'inter_client', 'none'),
            'aggregation_mode': getattr(args, 'aggregation_mode', 'boundary_aware'),
            'disable_boundary_fill': getattr(args, 'disable_boundary_fill', False),
            'disable_block_diagonal': getattr(args, 'disable_block_diagonal', False),
            'disable_node_vector_recon': getattr(args, 'disable_node_vector_recon', False),
            'disable_sbac': getattr(args, 'disable_sbac', False),
            'sbac_steps': getattr(args, 'sbac_steps', 100),
            'sbac_max_pairs': getattr(args, 'sbac_max_pairs', 20000),
            'sbac_hidden': getattr(args, 'sbac_hidden', 64),
            'sbac_lr': getattr(args, 'sbac_lr', 1e-3),
            'disable_halo': getattr(args, 'disable_halo', False),
            'halo_halo': getattr(args, 'halo_halo', True),
            'halo_hidden': getattr(args, 'halo_hidden', 64),
            'halo_model_mb_delta': getattr(trainer, 'halo_model_mb_delta', None),
            'disable_agf': getattr(args, 'disable_agf', False),
            'agf_t0': getattr(args, 'agf_t0', 5),
            'agf_ramp': getattr(args, 'agf_ramp', 20),
            'agf_tau': getattr(args, 'agf_tau', 1e-3),
            'agf_eta': getattr(args, 'agf_eta', 10.0),
            'agf_eps': getattr(args, 'agf_eps', 1.0),
            'max_batches_per_round': getattr(args, 'max_batches_per_round', None),
            # run_tag is consumed by results_io.partition_tag() -> filename stem.
            'run_tag': getattr(args, 'run_tag', ''),
            'nb_block': trainer.nb_block,
            'nb_chev_filter': trainer.nb_chev_filter,
            'nb_time_filter': trainer.nb_time_filter,
            'use_residual': getattr(args, 'use_residual', False),
            'agf_wfloor': getattr(args, 'agf_wfloor', 0.0),
            'use_st_embed': getattr(args, 'use_st_embed', False),
            'st_emb_dim': getattr(args, 'st_emb_dim', 16),
            'use_ms_decoder': getattr(args, 'use_ms_decoder', False),
            'ms_hidden': getattr(args, 'ms_hidden', 128),
            'backbone': getattr(args, 'backbone', 'astgcn'),
            'agcrn_rnn_units': getattr(args, 'agcrn_rnn_units', 64),
            'agcrn_embed_dim': getattr(args, 'agcrn_embed_dim', 10),
            'agcrn_cheb_k': getattr(args, 'agcrn_cheb_k', 2),
            'agcrn_layers': getattr(args, 'agcrn_layers', 2),
            'stid_node_dim': getattr(args, 'stid_node_dim', 32),
            'stid_temp_dim': getattr(args, 'stid_temp_dim', 32),
            'stid_embed_dim': getattr(args, 'stid_embed_dim', 32),
            'stid_layers': getattr(args, 'stid_layers', 3),
            'stid_personalize': getattr(args, 'stid_personalize', False),
            'stid_client_dim': getattr(args, 'stid_client_dim', 32),
            'stid_cluster_agg': getattr(args, 'stid_cluster_agg', False),
            'stid_cluster_tau': getattr(args, 'stid_cluster_tau', 0.5),
            'stid_membank': getattr(args, 'stid_membank', False),
            'stid_membank_size': getattr(args, 'stid_membank_size', 20),
            'stid_query_dim': getattr(args, 'stid_query_dim', 8),
            'stid_revin': getattr(args, 'stid_revin', False),
            'stid_revin_mask': getattr(args, 'stid_revin_mask', False),
            'stid_revin_thr': getattr(args, 'stid_revin_thr', 0.1),
            'revin_affine_local': getattr(args, 'revin_affine_local', False),
            'revin_affine_frozen': getattr(args, 'revin_affine_frozen', False),
            'stid_decomp': getattr(args, 'stid_decomp', False),
            'stid_decomp_kernel': getattr(args, 'stid_decomp_kernel', 5),
            'stid_moe': getattr(args, 'stid_moe', False),
            'stid_moe_experts': getattr(args, 'stid_moe_experts', 4),
            # KBS revision
            'eval_model': getattr(args, 'eval_model', 'broadcast'),
            'masked_loss': getattr(args, 'masked_loss', False),
            'loss_mask_thr': getattr(args, 'loss_mask_thr', 0.1),
            'eval_mask_thr': getattr(args, 'eval_mask_thr', 0.1),
            'select_masked': getattr(args, 'select_masked', False),
            'stid_revin_eps': getattr(args, 'stid_revin_eps', 1e-5),
            'revin_gamma_min': getattr(args, 'revin_gamma_min', 1e-3),
            'lr': float(getattr(trainer, 'lr', 0.0) or 0.0),
            'lr_schedule': getattr(args, 'lr_schedule', 'cosine'),
            'dropout': getattr(args, 'dropout', None),
            'batch_size': getattr(args, 'batch_size', None),
            'local_epochs': getattr(args, 'local_epochs', None),
            'loss_type': getattr(args, 'loss_type', None),
            'seed_list': list(seeds),
            'frozen_partition_dir': os.environ.get('FEDGTFP_PARTITION_DIR', ''),
            'data_split': getattr(args, 'data_split', None),
            'alpha': getattr(args, 'alpha', None),
        }
        try:
            results_io.write_run('fedgtfp', args.config_dataset, experiment_meta,
                                 [seed_artifacts[-1]], is_baseline=False)
            print(f"[artifacts] wrote fedgtfp-{results_io.dataset_tag(args.config_dataset)}"
                  f"-seed{seed} (+ rebuilt combined)")
        except Exception as e:
            print(f"[artifacts] write failed for seed {seed}: {e}")

        # Release this seed's memory BEFORE building the next trainer. Without
        # this the torch.compile/dynamo cache + CUDA-graph pools (and the loaded
        # data + models) accumulate across seeds and the OS OOM-killer eventually
        # SIGKILLs the process mid-run (no Python traceback). Resetting dynamo
        # frees the compile cache; empty_cache releases cached GPU memory.
        del trainer
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.cuda.is_available():
            mb = torch.cuda.memory_reserved() / (1024 ** 2)
            print(f"[cleanup] after seed {run_idx + 1}: torch reserved {mb:.0f} MB")
    return per_seed, partition_stats, seed_artifacts


def _summary(per_seed):
    """Compute mean/std/CI summary across seeds for MAE/RMSE/MAPE.

    Args:
        per_seed (list[dict]): Per-seed result dicts.

    Returns:
        dict: Summary block matching the results schema.
    """
    maes = [r['test_mae'] for r in per_seed]
    rmses = [r['test_rmse'] for r in per_seed]
    mapes = [r['test_mape'] for r in per_seed]
    summary = {
        'test_mae_mean': float(np.mean(maes)), 'test_mae_std': float(np.std(maes)),
        'test_mae_ci_95': _ci95(maes),
        'test_rmse_mean': float(np.mean(rmses)), 'test_rmse_std': float(np.std(rmses)),
        'test_rmse_ci_95': _ci95(rmses),
        'test_mape_mean': float(np.mean(mapes)), 'test_mape_std': float(np.std(mapes)),
        'test_mape_ci_95': _ci95(mapes),
    }

    # Per-horizon mean +/- std across seeds (when global per-horizon is present).
    horizons = [r['horizon'] for r in per_seed if r.get('horizon') is not None]
    if horizons:
        T = len(horizons[0]['per_horizon'])
        per_h = []
        for t in range(T):
            mae_t = [h['per_horizon'][t][0] for h in horizons]
            rmse_t = [h['per_horizon'][t][1] for h in horizons]
            mape_t = [h['per_horizon'][t][2] for h in horizons]
            per_h.append({
                'horizon': t + 1,
                'mae_mean': float(np.mean(mae_t)), 'mae_std': float(np.std(mae_t)),
                'rmse_mean': float(np.mean(rmse_t)), 'rmse_std': float(np.std(rmse_t)),
                'mape_mean': float(np.mean(mape_t)), 'mape_std': float(np.std(mape_t)),
            })
        summary['per_horizon'] = per_h
    return summary


def _print_per_horizon(summary):
    """Print the per-horizon mean +/- std table if present in the summary."""
    if not summary.get('per_horizon'):
        return
    print("\nPer-horizon test metrics (mean +/- std across seeds):")
    print(f"  {'h':>3} | {'MAE':>17} | {'RMSE':>17} | {'MAPE%':>15}")
    for h in summary['per_horizon']:
        print(f"  {h['horizon']:>3} | "
              f"{h['mae_mean']:8.3f} +/- {h['mae_std']:<5.3f} | "
              f"{h['rmse_mean']:8.3f} +/- {h['rmse_std']:<5.3f} | "
              f"{h['mape_mean']:6.2f} +/- {h['mape_std']:<4.2f}")


def main():
    """CLI entry point: statistical (Paper 1) or geographic (Paper 2) experiments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configurations/PEMS04_fedgtfp.conf')
    parser.add_argument('--num_clients', type=int, default=10)
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--data_split', type=str, default='noniid', choices=['iid', 'noniid'])
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size (0 = fall back to the config value). Frozen '
                             'protocol default is 64, matching the completed baselines: '
                             'at 64 each client takes 149 optimizer steps/round on '
                             'PEMS08 vs only 75 at 128, so the training budget is '
                             'identical to the baselines rather than half of it.')
    parser.add_argument('--data_device', type=str, default='auto',
                        choices=['auto', 'cpu'],
                        help="Where per-client data tensors live. 'auto' = compute "
                             "device (GPU-resident, fast). 'cpu' = keep in CPU RAM "
                             "and ship each batch to the GPU (bounded GPU memory; "
                             "use for large graphs like LargeST-SD).")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--aggregation', type=str, default='attention', choices=['attention', 'standard'])
    # Both regularizers are OFF by default. The task loss is SmoothL1 on
    # NORMALISED targets: at raw MAE ~15 on PEMS08 (std 145.6) that is only
    # ~0.007, while the graph-Laplacian term (Rayleigh quotient in [0,2], weight
    # ramping 0.01 -> 0.20) reached ~0.20 -- roughly 28x the forecasting
    # objective. The model was effectively optimising residual smoothness, which
    # produced a degenerate mean-trajectory solution (horizon-1 error worse than
    # persistence). Disabling both took PEMS08 seed 42 from 17.18 -> 14.93 MAE
    # and restored a monotonic horizon profile. Re-enable only with a weight
    # rescaled to the normalised loss (~1e-4..1e-3).
    parser.add_argument('--fedprox_mu', type=float, default=0.0)
    parser.add_argument('--use_graph_reg', type=lambda x: x.lower() == 'true', default=False)
    # NOTE: the defaults below are the FROZEN PAPER-2 PROTOCOL (see tasks.tex).
    # They are hardcoded here so launch scripts only carry the flags that
    # actually vary between experiment cells. Paper-1 style statistical runs must
    # now pass --partition_strategy statistical --evaluation_mode global
    # --inter_client none explicitly.
    parser.add_argument('--local_epochs', type=int, default=1)
    parser.add_argument('--server_momentum', type=float, default=0)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use_adaptive', type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument('--node_emb_dim', type=int, default=16)
    parser.add_argument('--loss_type', type=str, default='huber', choices=['huber', 'mae', 'mse'])
    parser.add_argument('--warmup_rounds', type=int, default=0)
    parser.add_argument('--personalization_epochs', type=int, default=0)
    # --- Paper 2 (geographic) arguments ---
    parser.add_argument('--partition_strategy', type=str, default='geographic_kmeans',
                        choices=['statistical', 'geographic_freeway', 'geographic_kmeans', 'geographic_county'])
    parser.add_argument('--metadata_path', type=str, default=None)
    parser.add_argument('--partition_save_path', type=str, default=None)
    parser.add_argument('--evaluation_mode', type=str, default='local', choices=['global', 'local', 'both'])
    parser.add_argument('--num_seeds', type=int, default=5)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 2024])
    parser.add_argument('--alpha_values', type=float, nargs='+', default=[0.1, 0.5])
    parser.add_argument('--compare_with', type=str, default=None,
                        help="Strategy to compare against via paired tests (e.g. 'statistical')")
    parser.add_argument('--min_sensors_per_client', type=int, default=None)
    parser.add_argument('--partition_seed', type=int, default=42,
                        help='Random seed for geographic partitioning. Fixed across model seeds for valid paired statistical tests.')
    parser.add_argument('--fast_mode', type=lambda x: x.lower() == 'true', default=False,
                        help='Enable cuDNN benchmark for ~10-20%% speedup. Sacrifices exact reproducibility for speed.')
    parser.add_argument('--eval_every', type=int, default=1,
                        help='Geographic mode only: evaluate every N rounds (plus the final round) to save time. '
                             'Default 1 evaluates every round. Larger values select the best checkpoint from a '
                             'coarser grid, which changes reported metrics.')
    parser.add_argument('--compile', dest='compile_models',
                        type=lambda x: x.lower() == 'true', default=True,
                        help='Wrap client models with torch.compile to fuse the launch-bound forward pass. '
                             'Results are numerically equivalent. First batches are slow (compilation).')
    parser.add_argument('--compile_mode', type=str, default='reduce-overhead',
                        choices=['reduce-overhead', 'default', 'max-autotune'],
                        help="torch.compile mode. 'reduce-overhead' uses CUDA graphs (fastest for this "
                             "launch-bound model); 'default' is the safe fallback if CUDA graphs error.")
    parser.add_argument('--graph_reg_schedule', type=str, default='ramp',
                        choices=['ramp', 'constant'],
                        help="Graph-reg weight schedule. 'ramp' = original 0.01->0.2 over training; "
                             "'constant' = fixed --graph_reg_value (test the divergence hypothesis).")
    parser.add_argument('--graph_reg_value', type=float, default=0.01,
                        help="Graph-reg weight used when --graph_reg_schedule constant.")
    parser.add_argument('--inter_client', type=str, default='bhmp',
                        choices=['none', 'bhmp'],
                        help="Inter-client spatial mechanism. 'none' = boundary-aware aggregation "
                             "only (current); 'bhmp' = Boundary Halo Message Passing.")
    parser.add_argument('--bhmp_dim', type=int, default=16,
                        help="BHMP message dimension d_msg (only used with --inter_client bhmp).")
    # --- Paper 2 aggregation-mode ablation (audit Item 4) ---
    parser.add_argument('--aggregation_mode', type=str, default='boundary_aware',
                        choices=['boundary_aware', 'fedavg', 'fedbn', 'fedrep',
                                 'none'],
                        help="Aggregation strategy. 'boundary_aware' (default) = proposed "
                             "model; 'fedavg'/'fedbn'/'fedrep' = strategy baselines on the "
                             "same ASTGCN backbone.")
    # --- Paper 2 boundary-aware sub-mechanism ablation (audit Item 5) ---
    parser.add_argument('--disable_boundary_fill', action='store_true',
                        help="Ablation: skip the cross-client boundary halo on bs/Vs "
                             "off-diagonals (block-diagonal only).")
    parser.add_argument('--disable_block_diagonal', action='store_true',
                        help="Ablation: skip per-client block-diagonal reconstruction of "
                             "bs/Vs (keep the global reference value).")
    parser.add_argument('--disable_node_vector_recon', action='store_true',
                        help="Ablation: skip per-sensor reconstruction of U1/U2/node_emb* "
                             "(keep the global reference value).")
    # --- FedGTFP v2 C1: SBAC (Self-Supervised Boundary Attention Completion) ---
    parser.add_argument('--disable_sbac', action='store_true',
                        help="Ablation: disable SBAC; cross-client bs/Vs fill reverts to "
                             "the frozen (term1+term2)/2 heuristic (BHMP-base).")
    parser.add_argument('--sbac_steps', type=int, default=100,
                        help="SBAC gradient steps per round (server-side fit).")
    parser.add_argument('--sbac_max_pairs', type=int, default=20000,
                        help="Max observed intra-client pairs sampled per round for SBAC.")
    parser.add_argument('--sbac_hidden', type=int, default=64,
                        help="SBAC MLP hidden width.")
    parser.add_argument('--sbac_lr', type=float, default=1e-3,
                        help="SBAC Adam learning rate.")
    # --- FedGTFP v2 C2: HALO (Embedding-Conditioned Halo Nodes) ---
    parser.add_argument('--disable_halo', action='store_true',
                        help="Ablation: disable HALO; client models built at N_c "
                             "(no extension). Reduces bit-identically to the C1 path.")
    parser.add_argument('--halo_no_halo_edges', dest='halo_halo', action='store_false',
                        help="Drop halo-halo edges in the extended graph Ā_c "
                             "(default keeps real edges among halo sensors).")
    parser.set_defaults(halo_halo=True)
    parser.add_argument('--halo_hidden', type=int, default=64,
                        help="HALO generator MLP hidden width.")
    # --- FedGTFP v2 C3: AGF (Agreement-Gated Progressive Fusion) ---
    parser.add_argument('--disable_agf', action='store_true',
                        help="Ablation: fused cross entry = plain mean of available "
                             "estimates (no agreement weight, no progressive gate). "
                             "With --disable_sbac --disable_halo -> frozen heuristic.")
    parser.add_argument('--agf_t0', type=int, default=5,
                        help="AGF progressive-gate ramp start round t0.")
    parser.add_argument('--agf_ramp', type=int, default=20,
                        help="AGF progressive-gate ramp length T_ramp (rounds).")
    parser.add_argument('--agf_tau', type=float, default=1e-3,
                        help="AGF agreement-weight constant tau.")
    parser.add_argument('--agf_eta', type=float, default=10.0,
                        help="AGF stability sensitivity eta (rho_t = exp(-eta*drift)).")
    parser.add_argument('--agf_eps', type=float, default=1.0,
                        help="AGF agreement-weight relative scale epsilon.")
    # --- Throughput cap + artifact variant tag (experiment plan, tasks.tex) ---
    parser.add_argument('--max_batches_per_round', type=int, default=None,
                        help="Train on at most N randomly-sampled batches per client "
                             "per round (reshuffled every round). Default None = full "
                             "pass = original behaviour (purely additive).")
    # Backbone capacity search (nb_block / filters). 0 = use the config value.
    parser.add_argument('--nb_block', dest='nb_block_override', type=int, default=0,
                        help="Override ASTGCN block count (0 = config, default 2).")
    parser.add_argument('--nb_chev_filter', dest='nb_chev_filter_override', type=int, default=0,
                        help="Override Chebyshev filter width (0 = config, default 64).")
    parser.add_argument('--nb_time_filter', dest='nb_time_filter_override', type=int, default=0,
                        help="Override time-conv filter width (0 = config, default 64).")
    parser.add_argument('--residual_head', dest='use_residual', action='store_true',
                        help="Predict the delta from the last observed value "
                             "(persistence residual); final head layer zero-init so "
                             "the model starts at persistence. Targets a short-horizon "
                             "deficit where a plain GRU is structurally anchored.")
    parser.add_argument('--st_embed', dest='use_st_embed', action='store_true',
                        help="STID Time-of-Day + Day-of-Week identity embeddings, "
                             "recovered from the stored sample timestamps (no data "
                             "regen) and injected at the readout as node-independent, "
                             "federated-averaged tables. Closes the speed-dataset gap "
                             "(the daily commute cycle the raw signal alone misses).")
    parser.add_argument('--st_emb_dim', type=int, default=16,
                        help="Dimension of each STID calendar embedding (ToD and DoW).")
    parser.add_argument('--ms_decoder', dest='use_ms_decoder', action='store_true',
                        help="Multi-step attention decoder: each of the H forecast "
                             "horizons attends over ALL T temporal frames, instead of "
                             "the last-frame MLP head. Fixes the long-horizon error "
                             "blowup (where the whole target gap lives); persistence "
                             "residual becomes horizon-weighted.")
    parser.add_argument('--ms_hidden', type=int, default=128,
                        help="Hidden dim of the multi-step attention decoder.")
    parser.add_argument('--backbone', type=str, default='astgcn',
                        choices=['astgcn', 'agcrn', 'stid'],
                        help="Encoder backbone: 'astgcn' (default) or 'agcrn' "
                             "(recurrent node-adaptive; the stronger encoder used "
                             "by the AGCRN-family baselines). Phase 1: run AGCRN "
                             "with the boundary mechanism off "
                             "(--inter_client none --disable_* --disable_node_vector_recon).")
    parser.add_argument('--agcrn_rnn_units', type=int, default=64,
                        help="AGCRN hidden dim (rnn_units).")
    parser.add_argument('--agcrn_embed_dim', type=int, default=10,
                        help="AGCRN node-embedding dim (drives adaptive adj + node-adaptive weights).")
    parser.add_argument('--agcrn_cheb_k', type=int, default=2,
                        help="AGCRN Chebyshev order (support-set size).")
    parser.add_argument('--agcrn_layers', type=int, default=2,
                        help="AGCRN encoder layers.")
    parser.add_argument('--stid_node_dim', type=int, default=32,
                        help="STID node (spatial) identity embedding dim.")
    parser.add_argument('--stid_temp_dim', type=int, default=32,
                        help="STID time-of-day / day-of-week embedding dim.")
    parser.add_argument('--stid_embed_dim', type=int, default=32,
                        help="STID input-series embedding dim.")
    parser.add_argument('--stid_layers', type=int, default=3,
                        help="STID number of residual MLP blocks.")
    parser.add_argument('--stid_personalize', action='store_true',
                        help="C1: Client-Adaptive Personalization (FiLM). Per-client "
                             "client_emb (kept personal) -> shared film_gen -> "
                             "per-channel (gamma,beta) modulating the encoder output. "
                             "Identity at init (film_gen zero-init) -> ON == plain STID "
                             "until learned. Targets client heterogeneity (speed sets).")
    parser.add_argument('--stid_client_dim', type=int, default=32,
                        help="C1: dimension of the per-client personalization embedding.")
    parser.add_argument('--stid_cluster_agg', action='store_true',
                        help="C2: Similarity-Clustered Aggregation. Broadcast a "
                             "per-client similarity-weighted aggregate of the shared "
                             "params instead of one global consensus. W[A,B] ~ "
                             "n_B*exp(cos(theta_A,theta_B)/tau). tau -> inf recovers "
                             "data-weighted FedAvg. Targets client heterogeneity.")
    parser.add_argument('--stid_cluster_tau', type=float, default=0.5,
                        help="C2: softmax temperature for similarity weighting. "
                             "Smaller = sharper clustering; large = ~FedAvg.")
    parser.add_argument('--stid_membank', action='store_true',
                        help="C1' (replaces FiLM): Federated Spatial Memory Bank. "
                             "Reconstruct each sensor's embedding by attention over "
                             "a SHARED (federated) bank of prototypes + a personal "
                             "residual, so tiny geographic clients draw on spatial "
                             "knowledge pooled across the whole network. Targets the "
                             "starved-embedding cause of the METR-LA loss.")
    parser.add_argument('--stid_membank_size', type=int, default=20,
                        help="C1': number of shared spatial prototypes (bank size K).")
    parser.add_argument('--stid_query_dim', type=int, default=8,
                        help="C1': dimension of the per-sensor query vector.")
    parser.add_argument('--stid_revin', action='store_true',
                        help="C-RevIN (Kim et al., ICLR'22): per-instance reversible "
                             "normalization of the signal channel. Normalize each "
                             "(sample,sensor) window by its own mean/std, predict, then "
                             "denormalize. Attacks within-window distribution shift of "
                             "non-stationary speed traffic. Stats are local (nothing "
                             "shared); the 2-scalar affine federates. Identity at init.")
    parser.add_argument('--stid_revin_mask', action='store_true',
                        help="RevIN refinement: compute per-window mean/std over VALID "
                             "entries only, excluding ~0 missing values (e.g. METR-LA's "
                             "~8%% dropouts) that otherwise distort the stats. No-op on "
                             "datasets without missing values.")
    parser.add_argument('--revin_affine_local', action='store_true',
                        help="ABLATION arm B: keep C-RevIN's gamma,beta per-client "
                             "instead of federating them. Tests whether sharing the "
                             "two scalars buys anything over plain per-client RevIN.")
    parser.add_argument('--revin_affine_frozen', action='store_true',
                        help="ABLATION arm C: hold gamma=1, beta=0 fixed. The "
                             "normalise/denormalise pair is exactly inverse, so this "
                             "makes C-RevIN pure per-window standardisation. If it "
                             "matches the learned affine, the two scalars are inert.")
    parser.add_argument('--stid_revin_thr', type=float, default=0.1,
                        help="Physical-scale threshold below which a value is treated "
                             "as missing for --stid_revin_mask (default 0.1).")
    # ---- KBS revision options -------------------------------------------- #
    parser.add_argument('--stid_revin_eps', type=float, default=1e-5,
                        help="C-RevIN variance floor in squared physical units: "
                             "sigma = sqrt(var + eps). Default 1e-5 (as submitted).")
    parser.add_argument('--revin_gamma_min', type=float, default=1e-3,
                        help="Floor on |gamma| in C-RevIN's inverse affine (division "
                             "only). Inactive while |gamma| >= this value.")
    parser.add_argument('--eval_model', type=str, default='broadcast',
                        choices=['broadcast', 'post_local'],
                        help="Geographic mode: which client model is scored. "
                             "'broadcast' (revision default) = server consensus for the "
                             "shared keys + the client's own node parameters, i.e. the "
                             "deployed model, as every baseline adapter scores. "
                             "'post_local' = the client model straight after local "
                             "training (the submitted version).")
    parser.add_argument('--masked_loss', action='store_true',
                        help="Exclude targets with |y| <= --loss_mask_thr (missing-"
                             "value sentinels) from the training loss.")
    parser.add_argument('--loss_mask_thr', type=float, default=0.1,
                        help="Validity threshold of --masked_loss (physical units).")
    parser.add_argument('--eval_mask_thr', type=float, default=0.1,
                        help="Validity threshold of the masked scores written to "
                             "result['scores'] (kept fixed at 0.1 for every table).")
    parser.add_argument('--select_masked', action='store_true',
                        help="Choose the best checkpoint (and drive the plateau LR "
                             "schedule) by the pooled masked validation MAE, i.e. the "
                             "headline rule with |y| > --eval_mask_thr, instead of the "
                             "client-averaged unmasked one. Geographic (local) mode. Used "
                             "with --masked_loss, whose models do not reproduce the "
                             "zero placeholders that the unmasked error rewards.")
    parser.add_argument('--stid_decomp', action='store_true',
                        help="C2: Federated Series Decomposition. Add explicit trend "
                             "(moving-avg) + seasonal (remainder) embeddings of the "
                             "signal to STID's time-series embedding. Supplies the "
                             "level-trajectory STID/RevIN lack. Zero-init -> starts as "
                             "plain STID; branches federate (decomposition learned "
                             "collaboratively). DLinear/Autoformer-grounded.")
    parser.add_argument('--stid_decomp_kernel', type=int, default=5,
                        help="C2: moving-average kernel for the trend component (odd).")
    parser.add_argument('--stid_moe', action='store_true',
                        help="C3: Federated Mixture-of-Experts. Replace the single "
                             "encoder with K SHARED expert encoders + a PER-CLIENT "
                             "softmax gate. Homogeneous clients concentrate on few "
                             "experts (no interference), heterogeneous clients mix. "
                             "Experts federate; gate stays personal. MoE-FL-grounded.")
    parser.add_argument('--stid_moe_experts', type=int, default=4,
                        help="C3: number of shared expert encoders K (default 4).")
    parser.add_argument('--agf_wfloor', type=float, default=0.0,
                        help="Lower bound on the AGF agreement weight (0 = none). "
                             "~0.7 stops estimator disagreement from throttling the "
                             "boundary injection.")
    parser.add_argument('--diag_edges', type=int, default=0,
                        help="Wiring diagnostic: print the per-estimate breakdown "
                             "(heuristic / SBAC / halo_A / halo_B / fused) for the "
                             "first N cut edges each round. 0 = off.")
    parser.add_argument('--verbose', action='store_true',
                        help="Echo per-round SBAC/AGF/FEEDBACK diagnostics to stdout. "
                             "Off by default: they are always recorded in the results "
                             "artifact, so the training log stays one line per round.")
    parser.add_argument('--run_tag', type=str, default='',
                        help="Variant tag folded into every artifact filename "
                             "(e.g. B1, C3, E7pseed, F1) so experiment-plan cells "
                             "sharing dataset+seed never overwrite each other. "
                             "Empty = current naming (Block A / main table).")
    parser.add_argument('--lr', dest='lr_override', type=float, default=0.0,
                        help="Override base learning rate (0 = use config/default 0.001).")
    parser.add_argument('--lr_decay_rounds', type=int, default=0,
                        help="Cosine LR decay horizon in rounds (0 = decay over all --rounds). "
                             "Set < rounds to decay LR early then fine-tune stably (geographic).")
    parser.add_argument('--lr_schedule', type=str, default='plateau',
                        choices=['cosine', 'plateau'],
                        help="LR schedule (geographic). 'cosine' = fixed decay; 'plateau' = adaptive "
                             "ReduceLROnPlateau (drops LR when validation stalls).")
    parser.add_argument('--lr_patience', type=int, default=5,
                        help="ReduceLROnPlateau: eval rounds with no improvement before dropping LR.")
    parser.add_argument('--lr_factor', type=float, default=0.5,
                        help="ReduceLROnPlateau: LR multiplier on plateau.")
    parser.add_argument('--results_json', type=str, default='',
                        help="Fixed results JSON path to APPEND this run's seed(s) into "
                             "(merge by seed). Use with one-seed-per-process runs to avoid the "
                             "cross-seed memory leak while still accumulating a combined summary.")
    args = parser.parse_args()

    dataset_name = args.config_dataset = os.path.basename(args.config).split('_')[0]

    print("=" * 60)
    print("FedGTFP: Federated Geographic Traffic Forecasting")
    print("=" * 60)
    print(f"  Partition strategy: {args.partition_strategy}")
    print(f"  Config: {args.config}")
    print(f"  Clients: {args.num_clients}, Rounds: {args.rounds}")
    print("=" * 60)

    if args.results_json:
        print("  [note] --results_json is deprecated; artifacts now go to "
              "fedgtfp_results/ (logs/results/prediction/horizon/per-client-horizon).")

    # -------------------- Statistical (Paper 1) path -------------------- #
    if args.partition_strategy == 'statistical':
        seeds = args.seeds if args.seeds else [args.seed]
        per_seed, _, _ = run_multi_seed(args, 'statistical', seeds)
        summary = _summary(per_seed)

        print("\n" + "=" * 60)
        print("STATISTICAL SUMMARY (this process)")
        print("=" * 60)
        print(f"Test MAE:  {summary['test_mae_mean']:.4f} +/- {summary['test_mae_std']:.4f} "
              f"CI95={summary['test_mae_ci_95']}")
        _print_per_horizon(summary)
        _print_artifact_locations('fedgtfp', dataset_name)
        return

    # -------------------- Geographic (Paper 2) path --------------------- #
    seeds = args.seeds if args.seeds else [args.seed]

    per_seed, partition_stats, _ = run_multi_seed(args, args.partition_strategy, seeds)
    summary = _summary(per_seed)

    # Optional paired statistical tests against a baseline strategy.
    if args.compare_with:
        print(f"\n{'='*60}\nPAIRED COMPARISON vs '{args.compare_with}'\n{'='*60}")
        base_per_seed, _, _ = run_multi_seed(args, args.compare_with, seeds)

        cur_maes = [r['test_mae'] for r in per_seed]
        base_maes = [r['test_mae'] for r in base_per_seed]
        tt = stats.ttest_rel(cur_maes, base_maes)
        try:
            wx = stats.wilcoxon(cur_maes, base_maes)
            wx_stat, wx_p = float(wx.statistic), float(wx.pvalue)
        except ValueError:
            # wilcoxon raises if all differences are zero.
            wx_stat, wx_p = float('nan'), float('nan')
        print(f"paired t-test:  t={float(tt.statistic):.4f}  p={float(tt.pvalue):.4g}")
        print(f"wilcoxon:       W={wx_stat:.4f}  p={wx_p:.4g}")

    if partition_stats is not None:
        print(f"\nPartition: sensors/client={partition_stats.get('sensors_per_client')}, "
              f"heterogeneity_ratio={partition_stats.get('heterogeneity_ratio')}, "
              f"cross_client_edges={partition_stats.get('total_cross_client_edges')}")

    print("\n" + "=" * 60)
    print("GEOGRAPHIC SUMMARY (this process)")
    print("=" * 60)
    print(f"Test MAE:  {summary['test_mae_mean']:.4f} +/- {summary['test_mae_std']:.4f} "
          f"CI95={summary['test_mae_ci_95']}")
    print(f"Test RMSE: {summary['test_rmse_mean']:.4f} +/- {summary['test_rmse_std']:.4f}")
    print(f"Test MAPE: {summary['test_mape_mean']:.2f}% +/- {summary['test_mape_std']:.2f}%")
    _print_per_horizon(summary)
    _print_artifact_locations('fedgtfp', dataset_name)


def _print_artifact_locations(model, dataset_name):
    """Print where the five standardized artifacts were written."""
    ds = results_io.dataset_tag(dataset_name)
    root = results_io.MODEL_ROOT
    print(f"\nArtifacts written under {root}/ for '{model}-{ds}-*':")
    print(f"  logs/                 per-round MAE/RMSE/MAPE/time/improvement")
    print(f"  results/              overall + per-seed + timing (+ combined summary)")
    print(f"  prediction/{model}/   y_true vs y_pred (.npz)")
    print(f"  horizon/{model}/      per-horizon + 15/30/45/60-min highlights")
    print(f"  per-client-horizon/{model}/  per-client per-horizon")


if __name__ == '__main__':
    main()
