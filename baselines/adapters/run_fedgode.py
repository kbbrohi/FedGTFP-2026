# -*- coding: utf-8 -*-
"""FedGTFP head-to-head adapter for FedGODE (Al-Huthaifi et al. 2024), single-process.

FedGODE = a dual-graph Spatio-Temporal Graph ODE (ODEGCN) backbone trained
federated. We import the REAL ODE backbone from the authors' repository
(baselines/repositories/FedGODE/models/model.py) via a thin wrapper and run it
under FedGTFP's protocol:

  * SAME geographic partition + disjoint per-client loaders / splits / 12-step,
  * normalized-space training (raw targets normalized; eval inverse-transformed),
  * LOCAL evaluation, same MAE/RMSE/MAPE,
  * the standardized 5 artifacts via lib.results_io (is_baseline=True).

Design decisions (approved):
  (1) Input length: feed the full 36-step history; the ODE block's temporal
      dimension follows it (a 1-line repo change to STGCNBlock, was hardcoded 12).
  (2) Semantic graph A_se = spatial graph A_sp (no per-client DTW).
  (3) Aggregation: FedAvg (average). Because clients own disjoint subgraphs with
      different N_c, only the SHAPE-MATCHED node-independent parameters are
      averaged (ODE dynamics weights w/d/w2/d2, temporal convolutions, prediction
      head -- i.e. the ODE backbone); the node-dependent bits (per-node diffusion
      coefficient alpha, BatchNorm-over-nodes) stay local, exactly as FedGTFP
      keeps node-dependent params client-local.
  (4) model.py GCN cuda hardcode made device-agnostic (that class is unused here).
  (5) Local evaluation.

Run as its OWN cell (not run_baselines --all) so the FedGODE 'models' package
does not collide with another repo's 'models' package in the same process.

  python baselines/adapters/run_fedgode.py --config configurations/PEMS08_fedgtfp.conf \
      --seeds 42 --rounds 100 --local_epochs 1 --num_clients 10
"""
import os
import sys
import time
import copy
import random
import configparser

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'baselines', 'implementations'))

from lib.geographic_partition import GeographicPartitioner
from lib.disjoint_data_loader import build_disjoint_client_loaders
from lib import results_io
from astgcn_model import load_adj   # reuse the project's adjacency loader

BASELINE = 'fedgode'
_FEDGODE_REPO = os.path.join(_ROOT, 'baselines', 'repositories', 'FedGODE')


# --------------------------------------------------------------------------- #
# Lazy, isolated import of the real ODE backbone                              #
# --------------------------------------------------------------------------- #
_ODEGCN = None


def _get_odegcn():
    """Import ODEGCN from the FedGODE repo, isolated from other 'models' packages.

    When launched via run_baselines.py the ``baselines/`` directory is on
    sys.path and contains a *regular* ``models`` package (baselines/models/ with
    __init__.py). A regular package always beats FedGODE's *namespace* ``models``
    package regardless of sys.path order, so a plain ``from models.model import
    ODEGCN`` binds to baselines/models -- which has no model.py -- and raises
    ``No module named 'models.model'``. We therefore drop any sys.path entry that
    exposes a competing regular ``models`` package for the duration of the import
    (restoring it afterwards) and purge the module cache on the way in and out.
    """
    global _ODEGCN
    if _ODEGCN is None:
        def _purge_models():
            for m in [k for k in list(sys.modules)
                      if k == 'models' or k.startswith('models.')]:
                del sys.modules[m]

        _purge_models()
        saved_path = list(sys.path)
        # A regular `models` package on any of these entries would shadow
        # FedGODE's namespace `models`; remove them just for this import.
        sys.path[:] = [p for p in sys.path
                       if not os.path.isfile(os.path.join(p, 'models', '__init__.py'))]
        sys.path.insert(0, _FEDGODE_REPO)
        try:
            from models.model import ODEGCN
        finally:
            sys.path[:] = saved_path
            _purge_models()
        _ODEGCN = ODEGCN
    return _ODEGCN


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    # cuDNN autotuner ON + deterministic OFF. FedGODE's temporal convs are
    # *dilated* Conv2d, whose deterministic/no-benchmark cuDNN path is
    # pathologically slow (the real cause of ~600s train/round -- not the ODE
    # solver, which the Euler rewrite left byte-identical). Input shapes are
    # fixed per client, so benchmark=True autotunes once per shape and reuses.
    # RNG-level reproducibility is preserved; only the conv algorithm choice is
    # non-deterministic, which is standard for multi-seed baselines reported as
    # mean +/- std.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_normalized_adj(A):
    """FedGODE's degree-normalised adjacency (copied to avoid importing
    utils.utils, which pulls in fastdtw)."""
    alpha = 0.8
    A = np.asarray(A, dtype=np.float64)
    D = np.array(np.sum(A, axis=1)).reshape((-1,))
    D[D <= 1e-4] = 1e-4
    diag = np.reciprocal(np.sqrt(D))
    A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A), diag.reshape((1, -1)))
    A_reg = alpha / 2 * (np.eye(A.shape[0]) + A_wave)
    return torch.from_numpy(A_reg.astype(np.float32))


def _fwd(cl, x):
    """Our loaders give x = (B, N_c, F, T); ODEGCN wants (B, N_c, T, F)."""
    return cl(x.permute(0, 1, 3, 2).contiguous())


# --------------------------------------------------------------------------- #
# Metrics + per-client local evaluation (matches the sibling adapters)        #
# --------------------------------------------------------------------------- #
def _metrics(pred, label, mask_thresh=10.0):
    mae = float(np.mean(np.abs(pred - label)))
    rmse = float(np.sqrt(np.mean((pred - label) ** 2)))
    mask = label > mask_thresh
    mape = (float(np.mean(np.abs((pred[mask] - label[mask]) / label[mask])) * 100)
            if mask.sum() > 0 else 0.0)
    return [mae, rmse, mape]


def _horizon_metrics(pred, label):
    T = pred.shape[-1]
    return {'avg': _metrics(pred, label),
            'per_horizon': [_metrics(pred[..., t], label[..., t]) for t in range(T)]}


def _eval_local(clients, client_datasets, split, device, mean, std, sensor_indices,
                collect_predictions=False):
    maes, rmses, mapes, pch_list = [], [], [], []
    per_client_horizon = {}
    pred_blocks, true_blocks, node_client, node_sensor = [], [], [], []
    for c, cl in enumerate(clients):
        cl.eval()
        preds, labs = [], []
        with torch.no_grad():
            for x, y in client_datasets[c][split]:
                out = _fwd(cl, x.to(device))               # (B, N_c, T_out) normalised
                preds.append((out * std + mean).cpu().numpy())
                labs.append(y.cpu().numpy())
        p = np.concatenate(preds, 0)
        l = np.concatenate(labs, 0)
        hm = _horizon_metrics(p, l)
        maes.append(hm['avg'][0]); rmses.append(hm['avg'][1]); mapes.append(hm['avg'][2])
        per_client_horizon[int(c)] = hm['per_horizon']
        pch_list.append(hm['per_horizon'])
        if collect_predictions:
            pred_blocks.append(p); true_blocks.append(l)
            node_client.extend([int(c)] * len(sensor_indices[c]))
            node_sensor.extend([int(s) for s in sensor_indices[c]])
    T = len(pch_list[0])
    horizon = [[float(np.mean([ph[t][m] for ph in pch_list])) for m in range(3)]
               for t in range(T)]
    out = {'mae_mean': float(np.mean(maes)), 'rmse_mean': float(np.mean(rmses)),
           'mape_mean': float(np.mean(mapes)),
           'per_horizon': horizon, 'per_client_horizon': per_client_horizon}
    if collect_predictions:
        out['pred'] = {
            'y_true': np.concatenate(true_blocks, axis=1),
            'y_pred': np.concatenate(pred_blocks, axis=1),
            'client_of_node': np.asarray(node_client, dtype=np.int64),
            'sensor_ids':     np.asarray(node_sensor,  dtype=np.int64),
        }
    return out


# --------------------------------------------------------------------------- #
# FedAvg over the shape-matched (node-independent) parameters only            #
# --------------------------------------------------------------------------- #
def fedavg_shared(clients):
    """Average only the parameters whose shape is identical across all clients
    (the ODE backbone, temporal convs, prediction head). Node-dependent params
    (alpha, BatchNorm-over-nodes) differ in size per subgraph and stay local."""
    sds = [cl.state_dict() for cl in clients]
    agg = {}
    for k in sds[0]:
        shapes = {tuple(sd[k].shape) for sd in sds}
        if len(shapes) == 1:
            agg[k] = sum(sd[k].float() for sd in sds) / len(sds)
    for cl in clients:
        sd = cl.state_dict()
        for k, v in agg.items():
            sd[k] = v.to(sd[k].dtype)
        cl.load_state_dict(sd)
    return len(agg), len(sds[0])


# --------------------------------------------------------------------------- #
# Federated training                                                          #
# --------------------------------------------------------------------------- #
def train_fedgode(clients, client_datasets, args, device, mean, std, sensor_indices):
    for cl in clients:
        cl.to(device)
    fedavg_shared(clients)                       # shared init for backbone params
    opts = [torch.optim.Adam(cl.parameters(), lr=args.lr) for cl in clients]

    round_history = []
    best_val = float('inf'); best_states = None; best_round = 0
    total_train_time = total_round_time = 0.0

    for rnd in range(args.rounds):
        r0 = time.time()
        for cl in clients:
            cl.train()
        t0 = time.time()
        for c, cl in enumerate(clients):
            for _ep in range(args.local_epochs):
                for x, y in client_datasets[c]['train']:
                    yt = (y.to(device) - mean) / std
                    out = _fwd(cl, x.to(device))           # (B, N_c, T_out) normalised
                    opts[c].zero_grad()
                    F.l1_loss(out, yt).backward()
                    opts[c].step()
        train_time = time.time() - t0

        fedavg_shared(clients)                   # aggregate backbone + broadcast

        val = _eval_local(clients, client_datasets, 'val', device, mean, std, sensor_indices)
        round_time = time.time() - r0
        total_train_time += train_time; total_round_time += round_time

        prev_best = best_val
        is_best = val['mae_mean'] < best_val
        if is_best:
            best_val = val['mae_mean']; best_round = rnd + 1
            best_states = [copy.deepcopy(cl.state_dict()) for cl in clients]
        round_history.append({
            'round': rnd + 1, 'mae': val['mae_mean'], 'rmse': val['rmse_mean'],
            'mape': val['mape_mean'], 'time_s': float(round_time),
            'dmae': (None if prev_best == float('inf') else float(prev_best - val['mae_mean'])),
            'is_best': bool(is_best),
        })
        print(f"Round {rnd+1:>3}/{args.rounds} | {round_time:6.1f}s "
              f"(train {train_time:5.1f}s) | local MAE {val['mae_mean']:8.4f} "
              f"RMSE {val['rmse_mean']:8.4f} MAPE {val['mape_mean']:6.2f}%"
              + ("   <- best" if is_best else ""))
    return (round_history, best_states, best_round, best_val,
            total_train_time, total_round_time)


# --------------------------------------------------------------------------- #
# One seed end-to-end                                                         #
# --------------------------------------------------------------------------- #
def run_seed(args, seed, device):
    ODEGCN = _get_odegcn()
    cfg = configparser.ConfigParser(); cfg.read(args.config)
    dataset = os.path.basename(args.config).split('_')[0]
    points_per_hour = cfg.getint('Data', 'points_per_hour', fallback=12)
    num_of_vertices = cfg.getint('Data', 'num_of_vertices')

    def _abs(p):
        return p if (not p or os.path.isabs(p)) else os.path.join(_ROOT, p)

    adj_path = _abs(cfg['Data']['adj_filename'])
    base = cfg['Data']['graph_signal_matrix_filename']
    if base.endswith('.npz'):
        base = base[:-4]
    h = cfg.getint('Training', 'num_of_hours', fallback=1)
    dd = cfg.getint('Training', 'num_of_days', fallback=1)
    w = cfg.getint('Training', 'num_of_weeks', fallback=1)
    npz_path = _abs(f"{base}_r{h}_d{dd}_w{w}_astcgn.npz")
    metadata_path = _abs(args.metadata_path
                         or cfg.get('Geographic', 'metadata_path', fallback=None) or None)

    set_seed(seed)

    sub = args.partition_strategy[len('geographic_'):]
    partitioner = GeographicPartitioner(
        dataset, num_clients=args.num_clients, strategy=sub,
        seed=args.partition_seed, min_sensors_per_client=args.min_sensors_per_client)
    partitioner.load_metadata(metadata_path=metadata_path, adj_path=adj_path)
    assignment = partitioner.partition()

    data_device = None if args.data_device == 'auto' else args.data_device
    client_datasets, geo_mean, geo_std = build_disjoint_client_loaders(
        npz_path, assignment, args.batch_size, device, shuffle=True, data_device=data_device)
    sensor_indices = {cid: client_datasets[cid]['sensor_indices'] for cid in sorted(client_datasets)}
    mean = float(np.asarray(geo_mean).reshape(-1)[0])
    std = float(np.asarray(geo_std).reshape(-1)[0])

    sample_x, sample_y = next(iter(client_datasets[0]['train']))
    len_input = sample_x.shape[-1]      # T = 36
    horizon = sample_y.shape[-1]        # T_out = 12
    in_channels = sample_x.shape[2]     # F = 1

    full_adj = load_adj(adj_path, num_of_vertices)

    # Per-client ODEGCN on the client's subgraph; A_se = A_sp (decision 2).
    clients = []
    for c in sorted(client_datasets):
        idx = np.array(sensor_indices[c])
        A = get_normalized_adj(full_adj[np.ix_(idx, idx)]).to(device)
        cl = ODEGCN(num_nodes=len(idx), num_features=in_channels,
                    num_timesteps_input=len_input, num_timesteps_output=horizon,
                    A_sp_hat=A, A_se_hat=A)
        clients.append(cl)

    n_params = sum(p.numel() for p in clients[0].parameters())
    print(f"[fedgode] {dataset} seed {seed}: {len(clients)} clients, his {len_input} "
          f"horizon {horizon}, client0 N={len(sensor_indices[0])} params {n_params:,}")

    (round_history, best_states, best_round, best_val,
     total_train, total_round) = train_fedgode(
        clients, client_datasets, args, device, mean, std, sensor_indices)
    print(f"[fedgode] scaler mean={mean:.3f} std={std:.3f} (normalized-space training)")

    if best_states is not None:
        for cl, st in zip(clients, best_states):
            cl.load_state_dict(st)
    test = _eval_local(clients, client_datasets, 'test', device, mean, std,
                       sensor_indices, collect_predictions=True)
    print(f"[fedgode] Test MAE {test['mae_mean']:.4f} RMSE {test['rmse_mean']:.4f} "
          f"MAPE {test['mape_mean']:.2f}% (best val round {best_round})")

    n_rounds = max(1, len(round_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'partition_strategy': args.partition_strategy,
                   'inter_client': 'graph_ode', 'evaluation_mode': 'local',
                   'num_clients': args.num_clients, 'rounds': args.rounds},
        'rounds': round_history,
        'footer': {'best_val_mae': round(best_val, 4), 'best_round': best_round,
                   'test_mae': round(test['mae_mean'], 4),
                   'test_rmse': round(test['rmse_mean'], 4),
                   'test_mape': round(test['mape_mean'], 4),
                   'total_train_time_sec': round(total_train, 2),
                   'total_round_time_sec': round(total_round, 2),
                   'avg_round_time_sec': round(total_round / n_rounds, 2)},
        'result': {'val_mae': float(best_val), 'test_mae': float(test['mae_mean']),
                   'test_rmse': float(test['rmse_mean']), 'test_mape': float(test['mape_mean']),
                   'total_train_time_sec': round(total_train, 2),
                   'avg_round_time_sec': round(total_round / n_rounds, 2),
                   'points_per_hour': points_per_hour},
        'pred': test['pred'],
        'horizon': test['per_horizon'],
        'per_client_horizon': test['per_client_horizon'],
    }
    meta = {'dataset': dataset, 'partition_strategy': args.partition_strategy,
            'num_clients': args.num_clients, 'evaluation_mode': 'local',
            'rounds': args.rounds, 'inter_client': 'graph_ode'}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


# --------------------------------------------------------------------------- #
# Entry points                                                                #
# --------------------------------------------------------------------------- #
def build_parser():
    import argparse
    p = argparse.ArgumentParser(description='Single-process FedGODE baseline adapter')
    p.add_argument('--config', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--local_epochs', type=int, default=1)
    p.add_argument('--num_clients', type=int, default=10)
    p.add_argument('--partition_strategy', type=str, default='geographic_kmeans')
    p.add_argument('--partition_seed', type=int, default=42)
    p.add_argument('--min_sensors_per_client', default='auto')
    p.add_argument('--metadata_path', type=str, default=None)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--data_device', type=str, default='auto', choices=['auto', 'cpu'])
    return p


def _finalize_and_run(args, device=None):
    if isinstance(args.min_sensors_per_client, str):
        args.min_sensors_per_client = (None if args.min_sensors_per_client.lower() == 'auto'
                                       else int(args.min_sensors_per_client))
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[fedgode] device={device}")
    for seed in args.seeds:
        run_seed(args, seed, device)


def run(config, seeds, rounds, device=None, **overrides):
    argv = ['--config', str(config), '--rounds', str(rounds), '--seeds']
    argv += [str(s) for s in seeds]
    args = build_parser().parse_args(argv)
    for k, v in overrides.items():
        if v is not None and hasattr(args, k):
            setattr(args, k, v)
    _finalize_and_run(args, device)


def main():
    _finalize_and_run(build_parser().parse_args())


if __name__ == '__main__':
    main()
