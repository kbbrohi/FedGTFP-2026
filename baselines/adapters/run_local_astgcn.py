# -*- coding: utf-8 -*-
"""Local-only ASTGCN baseline for FedGTFP (Paper 2).

Each geographically-partitioned client trains its own ASTGCN on its local
sensors with NO federation — weights are never shared.  This is the lower-bound
reference: it shows how much geographic federation (FedGTFP) actually helps
over independent per-region models.

Protocol:
    - Same geographic partition + disjoint loaders as FedGTFP
    - Each client's ASTGCN uses the subgraph adj restricted to its sensors
    - FL round structure (rounds × local_epochs) but aggregation step skipped
    - Local evaluation, 5-artifact output via lib.results_io

Convention (same as all FedGTFP adapters):
    - Input x: z-score normalised (from *_astcgn.npz)
    - Training loss: L1 on normalised y
    - Evaluation: inverse-transform prediction → pred * std + mean
"""
import os
import sys
import time
import copy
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
from astgcn_model import make_astgcn, load_adj

BASELINE = 'astgcn_local'


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #
def _metrics(pred, label, mask_thresh=10.0):
    mae  = float(np.mean(np.abs(pred - label)))
    rmse = float(np.sqrt(np.mean((pred - label) ** 2)))
    mask = label > mask_thresh
    mape = (float(np.mean(np.abs((pred[mask] - label[mask]) / label[mask])) * 100)
            if mask.sum() > 0 else 0.0)
    return [mae, rmse, mape]


def _horizon_metrics(pred, label):
    T = pred.shape[-1]
    return {'avg': _metrics(pred, label),
            'per_horizon': [_metrics(pred[..., t], label[..., t]) for t in range(T)]}


# --------------------------------------------------------------------------- #
# Eval (per-client local)                                                     #
# --------------------------------------------------------------------------- #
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
                # x: (B, N_c, 1, T) — disjoint_data_loader gives (B, N_c, F, T)
                out = cl(x.to(device))                               # (B, N_c, T_out) norm.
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
# Local-only training: FL round structure, no aggregation                     #
# --------------------------------------------------------------------------- #
def _train_local(clients, client_datasets, args, device, mean, std, sensor_indices,
                 full_adj, in_channels, nb_block, K, nb_chev_filter, nb_time_filter,
                 time_strides, len_input, horizon):
    for cl in clients:
        cl.to(device)
    opts = [torch.optim.Adam(cl.parameters(), lr=args.lr) for cl in clients]

    round_history = []
    best_val = float('inf')
    best_states = None
    best_round = 0
    total_train_time = total_round_time = 0.0

    for rnd in range(args.rounds):
        r0 = time.time()
        for cl in clients:
            cl.train()
        t0 = time.time()
        for c, cl in enumerate(clients):
            for _ep in range(args.local_epochs):
                for x, y in client_datasets[c]['train']:
                    # x: (B, N_c, 1, T) already normalised; y: (B, N_c, T) raw
                    yt = (y.to(device) - mean) / std
                    out = cl(x.to(device))             # (B, N_c, T_out) normalised
                    F.l1_loss(out, yt).backward()
                    opts[c].step()
                    opts[c].zero_grad()
        train_time = time.time() - t0
        # No aggregation — each client keeps its own weights

        val = _eval_local(clients, client_datasets, 'val', device, mean, std,
                          sensor_indices)
        round_time = time.time() - r0
        total_train_time += train_time
        total_round_time += round_time

        prev_best = best_val
        is_best = val['mae_mean'] < best_val
        if is_best:
            best_val = val['mae_mean']
            best_round = rnd + 1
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
# One seed                                                                    #
# --------------------------------------------------------------------------- #
def run_seed(args, seed, device):
    cfg = configparser.ConfigParser()
    cfg.read(args.config)
    dataset = os.path.basename(args.config).split('_')[0]
    points_per_hour = cfg.getint('Data', 'points_per_hour', fallback=12)
    num_of_vertices = cfg.getint('Data', 'num_of_vertices')

    def _abs(p):
        return p if (not p or os.path.isabs(p)) else os.path.join(_ROOT, p)

    adj_path = _abs(cfg['Data']['adj_filename'])
    base = cfg['Data']['graph_signal_matrix_filename']
    if base.endswith('.npz'):
        base = base[:-4]
    h  = cfg.getint('Training', 'num_of_hours', fallback=1)
    dd = cfg.getint('Training', 'num_of_days',  fallback=1)
    w  = cfg.getint('Training', 'num_of_weeks', fallback=1)
    npz_path = _abs(f"{base}_r{h}_d{dd}_w{w}_astcgn.npz")
    metadata_path = _abs(args.metadata_path
                         or cfg.get('Geographic', 'metadata_path', fallback=None) or None)

    nb_block        = cfg.getint('Training', 'nb_block',        fallback=2)
    K               = cfg.getint('Training', 'K',               fallback=3)
    nb_chev_filter  = cfg.getint('Training', 'nb_chev_filter',  fallback=64)
    nb_time_filter  = cfg.getint('Training', 'nb_time_filter',  fallback=64)
    in_channels     = cfg.getint('Training', 'in_channels',     fallback=1)

    torch.manual_seed(seed)
    np.random.seed(seed)

    sub = args.partition_strategy[len('geographic_'):]
    partitioner = GeographicPartitioner(
        dataset, num_clients=args.num_clients, strategy=sub,
        seed=args.partition_seed, min_sensors_per_client=args.min_sensors_per_client)
    partitioner.load_metadata(metadata_path=metadata_path, adj_path=adj_path)
    assignment = partitioner.partition()

    data_device = None if args.data_device == 'auto' else args.data_device
    client_datasets, geo_mean, geo_std = build_disjoint_client_loaders(
        npz_path, assignment, args.batch_size, device, shuffle=True,
        data_device=data_device)
    sensor_indices = {cid: client_datasets[cid]['sensor_indices']
                      for cid in sorted(client_datasets)}
    mean = float(np.asarray(geo_mean).reshape(-1)[0])
    std  = float(np.asarray(geo_std).reshape(-1)[0])

    # Infer len_input and horizon from a sample batch
    sample_x, sample_y = next(iter(client_datasets[0]['train']))
    len_input = sample_x.shape[-1]   # T
    horizon   = sample_y.shape[-1]   # T_out

    full_adj = load_adj(adj_path, num_of_vertices)

    # Build per-client ASTGCN using the client's subgraph adj
    clients = []
    for c in sorted(client_datasets):
        idx = np.array(sensor_indices[c])
        adj_c = full_adj[np.ix_(idx, idx)]
        N_c = len(idx)
        cl = make_astgcn(device, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
                         time_strides=h, adj_mx=adj_c, num_for_predict=horizon,
                         len_input=len_input, num_of_vertices=N_c)
        clients.append(cl)

    n_params = sum(p.numel() for p in clients[0].parameters())
    print(f"[astgcn_local] {dataset} seed {seed}: {len(clients)} clients, "
          f"horizon {horizon}, client0 N={len(sensor_indices[0])} params {n_params:,}")

    (round_history, best_states, best_round, best_val,
     total_train, total_round) = _train_local(
        clients, client_datasets, args, device, mean, std, sensor_indices,
        full_adj, in_channels, nb_block, K, nb_chev_filter, nb_time_filter,
        time_strides=h, len_input=len_input, horizon=horizon)
    print(f"[astgcn_local] scaler mean={mean:.3f} std={std:.3f}")

    if best_states is not None:
        for cl, st in zip(clients, best_states):
            cl.load_state_dict(st)
    test = _eval_local(clients, client_datasets, 'test', device, mean, std,
                       sensor_indices, collect_predictions=True)
    print(f"[astgcn_local] Test MAE {test['mae_mean']:.4f} RMSE {test['rmse_mean']:.4f} "
          f"MAPE {test['mape_mean']:.2f}% (best val round {best_round})")

    n_rounds = max(1, len(round_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'partition_strategy': args.partition_strategy,
                   'inter_client': 'none', 'evaluation_mode': 'local',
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
            'rounds': args.rounds, 'inter_client': 'none'}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


# --------------------------------------------------------------------------- #
# Entry points                                                                #
# --------------------------------------------------------------------------- #
def build_parser():
    import argparse
    p = argparse.ArgumentParser(description='Local-only ASTGCN baseline adapter')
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
        if args.min_sensors_per_client.lower() == 'auto':
            args.min_sensors_per_client = None
        else:
            args.min_sensors_per_client = int(args.min_sensors_per_client)
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[astgcn_local] device={device}")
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
