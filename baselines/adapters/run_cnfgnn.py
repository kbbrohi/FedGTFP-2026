# -*- coding: utf-8 -*-
"""FedGTFP head-to-head adapter for CNFGNN (Meng et al., KDD 2021), streamlined.

CNFGNN = federated per-node temporal models + a SERVER GNN over the graph that
captures cross-node spatial dependency. This streamlined single-process version
(see cnfgnn_model) uses per-client GRU encoders + linear heads (FedAvg'd) and a
shared 2-layer DENSE GCN over the GLOBAL normalized adjacency; every client's
encodings are gathered onto the global graph each batch, the GCN propagates, and
each client decodes with [its temporal hidden, its spatial embedding].

Runs under FedGTFP's protocol: same geographic partition + disjoint loaders +
12-step + local eval, normalized-space training (inverse-transform eval), and the
standardized 5 artifacts via lib.results_io (is_baseline=True). The cross-node
GCN couples all clients per batch, so batches are time-aligned across clients
(shared shuffle permutation), as in the FedGTP adapter.
"""
import os
import sys
import time
import copy
import argparse
import configparser

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'baselines', 'implementations'))

from lib.geographic_partition import GeographicPartitioner
from lib.disjoint_data_loader import build_disjoint_client_loaders
from lib import results_io
from cnfgnn_model import NodeModel, DenseGCN, normalize_adj, joint_forward, fedavg_nodes

BASELINE = 'cnfgnn'


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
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


# --------------------------------------------------------------------------- #
# Data: FedGTFP loaders -> per-client full tensors (B, N_c, F, T)/(B, N_c, T) #
# --------------------------------------------------------------------------- #
def _stacked_split(client_datasets, split):
    cids = sorted(client_datasets.keys())
    return ([client_datasets[c][split].x for c in cids],
            [client_datasets[c][split].y for c in cids])


def _iter_batches(n, batch_size, shuffle, generator=None):
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


# --------------------------------------------------------------------------- #
# Eval (joint forward; per-client local metrics + prediction bundle)          #
# --------------------------------------------------------------------------- #
def _eval_local(nodes, gcn, xs, ys, global_idx, n_total, Ahat, batch_size, device,
                mean, std, sensor_indices, collect_predictions=False):
    for nd in nodes:
        nd.eval()
    gcn.eval()
    C = len(nodes)
    preds = [[] for _ in range(C)]
    labels = [[] for _ in range(C)]
    n = xs[0].shape[0]
    with torch.no_grad():
        for bidx in _iter_batches(n, batch_size, shuffle=False):
            src = [xs[c][bidx].to(device) for c in range(C)]
            out = joint_forward(nodes, gcn, src, global_idx, n_total, Ahat, device)
            for c in range(C):
                out_raw = out[c] * std + mean                  # (B, N_c, T) raw
                preds[c].append(out_raw.cpu().numpy())
                labels[c].append(ys[c][bidx].cpu().numpy())
    maes, rmses, mapes = [], [], []
    per_client_horizon = {}
    pch_list = []
    pred_blocks, true_blocks, node_client, node_sensor = [], [], [], []
    for c in range(C):
        p = np.concatenate(preds[c], 0)
        l = np.concatenate(labels[c], 0)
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
    out = {
        'mae_mean': float(np.mean(maes)), 'rmse_mean': float(np.mean(rmses)),
        'mape_mean': float(np.mean(mapes)),
        'per_horizon': horizon, 'per_client_horizon': per_client_horizon,
    }
    if collect_predictions:
        out['pred'] = {
            'y_true': np.concatenate(true_blocks, axis=1),
            'y_pred': np.concatenate(pred_blocks, axis=1),
            'client_of_node': np.asarray(node_client, dtype=np.int64),
            'sensor_ids': np.asarray(node_sensor, dtype=np.int64),
        }
    return out


# --------------------------------------------------------------------------- #
# Federated training: joint encoders + server GCN, FedAvg the node models      #
# --------------------------------------------------------------------------- #
def train_cnfgnn(nodes, gcn, train_xs, train_ys, val_xs, val_ys, global_idx, n_total,
                 Ahat, args, device, mean, std, sensor_indices, seed):
    for nd in nodes:
        nd.to(device)
    gcn.to(device)
    fedavg_nodes(nodes)   # shared node init
    node_opts = [torch.optim.Adam(nd.parameters(), lr=args.lr) for nd in nodes]
    gcn_opt = torch.optim.Adam(gcn.parameters(), lr=args.lr)
    loss_fn = torch.nn.L1Loss()
    C = len(nodes)
    n = train_xs[0].shape[0]
    gen = torch.Generator()

    round_history = []
    best_val = float('inf')
    best_states = None
    best_round = 0
    total_train_time = total_round_time = 0.0

    for rnd in range(args.rounds):
        r0 = time.time()
        for nd in nodes:
            nd.train()
        gcn.train()
        t0 = time.time()
        for _ep in range(args.local_epochs):
            gen.manual_seed(seed * 100000 + rnd * 100 + _ep)   # shared perm across clients
            for bidx in _iter_batches(n, args.batch_size, shuffle=True, generator=gen):
                src = [train_xs[c][bidx].to(device) for c in range(C)]
                tgt = [train_ys[c][bidx].to(device) for c in range(C)]
                for o in node_opts:
                    o.zero_grad()
                gcn_opt.zero_grad()
                out = joint_forward(nodes, gcn, src, global_idx, n_total, Ahat, device)
                loss = sum(loss_fn(out[c], (tgt[c] - mean) / std) for c in range(C))
                loss.backward()
                for o in node_opts:
                    o.step()
                gcn_opt.step()
        train_time = time.time() - t0

        fedavg_nodes(nodes)   # average node models (server GCN persists, shared)

        val = _eval_local(nodes, gcn, val_xs, val_ys, global_idx, n_total, Ahat,
                          args.batch_size, device, mean, std, sensor_indices)
        round_time = time.time() - r0
        total_train_time += train_time
        total_round_time += round_time

        monitor = val['mae_mean']
        prev_best = best_val
        is_best = monitor < best_val
        if is_best:
            best_val = monitor
            best_round = rnd + 1
            best_states = ([copy.deepcopy(nd.state_dict()) for nd in nodes],
                           copy.deepcopy(gcn.state_dict()))
        round_history.append({
            'round': rnd + 1, 'mae': val['mae_mean'], 'rmse': val['rmse_mean'],
            'mape': val['mape_mean'], 'time_s': float(round_time),
            'dmae': (None if prev_best == float('inf') else float(prev_best - monitor)),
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
    cfg = configparser.ConfigParser()
    cfg.read(args.config)
    dataset = os.path.basename(args.config).split('_')[0]
    points_per_hour = cfg.getint('Data', 'points_per_hour', fallback=12)

    def _abs(p):
        return p if (not p or os.path.isabs(p)) else os.path.join(_ROOT, p)

    adj_filename = _abs(cfg['Data']['adj_filename'])
    base = cfg['Data']['graph_signal_matrix_filename']
    if base.endswith('.npz'):
        base = base[:-4]
    h = cfg.getint('Training', 'num_of_hours', fallback=1)
    dd = cfg.getint('Training', 'num_of_days', fallback=1)
    w = cfg.getint('Training', 'num_of_weeks', fallback=1)
    npz_path = _abs(f"{base}_r{h}_d{dd}_w{w}_astcgn.npz")
    metadata_path = _abs(args.metadata_path
                         or cfg.get('Geographic', 'metadata_path', fallback=None) or None)

    torch.manual_seed(seed)
    np.random.seed(seed)

    sub = args.partition_strategy[len('geographic_'):]
    partitioner = GeographicPartitioner(
        dataset, num_clients=args.num_clients, strategy=sub,
        seed=args.partition_seed, min_sensors_per_client=args.min_sensors_per_client)
    partitioner.load_metadata(metadata_path=metadata_path, adj_path=adj_filename)
    assignment = partitioner.partition()

    client_datasets, geo_mean, geo_std = build_disjoint_client_loaders(
        npz_path, assignment, args.batch_size, device, shuffle=False,
        data_device=(None if args.data_device == 'auto' else args.data_device))
    sensor_indices = {cid: client_datasets[cid]['sensor_indices']
                      for cid in sorted(client_datasets)}
    mean = float(np.asarray(geo_mean).reshape(-1)[0])
    std = float(np.asarray(geo_std).reshape(-1)[0])

    # Global graph (from the partitioner) -> normalized dense adjacency on device.
    adj = np.asarray(partitioner.full_adj)
    n_total = adj.shape[0]
    if getattr(args, 'graph', 'full') == 'identity':
        # Graph-off control (KBS revision, R2 comment on graph dependence): the
        # server GCN propagates over self-loops only, so it sees no road graph.
        # Everything else (architecture, parameters, training) is unchanged.
        adj = np.zeros_like(adj)
        print('[cnfgnn] GRAPH OFF: server GCN uses self-loops only')
    Ahat = normalize_adj(adj).to(device)
    global_idx = [torch.tensor(sensor_indices[c], dtype=torch.long, device=device)
                  for c in sorted(client_datasets)]

    train_xs, train_ys = _stacked_split(client_datasets, 'train')
    val_xs, val_ys = _stacked_split(client_datasets, 'val')
    test_xs, test_ys = _stacked_split(client_datasets, 'test')
    horizon = cfg.getint('Data', 'num_for_predict', fallback=12)

    nodes = [NodeModel(in_dim=args.input_dim, hidden=args.hidden_size,
                       layers=args.num_layers, horizon=horizon, dropout=args.dropout)
             for _ in sorted(client_datasets)]
    gcn = DenseGCN(hidden=args.hidden_size, dropout=args.dropout)
    nparams = sum(p.numel() for p in nodes[0].parameters()) + sum(p.numel() for p in gcn.parameters())
    print(f"[cnfgnn] {dataset} seed {seed}: {len(nodes)} clients, N={n_total}, "
          f"horizon {horizon}, node+gcn params {nparams:,}")

    (round_history, best_states, best_round, best_val,
     total_train, total_round) = train_cnfgnn(
        nodes, gcn, train_xs, train_ys, val_xs, val_ys, global_idx, n_total, Ahat,
        args, device, mean, std, sensor_indices, seed)
    print(f"[cnfgnn] scaler mean={mean:.3f} std={std:.3f} (normalized-space training)")

    if best_states is not None:
        node_states, gcn_state = best_states
        for nd, st in zip(nodes, node_states):
            nd.load_state_dict(st)
        gcn.load_state_dict(gcn_state)
    test = _eval_local(nodes, gcn, test_xs, test_ys, global_idx, n_total, Ahat,
                       args.batch_size, device, mean, std, sensor_indices,
                       collect_predictions=True)
    print(f"[cnfgnn] Test MAE {test['mae_mean']:.4f} RMSE {test['rmse_mean']:.4f} "
          f"MAPE {test['mape_mean']:.2f}% (best val round {best_round})")

    n_rounds = max(1, len(round_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'partition_strategy': args.partition_strategy,
                   'inter_client': 'server_gnn', 'evaluation_mode': 'local',
                   'num_clients': args.num_clients, 'rounds': args.rounds,
                   'graph': getattr(args, 'graph', 'full')},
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
            'rounds': args.rounds, 'inter_client': 'server_gnn',
            'graph': getattr(args, 'graph', 'full'), 'lr': args.lr,
            'seed_list': list(args.seeds)}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


def build_parser():
    p = argparse.ArgumentParser(description='Single-process CNFGNN baseline adapter')
    p.add_argument('--config', required=True, help='Path to a *_fedgtfp.conf')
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
    p.add_argument('--hidden_size', type=int, default=64)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--input_dim', type=int, default=1)
    p.add_argument('--data_device', type=str, default='auto', choices=['auto', 'cpu'])
    p.add_argument('--graph', type=str, default='full', choices=['full', 'identity'],
                   help="'identity' removes the road graph from the server GCN "
                        "(self-loops only): the matched graph-off control.")
    return p


def _finalize_and_run(args, device=None):
    if isinstance(args.min_sensors_per_client, str):
        if args.min_sensors_per_client.lower() == 'auto':
            args.min_sensors_per_client = None
        else:
            args.min_sensors_per_client = int(args.min_sensors_per_client)
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[cnfgnn] device={device}")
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
