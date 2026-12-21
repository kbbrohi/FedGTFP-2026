# -*- coding: utf-8 -*-
"""FedGTFP head-to-head adapter for NeighborFL (Lu et al., ACM JATS 2026), streamlined.

NeighborFL is an individualized FL scheme: each device keeps its OWN model and
aggregates only with a dynamically chosen set of "favorite neighbors", selected
by distance + error feedback (try the next-closest candidate each round, keep it
if it lowers validation error, drop the worst-reputation neighbor when error
keeps rising). Original is per-sensor + TensorFlow + online; this adapts it to
FedGTFP's protocol:

  * device = our 10 geographic CLIENTS (they share models, not data),
  * online -> our static split; selection driven by per-client VAL error,
  * candidates ordered by distance between CLIENT CENTROIDS in the partitioner's
    coordinate space (lat/lng where available, spectral embedding otherwise -- so
    it works for PEMS04/PEMS08 too),
  * streamlined backbone: per-node LSTM + linear head on our z-score pipeline
    (normalized-space training, inverse-transform eval) -- see neighborfl_model.
  * LOCAL eval + the standardized 5 artifacts via lib.results_io (is_baseline).

Each client's deployed model is the FedAvg of {itself} U {its favorite neighbors}.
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
from neighborfl_model import NeighborFLNet

BASELINE = 'neighborfl'


# --------------------------------------------------------------------------- #
# Metrics (match fedgtfp.FederatedGTFP._horizon_metrics)                      #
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
# Weight averaging + cheap val-MAE on an arbitrary weight set                 #
# --------------------------------------------------------------------------- #
def _avg_state_dicts(sds):
    keys = list(sds[0].keys())
    return {k: sum(sd[k] for sd in sds) / len(sds) for k in keys}


def _val_mae(template, weights, val_loader, device, mean, std):
    """Load `weights` into a scratch model and return raw-scale val MAE."""
    template.load_state_dict(weights)
    template.eval()
    num = den = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            out = template(x.to(device)) * std + mean      # (B, N, T) raw
            num += float(np.abs(out.cpu().numpy() - y.cpu().numpy()).sum())
            den += y.numel()
    return num / max(1.0, den)


# --------------------------------------------------------------------------- #
# Eval (per-client personalized model) -> local metrics + prediction bundle   #
# --------------------------------------------------------------------------- #
def _eval_local(clients, client_datasets, split, device, mean, std, sensor_indices,
                collect_predictions=False):
    maes, rmses, mapes = [], [], []
    per_client_horizon = {}
    pch_list = []
    pred_blocks, true_blocks, node_client, node_sensor = [], [], [], []
    for c, cl in enumerate(clients):
        cl.eval()
        preds, labs = [], []
        with torch.no_grad():
            for x, y in client_datasets[c][split]:
                out = cl(x.to(device)) * std + mean        # raw scale
                preds.append(out.cpu().numpy())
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
# NeighborFL training: per-client LSTM + error-driven favorite-neighbor agg   #
# --------------------------------------------------------------------------- #
def train_neighborfl(clients, client_datasets, centroids, args, device, mean, std,
                     sensor_indices):
    C = len(clients)
    for cl in clients:
        cl.to(device)
    # Shared global init (all clients start identical).
    init_sd = {k: v.clone() for k, v in clients[0].state_dict().items()}
    for cl in clients:
        cl.load_state_dict(init_sd)
    opts = [torch.optim.Adam(cl.parameters(), lr=args.lr) for cl in clients]
    loss_fn = torch.nn.L1Loss()
    template = NeighborFLNet(num_features=args.input_dim, hidden_size=args.hidden_size,
                             num_layers=args.num_layers,
                             num_for_predict=clients[0].projection.out_features,
                             dropout=args.dropout).to(device)

    # Candidate neighbors per client: all others, ordered close -> far by centroid.
    cand_order = {}
    for c in range(C):
        others = [d for d in range(C) if d != c]
        cand_order[c] = sorted(others, key=lambda d: float(np.linalg.norm(centroids[c] - centroids[d])))
    next_cand = {c: 0 for c in range(C)}
    favs = {c: set() for c in range(C)}
    rep = {c: {} for c in range(C)}
    err_records = {c: [] for c in range(C)}

    round_history = []
    best_val = float('inf')
    best_states = None
    best_round = 0
    total_train_time = total_round_time = 0.0

    for rnd in range(args.rounds):
        r0 = time.time()
        # 1) Local training: each client trains its (personalized) model on its data.
        for c, cl in enumerate(clients):
            cl.train()
            for _ep in range(args.local_epochs):
                for x, y in client_datasets[c]['train']:
                    x = x.to(device); y = y.to(device)
                    opts[c].zero_grad()
                    loss = loss_fn(cl(x), (y - mean) / std)
                    loss.backward()
                    opts[c].step()
        local_w = [{k: v.clone() for k, v in cl.state_dict().items()} for cl in clients]
        train_time = time.time() - r0

        # 2) Per-client neighbor selection + aggregation (error-driven).
        for c in range(C):
            vloader = client_datasets[c]['val']
            cur = _avg_state_dicts([local_w[c]] + [local_w[n] for n in favs[c]])
            err_cur = _val_mae(template, cur, vloader, device, mean, std)
            err_records[c].append(err_cur)
            added = False
            for _ in range(args.num_neighbors_try):
                if next_cand[c] >= len(cand_order[c]):
                    break
                n = cand_order[c][next_cand[c]]; next_cand[c] += 1
                if n in favs[c]:
                    continue
                tent = _avg_state_dicts([local_w[c]] + [local_w[m] for m in favs[c]] + [local_w[n]])
                err_new = _val_mae(template, tent, vloader, device, mean, std)
                diff = err_cur - err_new
                rep[c][n] = rep[c].get(n, 0.0) + diff
                if diff > 0:
                    favs[c].add(n); added = True
            # Error-driven removal: val error rising for `remove_rounds` and no add.
            if (not added and len(err_records[c]) > args.remove_rounds and favs[c]):
                last = err_records[c][-(args.remove_rounds + 1):]
                if all(a < b for a, b in zip(last, last[1:])):
                    worst = min(favs[c], key=lambda m: rep[c].get(m, 0.0))
                    favs[c].discard(worst)
            agg = _avg_state_dicts([local_w[c]] + [local_w[n] for n in favs[c]])
            clients[c].load_state_dict(agg)   # deploy personalized model

        val = _eval_local(clients, client_datasets, 'val', device, mean, std, sensor_indices)
        round_time = time.time() - r0
        total_train_time += train_time
        total_round_time += round_time

        monitor = val['mae_mean']
        prev_best = best_val
        is_best = monitor < best_val
        if is_best:
            best_val = monitor
            best_round = rnd + 1
            best_states = [copy.deepcopy(cl.state_dict()) for cl in clients]
        round_history.append({
            'round': rnd + 1, 'mae': val['mae_mean'], 'rmse': val['rmse_mean'],
            'mape': val['mape_mean'], 'time_s': float(round_time),
            'dmae': (None if prev_best == float('inf') else float(prev_best - monitor)),
            'is_best': bool(is_best),
        })
        favsz = float(np.mean([len(favs[c]) for c in range(C)]))
        print(f"Round {rnd+1:>3}/{args.rounds} | {round_time:6.1f}s "
              f"(train {train_time:5.1f}s) | local MAE {val['mae_mean']:8.4f} "
              f"RMSE {val['rmse_mean']:8.4f} MAPE {val['mape_mean']:6.2f}% "
              f"| avg favs {favsz:.1f}" + ("   <- best" if is_best else ""))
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
        npz_path, assignment, args.batch_size, device, shuffle=True,
        data_device=(None if args.data_device == 'auto' else args.data_device))
    sensor_indices = {cid: client_datasets[cid]['sensor_indices']
                      for cid in sorted(client_datasets)}
    mean = float(np.asarray(geo_mean).reshape(-1)[0])
    std = float(np.asarray(geo_std).reshape(-1)[0])

    # Client centroids in the partitioner's coordinate space (lat/lng or spectral),
    # used to order candidate neighbors close -> far.
    coords = np.asarray(partitioner.coords)
    centroids = [coords[np.asarray(sensor_indices[c], dtype=int)].mean(axis=0)
                 for c in sorted(client_datasets)]

    horizon = cfg.getint('Data', 'num_for_predict', fallback=12)
    clients = [NeighborFLNet(num_features=args.input_dim, hidden_size=args.hidden_size,
                             num_layers=args.num_layers, num_for_predict=horizon,
                             dropout=args.dropout)
               for _ in sorted(client_datasets)]
    nparams = sum(p.numel() for p in clients[0].parameters())
    print(f"[neighborfl] {dataset} seed {seed}: {len(clients)} clients, "
          f"horizon {horizon}, client0 params {nparams:,}")

    (round_history, best_states, best_round, best_val,
     total_train, total_round) = train_neighborfl(
        clients, client_datasets, centroids, args, device, mean, std, sensor_indices)
    print(f"[neighborfl] scaler mean={mean:.3f} std={std:.3f} (normalized-space training)")

    if best_states is not None:
        for cl, st in zip(clients, best_states):
            cl.load_state_dict(st)
    test = _eval_local(clients, client_datasets, 'test', device, mean, std,
                       sensor_indices, collect_predictions=True)
    print(f"[neighborfl] Test MAE {test['mae_mean']:.4f} RMSE {test['rmse_mean']:.4f} "
          f"MAPE {test['mape_mean']:.2f}% (best val round {best_round})")

    n_rounds = max(1, len(round_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'partition_strategy': args.partition_strategy,
                   'inter_client': 'fav_neighbors', 'evaluation_mode': 'local',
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
            'rounds': args.rounds, 'inter_client': 'fav_neighbors'}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


def build_parser():
    p = argparse.ArgumentParser(description='Single-process NeighborFL baseline adapter')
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
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--input_dim', type=int, default=1)
    # NeighborFL selection knobs (paper defaults).
    p.add_argument('--num_neighbors_try', type=int, default=1)
    p.add_argument('--remove_rounds', type=int, default=1)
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
    print(f"[neighborfl] device={device}")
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
