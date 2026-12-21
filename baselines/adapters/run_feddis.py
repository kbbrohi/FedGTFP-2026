# -*- coding: utf-8 -*-
"""FedGTFP head-to-head adapter for FedDis (Federated Disentangled ST), streamlined.

FedDis splits each client's representation into a PERSONAL (local) and a GLOBAL
(federated) component via two AGCRN encoders, minimizing their mutual information
with a CLUB estimator; the global encoder's node-independent weights are FedAvg'd,
the personal encoder + node embeddings stay local. There is NO inter-client
coupling at forward time, so clients train INDEPENDENTLY (like FedGRU) and the
only federation is the selective FedAvg each round.

Runs under FedGTFP's protocol: same geographic partition + disjoint loaders +
12-step + local eval, normalized-space training (inverse-transform eval), and the
standardized 5 artifacts via lib.results_io. Streamlined scope: dual AGCRN + CLUB
+ federate-global (drops pattern-memory + attention aggregation).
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
from feddis_model import DisSTLite, fedavg_global

BASELINE = 'feddis'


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


def _to_agcrn(x):
    """(B, N, F, T) -> (B, T, N, F)."""
    return x.permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------- #
# Eval (per-client) -> local metrics + prediction bundle                      #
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
                Y, _, _ = cl(_to_agcrn(x.to(device)))      # (B, N, T) normalized
                preds.append((Y * std + mean).cpu().numpy())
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
# Federated training: independent per-client (pred + CLUB MI), FedAvg global  #
# --------------------------------------------------------------------------- #
def train_feddis(clients, client_datasets, args, device, mean, std, sensor_indices):
    for cl in clients:
        cl.to(device)
    # Main optimizers exclude CLUB params (CLUB has its own optimizer, as in FedDis).
    main_opts, club_opts = [], []
    for cl in clients:
        club_params = set(cl.club.parameters())
        main = [p for p in cl.parameters() if p not in club_params]
        main_opts.append(torch.optim.Adam(main, lr=args.lr))
        club_opts.append(torch.optim.Adam(cl.club.parameters(), lr=1e-3))
    loss_fn = torch.nn.L1Loss()
    C = len(clients)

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
                    xa = _to_agcrn(x.to(device))
                    yt = (y.to(device) - mean) / std
                    Y, S, D = cl(xa)
                    # CLUB: train the MI estimator a few steps on detached reps.
                    Sr = torch.nn.functional.normalize(S.reshape(-1, S.shape[-1]).detach(), dim=1)
                    Dr = torch.nn.functional.normalize(D.reshape(-1, D.shape[-1]).detach(), dim=1)
                    for _ in range(args.mi_steps):
                        club_opts[c].zero_grad()
                        ll = cl.club.learning_loss(Sr, Dr)
                        ll.backward()
                        club_opts[c].step()
                    # Main loss: prediction + MI minimization (CLUB upper bound).
                    main_opts[c].zero_grad()
                    Sr2 = torch.nn.functional.normalize(S.reshape(-1, S.shape[-1]), dim=1)
                    Dr2 = torch.nn.functional.normalize(D.reshape(-1, D.shape[-1]), dim=1)
                    mi = cl.club(Sr2, Dr2)
                    loss = loss_fn(Y, yt) + args.mi_w * mi
                    loss.backward()
                    main_opts[c].step()
        train_time = time.time() - t0

        fedavg_global(clients)   # FedAvg the global component; personal stays local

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
        npz_path, assignment, args.batch_size, device, shuffle=True,
        data_device=(None if args.data_device == 'auto' else args.data_device))
    sensor_indices = {cid: client_datasets[cid]['sensor_indices']
                      for cid in sorted(client_datasets)}
    mean = float(np.asarray(geo_mean).reshape(-1)[0])
    std = float(np.asarray(geo_std).reshape(-1)[0])

    horizon = cfg.getint('Data', 'num_for_predict', fallback=12)
    clients = [DisSTLite(num_nodes=client_datasets[c]['num_sensors'], dim_in=args.input_dim,
                         d_model=args.d_model, embed_dim=args.embed_dim, cheb_k=args.cheb_k,
                         layers=args.num_layers, horizon=horizon, out_dim=1)
               for c in sorted(client_datasets)]
    nparams = sum(p.numel() for p in clients[0].parameters())
    print(f"[feddis] {dataset} seed {seed}: {len(clients)} clients, horizon {horizon}, "
          f"client0 params {nparams:,}")

    (round_history, best_states, best_round, best_val,
     total_train, total_round) = train_feddis(
        clients, client_datasets, args, device, mean, std, sensor_indices)
    print(f"[feddis] scaler mean={mean:.3f} std={std:.3f} (normalized-space training)")

    if best_states is not None:
        for cl, st in zip(clients, best_states):
            cl.load_state_dict(st)
    test = _eval_local(clients, client_datasets, 'test', device, mean, std,
                       sensor_indices, collect_predictions=True)
    print(f"[feddis] Test MAE {test['mae_mean']:.4f} RMSE {test['rmse_mean']:.4f} "
          f"MAPE {test['mape_mean']:.2f}% (best val round {best_round})")

    n_rounds = max(1, len(round_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'partition_strategy': args.partition_strategy,
                   'inter_client': 'disentangle', 'evaluation_mode': 'local',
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
            'rounds': args.rounds, 'inter_client': 'disentangle'}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


def build_parser():
    p = argparse.ArgumentParser(description='Single-process FedDis baseline adapter')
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
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--d_model', type=int, default=64)
    p.add_argument('--embed_dim', type=int, default=10)
    p.add_argument('--cheb_k', type=int, default=2)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--input_dim', type=int, default=1)
    p.add_argument('--mi_w', type=float, default=0.01)   # MI-min weight
    p.add_argument('--mi_steps', type=int, default=3)    # CLUB estimator steps/batch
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
    print(f"[feddis] device={device}")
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
