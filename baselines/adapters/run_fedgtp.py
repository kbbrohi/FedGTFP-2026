# -*- coding: utf-8 -*-
"""FedGTFP head-to-head adapter for FedGTP (KDD 2024), single-process.

Runs the faithful single-process FedGTP (baselines/implementations/fedgtp_model)
under FedGTFP's protocol:
  * SAME geographic partition (GeographicPartitioner, same partition_seed),
  * SAME disjoint per-client loaders / splits / 12-step horizon
    (lib.disjoint_data_loader.build_disjoint_client_loaders),
  * LOCAL evaluation (per-client, averaged), same MAE/RMSE/MAPE as FedGTFP,
  * the standardized 5 artifacts via lib.results_io (is_baseline=True).

Federated loop (mirrors model/BasicTrainer.Trainer.train):
  for round in rounds:
      for ep in local_epochs: train one pass (per-batch adptpolu EH-sum), val
      fedavg_shared(clients); reset optimizers
  test the best-val checkpoint; report per-horizon metrics.

Run (single process, on the server):
  python baselines/adapters/run_fedgtp.py \
      --config configurations/PEMS08_fedgtfp.conf --seeds 42 \
      --rounds 100 --local_epochs 1 --data_device cpu
"""
import os
import sys
import time
import copy
import argparse
import configparser

import numpy as np
import torch

# Project root on path so we can reuse FedGTFP's pipeline pieces.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'baselines', 'implementations'))

from lib.geographic_partition import GeographicPartitioner
from lib.disjoint_data_loader import build_disjoint_client_loaders
from lib import results_io
from fedgtp_model import FedGTPClient, joint_forward, fedavg_shared

BASELINE = 'fedgtp'


# --------------------------------------------------------------------------- #
# Metrics (match fedgtfp.FederatedGTFP._horizon_metrics)                      #
# --------------------------------------------------------------------------- #
def _metrics(pred, label, mask_thresh=10.0):
    """[mae, rmse, mape] on raw-scale arrays (MAPE ignores |label|<=thresh)."""
    mae = float(np.mean(np.abs(pred - label)))
    rmse = float(np.sqrt(np.mean((pred - label) ** 2)))
    mask = label > mask_thresh
    mape = (float(np.mean(np.abs((pred[mask] - label[mask]) / label[mask])) * 100)
            if mask.sum() > 0 else 0.0)
    return [mae, rmse, mape]


def _horizon_metrics(pred, label):
    """{'avg', 'per_horizon'} over (B, N, T) arrays (same shape convention as FedGTFP)."""
    T = pred.shape[-1]
    return {'avg': _metrics(pred, label),
            'per_horizon': [_metrics(pred[..., t], label[..., t]) for t in range(T)]}


# --------------------------------------------------------------------------- #
# Data: FedGTFP loaders -> AGCRN tensors (B, T, N, F)                          #
# --------------------------------------------------------------------------- #
def _astcgn_to_agcrn(x, y):
    """(B, N, F, T_in) / (B, N, T_out) -> source (B, T_in, N, F), target (B, T_out, N, 1)."""
    source = x.permute(0, 3, 1, 2).contiguous()        # (B, T_in, N, F)
    target = y.permute(0, 2, 1).unsqueeze(-1).contiguous()  # (B, T_out, N, 1)
    return source, target


def _stacked_split(client_datasets, split):
    """Per-client (x, y) full tensors for a split, as AGCRN-shaped tensors.

    Returns lists indexed by client id (sorted). All clients share the sample
    axis (same time windows), so batch b is time-aligned across clients.
    """
    cids = sorted(client_datasets.keys())
    xs, ys = [], []
    for c in cids:
        loader = client_datasets[c][split]
        s, t = _astcgn_to_agcrn(loader.x, loader.y)
        xs.append(s)
        ys.append(t)
    return xs, ys


# --------------------------------------------------------------------------- #
# Joint batch iteration (shared permutation => time-aligned across clients)   #
# --------------------------------------------------------------------------- #
def _iter_batches(n, batch_size, shuffle, generator=None):
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def _run_eval(clients, xs, ys, batch_size, device, mean, std):
    """Joint forward over a split; return concatenated (B, N_total, T) pred/label
    and per-client (pred, label) arrays. The model predicts in NORMALIZED space
    (FedGTP's design), so predictions are inverse-transformed to raw scale here;
    labels (ys) are already raw."""
    for cl in clients:
        cl.eval()
    C = len(clients)
    preds = [[] for _ in range(C)]
    labels = [[] for _ in range(C)]
    n = xs[0].shape[0]
    with torch.no_grad():
        for bidx in _iter_batches(n, batch_size, shuffle=False):
            src = [xs[c][bidx].to(device) for c in range(C)]
            out = joint_forward(clients, src)  # per-client (b, T, N_c, 1), normalized
            for c in range(C):
                out_raw = out[c] * std + mean
                preds[c].append(out_raw.squeeze(-1).permute(0, 2, 1).cpu().numpy())   # (b, N_c, T)
                labels[c].append(ys[c][bidx].squeeze(-1).permute(0, 2, 1).cpu().numpy())
    per_client = []
    for c in range(C):
        per_client.append((np.concatenate(preds[c], 0), np.concatenate(labels[c], 0)))
    return per_client


def _eval_local(clients, xs, ys, batch_size, device, sensor_indices, mean, std,
                collect_predictions=False):
    """Per-client local metrics (avg + per-horizon), averaged across clients,
    matching FedGTFP local eval. Optionally build the prediction bundle."""
    per_client = _run_eval(clients, xs, ys, batch_size, device, mean, std)
    maes, rmses, mapes = [], [], []
    per_client_horizon = {}
    pch_list = []
    pred_blocks, true_blocks, node_client, node_sensor = [], [], [], []
    for c, (p, l) in enumerate(per_client):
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
# Federated training (single process)                                         #
# --------------------------------------------------------------------------- #
def train_fedgtp(clients, train_xs, train_ys, val_xs, val_ys, args, device,
                 sensor_indices, seed, mean, std):
    """Run the FedGTP federated loop; return (round_history, best_eval_state).

    FedGTP's AGCRN trains in NORMALIZED space (matching the original), so the raw
    targets are normalized for the loss; eval inverse-transforms predictions.
    """
    for cl in clients:
        cl.to(device)
    opts = [torch.optim.Adam(cl.parameters(), lr=args.lr, eps=1e-8) for cl in clients]
    loss_fn = torch.nn.L1Loss()
    n = train_xs[0].shape[0]
    C = len(clients)

    round_history = []
    best_val = float('inf')
    best_states = None
    best_round = 0
    total_train_time = total_round_time = 0.0
    gen = torch.Generator()

    for rnd in range(args.rounds):
        r0 = time.time()
        for cl in clients:
            cl.train()
        t0 = time.time()
        for _ep in range(args.local_epochs):
            gen.manual_seed(seed * 100000 + rnd * 100 + _ep)  # shared perm across clients
            for bidx in _iter_batches(n, args.batch_size, shuffle=True, generator=gen):
                src = [train_xs[c][bidx].to(device) for c in range(C)]
                tgt = [train_ys[c][bidx].to(device) for c in range(C)]
                for o in opts:
                    o.zero_grad()
                out = joint_forward(clients, src)
                loss = sum(loss_fn(out[c], (tgt[c] - mean) / std) for c in range(C))
                loss.backward()
                for o in opts:
                    o.step()
        train_time = time.time() - t0

        # FedAvg shared params, then reset optimizers (matches BasicTrainer).
        fedavg_shared(clients)
        opts = [torch.optim.Adam(cl.parameters(), lr=args.lr, eps=1e-8) for cl in clients]

        # Validation (local, MAE-monitored).
        val = _eval_local(clients, val_xs, val_ys, args.batch_size, device,
                          sensor_indices, mean, std)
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
    return round_history, best_states, best_round, best_val, total_train_time, total_round_time


# --------------------------------------------------------------------------- #
# One seed end-to-end                                                         #
# --------------------------------------------------------------------------- #
def run_seed(args, seed, device):
    cfg = configparser.ConfigParser()
    cfg.read(args.config)
    dataset = os.path.basename(args.config).split('_')[0]
    num_of_vertices = cfg.getint('Data', 'num_of_vertices')
    points_per_hour = cfg.getint('Data', 'points_per_hour', fallback=12)

    # Config paths are relative to the PROJECT ROOT (fedgtfp.py runs from there);
    # run_baselines.py runs from baselines/, so resolve them against _ROOT.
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

    # SAME geographic partition as FedGTFP (partition is seed-invariant).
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
    # Train/val/test scaler (single-feature mean/std from the dataset). FedGTP
    # trains in normalized space; eval inverse-transforms to raw scale.
    mean = float(np.asarray(geo_mean).reshape(-1)[0])
    std = float(np.asarray(geo_std).reshape(-1)[0])

    train_xs, train_ys = _stacked_split(client_datasets, 'train')
    val_xs, val_ys = _stacked_split(client_datasets, 'val')
    test_xs, test_ys = _stacked_split(client_datasets, 'test')
    horizon = train_ys[0].shape[1]

    # Per-client FedGTP models. Match the original FedGTP init exactly
    # (client.py): xavier_uniform_ for dim>1 params, uniform_ for 1-D. This is
    # important for the adptpolu mechanism, which raises node embeddings to tensor
    # powers -- large (randn) embeddings make the injected term blow up.
    import torch.nn as nn

    def _init_like_fedgtp(model):
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.uniform_(p)

    clients = []
    for c in sorted(client_datasets):
        m = FedGTPClient(num_nodes=client_datasets[c]['num_sensors'],
                         input_dim=args.input_dim, rnn_units=args.rnn_units,
                         output_dim=1, horizon=horizon, num_layers=args.num_layers,
                         embed_dim=args.embed_dim, act_k=args.act_k)
        _init_like_fedgtp(m)
        clients.append(m)
    nparams = sum(p.numel() for p in clients[0].parameters())
    print(f"[fedgtp] {dataset} seed {seed}: {len(clients)} clients, "
          f"horizon {horizon}, client0 params {nparams:,}")

    (round_history, best_states, best_round, best_val,
     total_train, total_round) = train_fedgtp(
        clients, train_xs, train_ys, val_xs, val_ys, args, device, sensor_indices,
        seed, mean, std)
    print(f"[fedgtp] scaler mean={mean:.3f} std={std:.3f} (normalized-space training)")

    # Restore best-val checkpoint, then test (local).
    if best_states is not None:
        for cl, st in zip(clients, best_states):
            cl.load_state_dict(st)
    test = _eval_local(clients, test_xs, test_ys, args.batch_size, device,
                       sensor_indices, mean, std, collect_predictions=True)
    print(f"[fedgtp] Test MAE {test['mae_mean']:.4f} RMSE {test['rmse_mean']:.4f} "
          f"MAPE {test['mape_mean']:.2f}% (best val round {best_round})")

    n_rounds = max(1, len(round_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'partition_strategy': args.partition_strategy,
                   'inter_client': 'adptpolu', 'evaluation_mode': 'local',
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
            'rounds': args.rounds, 'inter_client': 'adptpolu'}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


def build_parser():
    p = argparse.ArgumentParser(description='Single-process FedGTP baseline adapter')
    p.add_argument('--config', required=True, help='Path to a *_fedgtfp.conf')
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--local_epochs', type=int, default=2)  # FedGTP paper R_l=2
    p.add_argument('--num_clients', type=int, default=10)
    p.add_argument('--partition_strategy', type=str, default='geographic_kmeans')
    p.add_argument('--partition_seed', type=int, default=42)
    p.add_argument('--min_sensors_per_client', default='auto')
    p.add_argument('--metadata_path', type=str, default=None)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--rnn_units', type=int, default=64)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--embed_dim', type=int, default=2)
    p.add_argument('--act_k', type=int, default=2)
    p.add_argument('--input_dim', type=int, default=1)
    p.add_argument('--data_device', type=str, default='auto', choices=['auto', 'cpu'])
    return p


def _finalize_and_run(args, device=None):
    """Normalize args, pick the device, and run every seed."""
    # Match fedgtfp.py: 'auto' -> None (partitioner auto-computes); digits -> int.
    if isinstance(args.min_sensors_per_client, str):
        if args.min_sensors_per_client.lower() == 'auto':
            args.min_sensors_per_client = None
        else:
            args.min_sensors_per_client = int(args.min_sensors_per_client)
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[fedgtp] device={device}")
    for seed in args.seeds:
        run_seed(args, seed, device)


def run(config, seeds, rounds, device=None, **overrides):
    """Programmatic entry point (used by run_baselines.py dispatch).

    Builds the adapter's arg namespace from its own defaults, applies overrides
    (e.g. num_clients, local_epochs, data_device), then runs all seeds.
    """
    argv = ['--config', str(config), '--rounds', str(rounds), '--seeds']
    argv += [str(s) for s in seeds]
    args = build_parser().parse_args(argv)
    for k, v in overrides.items():
        if v is not None and hasattr(args, k):
            setattr(args, k, v)
    _finalize_and_run(args, device)


def main():
    args = build_parser().parse_args()
    _finalize_and_run(args)


if __name__ == '__main__':
    main()
