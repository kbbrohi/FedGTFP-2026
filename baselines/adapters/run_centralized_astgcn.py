# -*- coding: utf-8 -*-
"""Centralized ASTGCN baseline for FedGTFP (Paper 2).

Trains a single ASTGCN on ALL sensors' data pooled together — no geographic
partition, no federation.  This is the centralized upper-bound reference:
optimal performance with no privacy or communication constraints.

Uses FedGTFP's *_fedgtfp.conf for all data paths and ASTGCN hyperparams
(nb_block, K, nb_chev_filter, nb_time_filter are already in [Training]).
Epoch-based training (not FL rounds) with best-val checkpoint.

Convention (same as all FedGTFP adapters):
    - Input x: already z-score normalised (from *_astcgn.npz)
    - Target y: raw values (from *_astcgn.npz)
    - Training loss: L1 on normalised y  → yt = (y - mean) / std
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
from torch.utils.data import DataLoader, TensorDataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'baselines', 'implementations'))

from lib import results_io
from astgcn_model import make_astgcn, load_adj

BASELINE = 'astgcn_centralized'


# --------------------------------------------------------------------------- #
# Data loading                                                                #
# --------------------------------------------------------------------------- #
def _load_data(npz_path, batch_size, data_device=None):
    """Load pre-processed astcgn.npz → (train/val/test loaders, mean, std)."""
    d = np.load(npz_path)
    # Channel 0 only (speed/flow), already z-score normalised
    train_x = d['train_x'][:, :, 0:1, :].astype(np.float32)   # (B, N, 1, T)
    train_y = d['train_target'].astype(np.float32)              # (B, N, T) raw
    val_x   = d['val_x'][:, :, 0:1, :].astype(np.float32)
    val_y   = d['val_target'].astype(np.float32)
    test_x  = d['test_x'][:, :, 0:1, :].astype(np.float32)
    test_y  = d['test_target'].astype(np.float32)
    mean_val = float(d['mean'].reshape(-1)[0])
    std_val  = float(d['std'].reshape(-1)[0])

    def _loader(x, y, shuffle):
        tx, ty = torch.from_numpy(x), torch.from_numpy(y)
        if data_device is not None:
            tx, ty = tx.to(data_device), ty.to(data_device)
        return DataLoader(TensorDataset(tx, ty), batch_size=batch_size, shuffle=shuffle)

    return (_loader(train_x, train_y, True),
            _loader(val_x,   val_y,   False),
            _loader(test_x,  test_y,  False),
            mean_val, std_val)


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
# Eval                                                                        #
# --------------------------------------------------------------------------- #
def _eval(model, loader, device, mean, std, collect_predictions=False):
    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)                                    # (B, N, T) normalised
            preds.append((out * std + mean).cpu().numpy())    # inverse-transform
            labs.append(y.numpy())
    p = np.concatenate(preds, 0)
    l = np.concatenate(labs, 0)
    hm = _horizon_metrics(p, l)
    out = {'mae': hm['avg'][0], 'rmse': hm['avg'][1], 'mape': hm['avg'][2],
           'per_horizon': hm['per_horizon']}
    if collect_predictions:
        out['pred'] = p
        out['true'] = l
    return out


# --------------------------------------------------------------------------- #
# Training (epoch-based)                                                      #
# --------------------------------------------------------------------------- #
def _train(model, train_loader, val_loader, device, mean, std, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_history = []
    best_val = float('inf')
    best_state = None
    best_epoch = 0
    total_train_time = total_epoch_time = 0.0

    for ep in range(epochs):
        e0 = time.time()
        model.train()
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            yt = (y - mean) / std          # normalise target
            out = model(x)                 # (B, N, T_out) normalised
            F.l1_loss(out, yt).backward()
            opt.step()
            opt.zero_grad()
        train_time = time.time() - t0

        val = _eval(model, val_loader, device, mean, std)
        epoch_time = time.time() - e0
        total_train_time += train_time
        total_epoch_time += epoch_time

        prev_best = best_val
        is_best = val['mae'] < best_val
        if is_best:
            best_val = val['mae']
            best_epoch = ep + 1
            best_state = copy.deepcopy(model.state_dict())

        epoch_history.append({
            'round': ep + 1, 'mae': val['mae'], 'rmse': val['rmse'],
            'mape': val['mape'], 'time_s': float(epoch_time),
            'dmae': (None if prev_best == float('inf')
                     else float(prev_best - val['mae'])),
            'is_best': bool(is_best),
        })
        print(f"Epoch {ep+1:>3}/{epochs} | {epoch_time:6.1f}s "
              f"(train {train_time:5.1f}s) | val MAE {val['mae']:8.4f} "
              f"RMSE {val['rmse']:8.4f} MAPE {val['mape']:6.2f}%"
              + ("   <- best" if is_best else ""))

    return epoch_history, best_state, best_epoch, best_val, total_train_time, total_epoch_time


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

    nb_block        = cfg.getint('Training', 'nb_block',        fallback=2)
    K               = cfg.getint('Training', 'K',               fallback=3)
    nb_chev_filter  = cfg.getint('Training', 'nb_chev_filter',  fallback=64)
    nb_time_filter  = cfg.getint('Training', 'nb_time_filter',  fallback=64)
    in_channels     = cfg.getint('Training', 'in_channels',     fallback=1)
    epochs          = cfg.getint('Training', 'epochs',          fallback=100)
    lr              = cfg.getfloat('Training', 'learning_rate', fallback=0.001)

    torch.manual_seed(seed)
    np.random.seed(seed)

    data_device = None if args.data_device == 'auto' else torch.device(args.data_device)
    train_loader, val_loader, test_loader, mean, std = _load_data(
        npz_path, args.batch_size, data_device)

    # Infer len_input and horizon from a sample batch
    sample_x, sample_y = next(iter(train_loader))
    len_input = sample_x.shape[-1]   # T
    horizon   = sample_y.shape[-1]   # T_out

    adj_mx = load_adj(adj_path, num_of_vertices)
    model  = make_astgcn(device, nb_block, in_channels, K, nb_chev_filter, nb_time_filter,
                         time_strides=h, adj_mx=adj_mx, num_for_predict=horizon,
                         len_input=len_input, num_of_vertices=num_of_vertices)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[astgcn_centralized] {dataset} seed {seed}: N={num_of_vertices}, "
          f"len_input={len_input}, horizon={horizon}, params {n_params:,}")

    (epoch_history, best_state, best_epoch, best_val,
     total_train, total_epoch) = _train(
        model, train_loader, val_loader, device, mean, std, epochs, lr)
    print(f"[astgcn_centralized] scaler mean={mean:.3f} std={std:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    N   = num_of_vertices
    test = _eval(model, test_loader, device, mean, std, collect_predictions=True)
    print(f"[astgcn_centralized] Test MAE {test['mae']:.4f} RMSE {test['rmse']:.4f} "
          f"MAPE {test['mape']:.2f}% (best epoch {best_epoch})")

    n_ep = max(1, len(epoch_history))
    seed_artifact = {
        'seed': int(seed), 'points_per_hour': points_per_hour,
        'header': {'model': BASELINE, 'dataset': dataset, 'seed': int(seed),
                   'evaluation_mode': 'global', 'inter_client': 'none',
                   'num_clients': 1, 'rounds': epochs},
        'rounds': epoch_history,
        'footer': {'best_val_mae': round(best_val, 4), 'best_epoch': best_epoch,
                   'test_mae': round(test['mae'], 4), 'test_rmse': round(test['rmse'], 4),
                   'test_mape': round(test['mape'], 4),
                   'total_train_time_sec': round(total_train, 2),
                   'total_epoch_time_sec': round(total_epoch, 2),
                   'avg_epoch_time_sec': round(total_epoch / n_ep, 2)},
        'result': {'val_mae': float(best_val), 'test_mae': float(test['mae']),
                   'test_rmse': float(test['rmse']), 'test_mape': float(test['mape']),
                   'total_train_time_sec': round(total_train, 2),
                   'avg_round_time_sec': round(total_epoch / n_ep, 2),
                   'points_per_hour': points_per_hour},
        'pred': {
            'y_true': test['true'],
            'y_pred': test['pred'],
            'client_of_node': np.full(N, -1, dtype=np.int64),  # -1 = centralized
            'sensor_ids': np.arange(N, dtype=np.int64),
        },
        'horizon': test['per_horizon'],
        'per_client_horizon': {0: test['per_horizon']},         # global model as "client 0"
    }
    meta = {'dataset': dataset, 'evaluation_mode': 'global',
            'num_clients': 1, 'epochs': epochs, 'inter_client': 'none'}
    results_io.write_run(BASELINE, dataset, meta, [seed_artifact], is_baseline=True)
    print(f"[artifacts] wrote {BASELINE}-{results_io.dataset_tag(dataset)}-seed{seed} "
          f"under {results_io.BASELINE_ROOT}/")


# --------------------------------------------------------------------------- #
# Entry points                                                                #
# --------------------------------------------------------------------------- #
def build_parser():
    import argparse
    p = argparse.ArgumentParser(description='Centralized ASTGCN baseline adapter')
    p.add_argument('--config', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--epochs', type=int, default=None,
                   help='Override epochs (else read from config).')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--data_device', type=str, default='auto', choices=['auto', 'cpu'])
    return p


def _finalize_and_run(args, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[astgcn_centralized] device={device}")
    for seed in args.seeds:
        run_seed(args, seed, device)


def run(config, seeds, rounds, device=None, **overrides):
    """Called by run_baselines.py.  `rounds` is mapped to epochs."""
    argv = ['--config', str(config), '--seeds'] + [str(s) for s in seeds]
    args = build_parser().parse_args(argv)
    # run_baselines passes `rounds`; treat as epochs for centralized
    args.epochs = rounds
    for k, v in overrides.items():
        if v is not None and hasattr(args, k):
            setattr(args, k, v)
    _finalize_and_run(args, device)


def main():
    _finalize_and_run(build_parser().parse_args())


if __name__ == '__main__':
    main()
