# -*- coding: utf-8 -*-
"""Timestamp and missing-value audit of the windowed archives (KBS revision).

Answers three reviewer requests with numbers taken from the archives the runs
actually load (``<base>_r1_d1_w1_astcgn.npz``):

1. Timestamp checks (R2, P14). Every sample stores its label-start index t.
   The input is three 12-step blocks, [t-2016, t-2004) (same clock hour one
   week earlier), [t-288, t-276) (one day earlier) and [t-12, t) (the last
   hour); the target is [t, t+12). The script verifies, from the stored data,
   that the recent block equals the series just before t and never the target,
   that no training or validation target index reaches into the test targets,
   and reports the exact boundaries between the chronological splits.

2. Missing values (R2, P4). The series is rebuilt from the stored targets
   (physical units). Entries with |x| <= tau are counted, split into isolated
   zeros (run length 1, the candidates for genuine near-zero readings), short
   runs, runs of at least one hour, and entries that fall in network-wide
   outages (>= 50% of sensors invalid at the same step).

3. Window statistics (R2, P4 and P9). For every sample and sensor the script
   counts the valid input entries and the standard deviation of the valid
   ones, giving the share of entirely invalid input windows (the floored-count
   fallback) and of near-constant windows (sigma below 0.1 and 1 unit), whose
   C-RevIN scale sits at the variance floor.

Usage (on a server, from the project root):
    python tools/audit_data.py --datasets PEMS04 PEMS08 METR-LA PEMS-BAY
Writes results/revision/audit_<DATASET>.json and prints a summary.
"""
import argparse
import configparser
import json
import os

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PPH = 12
WEEK, DAY, H = 7 * 24 * PPH, 24 * PPH, 12


def archive_path(dataset):
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(_ROOT, 'configurations', '%s_fedgtfp.conf' % dataset))
    base = cfg['Data']['graph_signal_matrix_filename']
    if base.endswith('.npz'):
        base = base[:-4]
    path = '%s_r1_d1_w1_astcgn.npz' % base
    return path if os.path.isabs(path) else os.path.join(_ROOT, path)


def input_index(t):
    """(S, 36) input indices of samples with label start t, in archive order."""
    t = np.asarray(t).reshape(-1, 1)
    blk = np.arange(H).reshape(1, -1)
    return np.concatenate([t - WEEK + blk, t - DAY + blk, t - H + blk], axis=1)


def runs_of(mask_1d):
    """Lengths of consecutive True runs in a 1-D boolean array."""
    m = np.concatenate([[False], mask_1d, [False]]).astype(np.int8)
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return ends - starts


def audit(dataset, tau=0.1, n_check=400, seed=0):
    path = archive_path(dataset)
    z = np.load(path)
    ts = {k: np.asarray(z['%s_timestamp' % k]).reshape(-1).astype(np.int64)
          for k in ('train', 'val', 'test')}
    tg = {k: np.asarray(z['%s_target' % k], dtype=np.float32) for k in ('train', 'val', 'test')}
    mean = float(np.asarray(z['mean']).reshape(-1)[0])
    std = float(np.asarray(z['std']).reshape(-1)[0])
    N = tg['train'].shape[1]
    out = {'dataset': dataset, 'archive': os.path.basename(path), 'sensors': int(N),
           'tau': tau, 'input_blocks': ['t-2016..t-2005 (week)', 't-288..t-277 (day)',
                                        't-12..t-1 (recent)'], 'target': 't..t+11'}

    # ---- rebuild the series: targets first, then the input history ----------
    t_all = np.concatenate([ts[k] for k in ('train', 'val', 'test')])
    lo, hi = int(t_all.min()) - WEEK, int(t_all.max()) + H
    S = np.full((hi - lo, N), np.nan, dtype=np.float32)
    for k in ('train', 'val', 'test'):
        for j in range(H):
            S[ts[k] - lo + j] = tg[k][:, :, j]
    from_targets = ~np.isnan(S).any(axis=1)
    X = {}
    for k in ('train', 'val', 'test'):
        X[k] = z['%s_x' % k]
        for c0 in range(0, ts[k].size, 1024):
            ii = input_index(ts[k][c0:c0 + 1024]) - lo                     # (s, 36)
            v = X[k][c0:c0 + 1024, :, 0, :] * std + mean                     # (s, N, 36)
            flat_i = ii.reshape(-1)
            flat_v = v.transpose(0, 2, 1).reshape(-1, N)
            empty = np.isnan(S[flat_i]).any(axis=1)
            S[flat_i[empty]] = flat_v[empty]
    covered = ~np.isnan(S).any(axis=1)

    # ---- 1. timestamps ------------------------------------------------------
    chk = {}
    for k in ('train', 'val', 'test'):
        chk[k] = {'samples': int(ts[k].size), 'label_start_min': int(ts[k].min()),
                  'label_start_max': int(ts[k].max()),
                  'sorted': bool(np.all(np.diff(ts[k]) > 0))}
    tr_max_target = int(ts['train'].max()) + H - 1
    va_max_target = int(ts['val'].max()) + H - 1
    te_min_target = int(ts['test'].min())
    chk['train_target_max'] = tr_max_target
    chk['val_target_max'] = va_max_target
    chk['test_target_min'] = te_min_target
    chk['gap_train_to_test_steps'] = te_min_target - tr_max_target - 1
    chk['gap_val_to_test_steps'] = te_min_target - va_max_target - 1
    chk['train_val_target_overlap_steps'] = max(0, tr_max_target - int(ts['val'].min()) + 1)
    chk['train_targets_end_before_test_targets'] = bool(tr_max_target < te_min_target)
    chk['val_test_target_overlap_steps'] = max(0, va_max_target - te_min_target + 1)
    chk['train_inputs_end_before_test_targets'] = bool(int(ts['train'].max()) - 1 < te_min_target)
    # input indices strictly before the label start, by construction; verify
    # against the stored inputs (recent block == series before t, != target).
    rng = np.random.default_rng(seed)
    data_ok, n_cmp, n_leak = True, 0, 0
    for k in ('train', 'val', 'test'):
        x = X[k]
        idx = rng.choice(ts[k].size, size=min(n_check, ts[k].size), replace=False)
        for i in idx:
            t = int(ts[k][i])
            ii = input_index([t])[0]
            assert ii.max() < t, (dataset, k, t)
            rec = x[i, :, 0, -H:] * std + mean            # (N, 12) physical
            pos = np.arange(t - H, t) - lo
            if pos.min() >= 0 and from_targets[pos].all():
                n_cmp += 1
                if not np.allclose(rec, S[pos].T, atol=1e-2 * max(1.0, std)):
                    data_ok = False
            tpos = np.arange(t, t + H) - lo
            if np.allclose(rec, S[tpos].T, atol=1e-6) and not np.allclose(S[pos].T, S[tpos].T):
                n_leak += 1
    chk['recent_block_matches_series_before_t'] = bool(data_ok)
    chk['recent_block_samples_compared'] = int(n_cmp)
    chk['samples_whose_input_equals_target'] = int(n_leak)
    out['timestamps'] = chk

    # ---- 2. missing values on the rebuilt series ----------------------------
    Sc = S[from_targets]
    inv = np.abs(Sc) <= tau
    n_inv = int(inv.sum())
    run_hist = {'1': 0, '2-11': 0, '12-287': 0, '>=288': 0}
    for j in range(N):
        for L in runs_of(inv[:, j]):
            if L == 1:
                run_hist['1'] += int(L)
            elif L < 12:
                run_hist['2-11'] += int(L)
            elif L < 288:
                run_hist['12-287'] += int(L)
            else:
                run_hist['>=288'] += int(L)
    frac_net = inv.mean(axis=1)
    outage = frac_net >= 0.5
    out['missing'] = {
        'steps_covered': int(Sc.shape[0]),
        'invalid_fraction': float(inv.mean()),
        'invalid_entries': n_inv,
        'share_by_run_length': {k: (v / n_inv if n_inv else 0.0) for k, v in run_hist.items()},
        'share_in_network_outages': float(inv[outage].sum() / n_inv) if n_inv else 0.0,
        'outage_steps': int(outage.sum()),
        'near_zero_valid_fraction': {str(c): float(((np.abs(Sc) > tau) & (np.abs(Sc) <= c)).mean())
                                     for c in (1.0, 5.0)},
    }

    # ---- 3. window statistics ----------------------------------------------
    win = {}
    for k in ('train', 'test'):
        allinv = lowsd01 = lowsd1 = halfinv = tot = 0
        tinv = 0
        for c0 in range(0, ts[k].size, 512):
            t = ts[k][c0:c0 + 512]
            ii = input_index(t) - lo                       # (s, 36)
            okrow = (ii.min(axis=1) >= 0)
            ii, t = ii[okrow], t[okrow]
            if ii.size == 0:
                continue
            V = S[ii]                                       # (s, 36, N)
            valid = np.abs(V) > tau
            valid &= ~np.isnan(V)
            cnt = valid.sum(axis=1)                         # (s, N)
            mu = np.where(valid, V, 0).sum(axis=1) / np.maximum(cnt, 1)
            var = (np.where(valid, (V - mu[:, None, :]) ** 2, 0)).sum(axis=1) / np.maximum(cnt, 1)
            sd = np.sqrt(var)
            tot += cnt.size
            allinv += int((cnt == 0).sum())
            halfinv += int((cnt < 18).sum())
            lowsd01 += int(((cnt > 0) & (sd < 0.1)).sum())
            lowsd1 += int(((cnt > 0) & (sd < 1.0)).sum())
            tt = tg[k][c0:c0 + 512][okrow]
            tinv += int((np.abs(tt) <= tau).sum())
        win[k] = {'windows': int(tot),
                  'all_inputs_invalid': allinv / tot if tot else None,
                  'half_or_more_inputs_invalid': halfinv / tot if tot else None,
                  'valid_sd_below_0.1': lowsd01 / tot if tot else None,
                  'valid_sd_below_1': lowsd1 / tot if tot else None,
                  'invalid_target_fraction': tinv / (tot * H) if tot else None}
    out['windows'] = win
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['PEMS04', 'PEMS08', 'METR-LA', 'PEMS-BAY'])
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--out_dir', default=os.path.join(_ROOT, 'results', 'revision'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for ds in args.datasets:
        try:
            res = audit(ds, tau=args.tau)
        except Exception as e:
            print('[%s] FAILED: %s' % (ds, e))
            continue
        with open(os.path.join(args.out_dir, 'audit_%s.json' % ds), 'w') as fh:
            json.dump(res, fh, indent=1)
        t, m, w = res['timestamps'], res['missing'], res['windows']
        print('\n== %s ==' % ds)
        print('  splits (label-start index): train %d..%d | val %d..%d | test %d..%d'
              % (t['train']['label_start_min'], t['train']['label_start_max'],
                 t['val']['label_start_min'], t['val']['label_start_max'],
                 t['test']['label_start_min'], t['test']['label_start_max']))
        print('  train targets end before test targets: %s (gap %d steps); '
              'val/test target overlap %d steps; train/val overlap %d steps'
              % (t['train_targets_end_before_test_targets'], t['gap_train_to_test_steps'],
                 t['val_test_target_overlap_steps'], t['train_val_target_overlap_steps']))
        print('  recent block == series before t: %s (%d samples); input == target: %d'
              % (t['recent_block_matches_series_before_t'], t['recent_block_samples_compared'],
                 t['samples_whose_input_equals_target']))
        print('  invalid %.4f | by run length %s | in outages %.3f'
              % (m['invalid_fraction'],
                 {k: round(v, 3) for k, v in m['share_by_run_length'].items()},
                 m['share_in_network_outages']))
        for k, v in w.items():
            if not v['windows']:
                continue
            print('  %s windows: all-invalid %.4f, >=half invalid %.4f, sd<0.1 %.4f, sd<1 %.4f, '
                  'invalid targets %.4f' % (k, v['all_inputs_invalid'], v['half_or_more_inputs_invalid'],
                                            v['valid_sd_below_0.1'], v['valid_sd_below_1'],
                                            v['invalid_target_fraction']))


if __name__ == '__main__':
    main()
