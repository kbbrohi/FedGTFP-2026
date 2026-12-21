# -*- coding: utf-8 -*-
"""One scoring rule for every method, regime and table (KBS revision).

The submitted manuscript mixed two rules: in-run scores averaged the per-client
errors with equal client weight ("client-averaged"), while the recomputed
METR-LA and affine-ablation scores pooled every sensor observation ("pooled").
With uneven client sizes the two differ (about 1 MAE on PEMS04). This module
computes all four combinations from the same prediction arrays so that every
table can state, and use, a single rule.

    pooled       every (window, sensor, step) entry has equal weight
    client-avg   per-client score first, then the unweighted mean over clients
    masked       entries with |y| <= thr (missing-value sentinels) are excluded
    unmasked     every entry counts

MAPE always ignores targets <= mape_thr (10 by default), as before.

The headline rule of the revised paper is ``pooled_masked``.
"""
import numpy as np


def _mae_rmse_mape(err, y, valid, mape_thr):
    """Return (mae, rmse, mape, n_valid) over the entries where ``valid``."""
    n = int(valid.sum())
    if n == 0:
        return float('nan'), float('nan'), float('nan'), 0
    e = err[valid]
    mae = float(np.abs(e).mean())
    rmse = float(np.sqrt((e.astype(np.float64) ** 2).mean()))
    mv = valid & (y > mape_thr)
    if mv.sum() > 0:
        mape = float(np.mean(np.abs(err[mv] / y[mv])) * 100.0)
    else:
        mape = float('nan')
    return mae, rmse, mape, n


def score_all(y_pred, y_true, client_of_node=None, thr=0.1, mape_thr=10.0,
              per_horizon=True):
    """Score one prediction array under the four rules.

    Args:
        y_pred, y_true (np.ndarray): shape (B, N, T), physical units.
        client_of_node (np.ndarray|None): length-N client id per sensor column;
            None or all-negative means there is no ownership (K=1, statistical
            or global evaluation), and client-averaged equals pooled.
        thr (float): validity threshold, entries with |y| <= thr are missing.
        mape_thr (float): MAPE ignores targets <= mape_thr.
        per_horizon (bool): also return pooled-masked metrics per step.

    Returns:
        dict: {'pooled_masked': {...}, 'pooled_unmasked': {...},
               'clientavg_masked': {...}, 'clientavg_unmasked': {...},
               'per_horizon_pooled_masked': [[mae, rmse, mape], ...],
               'invalid_fraction': float, 'mask_thr': thr}
    """
    y_pred = np.asarray(y_pred, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float32)
    err = y_pred - y_true
    valid_m = np.abs(y_true) > thr
    valid_u = np.ones_like(valid_m, dtype=bool)

    out = {'mask_thr': float(thr), 'mape_thr': float(mape_thr),
           'invalid_fraction': float(1.0 - valid_m.mean())}
    for name, valid in (('masked', valid_m), ('unmasked', valid_u)):
        mae, rmse, mape, n = _mae_rmse_mape(err, y_true, valid, mape_thr)
        out['pooled_' + name] = {'mae': mae, 'rmse': rmse, 'mape': mape, 'n': n}

    owned = (client_of_node is not None
             and np.asarray(client_of_node).size == y_true.shape[1]
             and (np.asarray(client_of_node) >= 0).all())
    if owned:
        con = np.asarray(client_of_node)
        for name, valid in (('masked', valid_m), ('unmasked', valid_u)):
            rows = []
            for k in np.unique(con):
                cols = con == k
                rows.append(_mae_rmse_mape(err[:, cols], y_true[:, cols],
                                           valid[:, cols], mape_thr)[:3])
            rows = np.asarray(rows, dtype=np.float64)
            out['clientavg_' + name] = {
                'mae': float(np.nanmean(rows[:, 0])),
                'rmse': float(np.nanmean(rows[:, 1])),
                'mape': float(np.nanmean(rows[:, 2])),
                'n_clients': int(rows.shape[0])}
    else:
        for name in ('masked', 'unmasked'):
            out['clientavg_' + name] = dict(out['pooled_' + name])

    if per_horizon:
        ph = []
        for t in range(y_true.shape[-1]):
            ph.append(list(_mae_rmse_mape(err[..., t], y_true[..., t],
                                          valid_m[..., t], mape_thr)[:3]))
        out['per_horizon_pooled_masked'] = ph
    return out


def headline(scores, rule='pooled_masked'):
    """Return (mae, rmse, mape) of one rule from a score_all() dict."""
    s = scores[rule]
    return s['mae'], s['rmse'], s['mape']
