# -*- coding: utf-8 -*-
"""Rescore every saved run under one rule (KBS revision, R2 P3 and P7).

Walks the per-seed prediction archives of FedGTFP and of every baseline,
scores each with lib/scoring.score_all (pooled / client-averaged, masked /
unmasked) and writes

    <out_dir>/rescored_runs.csv      one row per (model, dataset, tag, seed)
    <out_dir>/rescored_summary.csv   mean and std over seeds per configuration

Runs that kept no per-seed prediction archive fall back to their per-client
per-horizon JSON. Because every client is scored on the same test windows and
horizon, pooled unmasked MAE and RMSE follow exactly from the client scores and
client sizes:  MAE = sum_k n_k MAE_k / n,  RMSE = sqrt(sum_k n_k RMSE_k^2 / n).
Client sizes come from a FedGTFP archive of the same dataset and seed (all
methods share the partition at a given seed). Masked scores need predictions,
so those rows carry only the unmasked rules and source = 'per_client_json'.

Usage (project root; on the servers the roots sit at the project root):
    python tools/rescore_predictions.py --roots fedgtfp_results baseline_results
    python tools/rescore_predictions.py --roots results/fedgtfp_results results/baseline_results
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _ROOT)
from lib import scoring  # noqa: E402

STEM = re.compile(r'^(?P<model>[a-z0-9_]+)-(?P<ds>pems04|pems08|metr-la|pems-bay|largest-sd)'
                  r'-(?P<part>.*)-seed(?P<seed>\d+)\.(?:npz|json)$')
RULES = ('pooled_masked', 'pooled_unmasked', 'clientavg_masked', 'clientavg_unmasked')


def parse(path):
    m = STEM.match(os.path.basename(path))
    return None if m is None else (m['model'], m['ds'], m['part'], int(m['seed']))


def sizes_lookup(roots):
    """(dataset, part-prefix 'geographic_kmeans-c10', seed) -> client sizes."""
    out = {}
    for r in roots:
        for f in glob.glob(os.path.join(r, 'prediction', '*', '*-seed*.npz')):
            p = parse(f)
            if p is None:
                continue
            model, ds, part, seed = p
            key = (ds, '-'.join(part.split('-')[:2]), seed)
            if key in out:
                continue
            try:
                con = np.load(f)['client_of_node']
            except Exception:
                continue
            if (con >= 0).all():
                out[key] = np.bincount(con.astype(int))
    return out


def row_from_npz(path):
    d = np.load(path)
    s = scoring.score_all(d['y_pred'], d['y_true'], d['client_of_node'])
    row = {'source': 'prediction', 'invalid_fraction': s['invalid_fraction']}
    for r in RULES:
        for m in ('mae', 'rmse', 'mape'):
            row['%s_%s' % (r, m)] = s[r][m]
    return row


def row_from_client_json(path, sizes):
    obj = json.load(open(path))
    cl = obj.get('clients', {})
    if not cl:
        return None
    ks = sorted(int(k) for k in cl)
    mae = np.array([np.mean([h['mae'] for h in cl[str(k)]['per_horizon']]) for k in ks])
    rmse = np.array([np.sqrt(np.mean([h['rmse'] ** 2 for h in cl[str(k)]['per_horizon']]))
                     for k in ks])
    mape = np.array([np.mean([h['mape'] for h in cl[str(k)]['per_horizon']]) for k in ks])
    row = {'source': 'per_client_json', 'invalid_fraction': None,
           'clientavg_unmasked_mae': float(mae.mean()),
           'clientavg_unmasked_rmse': float(rmse.mean()),
           'clientavg_unmasked_mape': float(mape.mean())}
    if sizes is not None and len(sizes) == len(ks):
        n = np.asarray(sizes, dtype=float)
        row['pooled_unmasked_mae'] = float((n * mae).sum() / n.sum())
        row['pooled_unmasked_rmse'] = float(np.sqrt((n * rmse ** 2).sum() / n.sum()))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', default=['fedgtfp_results', 'baseline_results'])
    ap.add_argument('--out_dir', default=os.path.join(_ROOT, 'results', 'revision'))
    ap.add_argument('--datasets', nargs='*', default=None,
                    help='lower-case dataset tokens to keep, e.g. pems04 metr-la')
    args = ap.parse_args()
    roots = [r if os.path.isabs(r) else os.path.join(_ROOT, r) for r in args.roots]
    os.makedirs(args.out_dir, exist_ok=True)
    sizes = sizes_lookup(roots)

    rows, seen = [], set()
    for r in roots:
        for f in sorted(glob.glob(os.path.join(r, 'prediction', '*', '*-seed*.npz'))):
            p = parse(f)
            if p is None or (args.datasets and p[1] not in args.datasets):
                continue
            try:
                row = row_from_npz(f)
            except Exception as e:
                print('[skip] %s: %s' % (os.path.basename(f), e))
                continue
            seen.add(p)
            rows.append(dict(zip(('model', 'dataset', 'tag', 'seed'), p), root=r, **row))
        for f in sorted(glob.glob(os.path.join(r, 'per-client-horizon', '*', '*-seed*.json'))):
            p = parse(f)
            if p is None or p in seen or (args.datasets and p[1] not in args.datasets):
                continue
            key = (p[1], '-'.join(p[2].split('-')[:2]), p[3])
            row = row_from_client_json(f, sizes.get(key))
            if row is None:
                continue
            seen.add(p)
            rows.append(dict(zip(('model', 'dataset', 'tag', 'seed'), p), root=r, **row))

    cols = ['root', 'model', 'dataset', 'tag', 'seed', 'source', 'invalid_fraction'] + \
           ['%s_%s' % (r, m) for r in RULES for m in ('mae', 'rmse', 'mape')]
    with open(os.path.join(args.out_dir, 'rescored_runs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow(row)

    groups = defaultdict(list)
    for row in rows:
        groups[(row['model'], row['dataset'], row['tag'])].append(row)
    scols = ['model', 'dataset', 'tag', 'n_seeds', 'seeds', 'sources']
    for r in RULES:
        for m in ('mae', 'rmse', 'mape'):
            scols += ['%s_%s_mean' % (r, m), '%s_%s_std' % (r, m)]
    with open(os.path.join(args.out_dir, 'rescored_summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=scols)
        w.writeheader()
        for (model, ds, tag), rs in sorted(groups.items()):
            out = {'model': model, 'dataset': ds, 'tag': tag, 'n_seeds': len(rs),
                   'seeds': ' '.join(str(x['seed']) for x in sorted(rs, key=lambda q: q['seed'])),
                   'sources': ' '.join(sorted(set(x['source'] for x in rs)))}
            for r in RULES:
                for m in ('mae', 'rmse', 'mape'):
                    v = [x.get('%s_%s' % (r, m)) for x in rs]
                    v = [q for q in v if q is not None and np.isfinite(q)]
                    out['%s_%s_mean' % (r, m)] = float(np.mean(v)) if v else ''
                    out['%s_%s_std' % (r, m)] = float(np.std(v, ddof=1)) if len(v) > 1 else ''
            w.writerow(out)
    print('rescored %d runs in %d configurations -> %s'
          % (len(rows), len(groups), args.out_dir))


if __name__ == '__main__':
    main()
