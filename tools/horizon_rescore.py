# -*- coding: utf-8 -*-
"""Per-horizon scores of saved runs under the headline rule (KBS revision).

Revision runs store per_horizon_pooled_masked in their result JSON; the
submitted runs do not. This tool walks the per-seed prediction archives,
keeps the run tags that match --tag_regex (default: the submitted geographic
K=10 runs, tag exactly 'geographic_kmeans-c10'), scores each archive with
lib/scoring.score_all and writes one row per (model, dataset, tag, seed, step):

    <out_dir>/rescored_horizon.csv
        model, dataset, tag, seed, step, minutes, mae, rmse, mape

Errors are pooled over all clients and masked (|y| > 0.1; MAPE where y > 10),
exactly as the headline metric of the paper.

Usage (project root):
    python tools/horizon_rescore.py --roots baseline_results --out_dir results/revision/horizon
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _ROOT)
from lib import scoring  # noqa: E402

STEM = re.compile(r'^(?P<model>[a-z0-9_]+)-(?P<ds>pems04|pems08|metr-la|pems-bay)'
                  r'-(?P<part>.*)-seed(?P<seed>\d+)\.npz$')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', default=['baseline_results'])
    ap.add_argument('--out_dir', default=os.path.join(_ROOT, 'results', 'revision', 'horizon'))
    ap.add_argument('--tag_regex', default=r'^geographic_kmeans-c10$')
    ap.add_argument('--datasets', nargs='*', default=None,
                    help='lower-case dataset tokens to keep, e.g. metr-la pems08')
    ap.add_argument('--minutes_per_step', type=float, default=5.0)
    args = ap.parse_args()
    roots = [r if os.path.isabs(r) else os.path.join(_ROOT, r) for r in args.roots]
    keep = re.compile(args.tag_regex)
    os.makedirs(args.out_dir, exist_ok=True)

    rows, n_runs = [], 0
    for r in roots:
        for f in sorted(glob.glob(os.path.join(r, 'prediction', '*', '*-seed*.npz'))):
            m = STEM.match(os.path.basename(f))
            if m is None or not keep.search(m['part']) or \
                    (args.datasets and m['ds'] not in args.datasets):
                continue
            try:
                d = np.load(f)
                s = scoring.score_all(d['y_pred'], d['y_true'], d['client_of_node'],
                                      per_horizon=True)
            except Exception as e:  # unreadable or incomplete archive
                print('[skip] %s: %s' % (os.path.basename(f), e))
                continue
            n_runs += 1
            for k, (mae, rmse, mape) in enumerate(s['per_horizon_pooled_masked'], start=1):
                rows.append({'model': m['model'], 'dataset': m['ds'], 'tag': m['part'],
                             'seed': int(m['seed']), 'step': k,
                             'minutes': k * args.minutes_per_step,
                             'mae': mae, 'rmse': rmse, 'mape': mape})
            print('[ok] %s  overall pooled masked MAE %.4f'
                  % (os.path.basename(f), s['pooled_masked']['mae']))

    out = os.path.join(args.out_dir, 'rescored_horizon.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['model', 'dataset', 'tag', 'seed', 'step',
                                           'minutes', 'mae', 'rmse', 'mape'])
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print('scored %d runs, %d rows -> %s' % (n_runs, len(rows), out))


if __name__ == '__main__':
    main()
