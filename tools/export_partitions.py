# -*- coding: utf-8 -*-
"""Export the client assignments used by the submitted runs as frozen JSON files.

Every prediction archive stores, per sensor column, its owning client
(``client_of_node``) and its global sensor index (``sensor_ids``), in the column
order the loaders used. This script rebuilds the assignment from those arrays,
checks that all runs of a dataset agree, and writes

    partitions/<DATASET>_kmeans_c10.json

in the format of GeographicPartitioner.save_partition, so that
``export FEDGTFP_PARTITION_DIR=partitions`` makes every method load it.

PEMS04 is the exception that motivated the revision: before the eigensolver was
seeded (1 Sep 2026) its spectral partition followed the run seed, so the five
seeds used five partitions (shared by all methods at a given seed). The frozen
PEMS04 file is the seed-42 partition; the revised PEMS04 runs reuse it for all
five seeds, which makes every PEMS04 comparison paired.

Usage:
    python tools/export_partitions.py [--pred_dir results/fedgtfp_results/prediction/fedgtfp]
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASETS = {'pems04': ('PEMS04', 307), 'pems08': ('PEMS08', 170),
            'metr-la': ('METR-LA', 207), 'pems-bay': ('PEMS-BAY', 325)}


def assignment_of(npz_path):
    d = np.load(npz_path)
    con = np.asarray(d['client_of_node']).astype(int)
    sid = np.asarray(d['sensor_ids']).astype(int)
    out = collections.OrderedDict()
    for c, s in zip(con, sid):
        out.setdefault(int(c), []).append(int(s))
    return out


def key_of(assign):
    return tuple(sorted(tuple(sorted(v)) for v in assign.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', default=os.path.join(
        _ROOT, 'results', 'fedgtfp_results', 'prediction', 'fedgtfp'))
    ap.add_argument('--out_dir', default=os.path.join(_ROOT, 'partitions'))
    ap.add_argument('--reference_seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    report = {}
    for tag, (name, n_total) in DATASETS.items():
        files = sorted(glob.glob(os.path.join(
            args.pred_dir, 'fedgtfp-%s-geographic_kmeans-c10-*-seed*.npz' % tag)))
        if not files:
            print('[%s] no prediction files found' % name)
            continue
        keys = collections.Counter()
        by_seed = collections.defaultdict(set)
        ref = None
        for f in files:
            a = assignment_of(f)
            k = key_of(a)
            keys[k] += 1
            seed = int(f.rsplit('-seed', 1)[1].split('.')[0])
            by_seed[seed].add(k)
            if seed == args.reference_seed and ref is None:
                ref = a
        consistent_per_seed = all(len(v) == 1 for v in by_seed.values())
        print('[%s] %d archives, %d distinct partitions, one partition per seed: %s'
              % (name, len(files), len(keys), consistent_per_seed))
        if ref is None:
            print('  no seed-%d archive; skipped' % args.reference_seed)
            continue
        n = sum(len(v) for v in ref.values())
        assert n == n_total, (name, n, n_total)
        payload = {
            'dataset_name': name, 'strategy': 'kmeans', 'num_clients': len(ref),
            'seed': args.reference_seed, 'min_sensors_per_client': None,
            'total_sensors': n_total,
            'assignment': {str(c): ref[c] for c in sorted(ref)},
            'statistics': {'sensors_per_client': [len(ref[c]) for c in sorted(ref)],
                           'source': 'exported from the seed-%d prediction archive of the '
                                     'submitted runs' % args.reference_seed,
                           'distinct_partitions_in_submitted_runs': len(keys)},
        }
        out = os.path.join(args.out_dir, '%s_kmeans_c%d.json' % (name, len(ref)))
        with open(out, 'w') as fh:
            json.dump(payload, fh, indent=1)
        report[name] = {'archives': len(files), 'distinct': len(keys),
                        'sizes': payload['statistics']['sensors_per_client']}
        print('  wrote %s sizes=%s' % (out, payload['statistics']['sensors_per_client']))
    with open(os.path.join(args.out_dir, 'export_report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
