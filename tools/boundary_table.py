# -*- coding: utf-8 -*-
"""Table A.4 of the revised paper (boundary reconstruction), from the original run logs.

(a) STID backbone, geographic partition (K=10), five seeds: no boundary information
    (logs/test8/stidbb_<DS>.log) against boundary completion and halo nodes enabled
    together with agreement-gated fusion (logs/test8/stidbb_halo_<DS>.log).
    Mean +- population std over seeds; paired difference (mechanisms minus none)
    with its 95% t interval.
(b) ASTGCN-based configuration, PEMS08, test MAE per seed
    (logs/blockB_B<k>_PEMS08_seed<S>.log; B1 fixed heuristic, B2 + boundary
    completion, B3 + halo nodes; a missing or unfinished log is reported as n.c.).

Scores are those the runs logged: the submitted rule (post-local client models,
averaged over clients, unmasked). Usage, from the repository root:
    python tools/boundary_table.py
"""
import os
import re

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, 'logs')
RUN = re.compile(r'RUN \d+/\d+\s+strategy=\S+\s+seed=(\d+)')
TEST = re.compile(r'\[local\]\s+Test MAE: ([\d.]+) \+/- [\d.]+, RMSE: ([\d.]+), MAPE: ([\d.]+)%')


def per_seed(path):
    """{seed: (MAE, RMSE, MAPE)} for every run of a log that reached its test step."""
    text = open(path, encoding='utf-8', errors='replace').read()
    seeds = RUN.findall(text)
    tests = TEST.findall(text)
    return {int(s): tuple(float(v) for v in t) for s, t in zip(seeds, tests)}


def panel_a():
    print('(a) STID backbone, K=10, five seeds: none vs all three mechanisms with fusion')
    for ds in ('PEMS04', 'PEMS08', 'METR-LA', 'PEMS-BAY'):
        a = per_seed(os.path.join(LOGS, 'test8', 'stidbb_%s.log' % ds))
        b = per_seed(os.path.join(LOGS, 'test8', 'stidbb_halo_%s.log' % ds))
        seeds = sorted(set(a) & set(b))
        for k, metric in ((0, 'MAE'), (1, 'RMSE')):
            x = np.array([a[s][k] for s in seeds])
            y = np.array([b[s][k] for s in seeds])
            d = y - x
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            print('%-8s %-4s n=%d  none %.3f +- %.3f  all three %.3f +- %.3f  '
                  'delta %+.3f  95%% [%+.3f, %+.3f]  p=%.3f' % (
                      ds, metric, len(seeds), x.mean(), x.std(), y.mean(), y.std(),
                      d.mean(), d.mean() - half, d.mean() + half,
                      stats.ttest_rel(y, x).pvalue))


def panel_b():
    print('\n(b) ASTGCN-based configuration, PEMS08, test MAE per seed')
    names = (('B1', 'fixed heuristic'), ('B2', '+ boundary completion'), ('B3', '+ halo nodes'))
    for tag, name in names:
        row = []
        for seed in (42, 123, 456):
            path = os.path.join(LOGS, 'blockB_%s_PEMS08_seed%d.log' % (tag, seed))
            res = per_seed(path) if os.path.exists(path) else {}
            row.append('%.2f' % res[seed][0] if seed in res else 'n.c.')
        print('%-24s seed 42 %-6s  seed 123 %-6s  seed 456 %-6s' % (name, *row))


if __name__ == '__main__':
    panel_a()
    panel_b()
