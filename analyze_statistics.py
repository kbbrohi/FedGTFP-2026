# -*- coding: utf-8 -*-
"""Paired statistical analysis of the FedGTFP ablation ladder and headline claim.

Every configuration in this study is trained on the same seed list over the same
geographic partition, so each seed yields a *matched pair* between any two
configurations. This script exploits that: instead of comparing two means and
eyeballing the standard deviations, it analyses the per-seed differences, which
removes the partition-induced variance that dominates the per-cell std.

Two families of comparison are produced:

  COMPONENT each component against every base for which both runs exist,
            i.e. does this component earn its place?
  HEADLINE  the chosen configuration against every federated baseline, i.e.
            is the reported win real?

For each comparison and each (dataset, metric) cell it reports the mean paired
difference with a 95% CI, the paired t-test, the within-pair effect size d_z,
an exact Wilcoxon signed-rank test as a distribution-free check, and a
Holm-corrected p-value. Holm is applied across the four datasets within one
(comparison, metric) family -- the datasets are the real multiplicity; the three
metrics of one dataset are not independent tests of separate hypotheses.

Because the four datasets are themselves the only independent replicates, a
network-level aggregate with a cluster bootstrap over datasets is also reported.
A grid-wide claim rests on that number, not on the twelve cell-level tests.

Inputs are the combined ``<N>seeds.json`` artifacts written by lib/results_io.py;
per-seed metrics are read at full precision from ``per_seed_results``. The .log
files are never read -- they round MAPE to 2 dp, which corrupts averages.

Usage
-----
    python analyze_statistics.py                      # ladder + headline, stdout
    python analyze_statistics.py --latex out.tex      # also emit a LaTeX table
    python analyze_statistics.py --json stats.json    # also emit machine-readable
    python analyze_statistics.py --headline-config C1
    python analyze_statistics.py --datasets PEMS04 PEMS08

Run from the project root (where fedgtfp_results/ and baseline_results/ live).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

try:
    from scipy import stats as _st
except ImportError:                                          # pragma: no cover
    _st = None
    sys.stderr.write('warning: scipy not found; t-tests will use a local '
                     'implementation and Wilcoxon will be skipped\n')

# --------------------------------------------------------------------------- #
# Experiment definitions                                                      #
# --------------------------------------------------------------------------- #
DATASETS = ['PEMS04', 'PEMS08', 'METR-LA', 'PEMS-BAY']
METRICS = [('test_mae', 'MAE'), ('test_rmse', 'RMSE'), ('test_mape', 'MAPE')]

# The ablation ladder. '*' is the default run_tag; a dataset key overrides it.
#
# NOTE the METR-LA override on the C-RevIN rung: that dataset carries ~8.1%
# zero-valued readings, so its C1 run enables mask-aware statistics
# (STID_REVIN_MASK_NORES) while the three flow datasets use plain RevIN. This is
# a real protocol asymmetry in the ladder and is reported in the header of every
# run so it cannot be forgotten when the numbers are written up.
CONFIGS = {
    'backbone': {'*': 'STID_NORES'},
    'C2 only':  {'*': 'STID_DECOMP_NORES'},
    'C1':       {'*': 'STID_REVIN_NORES', 'METR-LA': 'STID_REVIN_MASK_NORES'},
    'C1+C2':    {'*': 'STID_REVIN_DECOMP_NORES'},
    'C1+C3':    {'*': 'STID_REVIN_MOE_NORES'},
    'C1+C2+C3': {'*': 'STID_REVIN_DECOMP_MOE_NORES'},
}

# Explicit comparisons rather than a linear ladder: each component is measured on
# every base for which both cells exist. Measuring C1 twice (over the backbone and
# over C2-only) is the point -- a component's effect on one base does not transfer
# to another, so the two readings together are the honest evidence.
COMPARISONS = [
    ('backbone', 'C1',       'C1 over the plain backbone'),
    ('C2 only',  'C1+C2',    'C1 over a decomposition base'),
    ('backbone', 'C2 only',  'C2 over the plain backbone'),
    ('C1',       'C1+C2',    'C2 over a C-RevIN base'),
    ('C1',       'C1+C3',    'C3 over a C-RevIN base'),
    ('C1+C2',    'C1+C2+C3', 'C3 over a C-RevIN + decomposition base'),
]

BASELINES = ['fedgru', 'bfrt', 'neighborfl', 'cnfgnn', 'fedgtp',
             'fedgode', 'feddis', 'autofed', 'pfedctp']

DEFAULT_STRATEGY = 'geographic_kmeans'
DEFAULT_CLIENTS = 10


# --------------------------------------------------------------------------- #
# Artifact loading                                                            #
# --------------------------------------------------------------------------- #
def _tag_for(spec, dataset):
    return spec.get(dataset, spec.get('*'))


def _find_combined(root, model, dataset, part):
    """Locate the combined <N>seeds.json for one cell, preferring the most seeds."""
    stem = '%s-%s%s-*seeds.json' % (model, dataset.lower(),
                                    ('-' + part) if part else '')
    hits = glob.glob(os.path.join(root, 'results', model, stem))
    if not hits:
        return None

    def nseeds(p):
        base = os.path.basename(p)
        try:
            return int(base.rsplit('-', 1)[1].split('seeds')[0])
        except (IndexError, ValueError):
            return 0

    return max(hits, key=nseeds)


def load_cell(project_root, model, dataset, run_tag='', is_baseline=False,
              strategy=DEFAULT_STRATEGY, clients=DEFAULT_CLIENTS):
    """Return {seed: {metric: value}} for one (model, dataset) cell, or None.

    ``project_root`` may be a single path or a list of paths. Separate ablation
    families were run under separate project roots (e.g. the plain-backbone runs
    wrote to paper2/temp/fedgtfp), so every root is searched in order and the
    first hit wins. Pass extra roots with --extra-roots.
    """
    roots = [project_root] if isinstance(project_root, str) else list(project_root)
    parts = [strategy, 'c%d' % clients]
    if run_tag:
        parts.append(run_tag)
    path = None
    for pr in roots:
        root = os.path.join(pr, 'baseline_results' if is_baseline
                            else 'fedgtfp_results')
        path = _find_combined(root, model, dataset, '-'.join(parts))
        if path is not None:
            break
    if path is None:
        return None
    with open(path) as fh:
        obj = json.load(fh)
    out = {}
    for row in obj.get('per_seed_results', []):
        seed = row.get('seed')
        if seed is None:
            continue
        out[int(seed)] = {k: float(row[k]) for k, _ in METRICS if k in row}
    return {'path': path, 'per_seed': out}


# --------------------------------------------------------------------------- #
# Statistics                                                                  #
# --------------------------------------------------------------------------- #
def _t_sf(t, df):
    """Two-sided p for a t statistic, without scipy if need be."""
    if _st is not None:
        return float(2 * _st.t.sf(abs(t), df))
    # regularised incomplete beta via continued fraction
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    import math

    def betacf(a, b, x):
        tiny = 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1.0 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            if abs(c) < tiny:
                c = tiny
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            if abs(c) < tiny:
                c = tiny
            de = d * c
            h *= de
            if abs(de - 1.0) < 3e-12:
                break
        return h

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        ib = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    else:
        ib = 1.0 - math.exp(b * math.log(1 - x) + a * math.log(x) - lbeta) * betacf(b, a, 1 - x) / b
    return float(min(1.0, max(0.0, ib)))


def paired_test(ref, new):
    """Paired comparison of two equal-length arrays. Sign: new - ref.

    Negative mean difference means `new` has the lower (better) error.
    """
    d = np.asarray(new, dtype=float) - np.asarray(ref, dtype=float)
    n = d.size
    res = {'n': int(n), 'delta': float(d.mean()),
           'wins': int((d < 0).sum()), 'losses': int((d > 0).sum())}
    if n < 2:
        res.update(sd=float('nan'), t=float('nan'), df=0, p=float('nan'),
                   d_z=float('nan'), ci=(float('nan'), float('nan')),
                   wilcoxon_p=float('nan'))
        return res
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    res['sd'] = sd
    if sd == 0.0:
        res.update(t=float('inf') if d.mean() else 0.0, df=n - 1,
                   p=0.0 if d.mean() else 1.0,
                   d_z=float('inf') if d.mean() else 0.0,
                   ci=(res['delta'], res['delta']), wilcoxon_p=float('nan'))
        return res
    t = res['delta'] / se
    df = n - 1
    tcrit = _st.t.ppf(0.975, df) if _st is not None else 2.776  # 2.776 = df 4
    res.update(t=float(t), df=int(df), p=_t_sf(t, df), d_z=float(res['delta'] / sd),
               ci=(float(res['delta'] - tcrit * se), float(res['delta'] + tcrit * se)))
    if _st is not None and np.any(d != 0):
        try:
            res['wilcoxon_p'] = float(
                _st.wilcoxon(d, zero_method='wilcox', mode='exact').pvalue)
        except (ValueError, TypeError):
            try:
                res['wilcoxon_p'] = float(_st.wilcoxon(d).pvalue)
            except ValueError:
                res['wilcoxon_p'] = float('nan')
    else:
        res['wilcoxon_p'] = float('nan')
    return res


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved. NaNs pass through."""
    idx = [i for i, p in enumerate(pvals) if p == p]
    out = [float('nan')] * len(pvals)
    if not idx:
        return out
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * pvals[i]
        running = max(running, adj)
        out[i] = float(min(1.0, running))
    return out


def cluster_bootstrap(per_dataset_deltas, n_boot=20000, seed=0):
    """Resample whole datasets (the only independent replicates) with replacement."""
    keys = sorted(per_dataset_deltas)
    means = np.array([np.mean(per_dataset_deltas[k]) for k in keys], dtype=float)
    if means.size == 0:
        return None
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(0, means.size, size=(n_boot, means.size))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    out = {'mean': float(means.mean()), 'ci': (float(lo), float(hi)),
           'n_clusters': int(means.size),
           'frac_favouring': float((draws < 0).mean()),
           'per_dataset': {k: float(np.mean(per_dataset_deltas[k])) for k in keys}}
    if means.size > 1:
        sd = float(means.std(ddof=1))
        if sd > 0:
            t = out['mean'] / (sd / np.sqrt(means.size))
            out['t'] = float(t)
            out['df'] = int(means.size - 1)
            out['p'] = _t_sf(t, means.size - 1)
    return out


# --------------------------------------------------------------------------- #
# Comparison drivers                                                          #
# --------------------------------------------------------------------------- #
def _aligned(ref_cell, new_cell, key):
    """Per-seed vectors over the seeds present in BOTH cells, seed-matched."""
    shared = sorted(set(ref_cell['per_seed']) & set(new_cell['per_seed']))
    shared = [s for s in shared
              if key in ref_cell['per_seed'][s] and key in new_cell['per_seed'][s]]
    ref = [ref_cell['per_seed'][s][key] for s in shared]
    new = [new_cell['per_seed'][s][key] for s in shared]
    return shared, ref, new


def compare_family(label, ref_cells, new_cells, datasets):
    """Run one comparison family: {metric: {dataset: stats}} plus cluster stats."""
    fam = {'label': label, 'metrics': {}, 'cluster': {}}
    for key, pretty in METRICS:
        rows, deltas = {}, {}
        for ds in datasets:
            rc, nc = ref_cells.get(ds), new_cells.get(ds)
            if not rc or not nc:
                continue
            seeds, ref, new = _aligned(rc, nc, key)
            if len(seeds) < 2:
                continue
            st = paired_test(ref, new)
            st['seeds'] = seeds
            st['ref_mean'] = float(np.mean(ref))
            st['new_mean'] = float(np.mean(new))
            rows[ds] = st
            deltas[ds] = (np.asarray(new) - np.asarray(ref)).tolist()
        if not rows:
            continue
        order = [d for d in datasets if d in rows]
        adj = holm([rows[d]['p'] for d in order])
        for d, a in zip(order, adj):
            rows[d]['p_holm'] = a
        fam['metrics'][pretty] = rows
        cb = cluster_bootstrap(deltas)
        if cb:
            fam['cluster'][pretty] = cb
    return fam


# --------------------------------------------------------------------------- #
# Reporting                                                                   #
# --------------------------------------------------------------------------- #
def _stars(p):
    if p != p:
        return '   '
    return '***' if p < 0.001 else '** ' if p < 0.01 else '*  ' if p < 0.05 else '   '


def print_family(fam, datasets):
    print('\n' + '=' * 108)
    print(fam['label'])
    print('=' * 108)
    print('  sign convention: negative delta = the NEW configuration has the '
          'lower (better) error')
    for pretty in [m for _, m in METRICS if m in fam['metrics']]:
        rows = fam['metrics'][pretty]
        print('\n  --- %s ---' % pretty)
        print('  %-10s %9s %9s %10s %19s %8s %7s %9s %9s %6s'
              % ('dataset', 'ref', 'new', 'delta', '95% CI', 't', 'd_z',
                 'p', 'p_holm', 'wins'))
        print('  ' + '-' * 104)
        for ds in [d for d in datasets if d in rows]:
            r = rows[ds]
            print('  %-10s %9.4f %9.4f %+10.4f  [%+8.4f,%+8.4f] %8.2f %7.2f '
                  '%9.4f %9.4f %3d/%-2d %s'
                  % (ds, r['ref_mean'], r['new_mean'], r['delta'],
                     r['ci'][0], r['ci'][1], r['t'], r['d_z'],
                     r['p'], r['p_holm'], r['wins'], r['n'],
                     _stars(r['p_holm'])))
        cb = fam['cluster'].get(pretty)
        if cb:
            extra = ''
            if 't' in cb:
                extra = '   t(%d)=%.2f, p=%.3f' % (cb['df'], cb['t'], cb['p'])
            print('  network-level (%d datasets): %+.4f  95%% CI [%+.4f, %+.4f]'
                  '   %.1f%% of resamples favour NEW%s'
                  % (cb['n_clusters'], cb['mean'], cb['ci'][0], cb['ci'][1],
                     100 * cb['frac_favouring'], extra))


def latex_family(fam, datasets):
    """A booktabs longtable-free fragment, one block per metric."""
    L = []
    L.append('% generated by analyze_statistics.py -- do not edit by hand')
    L.append('\\begin{tabular}{llrrrrrr}')
    L.append('\\toprule')
    L.append('Metric & Dataset & $\\Delta$ & 95\\% CI & $t$ & $d_z$ & $p$ & '
             '$p_{\\text{Holm}}$ \\\\')
    L.append('\\midrule')
    for pretty in [m for _, m in METRICS if m in fam['metrics']]:
        rows = fam['metrics'][pretty]
        first = True
        for ds in [d for d in datasets if d in rows]:
            r = rows[ds]
            L.append('%s & %s & $%+.4f$ & $[%+.3f, %+.3f]$ & $%.2f$ & $%.2f$ & '
                     '$%.4f$ & $%.4f$ \\\\'
                     % (pretty if first else '', ds, r['delta'], r['ci'][0],
                        r['ci'][1], r['t'], r['d_z'], r['p'], r['p_holm']))
            first = False
        cb = fam['cluster'].get(pretty)
        if cb:
            L.append('\\addlinespace')
            L.append('& \\emph{network-level} & $%+.4f$ & $[%+.3f, %+.3f]$ & '
                     '\\multicolumn{3}{l}{%d clusters, %.0f\\%% favour}  \\\\'
                     % (cb['mean'], cb['ci'][0], cb['ci'][1], cb['n_clusters'],
                        100 * cb['frac_favouring']))
        L.append('\\midrule')
    L[-1] = '\\bottomrule'
    L.append('\\end{tabular}')
    return '\n'.join(L)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Paired statistics for the FedGTFP ablation ladder and '
                    'the headline comparison against federated baselines.')
    ap.add_argument('--root', default='.', help='project root (default: cwd)')
    ap.add_argument('--extra-roots', nargs='*', default=[],
                    metavar='PATH',
                    help='additional project roots to search when a run '
                         'family wrote its artifacts elsewhere, e.g. '
                         '../temp/fedgtfp for the plain-backbone runs')
    ap.add_argument('--datasets', nargs='+', default=DATASETS)
    ap.add_argument('--strategy', default=DEFAULT_STRATEGY)
    ap.add_argument('--clients', type=int, default=DEFAULT_CLIENTS)
    ap.add_argument('--headline-config', default='C1+C2',
                    help='ladder rung to compare against the baselines')
    ap.add_argument('--skip-ladder', action='store_true')
    ap.add_argument('--skip-headline', action='store_true')
    ap.add_argument('--latex', metavar='PATH', help='write a LaTeX fragment')
    ap.add_argument('--json', metavar='PATH', help='write machine-readable output')
    ap.add_argument('--boot', type=int, default=20000,
                    help='cluster-bootstrap resamples (default 20000)')
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    roots = [root] + [os.path.abspath(p) for p in args.extra_roots]
    print('project root : %s' % root)
    for extra in roots[1:]:
        print('extra root   : %s' % extra)
    print('partition    : %s, K=%d' % (args.strategy, args.clients))
    print('datasets     : %s' % ', '.join(args.datasets))
    print('metrics read from per_seed_results in the combined JSON artifacts '
          '(full precision; .log files are never used)')

    # ---- load every configuration ----------------------------------------
    loaded, missing = {}, []
    for name, spec in CONFIGS.items():
        cells = {}
        for ds in args.datasets:
            tag = _tag_for(spec, ds)
            cell = load_cell(roots, 'fedgtfp', ds, run_tag=tag,
                             strategy=args.strategy, clients=args.clients)
            if cell is None:
                missing.append('%s / %s (run_tag=%s)' % (name, ds, tag))
            else:
                cells[ds] = cell
        loaded[name] = cells

    print()
    print('configurations found:')
    for name, spec in CONFIGS.items():
        tags = sorted({_tag_for(spec, d) for d in args.datasets})
        got = ', '.join('%s(n=%d)' % (d, len(loaded[name][d]['per_seed']))
                        for d in args.datasets if d in loaded[name]) or 'NONE'
        print('  %-10s tag=%-30s %s' % (name, '|'.join(tags), got))

    override = _tag_for(CONFIGS['C1'], 'METR-LA')
    if override != CONFIGS['C1']['*']:
        print()
        print('  PROTOCOL NOTE: the C1 rung uses %s on METR-LA and %s '
              'elsewhere. METR-LA carries ~8.1%% zero readings, so its C1 '
              'run is mask-aware while the flow datasets are not.'
              % (override, CONFIGS['C1']['*']))
        print('  State this in the paper; it is a real asymmetry.')
    if missing:
        print()
        print('  MISSING (%d cells) -- comparisons touching these are '
              'skipped:' % len(missing))
        for m in missing:
            print('    - %s' % m)

    out = {'root': root, 'strategy': args.strategy, 'clients': args.clients,
           'families': []}

    # ---- component increments --------------------------------------------
    families = []
    if not args.skip_ladder:
        for ref_name, new_name, why in COMPARISONS:
            ref_cells = loaded.get(ref_name, {})
            new_cells = loaded.get(new_name, {})
            shared = [d for d in args.datasets
                      if d in ref_cells and d in new_cells]
            if not shared:
                print('  skipped: %-10s -> %-10s  (%s)' % (ref_name, new_name, why))
                continue
            fam = compare_family('COMPONENT  %s  ->  %s   (%s)'
                                 % (ref_name, new_name, why),
                                 ref_cells, new_cells, shared)
            fam['kind'] = 'component'
            fam['ref'], fam['new'] = ref_name, new_name
            families.append(fam)

    # ---- headline vs each baseline ---------------------------------------
    if not args.skip_headline:
        chosen = loaded.get(args.headline_config)
        if chosen is None:
            print('\n  headline config %r not in the ladder; skipping'
                  % args.headline_config)
        else:
            for bl in BASELINES:
                bcells = {}
                for ds in args.datasets:
                    cell = load_cell(roots, bl, ds, is_baseline=True,
                                     strategy=args.strategy, clients=args.clients)
                    if cell is not None:
                        bcells[ds] = cell
                shared = [d for d in args.datasets
                          if d in bcells and d in chosen]
                if not shared:
                    continue
                fam = compare_family(
                    'HEADLINE  %s  vs  %s' % (bl, args.headline_config),
                    bcells, chosen, shared)
                fam['kind'] = 'headline'
                fam['ref'], fam['new'] = bl, args.headline_config
                families.append(fam)

    if not families:
        print('\nNo comparison could be made -- no matching artifact pairs were '
              'found.\nCheck --root, --strategy, --clients, and the run_tags in '
              'CONFIGS against\nthe filenames under fedgtfp_results/results/fedgtfp/.')
        return 1

    for fam in families:
        print_family(fam, args.datasets)

    # ---- summary ----------------------------------------------------------
    print('\n' + '=' * 108)
    print('SUMMARY -- significant cells after Holm correction (alpha = 0.05)')
    print('=' * 108)
    for fam in families:
        good = bad = 0
        for pretty, rows in fam['metrics'].items():
            for ds, r in rows.items():
                if r['p_holm'] == r['p_holm'] and r['p_holm'] < 0.05:
                    if r['delta'] < 0:
                        good += 1
                    else:
                        bad += 1
        total = sum(len(v) for v in fam['metrics'].values())
        print('  %-64s %2d/%2d favour NEW, %2d against'
              % (fam['label'][:64], good, total, bad))

    if args.latex:
        with open(args.latex, 'w') as fh:
            for fam in families:
                fh.write('%% %s\n' % fam['label'])
                fh.write(latex_family(fam, args.datasets))
                fh.write('\n\n')
        print('\nLaTeX fragment written to %s' % args.latex)

    if args.json:
        out['families'] = families
        with open(args.json, 'w') as fh:
            json.dump(out, fh, indent=2, default=float)
        print('JSON written to %s' % args.json)

    return 0


if __name__ == '__main__':
    sys.exit(main())
