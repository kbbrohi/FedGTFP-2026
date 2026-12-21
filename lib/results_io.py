# -*- coding: utf-8 -*-
"""Standardized experiment-artifact writer for FedGTFP (proposed model) and the
baselines.

Every run produces five artifact types under a model-family root:

    <root>/logs/<model>-<dataset>-<tag>.log
        Per-round table: MAE, RMSE, MAPE, time(s), dMAE (improvement), best flag.

    <root>/results/<model>-<dataset>-<tag>.json
        Overall result(s): per-seed test metrics, timing, comm cost, and -- for
        multi-seed -- the mean/std/CI summary.

    <root>/prediction/<model>/<model>-<dataset>-<tag>.npz
        Ground-truth vs prediction arrays (original scale) for the
        actual-vs-predicted plot. Single seed: full (samples, nodes, horizons)
        y_true/y_pred. Combined: y_true + per-seed-mean/std prediction.

    <root>/horizon/<model>/<model>-<dataset>-<tag>.json
        Full per-horizon metrics plus the 15/30/45/60-minute highlights for the
        horizon plot/table.

    <root>/per-client-horizon/<model>/<model>-<dataset>-<tag>.json
        Per-client per-horizon metrics for the per-client horizon plot/table.

Roots:  'fedgtfp_results' for the proposed model, 'baseline_results' for baselines.
Tags:   'seed42' for a single seed, '<N>seeds' for a combined multi-seed run.
Dataset names are lower-cased (PEMS08 -> pems08, METR-LA -> metr-la).
"""
import os
import re
import json
import glob

import numpy as np

try:
    from scipy import stats as _scipy_stats
except Exception:  # scipy optional; CI falls back to a point interval
    _scipy_stats = None

# Anchor output roots to the PROJECT ROOT (lib/ -> project root), so artifacts
# land in the same place regardless of the caller's cwd: fedgtfp.py runs from the
# project root, while baselines/run_baselines.py runs from baselines/.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ROOT = os.path.join(_PROJECT_ROOT, 'fedgtfp_results')
BASELINE_ROOT = os.path.join(_PROJECT_ROOT, 'baseline_results')

# Horizons (minutes) highlighted in the horizon artifact / plots.
HIGHLIGHT_MINUTES = [15, 30, 45, 60]


# --------------------------------------------------------------------------- #
# Naming / paths                                                              #
# --------------------------------------------------------------------------- #
def dataset_tag(name):
    """Lower-cased dataset token used in filenames (PEMS08 -> pems08)."""
    return str(name).lower()


def seed_tag(seeds):
    """'seed42' for a single seed, '<N>seeds' for several."""
    seeds = list(seeds)
    return f'seed{seeds[0]}' if len(seeds) == 1 else f'{len(seeds)}seeds'


def _root(is_baseline):
    return BASELINE_ROOT if is_baseline else MODEL_ROOT


def partition_tag(experiment_meta):
    """Filename token encoding partition strategy + client count + run tag.

    Ensures a sweep over partition strategy (Item 6), client count (Item 7), or
    an experiment-plan variant (``run_tag``: ablation block B1..B5, aggregation
    cell C1..C4, partition-seed cell E*, gate cell F*) never clobbers another
    cell's artifacts. Returns '' when no field is present (e.g. Paper-1
    statistical runs), preserving the original filenames.

    ``run_tag`` is appended LAST so an untagged run (Block A / the main table)
    keeps exactly its current filenames -- the tagging is purely additive.

    Examples:
        {'partition_strategy': 'geographic_kmeans', 'num_clients': 5} -> 'geographic_kmeans-c5'
        {..., 'run_tag': 'B1'} -> 'geographic_kmeans-c10-B1'
        {} -> ''
    """
    if not experiment_meta:
        return ''
    parts = []
    strat = experiment_meta.get('partition_strategy')
    if strat:
        parts.append(str(strat))
    nc = experiment_meta.get('num_clients')
    if nc is not None:
        parts.append(f'c{nc}')
    tag = experiment_meta.get('run_tag')
    if tag:
        parts.append(_sanitize_tag(tag))
    return '-'.join(parts)


def _sanitize_tag(tag):
    """Keep a run tag filename-safe: alphanumerics, dot, underscore only."""
    return ''.join(ch for ch in str(tag) if ch.isalnum() or ch in '._')


def _stem(model, dataset, part, tail):
    """Compose a filename stem: ``{model}-{dataset}[-{part}]-{tail}``.

    ``part`` is the partition_tag (may be ''); ``tail`` is the seed token
    ('seed42', '5seeds') or a glob ('seed*', '*seeds').
    """
    mid = f'-{part}' if part else ''
    return f'{model}-{dataset_tag(dataset)}{mid}-{tail}'


def artifact_paths(model, dataset, seeds, is_baseline=False, part=''):
    """Return {artifact: path} for a run and create the parent directories.

    ``part`` (partition_tag) is embedded in every stem so partition-strategy /
    client-count sweeps land in distinct files.
    """
    root = _root(is_baseline)
    stem = _stem(model, dataset, part, seed_tag(seeds))
    paths = {
        'log': os.path.join(root, 'logs', model, stem + '.log'),
        'results': os.path.join(root, 'results', model, stem + '.json'),
        'prediction': os.path.join(root, 'prediction', model, stem + '.npz'),
        'horizon': os.path.join(root, 'horizon', model, stem + '.json'),
        'per_client_horizon': os.path.join(
            root, 'per-client-horizon', model, stem + '.json'),
    }
    for p in paths.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
    return paths


def _minute_to_step(points_per_hour):
    """Minutes-per-forecast-step (e.g. 12 points/hour -> 5 min/step)."""
    return 60.0 / float(points_per_hour)


def boundary_topology_path(model, dataset, strategy, num_clients,
                           is_baseline=False, run_tag=''):
    """Path for the per-partition boundary-topology artifact (one per partition).

    The boundary topology depends on (dataset, strategy, num_clients) AND the
    partition seed -- NOT on the model seed -- so it is written once per
    partition. The stem encodes strategy + client count so a sweep over
    partition strategy (Item 6) or client count (Item 7) never clobbers it.

    ``run_tag`` additionally separates cells that share (strategy, num_clients)
    but use a DIFFERENT partition -- notably the partition-seed robustness block,
    where overwriting this file would silently corrupt the boundary-vs-interior
    analysis (different cut-edge set, same filename). Empty tag => unchanged path.
    """
    root = _root(is_baseline)
    stem = f'{model}-{dataset_tag(dataset)}-{strategy}-c{num_clients}'
    if run_tag:
        stem += f'-{_sanitize_tag(run_tag)}'
    path = os.path.join(root, 'boundary', stem + '.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def write_boundary_topology(model, dataset, strategy, num_clients,
                            client_sensors, boundary_sensors,
                            cross_client_edges, is_baseline=False,
                            extra=None, run_tag=''):
    """Write the boundary-vs-interior labelling for a geographic partition.

    This is the artifact that enables the boundary-vs-interior sensor analysis
    (audit Item 12). Every sensor is labelled boundary/interior per client, with
    a flat global lookup keyed by sensor id so the prediction npz (which stores
    `sensor_ids`) can be split post-hoc without re-deriving the partition.

    Args:
        model (str): model id used in filenames (e.g. 'fedgtfp').
        dataset (str): dataset name (case-insensitive; lower-cased in filename).
        strategy (str): partition strategy (e.g. 'geographic_kmeans').
        num_clients (int): number of clients.
        client_sensors (dict): {client_id: iterable of global sensor indices}.
        boundary_sensors (dict): {client_id: set/iterable of global sensor
            indices that have at least one cross-client edge}.
        cross_client_edges (list): [(i, j, ci, cj), ...] directed boundary edges.
        is_baseline (bool): write under baseline_results/ instead.
        extra (dict|None): additional top-level fields to record (e.g. stats).

    Returns:
        str: the path written.
    """
    clients = {}
    sensor_is_boundary = {}
    for cid in sorted(client_sensors, key=lambda c: int(c)):
        sensors = [int(s) for s in client_sensors[cid]]
        bset = set(int(s) for s in boundary_sensors.get(cid, ()))
        boundary = [s for s in sensors if s in bset]
        interior = [s for s in sensors if s not in bset]
        clients[str(int(cid))] = {
            'sensors': sensors,
            'boundary': boundary,
            'interior': interior,
            'num_sensors': len(sensors),
            'num_boundary': len(boundary),
            'num_interior': len(interior),
        }
        for s in sensors:
            sensor_is_boundary[str(s)] = 1 if s in bset else 0

    payload = {
        'dataset': dataset_tag(dataset),
        'partition_strategy': strategy,
        'num_clients': int(num_clients),
        'num_cross_client_edges': len(cross_client_edges),
        'clients': clients,
        'sensor_is_boundary': sensor_is_boundary,
        'cross_client_edges': [[int(i), int(j), int(ci), int(cj)]
                               for (i, j, ci, cj) in cross_client_edges],
    }
    if extra:
        payload.update(extra)

    path = boundary_topology_path(model, dataset, strategy, num_clients,
                                  is_baseline, run_tag=run_tag)
    write_results_json(path, payload)
    return path


# --------------------------------------------------------------------------- #
# Individual artifact writers                                                 #
# --------------------------------------------------------------------------- #
def _format_log_section(header, rounds, footer):
    """Render one seed's per-round table as a list of text lines."""
    lines = []
    for k, v in header.items():
        lines.append(f'# {k}: {v}')
    lines.append('# ' + '-' * 78)
    lines.append(f"# {'round':>5} | {'MAE':>10} | {'RMSE':>10} | {'MAPE%':>7} | "
                 f"{'time(s)':>8} | {'dMAE':>9} | best")
    for r in rounds:
        dmae = '' if r.get('dmae') is None else f"{r['dmae']:+.4f}"
        best = '*' if r.get('is_best') else ''
        lines.append(f"  {r['round']:>5} | {r['mae']:>10.4f} | {r['rmse']:>10.4f} | "
                     f"{r['mape']:>7.2f} | {r['time_s']:>8.2f} | {dmae:>9} | {best}")
    lines.append('# ' + '-' * 78)
    for k, v in footer.items():
        lines.append(f'# {k}: {v}')
    return lines


def write_log(path, sections):
    """Write the per-round log. `sections` is a list of (header, rounds, footer)."""
    out = []
    for i, (header, rounds, footer) in enumerate(sections):
        if i:
            out.append('')
            out.append('=' * 80)
            out.append('')
        out.extend(_format_log_section(header, rounds, footer))
    with open(path, 'w') as f:
        f.write('\n'.join(out) + '\n')


def write_results_json(path, payload):
    """Write the results JSON (per-seed dict or combined dict)."""
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)


def write_prediction_npz(path, y_true, y_pred, client_of_node, sensor_ids,
                         extra=None):
    """Write ground-truth / prediction arrays (original scale) for plotting.

    Args:
        y_true, y_pred (np.ndarray): shape (samples, nodes, horizons), float32.
        client_of_node (np.ndarray): (nodes,) owning client id per node (-1 if
            global eval / not applicable).
        sensor_ids (np.ndarray): (nodes,) global sensor index per node.
        extra (dict|None): additional named arrays to store.
    """
    payload = {
        'y_true': np.asarray(y_true, dtype=np.float32),
        'y_pred': np.asarray(y_pred, dtype=np.float32),
        'client_of_node': np.asarray(client_of_node, dtype=np.int64),
        'sensor_ids': np.asarray(sensor_ids, dtype=np.int64),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)


def _horizon_payload(per_horizon, points_per_hour):
    """Build the horizon-artifact dict from a per-horizon metric list.

    Args:
        per_horizon (list): [[mae, rmse, mape], ...] one row per forecast step.
        points_per_hour (int): used to map minutes -> step for the highlights.
    """
    minutes_per_step = _minute_to_step(points_per_hour)
    full = [{'step': t + 1,
             'minutes': round((t + 1) * minutes_per_step, 2),
             'mae': ph[0], 'rmse': ph[1], 'mape': ph[2]}
            for t, ph in enumerate(per_horizon)]
    highlight = []
    n = len(per_horizon)
    for minute in HIGHLIGHT_MINUTES:
        step = int(round(minute / minutes_per_step))  # 1-based
        if 1 <= step <= n:
            ph = per_horizon[step - 1]
            highlight.append({'minutes': minute, 'step': step,
                              'mae': ph[0], 'rmse': ph[1], 'mape': ph[2]})
    return {'points_per_hour': points_per_hour, 'per_horizon': full,
            'highlight': highlight}


def write_horizon_json(path, per_horizon, points_per_hour, meta=None):
    """Write the per-horizon artifact (single seed)."""
    payload = _horizon_payload(per_horizon, points_per_hour)
    if meta:
        payload['meta'] = meta
    write_results_json(path, payload)


def write_per_client_horizon_json(path, per_client_horizon, points_per_hour,
                                  meta=None):
    """Write the per-client per-horizon artifact (single seed).

    Args:
        per_client_horizon (dict): {client_id: [[mae, rmse, mape], ...]}.
    """
    clients = {}
    for cid, ph in per_client_horizon.items():
        clients[str(cid)] = _horizon_payload(ph, points_per_hour)
    payload = {'points_per_hour': points_per_hour, 'clients': clients}
    if meta:
        payload['meta'] = meta
    write_results_json(path, payload)


# --------------------------------------------------------------------------- #
# Aggregation helpers (across seeds)                                          #
# --------------------------------------------------------------------------- #
def _mean_std(values):
    return float(np.mean(values)), float(np.std(values))


def _aggregate_per_horizon(per_horizon_list, points_per_hour):
    """Mean/std across seeds for an overall per-horizon list."""
    T = len(per_horizon_list[0])
    minutes_per_step = _minute_to_step(points_per_hour)
    full = []
    for t in range(T):
        mae = [h[t][0] for h in per_horizon_list]
        rmse = [h[t][1] for h in per_horizon_list]
        mape = [h[t][2] for h in per_horizon_list]
        full.append({
            'step': t + 1, 'minutes': round((t + 1) * minutes_per_step, 2),
            'mae_mean': _mean_std(mae)[0], 'mae_std': _mean_std(mae)[1],
            'rmse_mean': _mean_std(rmse)[0], 'rmse_std': _mean_std(rmse)[1],
            'mape_mean': _mean_std(mape)[0], 'mape_std': _mean_std(mape)[1],
        })
    highlight = []
    for minute in HIGHLIGHT_MINUTES:
        step = int(round(minute / minutes_per_step))
        if 1 <= step <= T:
            highlight.append({'minutes': minute, 'step': step,
                              **{k: v for k, v in full[step - 1].items()
                                 if k not in ('step', 'minutes')}})
    return {'points_per_hour': points_per_hour, 'per_horizon': full,
            'highlight': highlight}


def _ci95(values):
    """95% t-confidence interval; [mean, mean] when n < 2 or scipy absent."""
    n = len(values)
    if n > 1 and _scipy_stats is not None:
        lo, hi = _scipy_stats.t.interval(
            0.95, n - 1, loc=np.mean(values), scale=_scipy_stats.sem(values))
        return [float(lo), float(hi)]
    return [float(np.mean(values)), float(np.mean(values))]


def _summary_from_per_seed(per_seed):
    """Mean/std/CI summary over a list of per-seed result dicts."""
    maes = [r['test_mae'] for r in per_seed]
    rmses = [r['test_rmse'] for r in per_seed]
    mapes = [r['test_mape'] for r in per_seed]
    return {
        'test_mae_mean': float(np.mean(maes)), 'test_mae_std': float(np.std(maes)),
        'test_mae_ci_95': _ci95(maes),
        'test_rmse_mean': float(np.mean(rmses)), 'test_rmse_std': float(np.std(rmses)),
        'test_rmse_ci_95': _ci95(rmses),
        'test_mape_mean': float(np.mean(mapes)), 'test_mape_std': float(np.std(mapes)),
        'test_mape_ci_95': _ci95(mapes),
    }


# --------------------------------------------------------------------------- #
# High-level orchestration: per-seed write + combined rebuild                 #
# --------------------------------------------------------------------------- #
def _write_per_seed(model, dataset, sa, experiment_meta, is_baseline):
    """Write all five artifacts for a single seed `sa`."""
    part = partition_tag(experiment_meta)
    paths = artifact_paths(model, dataset, [sa['seed']], is_baseline, part=part)
    pph = sa.get('points_per_hour', 12)

    write_log(paths['log'], [(sa['header'], sa['rounds'], sa['footer'])])

    write_results_json(paths['results'], {
        'experiment_metadata': experiment_meta,
        'seed': sa['seed'],
        'result': sa['result'],
    })

    pred = sa.get('pred')
    if pred is not None:
        write_prediction_npz(
            paths['prediction'], pred['y_true'], pred['y_pred'],
            pred['client_of_node'], pred['sensor_ids'],
            extra={'seed': np.asarray([sa['seed']], dtype=np.int64)})

    if sa.get('horizon'):
        write_horizon_json(paths['horizon'], sa['horizon'], pph,
                           meta={'seed': sa['seed'], **experiment_meta})

    if sa.get('per_client_horizon'):
        write_per_client_horizon_json(
            paths['per_client_horizon'], sa['per_client_horizon'], pph,
            meta={'seed': sa['seed'], **experiment_meta})


_SEED_RE = re.compile(r'-seed(\d+)\.')


def _seed_of(path):
    m = _SEED_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _combined_stem(model, dataset, n, part=''):
    return _stem(model, dataset, part, f'{n}seeds')


def _cleanup_stale_combined(model, dataset, is_baseline, keep_n, part=''):
    """Remove '<M>seeds' combined artifacts where M != keep_n (avoids orphans).

    Scoped to ``part`` so a sweep cell only cleans its OWN partition family's
    combined files, never another strategy's / client-count's.
    """
    root = _root(is_baseline)
    glob_tail = _stem(model, dataset, part, '*seeds')
    patterns = [
        os.path.join(root, 'logs', model, glob_tail + '.log'),
        os.path.join(root, 'results', model, glob_tail + '.json'),
        os.path.join(root, 'prediction', model, glob_tail + '.npz'),
        os.path.join(root, 'horizon', model, glob_tail + '.json'),
        os.path.join(root, 'per-client-horizon', model, glob_tail + '.json'),
    ]
    keep = f'-{keep_n}seeds.'
    for pat in patterns:
        for p in glob.glob(pat):
            if keep not in os.path.basename(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def rebuild_combined(model, dataset, experiment_meta, is_baseline=False):
    """(Re)build the '<N>seeds' combined artifacts from all per-seed files on disk.

    Idempotent and order-independent, so it works whether seeds ran in one
    process or one-seed-per-process. No combined files are produced for N < 2.
    All globs are scoped to this run's partition_tag so a partition-strategy /
    client-count sweep keeps each cell's artifacts separate.
    """
    root = _root(is_baseline)
    ds = dataset_tag(dataset)
    part = partition_tag(experiment_meta)

    seed_results = sorted(
        glob.glob(os.path.join(root, 'results', model, _stem(model, dataset, part, 'seed*') + '.json')),
        key=lambda p: (_seed_of(p) if _seed_of(p) is not None else 0))
    seeds = [_seed_of(p) for p in seed_results if _seed_of(p) is not None]
    n = len(seeds)
    if n < 2:
        return None

    _cleanup_stale_combined(model, dataset, is_baseline, n, part=part)
    stem = _combined_stem(model, dataset, n, part=part)

    # ---- results: per-seed + summary --------------------------------------
    per_seed = []
    pph = 12
    for p in seed_results:
        obj = json.load(open(p))
        r = dict(obj['result'])
        r['seed'] = obj.get('seed')
        per_seed.append(r)
        pph = r.get('points_per_hour', pph)
    meta = dict(experiment_meta)
    meta['seeds_used'] = seeds
    combined_results = {
        'experiment_metadata': meta,
        'per_seed_results': per_seed,
        'summary': _summary_from_per_seed(per_seed),
    }
    os.makedirs(os.path.join(root, 'results', model), exist_ok=True)
    write_results_json(os.path.join(root, 'results', model, stem + '.json'),
                       combined_results)

    # ---- log: concatenate the per-seed logs -------------------------------
    log_parts = []
    for s in seeds:
        lp = os.path.join(root, 'logs', model, _stem(model, dataset, part, f'seed{s}') + '.log')
        if os.path.exists(lp):
            log_parts.append(open(lp).read().rstrip('\n'))
    os.makedirs(os.path.join(root, 'logs', model), exist_ok=True)
    with open(os.path.join(root, 'logs', model, stem + '.log'), 'w') as f:
        f.write(('\n\n' + '=' * 80 + '\n\n').join(log_parts) + '\n')

    # ---- horizon: mean/std across seeds -----------------------------------
    hz_dir = os.path.join(root, 'horizon', model)
    hz_lists = []
    for s in seeds:
        hp = os.path.join(hz_dir, _stem(model, dataset, part, f'seed{s}') + '.json')
        if os.path.exists(hp):
            obj = json.load(open(hp))
            hz_lists.append([[h['mae'], h['rmse'], h['mape']]
                             for h in obj['per_horizon']])
    if hz_lists:
        payload = _aggregate_per_horizon(hz_lists, pph)
        payload['meta'] = meta
        write_results_json(os.path.join(hz_dir, stem + '.json'), payload)

    # ---- per-client horizon: mean/std across seeds ------------------------
    pch_dir = os.path.join(root, 'per-client-horizon', model)
    by_client = {}  # cid -> list (over seeds) of per_horizon lists
    for s in seeds:
        pp = os.path.join(pch_dir, _stem(model, dataset, part, f'seed{s}') + '.json')
        if not os.path.exists(pp):
            continue
        obj = json.load(open(pp))
        for cid, c in obj['clients'].items():
            ph = [[h['mae'], h['rmse'], h['mape']] for h in c['per_horizon']]
            by_client.setdefault(cid, []).append(ph)
    if by_client:
        clients = {cid: _aggregate_per_horizon(lst, pph)
                   for cid, lst in by_client.items()}
        write_results_json(os.path.join(pch_dir, stem + '.json'),
                           {'points_per_hour': pph, 'clients': clients,
                            'meta': meta})

    # ---- prediction: y_true + per-seed mean/std prediction ----------------
    pred_dir = os.path.join(root, 'prediction', model)
    y_true = client_of_node = sensor_ids = None
    psum = psq = None
    cnt = 0
    for s in seeds:
        np_path = os.path.join(pred_dir, _stem(model, dataset, part, f'seed{s}') + '.npz')
        if not os.path.exists(np_path):
            continue
        d = np.load(np_path)
        yp = d['y_pred'].astype(np.float64)
        if psum is None:
            y_true = d['y_true']
            client_of_node = d['client_of_node']
            sensor_ids = d['sensor_ids']
            psum = yp.copy()
            psq = yp * yp
        else:
            psum += yp
            psq += yp * yp
        cnt += 1
    if cnt:
        mean = (psum / cnt).astype(np.float32)
        var = np.maximum(psq / cnt - (psum / cnt) ** 2, 0.0)
        std = np.sqrt(var).astype(np.float32)
        np.savez_compressed(
            os.path.join(pred_dir, stem + '.npz'),
            y_true=np.asarray(y_true, dtype=np.float32),
            y_pred=mean, y_pred_mean=mean, y_pred_std=std,
            client_of_node=np.asarray(client_of_node, dtype=np.int64),
            sensor_ids=np.asarray(sensor_ids, dtype=np.int64),
            seeds=np.asarray(seeds, dtype=np.int64))

    return combined_results


def _add_scores(sa, experiment_meta):
    """Attach the four-rule scores (lib/scoring.py) to a seed's result dict.

    Computed from the seed's own prediction arrays, so every adapter's result
    JSON carries the revised paper's headline rule without per-adapter code.
    Never fatal; skipped when there is no prediction bundle or scores exist.
    """
    try:
        res = sa.get('result')
        pred = sa.get('pred')
        if res is None or pred is None or res.get('scores') is not None:
            return
        from lib import scoring
        thr = float(experiment_meta.get('eval_mask_thr', 0.1)) if experiment_meta else 0.1
        res['scores'] = scoring.score_all(pred['y_pred'], pred['y_true'],
                                          pred.get('client_of_node'), thr=thr)
    except Exception as e:  # pragma: no cover
        print('[results_io] scoring skipped: %s' % e)


def write_run(model, dataset, experiment_meta, seed_artifacts, is_baseline=False):
    """Write per-seed artifacts for this process's seeds, then rebuild combined.

    Args:
        model (str): model id used in filenames (e.g. 'fedgtfp', 'fedgtp').
        dataset (str): dataset name (case-insensitive; lower-cased in filenames).
        experiment_meta (dict): metadata stored in the JSON artifacts.
        seed_artifacts (list[dict]): one entry per seed run in THIS process.
        is_baseline (bool): write under baseline_results/ instead of fedgtfp_results/.

    Returns:
        dict|None: the combined results dict if one was (re)built, else None.
    """
    # KBS revision: baseline adapters have no --run_tag, so a rerun would
    # overwrite the submitted artifacts. FEDGTFP_RUN_TAG (set by the revision
    # launchers) is appended to the filename stem of baseline runs, and the
    # frozen-partition directory is recorded in the metadata.
    experiment_meta = dict(experiment_meta or {})
    env_tag = os.environ.get('FEDGTFP_RUN_TAG', '').strip()
    if env_tag and is_baseline and not experiment_meta.get('run_tag'):
        experiment_meta['run_tag'] = env_tag
    if os.environ.get('FEDGTFP_PARTITION_DIR'):
        experiment_meta.setdefault('frozen_partition_dir',
                                   os.environ.get('FEDGTFP_PARTITION_DIR'))
    for sa in seed_artifacts:
        _add_scores(sa, experiment_meta)
        _write_per_seed(model, dataset, sa, experiment_meta, is_baseline)
    return rebuild_combined(model, dataset, experiment_meta, is_baseline)
