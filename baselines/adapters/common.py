# -*- coding: utf-8 -*-
"""
baselines/adapters/common.py

Shared utilities for the FedGTFP baseline adapters (Phase 6 scaffolding).

Each adapter (run_<baseline>.py) is a thin shim that:
  1. loads a FedGTFP partition assignment (saved by
     lib.geographic_partition.GeographicPartitioner.save_partition),
  2. translates it into the format the baseline repository expects,
  3. invokes that baseline's training entry point, and
  4. writes results in a standardised JSON layout.

This module holds the dataset-agnostic plumbing for steps 1 and 4 (and helpers
for 2) so the per-baseline files stay focused on integration glue. The actual
baseline-specific translation/training calls are left as TODOs in each adapter.
"""

import os
import json

# Project root = two levels up from baselines/adapters/.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REPOSITORIES_DIR = os.path.join(PROJECT_ROOT, 'baselines', 'repositories')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'saved_results')

# Default per-dataset adjacency / sample paths (mirror the *_fedgtfp.conf files).
DATASET_PATHS = {
    'PEMS04': {
        'adj': 'data/raw/PEMS04/PEMS04_adj.npy',
        'npz': 'data/raw/PEMS04/PEMS04_r1_d1_w1_astcgn.npz',
        'num_of_vertices': 307,
    },
    'PEMS08': {
        'adj': 'data/raw/PEMS08/PEMS08_adj.npy',
        'npz': 'data/raw/PEMS08/PEMS08_r1_d1_w1_astcgn.npz',
        'num_of_vertices': 170,
    },
    'METR-LA': {
        'adj': 'data/raw/METR-LA/METR-LA_adj.npy',
        'npz': 'data/raw/METR-LA/METR-LA_r1_d1_w1_astcgn.npz',
        'num_of_vertices': 207,
    },
    'PEMS-BAY': {
        'adj': 'data/raw/PEMS-BAY/PEMS-BAY_adj.npy',
        'npz': 'data/raw/PEMS-BAY/PEMS-BAY_r1_d1_w1_astcgn.npz',
        'num_of_vertices': 325,
    },
    'LargeST-SD': {
        'adj': 'data/raw/LargeST-SD/sd_rn_adj.npy',
        'npz': 'data/raw/LargeST-SD/LargeST-SD_r1_d1_w1_astcgn.npz',
        'num_of_vertices': 716,
    },
}


def repo_path(*parts):
    """Build an absolute path inside baselines/repositories/.

    Args:
        *parts (str): Path components under the repositories directory.

    Returns:
        str: The absolute path.
    """
    return os.path.join(REPOSITORIES_DIR, *parts)


def load_partition_json(path):
    """Load a FedGTFP partition assignment JSON.

    Args:
        path (str): Path to a JSON saved by GeographicPartitioner.save_partition.

    Returns:
        dict: With keys including 'dataset_name', 'strategy', 'num_clients',
        'seed', and 'assignment' (client_id-string -> list[int] sensor indices).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError('[load_partition_json] not found: %s' % path)
    with open(path, 'r') as f:
        return json.load(f)


def partition_to_client_sensor_lists(partition):
    """Extract {client_id(int): list[int] sensor indices} from a partition dict.

    Args:
        partition (dict): Output of load_partition_json.

    Returns:
        dict[int, list[int]]: Per-client global sensor index lists.
    """
    assignment = partition.get('assignment', {})
    return {int(cid): [int(s) for s in idx] for cid, idx in assignment.items()}


def default_partition_path(dataset, strategy, num_clients, seed):
    """Conventional location of a saved partition for a configuration.

    Args:
        dataset (str): Dataset name.
        strategy (str): Partition strategy.
        num_clients (int): Number of clients.
        seed (int): Partition seed.

    Returns:
        str: A path under saved_results/partitions/.
    """
    fname = '%s_%s_%dclients_seed%d.json' % (dataset, strategy, num_clients, seed)
    return os.path.join(RESULTS_DIR, 'partitions', fname)


def standardized_result(baseline_name, dataset, strategy, num_clients, seed,
                        metrics, extra=None):
    """Build the standardised result dict shared by all baseline adapters.

    Args:
        baseline_name (str): Baseline identifier (e.g. 'fedgtp').
        dataset (str): Dataset name.
        strategy (str): Partition strategy.
        num_clients (int): Number of clients.
        seed (int): Run seed.
        metrics (dict): At minimum test_mae/test_rmse/test_mape (floats).
        extra (dict, optional): Any extra fields to attach.

    Returns:
        dict: The standardised result structure.
    """
    result = {
        'experiment_metadata': {
            'baseline': baseline_name,
            'dataset': dataset,
            'partition_strategy': strategy,
            'num_clients': num_clients,
            'seed': seed,
        },
        'metrics': {
            'test_mae': metrics.get('test_mae'),
            'test_rmse': metrics.get('test_rmse'),
            'test_mape': metrics.get('test_mape'),
        },
    }
    if extra:
        result['extra'] = extra
    return result


def save_results(baseline_name, dataset, strategy, seed, metrics, extra=None,
                 num_clients=None):
    """Persist baseline results to saved_results/{baseline}_results/.

    Output path: saved_results/{baseline_name}_results/{dataset}_{strategy}_{seed}.json

    Args:
        baseline_name (str): Baseline identifier (e.g. 'fedgtp').
        dataset (str): Dataset name.
        strategy (str): Partition strategy.
        seed (int): Run seed.
        metrics (dict): Metric dict (see standardized_result).
        extra (dict, optional): Extra fields.
        num_clients (int, optional): Number of clients (recorded in metadata).

    Returns:
        str: The path written.
    """
    out_dir = os.path.join(RESULTS_DIR, '%s_results' % baseline_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, '%s_%s_%s.json' % (dataset, strategy, seed))

    result = standardized_result(baseline_name, dataset, strategy, num_clients,
                                 seed, metrics, extra=extra)
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print('[common.save_results] wrote %s' % out_path)
    return out_path


def build_arg_parser(description):
    """Build the argument parser common to every baseline adapter.

    Args:
        description (str): Adapter description for --help.

    Returns:
        argparse.ArgumentParser: Parser with --dataset, --partition_strategy,
        --num_clients, --seed, and --partition_path.
    """
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--dataset', type=str, required=True,
                   choices=list(DATASET_PATHS.keys()))
    p.add_argument('--partition_strategy', type=str, default='geographic_kmeans')
    p.add_argument('--num_clients', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--partition_path', type=str, default=None,
                   help='Path to a saved partition JSON; if omitted, the '
                        'conventional default_partition_path is used.')
    return p


def resolve_partition_path(args):
    """Return the partition JSON path for a parsed adapter args namespace.

    Args:
        args: Parsed args from build_arg_parser.

    Returns:
        str: --partition_path if given, else the conventional default.
    """
    if getattr(args, 'partition_path', None):
        return args.partition_path
    return default_partition_path(args.dataset, args.partition_strategy,
                                  args.num_clients, args.seed)
