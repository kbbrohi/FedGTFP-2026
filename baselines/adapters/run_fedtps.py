# -*- coding: utf-8 -*-
"""run_fedtps.py - FedGTFP adapter for FedTPS.

Baseline repository: baselines/repositories/FedTPS

Scaffolding only (Phase 6): loads a FedGTFP partition, (TODO) translates it into
FedTPS's expected input format, (TODO) runs FedTPS's training entry point, and
saves standardized results via common.save_results.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

BASELINE_NAME = 'fedtps'
REPO_DIR = common.repo_path('FedTPS')


def translate_partition(partition, dataset):
    """TODO: translate a FedGTFP partition into FedTPS's input format.

    Args:
        partition (dict): Loaded partition JSON.
        dataset (str): Dataset name.

    Returns:
        object: Baseline-specific client/sensor structure.

    Raises:
        NotImplementedError: Scaffolding placeholder.
    """
    client_sensors = common.partition_to_client_sensor_lists(partition)
    paths = common.DATASET_PATHS[dataset]
    # TODO: map client_sensors + paths into FedTPS's expected config/data
    #       structures (see REPO_DIR for FedTPS's entry point and data loader).
    raise NotImplementedError('translate_partition for %s not implemented' % BASELINE_NAME)


def run_training(args, translated):
    """TODO: invoke FedTPS's training entry point.

    Args:
        args: Parsed adapter args.
        translated: Output of translate_partition.

    Returns:
        dict: metrics with test_mae/test_rmse/test_mape.

    Raises:
        NotImplementedError: Scaffolding placeholder.
    """
    # TODO: sys.path.insert(0, REPO_DIR); import the FedTPS training module and
    #       run it with the translated partition; collect test metrics.
    raise NotImplementedError('run_training for %s not implemented' % BASELINE_NAME)


def main():
    """Adapter entry point."""
    parser = common.build_arg_parser('FedGTFP adapter for FedTPS')
    args = parser.parse_args()

    partition_path = common.resolve_partition_path(args)
    partition = common.load_partition_json(partition_path)

    translated = translate_partition(partition, args.dataset)
    metrics = run_training(args, translated)

    common.save_results(BASELINE_NAME, args.dataset, args.partition_strategy,
                        args.seed, metrics, num_clients=args.num_clients)


if __name__ == '__main__':
    main()
