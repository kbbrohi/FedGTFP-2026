#!/usr/bin/env python3
"""Paper 2 (FedGTFP) baseline runner -- single entry point for the FEDERATED baselines.

Each baseline is implemented as an adapter under ``baselines/adapters/`` that:
  * reuses FedGTFP's geographic partition + disjoint per-client loaders (the SAME
    splits, 12-step horizon, and local evaluation as the proposed model), and
  * writes the 5 standardized artifacts to ``baseline_results/`` via
    ``lib.results_io`` (logs / results / prediction / horizon / per-client-horizon).

This script only DISPATCHES to the right adapter; all data loading, training,
evaluation, and artifact output live in the adapter. (The Paper-1 centralized
baseline machinery that used to live here has been removed -- this file is purely
about Paper 2.)

Usage (paths are resolved absolutely, so it runs from anywhere):
    python run_baselines.py --models fedgtp --dataset PEMS08 \
        --seeds 42 --rounds 5 --local_epochs 1 --num_clients 10
    python run_baselines.py --all --dataset PEMS08 \
        --seeds 42 123 456 789 2024 --rounds 100
    # LargeST-SD needs CPU-resident data (and a high-RAM session):
    python run_baselines.py --models fedgtp --dataset LargeST-SD --data_device cpu ...
"""
import argparse
import importlib
import os
import sys
import time

import torch

# Federated baseline adapters: baseline name -> module name under
# baselines/adapters/. Add an entry here as each adapter is implemented.
ADAPTER_BASELINES = {
    # Federated baselines (all use geographic partition + disjoint loaders)
    'fedgtp':       'run_fedgtp',
    'fedgode':      'run_fedgode',
    'fedgru':       'run_fedgru',
    'bfrt':         'run_bfrt',
    'neighborfl':   'run_neighborfl',
    'cnfgnn':       'run_cnfgnn',
    'feddis':       'run_feddis',
    'autofed':      'run_autofed',
    'pfedctp':      'run_pfedctp',
    'lstmdstgcrn':  'run_federated_lstm_dstgcrn',
    # Centralized reference baselines (ASTGCN backbone, same as FedGTFP)
    'astgcn_centralized': 'run_centralized_astgcn',  # upper bound: all sensors pooled
    'astgcn_local':       'run_local_astgcn',         # lower bound: no federation
}

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _fed_config_for(dataset, config_arg):
    """Resolve the ``*_fedgtfp.conf`` an adapter needs (it has [Geographic]).

    Uses an explicit ``--config`` if it points at a fedgtfp conf, else derives
    ``configurations/<dataset>_fedgtfp.conf`` from the dataset name.
    """
    if config_arg and config_arg.endswith('_fedgtfp.conf') and os.path.exists(config_arg):
        return config_arg
    return os.path.join(_ROOT, 'configurations', '%s_fedgtfp.conf' % dataset)


def run_adapter_baseline(name, args, device):
    """Dispatch to a federated baseline adapter (e.g. FedGTP).

    The adapter owns partition + training + the 5-artifact output; here we only
    hand it the fedgtfp config, seeds, and the federated knobs.
    """
    sys.path.insert(0, os.path.join(_HERE, 'adapters'))
    sys.path.insert(0, _ROOT)  # Add project root so adapters can import from lib/
    mod = importlib.import_module(ADAPTER_BASELINES[name.lower()])
    config = _fed_config_for(args.dataset, args.config)
    if not os.path.exists(config):
        print("[run_baselines] adapter config not found: %s" % config)
        return
    le = 'own' if args.local_epochs is None else str(args.local_epochs)
    lr_note = 'adapter default' if args.lr is None else str(args.lr)
    print("\n%s\n# Baseline '%s' | dataset=%s | config=%s\n# rounds=%d local_epochs=%s "
          "clients=%d partition=%s data_device=%s lr=%s | seeds=%s\n%s"
          % ('#' * 100, name, args.dataset, os.path.basename(config), args.rounds,
             le, args.num_clients, args.partition_strategy,
             args.data_device, lr_note, args.seeds, '#' * 100))
    # compile_models is forwarded to every adapter, but run() only applies an
    # override when the adapter's parser actually defines it (hasattr guard), so
    # adapters without a --compile flag are unaffected.
    mod.run(config, args.seeds, rounds=args.rounds, device=device,
            local_epochs=args.local_epochs, num_clients=args.num_clients,
            data_device=args.data_device, partition_strategy=args.partition_strategy,
            batch_size=args.batch_size, compile_models=args.compile_models,
            compile_mode=args.compile_mode, lr=args.lr,
            graph=args.graph)


def main():
    parser = argparse.ArgumentParser(description='Paper 2 federated baseline runner')
    parser.add_argument('--dataset', required=True,
                        help='PEMS04 | PEMS08 | METR-LA | PEMS-BAY | LargeST-SD')
    parser.add_argument('--models', nargs='+', default=None,
                        help='Baselines to run. Available: %s' % list(ADAPTER_BASELINES))
    parser.add_argument('--all', action='store_true',
                        help='Run every registered baseline.')
    parser.add_argument('--config', default=None,
                        help='Optional explicit *_fedgtfp.conf (else derived from --dataset).')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456, 789, 2024])
    parser.add_argument('--rounds', type=int, default=100,
                        help='Federated rounds.')
    parser.add_argument('--local_epochs', type=int, default=None,
                        help='Override local epochs per round. Default (None) lets '
                             'each baseline use its OWN paper value.')
    parser.add_argument('--num_clients', type=int, default=10)
    parser.add_argument('--lr', type=float, default=None,
                        help='Override every selected adapter\'s learning rate. '
                             'Left unset, each adapter keeps its own default '
                             '(1e-3 for fedgru/bfrt/neighborfl/cnfgnn/fedgode, '
                             '3e-3 for fedgtp/feddis/autofed/pfedctp).')
    parser.add_argument('--compile', dest='compile_models',
                        type=lambda s: str(s).lower() == 'true', default=False,
                        help="torch.compile client models where the adapter supports "
                             "it (currently lstmdstgcrn). Big win for launch-bound "
                             "recurrent baselines; ignored by adapters without it.")
    parser.add_argument('--compile_mode', type=str, default='reduce-overhead',
                        choices=['reduce-overhead', 'default', 'max-autotune'],
                        help="torch.compile mode; 'reduce-overhead' engages CUDA graphs.")
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size. Default (None) lets each '
                             'baseline use its OWN default.')
    parser.add_argument('--partition_strategy', type=str, default='geographic_kmeans')
    parser.add_argument('--data_device', type=str, default='auto', choices=['auto', 'cpu'],
                        help="'cpu' keeps per-client data in host RAM (use for LargeST-SD).")
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--graph', type=str, default=None, choices=['full', 'identity'],
                        help="CNFGNN only: 'identity' = graph-off control (server GCN "
                             "over self-loops). Ignored by adapters without --graph.")
    args = parser.parse_args()

    if args.all:
        models_to_run = list(ADAPTER_BASELINES)
    elif args.models:
        unknown = [m for m in args.models if m.lower() not in ADAPTER_BASELINES]
        if unknown:
            print("Unknown baseline(s): %s. Available: %s"
                  % (unknown, list(ADAPTER_BASELINES)))
            sys.exit(1)
        models_to_run = args.models
    else:
        print("Specify --all or --models %s" % list(ADAPTER_BASELINES))
        sys.exit(1)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print("Using device: %s" % device)

    t0 = time.time()
    for name in models_to_run:
        run_adapter_baseline(name, args, device)
    print("\nAll baselines done in %.1f min. Artifacts under baseline_results/."
          % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
