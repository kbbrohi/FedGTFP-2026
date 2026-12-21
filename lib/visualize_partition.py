# -*- coding: utf-8 -*-
"""
lib/visualize_partition.py

Phase 2.2 visualisation helper for geographic partitions.

Produces a scatter plot of all sensors coloured by their assigned federated
client. For datasets with real coordinates the axes are longitude/latitude; for
datasets that fell back to a spectral graph embedding (PEMS04/PEMS08) the axes
are the two spectral components.

This function is NOT invoked during Phase 2 implementation; it is intended to be
called manually for verification, e.g.::

    from lib.geographic_partition import GeographicPartitioner
    from lib.visualize_partition import visualize_partition

    p = GeographicPartitioner('METR-LA', num_clients=10, strategy='kmeans')
    p.load_metadata(metadata_path='data/raw/METR-LA/graph_sensor_locations.csv',
                    adj_path='data/raw/METR-LA/METR-LA_adj.npy')
    p.partition_kmeans()
    visualize_partition('METR-LA', p, None)
"""

import os

import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless backend; safe on servers without DISPLAY
import matplotlib.pyplot as plt


def _default_output_path(dataset_name, partitioner):
    """Build the conventional output path for a partition plot.

    Args:
        dataset_name (str): Dataset identifier.
        partitioner (GeographicPartitioner): Partitioner with strategy/clients.

    Returns:
        str: plots/partitions/{dataset}_{strategy}_{num_clients}clients.png
    """
    fname = '%s_%s_%dclients.png' % (dataset_name, partitioner.strategy,
                                     partitioner.num_clients)
    return os.path.join('plots', 'partitions', fname)


def visualize_partition(dataset_name, partitioner, output_path):
    """Render and save a scatter plot of sensors coloured by client assignment.

    Args:
        dataset_name (str): Dataset identifier (used in the title).
        partitioner (GeographicPartitioner): A partitioner that has already had
            ``load_metadata`` and a ``partition_*`` method called, so that
            ``coords`` and the assignment are available.
        output_path (str, optional): Destination PNG path. If None, a default
            path under plots/partitions/ is used. Parent directories are created.

    Returns:
        str: The path the figure was written to.

    Raises:
        RuntimeError: If the partitioner has no coordinates or assignment.
    """
    if partitioner.coords is None:
        raise RuntimeError('[visualize_partition] partitioner has no coords; call load_metadata()')
    assignment = partitioner.get_client_sensors()   # raises if no partition

    coords = np.asarray(partitioner.coords)
    is_spectral = getattr(partitioner, 'coord_kind', None) == 'spectral'

    if output_path is None:
        output_path = _default_output_path(dataset_name, partitioner)
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap('tab20')
    client_ids = sorted(assignment.keys())

    for k, cid in enumerate(client_ids):
        idx = np.asarray(assignment[cid], dtype=int)
        if idx.size == 0:
            continue
        # For lat/lng, plot longitude on x and latitude on y (conventional map
        # orientation); coords columns are [lat, lng].
        if is_spectral:
            xs, ys = coords[idx, 0], coords[idx, 1]
        else:
            xs, ys = coords[idx, 1], coords[idx, 0]
        ax.scatter(xs, ys, s=12, color=cmap(k % 20),
                   label='client %d (n=%d)' % (cid, idx.size))

    if is_spectral:
        ax.set_xlabel('spectral component 1')
        ax.set_ylabel('spectral component 2')
        space = 'spectral embedding'
    else:
        ax.set_xlabel('longitude')
        ax.set_ylabel('latitude')
        space = 'lat/lng'

    ax.set_title('%s geographic partition (%s, %d clients) - %s'
                 % (dataset_name, partitioner.strategy, partitioner.num_clients, space))
    ax.legend(loc='best', fontsize='small', markerscale=1.5, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print('[visualize_partition] saved:', output_path)
    return output_path
