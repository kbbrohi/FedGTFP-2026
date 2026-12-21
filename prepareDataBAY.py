# -*- coding: utf-8 -*-
"""
prepareDataBAY.py

Phase 1.2 preprocessing script for the PEMS-BAY dataset.

Converts the raw PEMS-BAY traffic speed HDF5 file into the .npz sample format
consumed by the existing ASTGCN / Fed-ASTGCN pipeline (see prepareData.py and
lib/utils.load_graphdata_channel1). It also extracts the adjacency matrix from
the supplied pickle tuple and stores it as a uniform (N, N) .npy file.

Output:
    data/raw/PEMS-BAY/PEMS-BAY_r1_d1_w1_astcgn.npz
    data/raw/PEMS-BAY/PEMS-BAY_adj.npy

Notes
-----
* Single-feature dataset: the produced x tensor has F = 1 (do NOT pad to F = 3).
* The .h5 file is read with h5py (NOT pd.read_hdf); root key auto-detected
  (PEMS-BAY uses 'speed'). Sensor IDs in axis0 are integers for this dataset.
* This script is intentionally standalone; it embeds copies of the sliding-window
  helpers so it can be uploaded and run on the server without other modules.
* The script is NOT meant to be run on the local Windows machine (it requires
  server RAM); it is written and verified statically here.
"""

import os
import pickle

import numpy as np
import h5py
import pandas as pd


# --------------------------------------------------------------------------- #
# Configuration constants                                                      #
# --------------------------------------------------------------------------- #
DATASET_NAME = 'PEMS-BAY'

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw', DATASET_NAME)

H5_PATH = os.path.join(DATA_DIR, 'pems-bay.h5')
ADJ_PKL_PATH = os.path.join(DATA_DIR, 'adj_mx_bay.pkl')

# np.savez_compressed appends the '.npz' suffix automatically, so the base name
# below results in PEMS-BAY_r1_d1_w1_astcgn.npz.
OUT_NPZ_BASE = os.path.join(DATA_DIR, 'PEMS-BAY_r1_d1_w1_astcgn')
OUT_ADJ_PATH = os.path.join(DATA_DIR, 'PEMS-BAY_adj.npy')

# Temporal context configuration (matches prepareData.py defaults).
NUM_OF_WEEKS = 1
NUM_OF_DAYS = 1
NUM_OF_HOURS = 1
POINTS_PER_HOUR = 12      # 5-minute sampling interval -> 12 points / hour
# Horizon. Overridable from the environment so a long-horizon run can be driven
# from a bash script without editing this file:  NUM_FOR_PREDICT=48 python ...
NUM_FOR_PREDICT = int(os.environ.get('NUM_FOR_PREDICT', 12))

# Keep each horizon in its own archive. Empty at 12, so the existing filename
# is unchanged and no published result is invalidated.
if int(NUM_FOR_PREDICT) != 12:
    OUT_NPZ_BASE += '_p%d' % int(NUM_FOR_PREDICT)


# --------------------------------------------------------------------------- #
# Sliding-window helpers (copied from prepareData.py to stay standalone)        #
# --------------------------------------------------------------------------- #
def search_data(sequence_length, num_of_depend, label_start_idx,
                num_for_predict, units, points_per_hour):
    """Locate the (start, end) index ranges for one temporal dependency type.

    Mirrors prepareData.search_data exactly so generated samples are identical
    in structure to the existing PEMS pipeline.

    Args:
        sequence_length (int): Total length of the history sequence.
        num_of_depend (int): Number of dependency windows of this type.
        label_start_idx (int): First index of the prediction target.
        num_for_predict (int): Number of points predicted per sample.
        units (int): Stride unit (week: 7 * 24, day: 24, hour: 1).
        points_per_hour (int): Number of points per hour.

    Returns:
        list[tuple[int, int]] or None: Reversed list of (start, end) ranges, or
        None when the requested window falls outside the sequence.

    Raises:
        ValueError: If points_per_hour is not positive.
    """
    if points_per_hour < 0:
        raise ValueError("[search_data] points_per_hour should be greater than 0!")

    if label_start_idx + num_for_predict > sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        if units == 1:
            # Recent component. The original offset is points_per_hour * i, a
            # fixed 12 steps, which keeps the window
            # [start, start + num_for_predict) strictly before the target only
            # while num_for_predict <= points_per_hour. At num_for_predict = 48
            # the window would run to label_start_idx + 36 and hand the model 36
            # of the 48 values it is asked to predict. Stepping back in blocks of
            # num_for_predict keeps block i immediately before the target at every
            # horizon, and is identical to the original when
            # num_for_predict == points_per_hour == 12.
            start_idx = label_start_idx - num_for_predict * i
        else:
            # Daily and weekly components align to the same clock time on the
            # previous day/week; those offsets (288 and 2016) exceed every horizon
            # studied here, so their windows stay in the past unchanged.
            start_idx = label_start_idx - points_per_hour * units * i
        end_idx = start_idx + num_for_predict
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]


def get_sample_indices(data_sequence, num_of_weeks, num_of_days, num_of_hours,
                       label_start_idx, num_for_predict, points_per_hour=12):
    """Assemble the week/day/hour history samples and the target for one index.

    Mirrors prepareData.get_sample_indices.

    Args:
        data_sequence (np.ndarray): Shape (sequence_length, num_of_vertices,
            num_of_features).
        num_of_weeks (int): Number of weekly dependency windows.
        num_of_days (int): Number of daily dependency windows.
        num_of_hours (int): Number of hourly dependency windows.
        label_start_idx (int): First index of the prediction target.
        num_for_predict (int): Number of points predicted per sample.
        points_per_hour (int): Number of points per hour.

    Returns:
        tuple: (week_sample, day_sample, hour_sample, target). Any of the
        samples may be None when the corresponding dependency is unavailable.
    """
    week_sample, day_sample, hour_sample = None, None, None

    if label_start_idx + num_for_predict > data_sequence.shape[0]:
        return week_sample, day_sample, hour_sample, None

    if num_of_weeks > 0:
        week_indices = search_data(data_sequence.shape[0], num_of_weeks,
                                   label_start_idx, num_for_predict,
                                   7 * 24, points_per_hour)
        if not week_indices:
            return None, None, None, None
        week_sample = np.concatenate([data_sequence[i: j]
                                      for i, j in week_indices], axis=0)

    if num_of_days > 0:
        day_indices = search_data(data_sequence.shape[0], num_of_days,
                                  label_start_idx, num_for_predict,
                                  24, points_per_hour)
        if not day_indices:
            return None, None, None, None
        day_sample = np.concatenate([data_sequence[i: j]
                                     for i, j in day_indices], axis=0)

    if num_of_hours > 0:
        hour_indices = search_data(data_sequence.shape[0], num_of_hours,
                                   label_start_idx, num_for_predict,
                                   1, points_per_hour)
        if not hour_indices:
            return None, None, None, None
        hour_sample = np.concatenate([data_sequence[i: j]
                                      for i, j in hour_indices], axis=0)

    target = data_sequence[label_start_idx: label_start_idx + num_for_predict]

    return week_sample, day_sample, hour_sample, target


def normalization(train, val, test):
    """Z-score normalise val/test using statistics computed on train only.

    Mirrors prepareData.normalization. Statistics are reduced over the batch,
    node and time axes (axis 0, 1, 3), preserving the feature axis.

    Args:
        train (np.ndarray): Train tensor of shape (B, N, F, T).
        val (np.ndarray): Validation tensor of shape (B, N, F, T).
        test (np.ndarray): Test tensor of shape (B, N, F, T).

    Returns:
        tuple: (stats, train_norm, val_norm, test_norm) where stats is a dict
        with keys '_mean' and '_std', each of shape (1, 1, F, 1).
    """
    assert train.shape[1:] == val.shape[1:] and val.shape[1:] == test.shape[1:]
    mean = train.mean(axis=(0, 1, 3), keepdims=True)
    std = train.std(axis=(0, 1, 3), keepdims=True)
    print('[normalization] mean.shape:', mean.shape)
    print('[normalization] std.shape:', std.shape)

    def normalize(x):
        return (x - mean) / std

    train_norm = normalize(train)
    val_norm = normalize(val)
    test_norm = normalize(test)

    return {'_mean': mean, '_std': std}, train_norm, val_norm, test_norm


# --------------------------------------------------------------------------- #
# Dataset-specific loading                                                      #
# --------------------------------------------------------------------------- #
def load_h5_traffic(h5_path):
    """Load traffic values, timestamps and sensor IDs from a pandas HDF5 file.

    Uses h5py with an auto-detected root group key (never pd.read_hdf). The
    pandas HDFStore "fixed" layout stores the value block under
    <root>/block0_values, the columns under <root>/axis0 and the timestamp
    index under <root>/axis1.

    Args:
        h5_path (str): Path to the .h5 file.

    Returns:
        tuple: (data, datetime_index, sensor_ids) where
            data (np.ndarray): float32 array of shape (T, N, 1).
            datetime_index (pd.DatetimeIndex): Timestamps of length T.
            sensor_ids (list[str]): Decoded sensor identifiers of length N.

    Raises:
        FileNotFoundError: If h5_path does not exist.
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError('[load_h5_traffic] file not found: %s' % h5_path)

    with h5py.File(h5_path, 'r') as f:
        root_key = list(f.keys())[0]            # auto-detect root group ('speed')
        print('[load_h5_traffic] detected root key: %r' % root_key)
        group = f[root_key]

        values = group['block0_values'][:]       # (T, N)
        axis0 = group['axis0'][:]                 # sensor ids (integers here)
        axis1 = group['axis1'][:]                 # int64 nanosecond timestamps

    # PEMS-BAY sensor IDs are integers; decode defensively in case of bytes.
    if hasattr(axis0, 'dtype') and axis0.dtype.kind == 'S':
        sensor_ids = [s.decode('utf-8') for s in axis0]
    else:
        sensor_ids = [str(s) for s in axis0]

    datetime_index = pd.to_datetime(axis1)        # int64 ns -> DatetimeIndex

    # (T, N) traffic values -> (T, N, 1) single-feature tensor.
    data = values.astype(np.float32)[:, :, np.newaxis]

    print('[load_h5_traffic] raw values shape: %s' % (values.shape,))
    print('[load_h5_traffic] num sensors: %d' % len(sensor_ids))
    print('[load_h5_traffic] time range: %s -> %s'
          % (datetime_index[0], datetime_index[-1]))

    return data, datetime_index, sensor_ids


def extract_adjacency_from_pkl(pkl_path):
    """Extract the (N, N) adjacency matrix from a METR-LA/PEMS-BAY pickle tuple.

    The pickle contains a tuple (sensor_ids, sensor_id_to_ind, adj_mx); the
    adjacency is at index [2]. Decoded with encoding='latin1' for py2/py3
    pickle compatibility.

    Args:
        pkl_path (str): Path to adj_mx_bay.pkl.

    Returns:
        np.ndarray: Adjacency matrix of shape (N, N), dtype float32.

    Raises:
        FileNotFoundError: If pkl_path does not exist.
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError('[extract_adjacency_from_pkl] file not found: %s' % pkl_path)

    with open(pkl_path, 'rb') as f:
        obj = pickle.load(f, encoding='latin1')

    adj_mx = np.asarray(obj[2], dtype=np.float32)   # index [2] of the tuple
    print('[extract_adjacency_from_pkl] adjacency shape: %s' % (adj_mx.shape,))
    return adj_mx


# --------------------------------------------------------------------------- #
# Core sample generation                                                        #
# --------------------------------------------------------------------------- #
def read_and_generate_dataset(data_seq, datetime_index,
                              num_of_weeks, num_of_days, num_of_hours,
                              num_for_predict, points_per_hour):
    """Build normalised train/val/test sample tensors from a traffic sequence.

    Replicates prepareData.read_and_generate_dataset but operates on an
    in-memory (T, N, 1) array and produces single-feature (F = 1) output.

    Args:
        data_seq (np.ndarray): Traffic sequence of shape (T, N, 1).
        datetime_index (pd.DatetimeIndex): Timestamps of length T (used for
            reporting the chronological coverage of each split).
        num_of_weeks (int): Number of weekly dependency windows.
        num_of_days (int): Number of daily dependency windows.
        num_of_hours (int): Number of hourly dependency windows.
        num_for_predict (int): Prediction horizon.
        points_per_hour (int): Number of points per hour.

    Returns:
        dict: all_data with 'train', 'val', 'test' sub-dicts (keys 'x',
        'target', 'timestamp') and a 'stats' sub-dict (keys '_mean', '_std').
    """
    all_samples = []
    for idx in range(data_seq.shape[0]):
        sample = get_sample_indices(data_seq, num_of_weeks, num_of_days,
                                    num_of_hours, idx, num_for_predict,
                                    points_per_hour)
        if (sample[0] is None) and (sample[1] is None) and (sample[2] is None):
            continue

        week_sample, day_sample, hour_sample, target = sample

        sample = []
        if num_of_weeks > 0:
            week_sample = np.expand_dims(week_sample, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T)
            sample.append(week_sample)
        if num_of_days > 0:
            day_sample = np.expand_dims(day_sample, axis=0).transpose((0, 2, 3, 1))    # (1,N,F,T)
            sample.append(day_sample)
        if num_of_hours > 0:
            hour_sample = np.expand_dims(hour_sample, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T)
            sample.append(hour_sample)

        target = np.expand_dims(target, axis=0).transpose((0, 2, 3, 1))[:, :, 0, :]    # (1,N,T)
        sample.append(target)

        time_sample = np.expand_dims(np.array([idx]), axis=0)                          # (1,1)
        sample.append(time_sample)

        all_samples.append(sample)

    print('[read_and_generate_dataset] total valid samples: %d' % len(all_samples))

    split_line1 = int(len(all_samples) * 0.6)
    split_line2 = int(len(all_samples) * 0.8)

    training_set = [np.concatenate(i, axis=0) for i in zip(*all_samples[:split_line1])]
    validation_set = [np.concatenate(i, axis=0) for i in zip(*all_samples[split_line1: split_line2])]
    testing_set = [np.concatenate(i, axis=0) for i in zip(*all_samples[split_line2:])]

    train_x = np.concatenate(training_set[:-2], axis=-1)    # (B,N,F,T')
    val_x = np.concatenate(validation_set[:-2], axis=-1)
    test_x = np.concatenate(testing_set[:-2], axis=-1)

    train_target = training_set[-2]                          # (B,N,T)
    val_target = validation_set[-2]
    test_target = testing_set[-2]

    train_timestamp = training_set[-1]                       # (B,1)
    val_timestamp = validation_set[-1]
    test_timestamp = testing_set[-1]

    (stats, train_x_norm, val_x_norm, test_x_norm) = normalization(train_x, val_x, test_x)

    all_data = {
        'train': {'x': train_x_norm, 'target': train_target, 'timestamp': train_timestamp},
        'val': {'x': val_x_norm, 'target': val_target, 'timestamp': val_timestamp},
        'test': {'x': test_x_norm, 'target': test_target, 'timestamp': test_timestamp},
        'stats': {'_mean': stats['_mean'], '_std': stats['_std']},
    }

    print('[read_and_generate_dataset] train x:', all_data['train']['x'].shape)
    print('[read_and_generate_dataset] train target:', all_data['train']['target'].shape)
    print('[read_and_generate_dataset] val x:', all_data['val']['x'].shape)
    print('[read_and_generate_dataset] val target:', all_data['val']['target'].shape)
    print('[read_and_generate_dataset] test x:', all_data['test']['x'].shape)
    print('[read_and_generate_dataset] test target:', all_data['test']['target'].shape)
    print('[read_and_generate_dataset] train _mean:', stats['_mean'].shape)
    print('[read_and_generate_dataset] train _std:', stats['_std'].shape)

    # Report the chronological time range covered by each split using the stored
    # label-start indices (timestamp column holds the integer index into data_seq).
    _report_split_time_ranges(datetime_index, train_timestamp, val_timestamp, test_timestamp)

    return all_data


def _report_split_time_ranges(datetime_index, train_ts, val_ts, test_ts):
    """Print the wall-clock time range of each chronological split.

    Args:
        datetime_index (pd.DatetimeIndex): Full timestamp index.
        train_ts (np.ndarray): Train label-start indices, shape (B, 1).
        val_ts (np.ndarray): Validation label-start indices, shape (B, 1).
        test_ts (np.ndarray): Test label-start indices, shape (B, 1).
    """
    for name, ts in (('train', train_ts), ('val', val_ts), ('test', test_ts)):
        if ts.size == 0:
            print('[_report_split_time_ranges] %s split is empty' % name)
            continue
        first = int(ts[0, 0])
        last = int(ts[-1, 0])
        print('[_report_split_time_ranges] %s: %s -> %s'
              % (name, datetime_index[first], datetime_index[last]))


def save_npz(all_data, out_base):
    """Persist the generated splits to a compressed .npz archive.

    Args:
        all_data (dict): Output of read_and_generate_dataset.
        out_base (str): Output path WITHOUT the .npz suffix.

    Returns:
        str: The full path of the written .npz file.
    """
    print('[save_npz] save file:', out_base)
    np.savez_compressed(
        out_base,
        train_x=all_data['train']['x'], train_target=all_data['train']['target'],
        train_timestamp=all_data['train']['timestamp'],
        val_x=all_data['val']['x'], val_target=all_data['val']['target'],
        val_timestamp=all_data['val']['timestamp'],
        test_x=all_data['test']['x'], test_target=all_data['test']['target'],
        test_timestamp=all_data['test']['timestamp'],
        mean=all_data['stats']['_mean'], std=all_data['stats']['_std'],
    )
    return out_base + '.npz'


def verify_npz(npz_path):
    """Reload the saved archive and assert that all shapes are consistent.

    Args:
        npz_path (str): Path to the saved .npz file.

    Raises:
        AssertionError: If any stored array has an unexpected rank or the
            feature dimension is not 1.
    """
    print('[verify_npz] verifying:', npz_path)
    data = np.load(npz_path)
    for key in ('train_x', 'val_x', 'test_x'):
        arr = data[key]
        assert arr.ndim == 4, '[verify_npz] %s should be 4-D, got %s' % (key, arr.shape)
        assert arr.shape[2] == 1, '[verify_npz] %s feature dim should be 1, got %d' % (key, arr.shape[2])
        assert arr.shape[3] == NUM_FOR_PREDICT * (NUM_OF_WEEKS + NUM_OF_DAYS + NUM_OF_HOURS), \
            '[verify_npz] %s time dim mismatch: %d' % (key, arr.shape[3])
    for key in ('train_target', 'val_target', 'test_target'):
        arr = data[key]
        assert arr.ndim == 3, '[verify_npz] %s should be 3-D, got %s' % (key, arr.shape)
        assert arr.shape[2] == NUM_FOR_PREDICT, '[verify_npz] %s horizon mismatch: %d' % (key, arr.shape[2])
    assert data['mean'].shape[2] == 1 and data['std'].shape[2] == 1, \
        '[verify_npz] mean/std feature dim should be 1'
    print('[verify_npz] all shape checks passed.')
    print('[verify_npz]   train_x=%s val_x=%s test_x=%s'
          % (data['train_x'].shape, data['val_x'].shape, data['test_x'].shape))


# --------------------------------------------------------------------------- #
# Entry point                                                                   #
# --------------------------------------------------------------------------- #
def main():
    """Run the full PEMS-BAY preprocessing pipeline end to end."""
    print('[main] === PEMS-BAY preprocessing ===')

    # 1) Load raw traffic data and timestamps.
    data_seq, datetime_index, sensor_ids = load_h5_traffic(H5_PATH)

    # 2) Extract and persist the adjacency matrix in uniform .npy format.
    adj_mx = extract_adjacency_from_pkl(ADJ_PKL_PATH)
    assert adj_mx.shape[0] == data_seq.shape[1], \
        '[main] adjacency N (%d) != number of sensors (%d)' % (adj_mx.shape[0], data_seq.shape[1])
    np.save(OUT_ADJ_PATH, adj_mx)
    print('[main] saved adjacency:', OUT_ADJ_PATH)

    # 3) Generate normalised sliding-window samples.
    all_data = read_and_generate_dataset(
        data_seq, datetime_index,
        NUM_OF_WEEKS, NUM_OF_DAYS, NUM_OF_HOURS,
        NUM_FOR_PREDICT, POINTS_PER_HOUR,
    )

    # 4) Save and verify.
    npz_path = save_npz(all_data, OUT_NPZ_BASE)
    verify_npz(npz_path)

    print('[main] === done ===')


if __name__ == '__main__':
    main()
