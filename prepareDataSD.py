# -*- coding: utf-8 -*-
"""
prepareDataSD.py

Phase 1.3 preprocessing script for the LargeST-SD (San Diego) dataset.
Memory-efficient version using chunked processing to avoid OOM kills.

Converts sd_his_2019.h5 into LargeST-SD_r1_d1_w1_astcgn.npz matching
the format produced by prepareData.py for PEMS datasets.
"""

import os
import gc
import numpy as np
import h5py
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
DATASET_NAME = 'LargeST-SD'
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw', DATASET_NAME)

H5_PATH = os.path.join(DATA_DIR, 'sd_his_2019.h5')
ADJ_NPY_PATH = os.path.join(DATA_DIR, 'sd_rn_adj.npy')
META_CSV_PATH = os.path.join(DATA_DIR, 'sd_meta.csv')
OUT_NPZ_BASE = os.path.join(DATA_DIR, 'LargeST-SD_r1_d1_w1_astcgn')

NUM_OF_WEEKS = 1
NUM_OF_DAYS = 1
NUM_OF_HOURS = 1
POINTS_PER_HOUR = 12
# Horizon. Overridable from the environment so a long-horizon run can be driven
# from a bash script without editing this file:  NUM_FOR_PREDICT=48 python ...
NUM_FOR_PREDICT = int(os.environ.get('NUM_FOR_PREDICT', 12))

# Keep each horizon in its own archive. Empty at 12, so the existing filename
# is unchanged and no published result is invalidated.
if int(NUM_FOR_PREDICT) != 12:
    OUT_NPZ_BASE += '_p%d' % int(NUM_FOR_PREDICT)

# Chunk size: number of label_start_idx values processed per chunk.
# Each chunk requires approximately:
# chunk_size * 716 * 1 * 36 * 4 bytes for x
# chunk_size * 716 * 12 * 4 bytes for target
# 5000 samples * 716 * 36 * 4 = ~515 MB, safe for 48 GB server
CHUNK_SIZE = 5000


# --------------------------------------------------------------------------- #
# Sliding-window helpers (identical to prepareData.py)                        #
# --------------------------------------------------------------------------- #
def search_data(sequence_length, num_of_depend, label_start_idx,
                num_for_predict, units, points_per_hour):
    if points_per_hour < 0:
        raise ValueError("points_per_hour should be greater than 0!")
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


def get_sample_indices(seq_len, num_of_weeks, num_of_days, num_of_hours,
                       label_start_idx, num_for_predict, points_per_hour=12):
    """Return (week_ranges, day_ranges, hour_ranges) or None if invalid."""
    if label_start_idx + num_for_predict > seq_len:
        return None

    week_ranges = day_ranges = hour_ranges = None

    if num_of_weeks > 0:
        week_ranges = search_data(seq_len, num_of_weeks, label_start_idx,
                                  num_for_predict, 7 * 24, points_per_hour)
        if week_ranges is None:
            return None

    if num_of_days > 0:
        day_ranges = search_data(seq_len, num_of_days, label_start_idx,
                                 num_for_predict, 24, points_per_hour)
        if day_ranges is None:
            return None

    if num_of_hours > 0:
        hour_ranges = search_data(seq_len, num_of_hours, label_start_idx,
                                  num_for_predict, 1, points_per_hour)
        if hour_ranges is None:
            return None

    return week_ranges, day_ranges, hour_ranges


# --------------------------------------------------------------------------- #
# H5 loading                                                                   #
# --------------------------------------------------------------------------- #
def load_h5_traffic(h5_path):
    """Load traffic data using h5py. Returns (data, datetime_index, sensor_ids)."""
    if not os.path.exists(h5_path):
        raise FileNotFoundError('[load_h5_traffic] not found: %s' % h5_path)

    with h5py.File(h5_path, 'r') as f:
        root_key = list(f.keys())[0]
        print('[load_h5_traffic] detected root key: %r' % root_key)
        group = f[root_key]
        values = group['block0_values'][:]    # (T, N)
        axis0 = group['axis0'][:]
        axis1 = group['axis1'][:]

    if hasattr(axis0, 'dtype') and axis0.dtype.kind == 'S':
        sensor_ids = [s.decode('utf-8') for s in axis0]
    else:
        sensor_ids = [str(s) for s in axis0]

    datetime_index = pd.to_datetime(axis1)
    data = values.astype(np.float32)[:, :, np.newaxis]  # (T, N, 1)

    print('[load_h5_traffic] raw values shape: %s' % (values.shape,))
    print('[load_h5_traffic] num sensors: %d' % len(sensor_ids))
    print('[load_h5_traffic] time range: %s -> %s'
          % (datetime_index[0], datetime_index[-1]))

    return data, datetime_index, sensor_ids


# --------------------------------------------------------------------------- #
# First pass: find all valid label indices                                     #
# --------------------------------------------------------------------------- #
def find_valid_indices(seq_len, num_of_weeks, num_of_days, num_of_hours,
                       num_for_predict, points_per_hour):
    """Find all valid label_start_idx values without building any samples."""
    print('[find_valid_indices] scanning %d timesteps...' % seq_len)
    valid = []
    for idx in range(seq_len):
        result = get_sample_indices(seq_len, num_of_weeks, num_of_days,
                                    num_of_hours, idx, num_for_predict,
                                    points_per_hour)
        if result is not None:
            valid.append(idx)
    print('[find_valid_indices] found %d valid indices' % len(valid))
    return valid


# --------------------------------------------------------------------------- #
# Build samples for a batch of indices                                         #
# --------------------------------------------------------------------------- #
def build_samples_for_indices(data_seq, indices, num_of_weeks, num_of_days,
                               num_of_hours, num_for_predict, points_per_hour):
    """Build x and target arrays for a list of label_start_idx values.

    Args:
        data_seq: (T, N, F) numpy array
        indices: list of label_start_idx values

    Returns:
        x_batch: (len(indices), N, F, T_in) float32
        target_batch: (len(indices), N, T_out) float32
        ts_batch: (len(indices), 1) int64
    """
    seq_len = data_seq.shape[0]
    N = data_seq.shape[1]
    F = data_seq.shape[2]
    T_in = num_for_predict * (
        (1 if num_of_weeks > 0 else 0) +
        (1 if num_of_days > 0 else 0) +
        (1 if num_of_hours > 0 else 0)
    )

    x_list = []
    target_list = []
    ts_list = []

    for idx in indices:
        result = get_sample_indices(seq_len, num_of_weeks, num_of_days,
                                    num_of_hours, idx, num_for_predict,
                                    points_per_hour)
        if result is None:
            continue

        week_ranges, day_ranges, hour_ranges = result
        parts = []

        if num_of_weeks > 0:
            week_sample = np.concatenate(
                [data_seq[s:e] for s, e in week_ranges], axis=0)
            parts.append(week_sample)

        if num_of_days > 0:
            day_sample = np.concatenate(
                [data_seq[s:e] for s, e in day_ranges], axis=0)
            parts.append(day_sample)

        if num_of_hours > 0:
            hour_sample = np.concatenate(
                [data_seq[s:e] for s, e in hour_ranges], axis=0)
            parts.append(hour_sample)

        x_concat = np.concatenate(parts, axis=0)  # (T_in, N, F)
        x_transposed = x_concat.transpose(1, 2, 0)  # (N, F, T_in)

        target = data_seq[idx: idx + num_for_predict, :, 0]  # (T_out, N)
        target_transposed = target.T  # (N, T_out)

        x_list.append(x_transposed)
        target_list.append(target_transposed)
        ts_list.append(idx)

    if len(x_list) == 0:
        return None, None, None

    x_batch = np.stack(x_list, axis=0).astype(np.float32)       # (B, N, F, T_in)
    target_batch = np.stack(target_list, axis=0).astype(np.float32)  # (B, N, T_out)
    ts_batch = np.array(ts_list, dtype=np.int64).reshape(-1, 1)  # (B, 1)

    return x_batch, target_batch, ts_batch


# --------------------------------------------------------------------------- #
# Chunked sample generation                                                    #
# --------------------------------------------------------------------------- #
def generate_chunked(data_seq, valid_indices, split_name, chunk_size=CHUNK_SIZE):
    """Generate x, target, timestamp arrays for a set of indices in chunks.

    Processes indices in chunks of chunk_size to avoid peak memory spikes.
    Returns assembled arrays after all chunks are processed.
    """
    all_x = []
    all_target = []
    all_ts = []
    total = len(valid_indices)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk_indices = valid_indices[start:end]

        x_chunk, target_chunk, ts_chunk = build_samples_for_indices(
            data_seq, chunk_indices,
            NUM_OF_WEEKS, NUM_OF_DAYS, NUM_OF_HOURS,
            NUM_FOR_PREDICT, POINTS_PER_HOUR)

        if x_chunk is not None:
            all_x.append(x_chunk)
            all_target.append(target_chunk)
            all_ts.append(ts_chunk)

        if (start // chunk_size) % 5 == 0:
            print(f'  [{split_name}] processed {end}/{total} indices...')

        # Free chunk memory immediately
        del x_chunk, target_chunk, ts_chunk
        gc.collect()

    if len(all_x) == 0:
        raise RuntimeError(f'[generate_chunked] no valid samples for {split_name}')

    print(f'  [{split_name}] concatenating {len(all_x)} chunks...')
    x = np.concatenate(all_x, axis=0)
    target = np.concatenate(all_target, axis=0)
    ts = np.concatenate(all_ts, axis=0)

    del all_x, all_target, all_ts
    gc.collect()

    print(f'  [{split_name}] x={x.shape} target={target.shape}')
    return x, target, ts


# --------------------------------------------------------------------------- #
# Normalization                                                                #
# --------------------------------------------------------------------------- #
def normalization(train, val, test):
    assert train.shape[1:] == val.shape[1:] and val.shape[1:] == test.shape[1:]
    mean = train.mean(axis=(0, 1, 3), keepdims=True)
    std = train.std(axis=(0, 1, 3), keepdims=True)
    std = np.where(std == 0, 1.0, std)  # avoid division by zero
    print('[normalization] mean.shape:', mean.shape)
    print('[normalization] std.shape:', std.shape)

    def normalize(x):
        return (x - mean) / std

    return {'_mean': mean, '_std': std}, normalize(train), normalize(val), normalize(test)


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def main():
    print('[main] === LargeST-SD preprocessing (memory-efficient) ===')

    # 1) Load raw traffic data
    data_seq, datetime_index, sensor_ids = load_h5_traffic(H5_PATH)
    seq_len = data_seq.shape[0]

    # 2) Validate adjacency
    adj_mx = np.load(ADJ_NPY_PATH)
    print('[main] adjacency shape: %s (preserved, not modified)' % (adj_mx.shape,))
    assert adj_mx.shape[0] == adj_mx.shape[1] == data_seq.shape[1], \
        'Adjacency shape mismatch'
    del adj_mx
    gc.collect()

    # 3) Confirm metadata present
    if os.path.exists(META_CSV_PATH):
        print('[main] sensor metadata present (preserved):', META_CSV_PATH)
    else:
        print('[main] WARNING: metadata missing:', META_CSV_PATH)

    # 4) Find all valid indices in one pass (memory efficient)
    valid_indices = find_valid_indices(
        seq_len, NUM_OF_WEEKS, NUM_OF_DAYS, NUM_OF_HOURS,
        NUM_FOR_PREDICT, POINTS_PER_HOUR)

    total = len(valid_indices)
    split1 = int(total * 0.6)
    split2 = int(total * 0.8)

    train_indices = valid_indices[:split1]
    val_indices = valid_indices[split1:split2]
    test_indices = valid_indices[split2:]

    print(f'[main] split sizes: train={len(train_indices)} '
          f'val={len(val_indices)} test={len(test_indices)}')

    # 5) Build train, val, test in chunks
    print('[main] building train samples...')
    train_x, train_target, train_ts = generate_chunked(
        data_seq, train_indices, 'train')

    print('[main] building val samples...')
    val_x, val_target, val_ts = generate_chunked(
        data_seq, val_indices, 'val')

    print('[main] building test samples...')
    test_x, test_target, test_ts = generate_chunked(
        data_seq, test_indices, 'test')

    # Free raw data now that samples are built
    del data_seq
    gc.collect()
    print('[main] raw data freed from memory')

    # 6) Normalize using train statistics only
    print('[main] normalizing...')
    stats, train_x_norm, val_x_norm, test_x_norm = normalization(
        train_x, val_x, test_x)

    del train_x, val_x, test_x
    gc.collect()

    # 7) Save
    print('[main] saving .npz...')
    np.savez_compressed(
        OUT_NPZ_BASE,
        train_x=train_x_norm, train_target=train_target,
        train_timestamp=train_ts,
        val_x=val_x_norm, val_target=val_target,
        val_timestamp=val_ts,
        test_x=test_x_norm, test_target=test_target,
        test_timestamp=test_ts,
        mean=stats['_mean'], std=stats['_std'],
    )
    npz_path = OUT_NPZ_BASE + '.npz'
    print('[main] saved:', npz_path)

    # 8) Verify
    print('[main] verifying...')
    data = np.load(npz_path)
    for key in ('train_x', 'val_x', 'test_x'):
        arr = data[key]
        assert arr.ndim == 4, f'{key} should be 4-D'
        assert arr.shape[2] == 1, f'{key} feature dim should be 1'
        assert arr.shape[3] == 36, f'{key} time dim should be 36'
        print(f'  {key}: {arr.shape}')
    for key in ('train_target', 'val_target', 'test_target'):
        arr = data[key]
        assert arr.ndim == 3, f'{key} should be 3-D'
        assert arr.shape[2] == 12, f'{key} horizon should be 12'
        print(f'  {key}: {arr.shape}')
    print('[main] all shape checks passed.')

    # Report time ranges
    for name, ts in [('train', train_ts), ('val', val_ts), ('test', test_ts)]:
        first = int(ts[0, 0])
        last = int(ts[-1, 0])
        print(f'[main] {name} label indices: {first} -> {last}')

    print('[main] === done ===')


if __name__ == '__main__':
    main()