import os
import h5py
import numpy as np
import pandas as pd
import pickle

base = 'data/raw'

print("="*60)
print("DATASET VERIFICATION")
print("="*60)

# PEMS04
print("\n1. PEMS04")
try:
    pems04_files = os.listdir(os.path.join(base, 'PEMS04'))
    print(f"   Files: {pems04_files}")
    data = np.load(os.path.join(base, 'PEMS04', 
                  [f for f in pems04_files if f.endswith('.npz')][0]))
    print(f"   Data shape: {data[list(data.keys())[0]].shape}")
except Exception as e:
    print(f"   ERROR: {e}")

# PEMS08
print("\n2. PEMS08")
try:
    pems08_files = os.listdir(os.path.join(base, 'PEMS08'))
    print(f"   Files: {pems08_files}")
    data = np.load(os.path.join(base, 'PEMS08',
                  [f for f in pems08_files if f.endswith('.npz')][0]))
    print(f"   Data shape: {data[list(data.keys())[0]].shape}")
except Exception as e:
    print(f"   ERROR: {e}")

# METR-LA
print("\n3. METR-LA")
try:
    with h5py.File(os.path.join(base, 'METR-LA', 'metr-la.h5'), 'r') as f:
        data_key = list(f.keys())[0]
        shape = f[data_key]['block0_values'].shape
    print(f"   Traffic data shape: {shape}")
    with open(os.path.join(base, 'METR-LA', 'adj_mx.pkl'), 'rb') as f:
        sensor_ids, _, adj = pickle.load(f, encoding='latin1')
    print(f"   Sensors: {len(sensor_ids)}, Adjacency: {adj.shape}")
except Exception as e:
    print(f"   ERROR: {e}")

# PEMS-BAY
print("\n4. PEMS-BAY")
try:
    with h5py.File(os.path.join(base, 'PEMS-BAY', 'pems-bay.h5'), 'r') as f:
        data_key = list(f.keys())[0]
        shape = f[data_key]['block0_values'].shape
    print(f"   Traffic data shape: {shape}")
    with open(os.path.join(base, 'PEMS-BAY', 'adj_mx_bay.pkl'), 'rb') as f:
        sensor_ids, _, adj = pickle.load(f, encoding='latin1')
    print(f"   Sensors: {len(sensor_ids)}, Adjacency: {adj.shape}")
except Exception as e:
    print(f"   ERROR: {e}")

# LargeST-SD
print("\n5. LargeST-SD")
try:
    sd_meta = pd.read_csv(os.path.join(base, 'LargeST-SD', 'sd_meta.csv'))
    print(f"   Sensors in metadata: {len(sd_meta)}")
    print(f"   Metadata columns: {sd_meta.columns.tolist()}")
    sd_adj = np.load(os.path.join(base, 'LargeST-SD', 'sd_rn_adj.npy'))
    print(f"   Adjacency shape: {sd_adj.shape}")
    with h5py.File(os.path.join(base, 'LargeST-SD', 'sd_his_2019.h5'), 'r') as f:
        data_key = list(f.keys())[0]
        shape = f[data_key]['block0_values'].shape
    print(f"   Traffic data shape: {shape}")
except Exception as e:
    print(f"   ERROR: {e}")

print("\n" + "="*60)
print("VERIFICATION COMPLETE")
print("="*60)