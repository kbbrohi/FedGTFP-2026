"""Verify which tag is Arm A / the plain backbone, and check for any
statistical-partition prediction files under other names. Run from the
fedgtfp project root on server1.

    python3 recompute_arm_a.py
"""
import glob
import os
import numpy as np

PRED_DIR = "fedgtfp_results/prediction/fedgtfp"
SEEDS = [42, 123, 456, 789, 2024]
TAU = 0.1

DATASETS = {
    "pems04": "PEMS04",
    "pems08": "PEMS08",
    "metr-la": "METR-LA",
    "pems-bay": "PEMS-BAY",
}

CANDIDATES = [
    ("STID_CENTRAL (c1, candidate: none/backbone)", "{ds}-geographic_kmeans-c1-STID_CENTRAL-seed{seed}.npz"),
    ("STID_LOCAL (c10, candidate: local ref)", "{ds}-geographic_kmeans-c10-STID_LOCAL-seed{seed}.npz"),
    ("STID_REVIN_NORES (c10, candidate: Arm A, unmasked stats)", "{ds}-geographic_kmeans-c10-STID_REVIN_NORES-seed{seed}.npz"),
    ("STID_REVIN_MASK_NORES (c10, candidate: Arm A, masked stats)", "{ds}-geographic_kmeans-c10-STID_REVIN_MASK_NORES-seed{seed}.npz"),
    ("STID_REVIN_DECOMP_NORES (c10, candidate: FedGTFP full)", "{ds}-geographic_kmeans-c10-STID_REVIN_DECOMP_NORES-seed{seed}.npz"),
]


def masked_mae(y_true, y_pred, tau=TAU):
    mask = np.abs(y_true) > tau
    return float(np.mean(np.abs(y_pred[mask] - y_true[mask])))


def unmasked_mae(y_true, y_pred):
    return float(np.mean(np.abs(y_pred - y_true)))


def main():
    print(f"{'tag':60s} {'dataset':10s} {'n':>3s} {'unmasked_MAE':>13s} {'masked_MAE':>11s}")
    for label, pattern in CANDIDATES:
        for ds_key, ds_name in DATASETS.items():
            mae_u_list, mae_m_list = [], []
            for seed in SEEDS:
                fname = pattern.format(ds=ds_key, seed=seed)
                path = os.path.join(PRED_DIR, f"fedgtfp-{fname}")
                if not os.path.exists(path):
                    continue
                d = np.load(path)
                y_true, y_pred = d["y_true"], d["y_pred"]
                mae_u_list.append(unmasked_mae(y_true, y_pred))
                mae_m_list.append(masked_mae(y_true, y_pred))
            if not mae_m_list:
                print(f"{label:60s} {ds_name:10s} {'--':>3s} {'no files':>13s}")
                continue
            print(f"{label:60s} {ds_name:10s} {len(mae_m_list):>3d} "
                  f"{np.mean(mae_u_list):>13.4f} {np.mean(mae_m_list):>11.4f}")

    print()
    print("Searching for ANY statistical-partition prediction files...")
    matches = glob.glob(os.path.join(PRED_DIR, "*statistical*"))
    print(f"  {len(matches)} files found matching '*statistical*'")
    for m in matches[:20]:
        print("   ", os.path.basename(m))


if __name__ == "__main__":
    main()
