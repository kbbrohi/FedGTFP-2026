"""Recompute masked MAE/RMSE for every affine/sweep cell, matching the
paper's own stated protocol: |y|>0.1 validity mask, scored per seed then
averaged. Run from the fedgtfp project root on server1.

    python3 recompute_masked.py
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

CELLS = [
    ("AFFINE_LOCAL  (arm B, c10)", "{ds}-geographic_kmeans-c10-AFFINE_LOCAL-seed{seed}.npz"),
    ("AFFINE_FROZEN (arm C, c10)", "{ds}-geographic_kmeans-c10-AFFINE_FROZEN-seed{seed}.npz"),
    ("SWEEP_CENTRAL_REVIN (c1)   ", "{ds}-geographic_kmeans-c1-SWEEP_CENTRAL_REVIN-seed{seed}.npz"),
    ("SWEEP_STAT_REVIN (statistical, +RevIN)", "{ds}-statistical-c10-SWEEP_STAT_REVIN-seed{seed}.npz"),
    ("SWEEP_STAT_BACKBONE (statistical, backbone)", "{ds}-statistical-c10-SWEEP_STAT_BACKBONE-seed{seed}.npz"),
]


def masked_mae_rmse(y_true, y_pred, tau=TAU):
    mask = np.abs(y_true) > tau
    err = y_pred[mask] - y_true[mask]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse


def unmasked_mae_rmse(y_true, y_pred):
    err = y_pred - y_true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def main():
    print(f"{'cell':55s} {'dataset':10s} {'n_seeds':>7s} {'unmasked_MAE':>13s} {'masked_MAE':>11s} {'masked_RMSE':>11s}")
    for label, pattern in CELLS:
        for ds_key, ds_name in DATASETS.items():
            mae_u_list, mae_m_list, rmse_m_list = [], [], []
            for seed in SEEDS:
                fname = pattern.format(ds=ds_key, seed=seed)
                path = os.path.join(PRED_DIR, f"fedgtfp-{fname}")
                if not os.path.exists(path):
                    continue
                d = np.load(path)
                y_true, y_pred = d["y_true"], d["y_pred"]
                mae_u, _ = unmasked_mae_rmse(y_true, y_pred)
                mae_m, rmse_m = masked_mae_rmse(y_true, y_pred)
                mae_u_list.append(mae_u)
                mae_m_list.append(mae_m)
                rmse_m_list.append(rmse_m)
            if not mae_m_list:
                print(f"{label:55s} {ds_name:10s} {'--':>7s} {'no files found':>13s}")
                continue
            print(f"{label:55s} {ds_name:10s} {len(mae_m_list):>7d} "
                  f"{np.mean(mae_u_list):>13.4f} {np.mean(mae_m_list):>11.4f} {np.mean(rmse_m_list):>11.4f}")

    # also check for the "arm A" (shared, default) prediction files -- same
    # filename convention but WITHOUT a run_tag suffix, since arm A is just
    # the paper's own main geographic FedGTFP run.
    print()
    print("Looking for arm A (shared/default) and SWEEP_CENTRAL_BACKBONE files...")
    for ds_key, ds_name in DATASETS.items():
        for pat, lbl in [
            (f"fedgtfp-{ds_key}-geographic_kmeans-c10-seed*.npz", "arm A (default geographic run)"),
            (f"fedgtfp-{ds_key}-geographic_kmeans-c1-SWEEP_CENTRAL_BACKBONE-seed*.npz", "SWEEP_CENTRAL_BACKBONE"),
        ]:
            matches = glob.glob(os.path.join(PRED_DIR, pat))
            print(f"  {ds_name:10s} {lbl:35s}: {len(matches)} files found")


if __name__ == "__main__":
    main()
