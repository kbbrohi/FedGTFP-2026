"""Per-seed masked MAE for METR-LA arms A/B/C, plus a manual paired t-test
(no scipy dependency assumed). Run from the fedgtfp project root on server1.

    python3 recompute_affine_stats.py
"""
import math
import os
import numpy as np

PRED_DIR = "fedgtfp_results/prediction/fedgtfp"
SEEDS = [42, 123, 456, 789, 2024]
TAU = 0.1

ARMS = {
    "A": "metr-la-geographic_kmeans-c10-STID_REVIN_MASK_NORES-seed{seed}.npz",
    "B": "metr-la-geographic_kmeans-c10-AFFINE_LOCAL-seed{seed}.npz",
    "C": "metr-la-geographic_kmeans-c10-AFFINE_FROZEN-seed{seed}.npz",
}


def masked_mae(y_true, y_pred, tau=TAU):
    mask = np.abs(y_true) > tau
    return float(np.mean(np.abs(y_pred[mask] - y_true[mask])))


def paired_ttest(a, b):
    diffs = np.array(a) - np.array(b)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se = sd_d / math.sqrt(n)
    t = mean_d / se if se > 0 else float("nan")
    return mean_d, t, n


def main():
    per_arm = {}
    for arm, pattern in ARMS.items():
        vals = []
        for seed in SEEDS:
            path = os.path.join(PRED_DIR, f"fedgtfp-{pattern.format(seed=seed)}")
            if not os.path.exists(path):
                print(f"MISSING: {path}")
                continue
            d = np.load(path)
            vals.append(masked_mae(d["y_true"], d["y_pred"]))
        per_arm[arm] = vals
        print(f"Arm {arm}: per-seed masked MAE = {[round(v,4) for v in vals]}  mean={np.mean(vals):.4f}")

    print()
    for pair in [("A", "B"), ("A", "C")]:
        x, y = per_arm[pair[0]], per_arm[pair[1]]
        if len(x) == len(y) and len(x) > 1:
            mean_d, t, n = paired_ttest(y, x)  # B-A or C-A, matching "Delta favours simpler arm" convention
            print(f"{pair[1]} vs {pair[0]}: n={n}  mean_diff(B-A or C-A)={mean_d:.4f}  t={t:.3f}")
        else:
            print(f"{pair[1]} vs {pair[0]}: cannot pair (n_A={len(x)}, n_other={len(y)})")


if __name__ == "__main__":
    main()
