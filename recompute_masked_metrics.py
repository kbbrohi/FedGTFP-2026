# -*- coding: utf-8 -*-
"""Recompute test metrics with a zero-target mask, from stored predictions.

WHY
fedgtfp.py:2127 computes MAE and RMSE over every entry of the target tensor,
including entries that are stored zeros standing for missing readings. Only
MAPE is masked (labels > 10). METR-LA carries 12.41% such entries in its test
split, so its MAE and RMSE are inflated by roughly 14% and 21%; the other three
benchmarks carry 1.3%, 0.36% and 0.01% and are essentially unaffected.

The metric is a pure function of y_true and y_pred, both of which are stored in
the prediction artifacts. So the correction needs no retraining -- it is a
re-scoring of runs that already exist.

WHAT THIS DOES AND DOES NOT FIX
The training loss (nn.SmoothL1Loss, unmasked) is a separate matter. These
models were trained to predict the stored zeros, so a masked evaluation reports
their honest forecasting accuracy on real observations, not the accuracy a
model trained with a masked loss would reach. That model would likely score
better on METR-LA still. This tool therefore UNDER-claims, which is the right
direction to err; the manuscript should say so explicitly.

MASKS
  MAE, RMSE : |y_true| > VALID_THR (0.1)  -- excludes stored-missing only
  MAPE      : y_true > MAPE_THR (10.0)    -- unchanged from the original code,
              so the MAPE column stays comparable to what was reported

USAGE
  python recompute_masked_metrics.py                 # everything, cached
  python recompute_masked_metrics.py --datasets metr-la
  python recompute_masked_metrics.py --force         # ignore the cache
"""
import argparse
import glob
import io
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))
FED_PRED = os.path.join(ROOT, "results", "fedgtfp_results", "prediction", "fedgtfp")
BASE_PRED = os.path.join(ROOT, "results", "baseline_results", "prediction")
CACHE = os.path.join(ROOT, "results", "masked_metrics.json")

VALID_THR = 0.1
MAPE_THR = 10.0

DATASETS = ["pems04", "pems08", "metr-la", "pems-bay"]
LABEL = {"pems04": "PEMS04", "pems08": "PEMS08",
         "metr-la": "METR-LA", "pems-bay": "PEMS-BAY"}

OUR_TAGS = [
    "STID_NORES", "STID_REVIN_NORES", "STID_REVIN_MASK_NORES",
    "STID_DECOMP_NORES", "STID_REVIN_DECOMP_NORES",
    "STID_REVIN_MOE_NORES", "STID_REVIN_DECOMP_MOE_NORES",
    "STID_CENTRAL", "STID_LOCAL",
]
BASELINES = ["fedgru", "bfrt", "neighborfl", "cnfgnn", "fedgtp",
             "fedgode", "feddis", "autofed", "pfedctp"]


def score(path):
    """Masked and unmasked metrics for one prediction file.

    Loads one array at a time and frees it: the long-horizon files reach
    450 MB and holding several at once is what OOM-killed the preprocessing
    earlier in this project.
    """
    d = np.load(path)
    key = "y_pred_mean" if "y_pred_mean" in d.files else "y_pred"
    yt = d[key.replace("y_pred_mean", "y_true").replace("y_pred", "y_true")]
    yt = yt.astype(np.float64)
    yp = d[key].astype(np.float64)
    d.close()

    err = np.abs(yp - yt)
    out = {
        "mae_raw": float(err.mean()),
        "rmse_raw": float(np.sqrt(((yp - yt) ** 2).mean())),
    }

    valid = np.abs(yt) > VALID_THR
    out["invalid_frac"] = float(1.0 - valid.mean())
    if valid.any():
        out["mae"] = float(err[valid].mean())
        out["rmse"] = float(np.sqrt(((yp[valid] - yt[valid]) ** 2).mean()))
    else:
        out["mae"] = out["rmse"] = float("nan")

    mp = yt > MAPE_THR
    out["mape"] = (float((err[mp] / yt[mp]).mean() * 100.0)
                   if mp.any() else float("nan"))

    del d, yt, yp, err, valid, mp
    return out


def seed_of(path):
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


def gather(pattern):
    """Per-seed files if present, else the combined file."""
    per = [p for p in glob.glob(pattern) if seed_of(p) is not None]
    if per:
        return sorted(per, key=seed_of), "per-seed"
    comb = [p for p in glob.glob(pattern) if re.search(r"\d+seeds\.npz$", p)]
    return (sorted(comb), "combined") if comb else ([], "none")


def aggregate(files):
    rows = [score(f) for f in files]
    if not rows:
        return None
    keys = rows[0].keys()
    out = {"n": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = float(v.mean())
        out[k + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cache = {}
    if os.path.exists(CACHE) and not args.force:
        cache = json.load(io.open(CACHE, encoding="utf-8"))
        print("loaded cache with %d entries\n" % len(cache))

    todo = []
    for ds in args.datasets:
        for tag in OUR_TAGS:
            k = 1 if tag == "STID_CENTRAL" else 10
            todo.append((ds, tag, os.path.join(
                FED_PRED, "fedgtfp-%s-geographic_kmeans-c%d-%s-*.npz" % (ds, k, tag))))
        for m in BASELINES:
            todo.append((ds, m, os.path.join(
                BASE_PRED, m, "%s-%s-geographic_kmeans-c10-*.npz" % (m, ds))))

    for ds, tag, pat in todo:
        ck = "%s::%s" % (ds, tag)
        if ck in cache and not args.force:
            continue
        files, kind = gather(pat)
        if not files:
            continue
        print("  scoring %-30s %-9s %s (%d files)" % (tag, LABEL[ds], kind, len(files)))
        agg = aggregate(files)
        if agg:
            agg["source"] = kind
            cache[ck] = agg
            json.dump(cache, io.open(CACHE, "w", encoding="utf-8"), indent=1)

    print("\ncache written: %s (%d entries)\n" % (CACHE, len(cache)))

    for ds in args.datasets:
        print("=" * 84)
        print("%s   (MAE/RMSE masked at |y|>%.1f; MAPE unchanged at y>%.0f)"
              % (LABEL[ds], VALID_THR, MAPE_THR))
        print("%-30s %4s %8s %8s %8s %8s %8s %8s" % (
            "method", "n", "MAEraw", "MAE", "dMAE", "RMSEraw", "RMSE", "MAPE"))
        print("-" * 84)
        sources = set()
        for tag in OUR_TAGS + BASELINES:
            r = cache.get("%s::%s" % (ds, tag))
            if not r:
                continue
            sources.add(r.get("source", "?"))
            flag = "" if r.get("source") == "per-seed" else "  <- combined"
            print("%-30s %4d %8.3f %8.3f %+8.3f %8.3f %8.3f %8.2f%s" % (
                tag, r["n"], r["mae_raw"], r["mae"], r["mae"] - r["mae_raw"],
                r["rmse_raw"], r["rmse"], r["mape"], flag))
        if len(sources) > 1:
            print("")
            print("  *** MIXED SOURCES -- these rows are NOT comparable. ***")
            print("  Rows marked 'combined' are scored on the seed-averaged")
            print("  prediction, which cancels seed noise and lowers error by")
            print("  roughly 0.04 MAE on METR-LA. Per-seed rows get no such")
            print("  help. Pull per-seed prediction files for the combined")
            print("  rows before putting any of this in a table.")
        inv = [r["invalid_frac"] for k, r in cache.items() if k.startswith(ds + "::")]
        if inv:
            print("invalid fraction in test targets: %.2f%%" % (100 * np.mean(inv)))
        print()


if __name__ == "__main__":
    main()
