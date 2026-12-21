# -*- coding: utf-8 -*-
"""Emit corrected METR-LA table cells under masked evaluation.

Produces, per method: MAE / RMSE / MAPE as mean +/- sd over five seeds, each
scored per seed and then averaged. Feeds Table 3 (main comparison) and Table 5
(component ablation).

Masks:
  MAE, RMSE  |y_true| > 0.1   excludes stored-missing entries only
  MAPE       y_true > 10.0    unchanged from the original implementation
"""
import glob
import io
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
EXTRA = os.path.join(ROOT, "results", "fedgtfp_results", "metr_preds")
SEARCH_FED = [
    os.path.join(ROOT, "results", "fedgtfp_results", "prediction", "fedgtfp"),
    os.path.join(ROOT, "results", "fedgtfp_results",
                 "stid_nores-fedgtfp_results", "prediction", "fedgtfp"),
    os.path.join(EXTRA, "fedgtfp_results", "stid_nores-fedgtfp_results",
                 "prediction", "fedgtfp"),
]
SEARCH_BASE = [
    os.path.join(ROOT, "results", "baseline_results", "prediction"),
    os.path.join(EXTRA, "baseline_results", "prediction"),
]

ROWS = [
    ("STID (central.)",                  "fed", "STID_CENTRAL", 1),
    ("STID (local)",                     "fed", "STID_LOCAL", 10),
    ("FedGRU",                           "base", "fedgru", 10),
    ("BFRT",                             "base", "bfrt", 10),
    ("NeighborFL",                       "base", "neighborfl", 10),
    ("CNFGNN",                           "base", "cnfgnn", 10),
    ("FedGTP",                           "base", "fedgtp", 10),
    ("FedGODE",                          "base", "fedgode", 10),
    ("FedDis",                           "base", "feddis", 10),
    ("AutoFed",                          "base", "autofed", 10),
    ("pFedCTP",                          "base", "pfedctp", 10),
    ("STID backbone (ours)",             "fed", "STID_NORES", 10),
    ("STID + C-RevIN (ours)",            "fed", "STID_REVIN_MASK_NORES", 10),
    ("STID + C-RevIN + Decomp (ours)",   "fed", "STID_REVIN_DECOMP_NORES", 10),
    # ablation-only rows
    ("  C-RevIN unmasked stats",         "fed", "STID_REVIN_NORES", 10),
    ("  Decomp alone",                   "fed", "STID_DECOMP_NORES", 10),
    ("  C-RevIN + MoE",                  "fed", "STID_REVIN_MOE_NORES", 10),
    ("  full C1+C2+C3",                  "fed", "STID_REVIN_DECOMP_MOE_NORES", 10),
]


def seed_of(p):
    m = re.search(r"seed(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else None


def files_for(kind, tag, k):
    out = []
    if kind == "fed":
        stem = "fedgtfp-metr-la-geographic_kmeans-c%d-%s-seed*.npz" % (k, tag)
        for d in SEARCH_FED:
            out += glob.glob(os.path.join(d, stem))
    else:
        stem = "%s-metr-la-geographic_kmeans-c10-seed*.npz" % tag
        for d in SEARCH_BASE:
            out += glob.glob(os.path.join(d, tag, stem))
    return sorted({p for p in out if seed_of(p)}, key=seed_of)


def score(path):
    d = np.load(path)
    yt = d["y_true"].astype(np.float64)
    yp = (d["y_pred"] if "y_pred" in d.files else d["y_pred_mean"]).astype(np.float64)
    d.close()
    e = np.abs(yp - yt)
    v = np.abs(yt) > 0.1
    mp = yt > 10.0
    r = (float(e[v].mean()),
         float(np.sqrt(((yp[v] - yt[v]) ** 2).mean())),
         float((e[mp] / yt[mp]).mean() * 100.0))
    del yt, yp, e, v, mp
    return r


res = {}
for label, kind, tag, k in ROWS:
    fs = files_for(kind, tag, k)
    if not fs:
        print("MISSING %s" % label, file=sys.stderr)
        continue
    a = np.array([score(f) for f in fs])
    res[label] = {
        "n": len(fs),
        "mae": (a[:, 0].mean(), a[:, 0].std(ddof=1)),
        "rmse": (a[:, 1].mean(), a[:, 1].std(ddof=1)),
        "mape": (a[:, 2].mean(), a[:, 2].std(ddof=1)),
    }

print("METR-LA under masked evaluation, per-seed averaged\n")
print("%-32s %3s %16s %16s %16s" % ("method", "n", "MAE", "RMSE", "MAPE"))
print("-" * 88)
for label, _, _, _ in ROWS:
    r = res.get(label)
    if not r:
        continue
    print("%-32s %3d  %6.3f +/-%.3f  %6.3f +/-%.3f  %6.2f +/-%.2f" % (
        label, r["n"], r["mae"][0], r["mae"][1],
        r["rmse"][0], r["rmse"][1], r["mape"][0], r["mape"][1]))

# best among federated rows (references and our ablation base excluded, per the
# existing Table 3 convention)
EXCL = {"STID (central.)", "STID (local)", "STID backbone (ours)"}
comp = {k: v for k, v in res.items() if k not in EXCL and not k.startswith("  ")}
print("\nbest federated per metric (Table 3 bolding convention):")
for m in ("mae", "rmse", "mape"):
    b = min(comp, key=lambda k: comp[k][m][0])
    print("  %-5s %-32s %.3f" % (m.upper(), b, comp[b][m][0]))

print("\n\nLaTeX cells, METR-LA (MAE & RMSE & MAPE):\n")
for label, _, _, _ in ROWS:
    r = res.get(label)
    if not r:
        continue
    print("%% %-32s $%.2f \\pm %.2f$ & $%.2f \\pm %.2f$ & $%.2f \\pm %.2f$" % (
        label, r["mae"][0], r["mae"][1], r["rmse"][0], r["rmse"][1],
        r["mape"][0], r["mape"][1]))

json.dump({k: {kk: list(vv) if isinstance(vv, tuple) else vv
               for kk, vv in v.items()} for k, v in res.items()},
          io.open(os.path.join(ROOT, "results", "metrla_rows.json"), "w",
                  encoding="utf-8"), indent=1)
print("\nwritten: results/metrla_rows.json")
