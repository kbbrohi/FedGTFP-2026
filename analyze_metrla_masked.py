# -*- coding: utf-8 -*-
"""METR-LA under a masked metric: per-seed, like-for-like, every method.

Answers three questions the paper depends on:

  Q1  Does C-RevIN still beat its own backbone once missing entries stop being
      scored as ground-truth zeros?
  Q2  Does FedGTFP still lead every METR-LA cell against the nine baselines?
  Q3  How much of the reported mask-aware gain (0.346 MAE) was the metric?

METHOD
Everything is scored per seed and then averaged. That matters: scoring the
seed-averaged prediction instead is worth roughly 0.037 MAE of free ensembling
gain on METR-LA, which is the same order as the margins in dispute. Any method
lacking per-seed files is reported but EXCLUDED from the ranking, and said so.

  MAE, RMSE : masked at |y_true| > 0.1  (excludes stored-missing only)
  MAPE      : y_true > 10.0             (unchanged from the original code)

Paired tests use the five seeds as replicates, matching the paper's protocol.
"""
import glob
import io
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
try:
    from scipy import stats as _st
except ImportError:
    _st = None

ROOT = os.path.dirname(os.path.abspath(__file__))
FED = os.path.join(ROOT, "results", "fedgtfp_results", "prediction", "fedgtfp")
FED_NESTED = os.path.join(ROOT, "results", "fedgtfp_results",
                          "stid_nores-fedgtfp_results", "prediction", "fedgtfp")
BASE = os.path.join(ROOT, "results", "baseline_results", "prediction")
# the METR-LA per-seed pull was extracted into its own subtree; search it too
EXTRA = os.path.join(ROOT, "results", "fedgtfp_results", "metr_preds")
FED_EXTRA = os.path.join(EXTRA, "fedgtfp_results", "stid_nores-fedgtfp_results",
                         "prediction", "fedgtfp")
BASE_EXTRA = os.path.join(EXTRA, "baseline_results", "prediction")

VALID_THR, MAPE_THR = 0.1, 10.0

OURS = [
    ("STID backbone",            "STID_NORES"),
    ("C-RevIN (unmasked stats)", "STID_REVIN_NORES"),
    ("C-RevIN (mask-aware)",     "STID_REVIN_MASK_NORES"),
    ("Decomp only",              "STID_DECOMP_NORES"),
    ("FedGTFP (C-RevIN+Decomp)", "STID_REVIN_DECOMP_NORES"),
    ("C-RevIN+MoE",              "STID_REVIN_MOE_NORES"),
    ("full (C1+C2+C3)",          "STID_REVIN_DECOMP_MOE_NORES"),
    ("STID (central.)",          "STID_CENTRAL"),
    ("STID (local)",             "STID_LOCAL"),
]
BASELINES = ["fedgru", "bfrt", "neighborfl", "cnfgnn", "fedgtp",
             "fedgode", "feddis", "autofed", "pfedctp"]


def seed_of(p):
    m = re.search(r"seed(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else None


def our_files(tag):
    k = 1 if tag == "STID_CENTRAL" else 10
    stem = "fedgtfp-metr-la-geographic_kmeans-c%d-%s-seed*.npz" % (k, tag)
    hits = (glob.glob(os.path.join(FED, stem))
            + glob.glob(os.path.join(FED_NESTED, stem))
            + glob.glob(os.path.join(FED_EXTRA, stem)))
    return sorted({p for p in hits if seed_of(p)}, key=seed_of)


def base_files(m):
    stem = "%s-metr-la-geographic_kmeans-c10-seed*.npz" % m
    hits = (glob.glob(os.path.join(BASE, m, stem))
            + glob.glob(os.path.join(BASE_EXTRA, m, stem)))
    return sorted({p for p in hits}, key=seed_of)


def score(path):
    d = np.load(path)
    yt = d["y_true"].astype(np.float64)
    yp = d["y_pred"].astype(np.float64) if "y_pred" in d.files \
        else d["y_pred_mean"].astype(np.float64)
    d.close()
    err = np.abs(yp - yt)
    v = np.abs(yt) > VALID_THR
    mp = yt > MAPE_THR
    out = (float(err.mean()),
           float(err[v].mean()),
           float(np.sqrt(((yp - yt) ** 2).mean())),
           float(np.sqrt(((yp[v] - yt[v]) ** 2).mean())),
           float((err[mp] / yt[mp]).mean() * 100.0))
    del yt, yp, err, v, mp
    return out


def collect(files):
    if not files:
        return None
    a = np.array([score(f) for f in files])   # cols: maeraw, mae, rmseraw, rmse, mape
    return {"n": len(files), "seeds": [seed_of(f) for f in files],
            "per_seed_mae": a[:, 1], "per_seed_rmse": a[:, 3],
            "mae_raw": a[:, 0].mean(), "mae": a[:, 1].mean(),
            "rmse_raw": a[:, 2].mean(), "rmse": a[:, 3].mean(),
            "mape": a[:, 4].mean(),
            "mae_sd": a[:, 1].std(ddof=1) if len(a) > 1 else 0.0,
            "rmse_sd": a[:, 3].std(ddof=1) if len(a) > 1 else 0.0}


def paired(a, b):
    """b - a over shared seeds; negative favours b."""
    if a is None or b is None or a["n"] != b["n"] or a["n"] < 2:
        return None
    d = b["per_seed_mae"] - a["per_seed_mae"]
    out = {"delta": float(d.mean()), "wins": int((d < 0).sum()), "n": len(d)}
    if _st is not None:
        t, p = _st.ttest_rel(b["per_seed_mae"], a["per_seed_mae"])
        out["t"], out["p"] = float(t), float(p)
    return out


R = {}
print("scoring (per-seed only) ...")
for name, tag in OURS:
    r = collect(our_files(tag))
    if r:
        R[name] = r
        print("  %-26s n=%d" % (name, r["n"]))
    else:
        print("  %-26s MISSING" % name)
for m in BASELINES:
    r = collect(base_files(m))
    if r:
        R[m] = r
        print("  %-26s n=%d" % (m, r["n"]))
    else:
        print("  %-26s MISSING (no per-seed files)" % m)

print("\n" + "=" * 80)
print("METR-LA, masked metric, per-seed averaged")
print("%-27s %3s %8s %8s %8s %8s %8s" % ("method", "n", "MAEraw", "MAE", "sd", "RMSE", "MAPE"))
print("-" * 80)
for k in [n for n, _ in OURS] + BASELINES:
    r = R.get(k)
    if not r:
        continue
    print("%-27s %3d %8.3f %8.3f %8.3f %8.3f %8.2f"
          % (k, r["n"], r["mae_raw"], r["mae"], r["mae_sd"], r["rmse"], r["mape"]))

print("\n" + "=" * 80)
print("Q1  Does C-RevIN still beat the backbone under a masked metric?")
print("=" * 80)
for label, tag in (("C-RevIN (mask-aware)", "C-RevIN (mask-aware)"),
                   ("FedGTFP (C-RevIN+Decomp)", "FedGTFP (C-RevIN+Decomp)")):
    t = paired(R.get("STID backbone"), R.get(tag))
    if t:
        extra = ("  t=%+.2f p=%.4f" % (t["t"], t["p"])) if "t" in t else ""
        print("  backbone -> %-26s  %+.4f MAE  %d/%d seeds%s"
              % (tag, t["delta"], t["wins"], t["n"], extra))
    else:
        print("  backbone -> %-26s  cannot pair (missing or unequal n)" % tag)

print("\n" + "=" * 80)
print("Q2  Does FedGTFP still lead every METR-LA cell?")
print("=" * 80)
comparable = {k: v for k, v in R.items() if v["n"] >= 2}
for metric, key in (("MAE", "mae"), ("RMSE", "rmse"), ("MAPE", "mape")):
    order = sorted(comparable, key=lambda k: comparable[k][key])
    best = order[0]
    ours = "FedGTFP (C-RevIN+Decomp)"
    mark = "OURS BEST" if best == ours else "beaten by %s" % best
    gap = comparable[ours][key] - comparable[best][key] if ours in comparable else float("nan")
    print("  %-5s best=%-27s %8.3f   %s (gap %+.3f)"
          % (metric, best, comparable[best][key], mark, gap))

print("\n" + "=" * 80)
print("Q3  How much of the mask-aware gain was the metric?")
print("=" * 80)
u, m = R.get("C-RevIN (unmasked stats)"), R.get("C-RevIN (mask-aware)")
if u and m:
    print("  reported (unmasked metric): %.4f -> %.4f  = %+.4f"
          % (u["mae_raw"], m["mae_raw"], m["mae_raw"] - u["mae_raw"]))
    print("  honest   (masked metric)  : %.4f -> %.4f  = %+.4f"
          % (u["mae"], m["mae"], m["mae"] - u["mae"]))

missing = [b for b in BASELINES if b not in R]
if missing:
    print("\n*** EXCLUDED from ranking, no per-seed files: %s ***" % ", ".join(missing))

json.dump({k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
               for kk, vv in v.items()} for k, v in R.items()},
          io.open(os.path.join(ROOT, "results", "metrla_masked.json"), "w",
                  encoding="utf-8"), indent=1)
print("\nwritten: results/metrla_masked.json")
