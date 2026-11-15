# -*- coding: utf-8 -*-
"""The partition sweep: does C-RevIN's benefit depend on the partition?

The paper argues geographic partitioning is a distinct, harsher regime because
it severs the road graph. Its remedy, C-RevIN, corrects per-window distribution
shift, which exists just as much without any partition at all. This measures
the SAME contrast -- backbone vs backbone + C-RevIN -- under three regimes of
increasing severity:

    centralised   K=1, no partition            STID_CENTRAL      vs SWEEP_CENTRAL_REVIN
    statistical   sample-wise non-IID, K=10    SWEEP_STAT_BACKBONE vs SWEEP_STAT_REVIN
    geographic    disjoint subgraphs, K=10     STID_NORES        vs STID_REVIN_NORES

Decided in advance, before looking:
  gain grows across the three  -> the framing is demonstrated, put it in the abstract
  gain is flat                 -> the honest paper is about distribution shift alone,
                                  and Section 3's cut-edge formalism becomes a paragraph

Paired per seed, since every regime uses the same five seeds.
"""
import glob
import io
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
try:
    from scipy import stats as _st
except ImportError:
    _st = None

ROOT = os.path.dirname(os.path.abspath(__file__))
DIRS = [
    os.path.join(ROOT, "results", "fedgtfp_results", "results", "fedgtfp"),
    os.path.join(ROOT, "results", "fedgtfp_results", "sweep", "fedgtfp_results",
                 "results", "fedgtfp"),
    os.path.join(ROOT, "results", "fedgtfp_results", "New-Runs", "fedgtfp_results",
                 "results", "fedgtfp"),
]
DS = ["pems04", "pems08", "metr-la", "pems-bay"]
LABEL = {"pems04": "PEMS04", "pems08": "PEMS08",
         "metr-la": "METR-LA", "pems-bay": "PEMS-BAY"}

REGIMES = [
    ("centralised (K=1)",   "STID_CENTRAL",        1,  "SWEEP_CENTRAL_REVIN",  1),
    ("statistical (K=10)",  "SWEEP_STAT_BACKBONE", 10, "SWEEP_STAT_REVIN",    10),
    ("geographic (K=10)",   "STID_NORES",          10, "STID_REVIN_NORES",    10),
]
KSENS = [
    ("K=5",  "KSENS_K5_BACKBONE",  "KSENS_K5_REVIN",  5),
    ("K=10", "STID_NORES",         "STID_REVIN_NORES", 10),
    ("K=20", "KSENS_K20_BACKBONE", "KSENS_K20_REVIN", 20),
]


def per_seed(ds, tag, k=10):
    """{seed: test_mae} from whichever directory holds the combined artifact."""
    for d in DIRS:
        for strat in ("geographic_kmeans", "statistical"):
            hits = glob.glob(os.path.join(
                d, "fedgtfp-%s-%s-c%d-%s-*seeds.json" % (ds, strat, k, tag)))
            if hits:
                o = json.load(io.open(hits[0], encoding="utf-8"))
                return {r["seed"]: r["test_mae"] for r in o["per_seed_results"]}
    return None


def contrast(ds, base_tag, base_k, revin_tag, revin_k):
    a, b = per_seed(ds, base_tag, base_k), per_seed(ds, revin_tag, revin_k)
    if not a or not b:
        return None
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    x = np.array([a[s] for s in shared])
    y = np.array([b[s] for s in shared])
    d = y - x
    out = {"n": len(shared), "base": x.mean(), "revin": y.mean(),
           "delta": d.mean(), "rel": 100.0 * d.mean() / x.mean(),
           "wins": int((d < 0).sum())}
    if _st is not None and len(shared) > 1:
        t, p = _st.ttest_rel(y, x)
        out["t"], out["p"] = float(t), float(p)
    return out


print("=" * 88)
print("PARTITION SWEEP -- C-RevIN gain by regime (negative favours C-RevIN)")
print("=" * 88)
print("%-20s %-10s %8s %8s %9s %8s %7s %s"
      % ("regime", "dataset", "backbone", "+C-RevIN", "delta", "rel %", "wins", "p"))
print("-" * 88)

table = {}
for name, bt, bk, rt, rk in REGIMES:
    rows = []
    for ds in DS:
        c = contrast(ds, bt, bk, rt, rk)
        if not c:
            print("%-20s %-10s  (missing)" % (name, LABEL[ds]))
            continue
        rows.append(c)
        p = ("%7.4f" % c["p"]) if "p" in c else "     --"
        print("%-20s %-10s %8.3f %8.3f %+9.3f %+7.2f %4d/%d %s"
              % (name, LABEL[ds], c["base"], c["revin"], c["delta"],
                 c["rel"], c["wins"], c["n"], p))
    if rows:
        table[name] = rows
        mrel = np.mean([r["rel"] for r in rows])
        mabs = np.mean([r["delta"] for r in rows])
        sig = sum(1 for r in rows if r.get("p", 1) < 0.05 and r["delta"] < 0)
        print("%-20s %-10s %8s %8s %+9.3f %+7.2f   %d/%d cells significant"
              % ("", "MEAN", "", "", mabs, mrel, sig, len(rows)))
    print()

print("=" * 88)
print("THE QUESTION: does the gain grow with partition severity?")
print("=" * 88)
for name, _, _, _, _ in REGIMES:
    if name in table:
        rows = table[name]
        print("  %-20s mean relative gain %+6.2f%%   (%d datasets)"
              % (name, np.mean([r["rel"] for r in rows]), len(rows)))
order = [n for n, _, _, _, _ in REGIMES if n in table]
if len(order) == 3:
    g = [np.mean([r["rel"] for r in table[n]]) for n in order]
    print()
    if g[0] > g[1] > g[2]:
        print("  -> gain GROWS with severity. The geographic framing is demonstrated.")
    elif abs(max(g) - min(g)) < 0.5:
        print("  -> gain is FLAT across regimes (spread %.2f pp). The framing is not"
              % (max(g) - min(g)))
        print("     supported: C-RevIN does the same work with or without a partition.")
    else:
        print("  -> gain varies but NOT monotonically in severity (%s)."
              % ", ".join("%.2f" % x for x in g))
        print("     Report the pattern as measured; do not claim a trend.")

print()
print("=" * 88)
print("K-SENSITIVITY -- gain against client count")
print("=" * 88)
print("%-8s %-10s %8s %8s %9s %8s %s"
      % ("K", "dataset", "backbone", "+C-RevIN", "delta", "rel %", "p"))
print("-" * 88)
# A mean is only comparable across K if it covers the same datasets at every K.
# PEMS-BAY runs at K=10 only, so averaging "whatever is present" would put its
# -2.02% into one row and not the others -- which is how -3.29% reached the
# manuscript alongside -4.10% and -4.09%.
kcells = {}
for kname, bt, rt, kk in KSENS:
    for ds in DS:
        c = contrast(ds, bt, kk, rt, kk)
        if c:
            kcells[(kname, ds)] = c
present = {kname: {ds for ds in DS if (kname, ds) in kcells}
           for kname, _, _, _ in KSENS}
common = set(DS)
for kname in present:
    common &= present[kname]

print("Mean is over datasets available at EVERY K: %s"
      % (", ".join(LABEL[d] for d in DS if d in common) or "none"))
extra = sorted({ds for v in present.values() for ds in v} - common)
if extra:
    print("Excluded from the mean (not run at all three K): %s"
          % ", ".join(LABEL[d] for d in extra))
print()

for kname, bt, rt, kk in KSENS:
    rows = []
    for ds in DS:
        c = kcells.get((kname, ds))
        if not c:
            continue
        if ds in common:
            rows.append(c)
        p = ("%7.4f" % c["p"]) if "p" in c else "     --"
        mark = "" if ds in common else "  (excluded from mean)"
        print("%-8s %-10s %8.3f %8.3f %+9.3f %+7.2f %s%s"
              % (kname, LABEL[ds], c["base"], c["revin"], c["delta"],
                 c["rel"], p, mark))
    if rows:
        print("%-8s %-10s %8s %8s %+9.3f %+7.2f   (n=%d datasets)"
              % ("", "MEAN", "", "", np.mean([r["delta"] for r in rows]),
                 np.mean([r["rel"] for r in rows]), len(rows)))
    print()
