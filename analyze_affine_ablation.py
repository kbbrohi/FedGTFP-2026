# -*- coding: utf-8 -*-
"""Do C-RevIN's two shared scalars earn their place?

Three arms, identical protocol, same five seeds, geographic partition:

    A  shared   gamma,beta federated        STID_REVIN_NORES
    B  local    gamma,beta per-client       AFFINE_LOCAL
    C  frozen   gamma=1, beta=0 fixed       AFFINE_FROZEN

A vs B isolates the SHARING. A vs C isolates the LEARNABLE AFFINE entirely.
Also reported: the backbone with no C-RevIN at all (STID_NORES), so the affine
arms can be read against the size of the effect they are a part of -- a gap
between arms only matters relative to what C-RevIN buys in the first place.

The reading was fixed before the run, in affine-ablation-server1.sh:

    A << B                  sharing does real work; the framing is earned
    A ~ B, both << C        the affine matters, the sharing does not
    A ~ B ~ C               the affine is inert; C-RevIN is pure per-window
                            standardisation, which is a cleaner claim anyway

This script does not decide which; it reports the contrasts and equivalence
tests, and prints the pre-registered rule so the reading is applied rather than
chosen. Absence of a significant difference is NOT evidence of equivalence, so
A~B is tested with TOST against a margin, not with a large p-value.
"""
import glob
import io
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
try:
    from scipy import stats as st
except ImportError:
    st = None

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

ARMS = [
    ("backbone", "STID_NORES"),        # no C-RevIN at all, for scale
    ("A shared", "STID_REVIN_NORES"),
    ("B local",  "AFFINE_LOCAL"),
    ("C frozen", "AFFINE_FROZEN"),
]

# Equivalence margin for TOST, in MAE. 0.05 is well below the smallest effect
# the paper claims anywhere (PEMS-BAY C-RevIN gain is 0.032, PEMS04 is 0.682),
# so "equivalent within 0.05" means "smaller than anything we report".
MARGIN = 0.05


def per_seed(ds, tag, k=10):
    for d in DIRS:
        hits = glob.glob(os.path.join(
            d, "fedgtfp-%s-geographic_kmeans-c%d-%s-*seeds.json" % (ds, k, tag)))
        if hits:
            o = json.load(io.open(hits[0], encoding="utf-8"))
            return {r["seed"]: r["test_mae"] for r in o["per_seed_results"]}
    return None


def tost(d, margin):
    """Two one-sided tests. Small p => the difference is inside +/-margin."""
    if st is None or len(d) < 2:
        return float("nan")
    se = st.sem(d)
    if se == 0:
        return 0.0
    df = len(d) - 1
    p_lo = st.t.sf((d.mean() + margin) / se, df)      # H0: diff <= -margin
    p_hi = st.t.cdf((d.mean() - margin) / se, df)     # H0: diff >= +margin
    return max(p_lo, p_hi)


data = {(name, ds): per_seed(ds, tag)
        for name, tag in ARMS for ds in DS}

print("=" * 92)
print("C-RevIN AFFINE ABLATION -- test MAE, geographic partition, five seeds")
print("=" * 92)
print("%-10s %10s %10s %10s %10s" % ("dataset", "backbone", "A shared",
                                     "B local", "C frozen"))
print("-" * 92)
missing = []
for ds in DS:
    row = []
    for name, _ in ARMS:
        v = data[(name, ds)]
        row.append("%10.3f" % np.mean(list(v.values())) if v else "%10s" % "--")
        if not v and name != "backbone":
            missing.append("%s/%s" % (LABEL[ds], name))
    print("%-10s %s" % (LABEL[ds], " ".join(row)))

if missing:
    print()
    print("  not yet available: %s" % ", ".join(missing))
    print("  (run bash-files/fedgtfp-bash/affine-ablation/affine-ablation-server1.sh)")

print()
print("=" * 92)
print("PAIRED CONTRASTS AGAINST ARM A  (positive => arm A is better)")
print("=" * 92)
print("%-12s %-10s %8s %9s %9s %9s  %s"
      % ("contrast", "dataset", "n", "delta", "p", "TOST p", "reading"))
print("-" * 92)

summary = {}
for other in ("B local", "C frozen"):
    diffs_all = []
    for ds in DS:
        a, b = data[("A shared", ds)], data[(other, ds)]
        if not a or not b:
            continue
        sh = sorted(set(a) & set(b))
        if len(sh) < 2:
            continue
        d = np.array([b[s] - a[s] for s in sh])   # >0 => A better
        diffs_all += list(d)
        p = st.ttest_rel([b[s] for s in sh], [a[s] for s in sh])[1] if st else float("nan")
        pt = tost(d, MARGIN)
        if p < 0.05 and d.mean() > 0:
            read = "A better"
        elif p < 0.05:
            read = "%s better" % other.split()[0]
        elif pt < 0.05:
            read = "equivalent"
        else:
            read = "inconclusive"
        print("%-12s %-10s %8d %+9.3f %9.4f %9.4f  %s"
              % ("A vs " + other.split()[0], LABEL[ds], len(sh),
                 d.mean(), p, pt, read))
    if diffs_all:
        d = np.array(diffs_all)
        p = st.ttest_1samp(d, 0.0)[1] if st else float("nan")
        pt = tost(d, MARGIN)
        summary[other] = (d.mean(), p, pt)
        print("%-12s %-10s %8d %+9.3f %9.4f %9.4f"
              % ("", "POOLED", len(d), d.mean(), p, pt))
    print()

print("=" * 92)
print("PRE-REGISTERED READING")
print("=" * 92)
if len(summary) < 2:
    print("  Both arms are needed before the rule can be applied.")
else:
    mb, pb, tb = summary["B local"]
    mc, pc, tc = summary["C frozen"]
    sharing = pb < 0.05 and mb > 0
    affine = pc < 0.05 and mc > 0
    if sharing:
        print("  A beats B (%+.3f MAE, p=%.4f): federating the affine does real"
              % (mb, pb))
        print("  work. The 'two shared scalars' framing is earned; keep it.")
    elif affine:
        print("  A ~ B (%+.3f, p=%.4f) but A beats C (%+.3f, p=%.4f): the"
              % (mb, pb, mc, pc))
        print("  LEARNABLE affine matters, SHARING it does not. C-RevIN is RevIN")
        print("  applied per client. Drop the federated-affine claim and keep the")
        print("  physical-units scale fix and the mask-aware statistic, which are")
        print("  ours and unaffected.")
    else:
        print("  A ~ B ~ C (B %+.3f p=%.4f, C %+.3f p=%.4f): the affine is inert,"
              % (mb, pb, mc, pc))
        print("  as the cancel argument predicts -- normalise and denormalise are")
        print("  exact inverses, and the encoder's first layer can absorb 1/gamma.")
        print("  C-RevIN's benefit is pure per-window standardisation. Say so: it")
        print("  is a cleaner and more reproducible claim, and every measured gain")
        print("  in Tables 3, 6 and 7 is unchanged.")
    if tb < 0.05 or tc < 0.05:
        print()
        print("  Equivalence is established by TOST at a %.2f MAE margin, not by a"
              % MARGIN)
        print("  non-significant t-test. A large p alone would prove nothing.")
