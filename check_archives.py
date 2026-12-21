"""Verify a preprocessed archive before training on it.

Catches the failure that produced the invalid p48 results: at horizons above
points_per_hour the recent-component window ran past the prediction start, so the
model was handed part of its own target. This checks the generated .npz directly
rather than trusting the index arithmetic.

    python check_archives.py                     # every archive under ./data
    python check_archives.py --horizon 48        # only the _p48 archives

Exit status is non-zero if any check fails, so it can gate a training run:

    python check_archives.py --horizon 48 && bash bash-files/pems08/run_...sh
"""
import argparse
import glob
import os
import sys

import numpy as np

EXPECTED_COMPONENTS = 3          # week + day + recent
SAMPLE_WINDOWS = 800             # windows inspected per split (leakage is systematic)
LEAK_FRACTION = 0.50             # flag only if >50% of informative windows match.
                                 # An overrun window leaks in every sample (~100%);
                                 # chance agreement on real traffic peaks near 5%.
MIN_RUN = 3                      # ignore matched runs shorter than this: consecutive
                                 # readings are often identical, so 1-2 step runs
                                 # coincide by chance and carry no evidence.


def check(path):
    """Return (ok, list_of_messages) for one archive."""
    msgs = []
    ok = True
    d = np.load(path)

    need = ['train_x', 'train_target', 'val_x', 'val_target',
            'test_x', 'test_target', 'mean', 'std']
    missing = [k for k in need if k not in d]
    if missing:
        return False, [f'missing arrays: {missing}']

    H = d['train_target'].shape[2]
    L = d['train_x'].shape[3]

    # ---- 1. input length must be an exact multiple of the horizon ----
    if L != EXPECTED_COMPONENTS * H:
        ok = False
        msgs.append(f'len_input {L} != {EXPECTED_COMPONENTS} x horizon {H}')
    else:
        msgs.append(f'horizon {H}, len_input {L} = {EXPECTED_COMPONENTS} x {H}  OK')

    # ---- 2. leakage: reconstruct raw inputs and compare against targets ----
    # x is stored normalised; undo it so inputs and targets are on one scale.
    # NOTE: a .npz is compressed, so every d['key'] access decompresses the whole
    # array (PEMS04 train_x is ~2.4 GB in float64). Touch each array exactly once
    # and immediately reduce it to the sampled recent block.
    mean, std = d['mean'], d['std']
    m0, s0 = mean[:, :, 0:1, :], std[:, :, 0:1, :]
    train_stats = None
    for split in ('train', 'val', 'test'):
        y_full = d[f'{split}_target']
        nb = y_full.shape[0]
        sel = slice(0, min(nb, SAMPLE_WINDOWS))
        y = y_full[sel]                           # (b, N, H) raw, feature 0
        del y_full
        x_full = d[f'{split}_x']                  # single decompression
        if split == 'train':
            train_stats = (float(x_full.mean()), float(x_full.std()))
        x = x_full[sel, :, 0:1, -H:] * s0 + m0
        del x_full
        recent = x[:, :, 0, :]                    # feature 0, recent block

        # The buggy window ran from t-points_per_hour to t-points_per_hour+H, so
        # the tail of the recent block reproduced the head of the target shifted
        # by an arbitrary amount. Scan EVERY shift, not a guessed few: for shift
        # s, recent[s:] and y[:H-s] describe the same absolute timesteps if the
        # input window overran the prediction start by H-s steps.
        # Real traffic contains flat stretches (a stalled or idle sensor reporting
        # the same value for hours), so a handful of windows coincide by accident.
        # Genuine leakage is structural and matches essentially EVERY window, so
        # judge by the matching fraction among informative (non-constant) windows.
        informative = (recent.std(axis=2) > 1e-9) & (y.std(axis=2) > 1e-9)
        n_inf = int(informative.sum())
        worst = None
        peak = (0.0, 0)
        for shift in range(0, H - MIN_RUN + 1):
            overlap = H - shift
            # A run of one or two values proves nothing: consecutive 5-minute
            # readings are frequently identical because flow counts are quantised,
            # so short runs coincide in a few percent of windows by chance.
            if overlap < MIN_RUN:
                continue
            a = recent[:, :, shift:]
            b = y[:, :, :overlap] if shift else y
            match = np.isclose(a, b, rtol=1e-9, atol=1e-6).all(axis=2) & informative
            frac = match.sum() / max(n_inf, 1)
            if frac > peak[0]:
                peak = (frac, overlap)
            # An overrun window leaks in EVERY sample -- it is structural, not
            # sporadic -- so genuine leakage sits near 100% while chance sits
            # around 5%. The threshold separates those by a wide margin.
            if frac > LEAK_FRACTION and (worst is None or overlap > worst[0]):
                worst = (overlap, shift, frac, int(match.sum()))
        if worst:
            ok = False
            overlap, shift, frac, n_bad = worst
            msgs.append(f'{split}: LEAKAGE - the recent block reproduces {overlap} '
                        f'target steps (offset {shift}) in {100*frac:.1f}% of '
                        f'informative windows ({n_bad}/{n_inf})')
        else:
            msgs.append(f'{split}: no systematic input/target overlap; worst run of '
                        f'{peak[1]} steps matched only {100*peak[0]:.2f}% of '
                        f'{n_inf} informative windows  OK')

    # ---- 3. normalisation fitted on train only (stats cached above) ----
    m, s = train_stats
    if abs(m) < 0.05 and abs(s - 1.0) < 0.10:
        msgs.append(f'train_x standardised (mean {m:+.3f}, std {s:.3f})  OK')
    else:
        ok = False
        msgs.append(f'train_x not standardised (mean {m:+.3f}, std {s:.3f})')

    # ---- 4. split proportions ----
    n = [d[f'{s}_x'].shape[0] for s in ('train', 'val', 'test')]
    tot = sum(n)
    frac = [x / tot for x in n]
    if abs(frac[0] - 0.6) < 0.02 and abs(frac[1] - 0.2) < 0.02:
        msgs.append(f'split {n[0]}/{n[1]}/{n[2]} = 60/20/20  OK')
    else:
        ok = False
        msgs.append(f'split {n[0]}/{n[1]}/{n[2]} is not 60/20/20')

    return ok, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--horizon', type=int, default=None,
                    help='check only the _p<H> archives for this horizon')
    args = ap.parse_args()

    # Recursive: FedGTFP writes to data/raw/<DS>/, paper 1 wrote to data/<DS>/.
    # '**' with recursive=True matches both, so the gate cannot silently find
    # nothing and be mistaken for a pass.
    if args.horizon and args.horizon != 12:
        pat = os.path.join(args.data_dir, '**', f'*_astcgn_p{args.horizon}.npz')
    elif args.horizon == 12:
        pat = os.path.join(args.data_dir, '**', '*_r1_d1_w1_astcgn.npz')
    else:
        pat = os.path.join(args.data_dir, '**', '*_astcgn*.npz')

    files = sorted(f for f in glob.glob(pat, recursive=True)
                   if '_d0_w0' not in f)
    if not files:
        print(f'no archives matched {pat}')
        return 1

    all_ok = True
    for f in files:
        ok, msgs = check(f)
        all_ok &= ok
        print(f'\n{"=" * 74}\n{f}\n{"=" * 74}')
        for m in msgs:
            print(f'  [{"PASS" if "OK" in m else "FAIL"}] {m}')

    print(f'\n{"=" * 74}')
    print('RESULT:', 'ALL ARCHIVES OK' if all_ok else '*** DO NOT TRAIN ON THESE ***')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
