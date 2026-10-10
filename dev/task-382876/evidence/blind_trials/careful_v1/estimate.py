"""Estimate the median and 95th percentile of the incubation-period distribution.

Usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Method (see est_core.py): joint penalised likelihood of exposure windows and onset days,
with
  * infection times drawn from an unknown smooth epidemic curve g (log-spline in calendar time),
    estimated jointly -> accounts for the non-uniform position of infection inside wide windows
    when the epidemic grows/declines;
  * a flexible log-spline incubation density on [0, 21] days;
  * double interval censoring (infection window, onset day) handled exactly on a 1/4-day grid;
  * right truncation (onset <= T) through the normaliser  int g(s) P(s + X < T + 1) ds;
  * windows cut at day 0 and at the onset day are coarsened at random, so the joint
    likelihood (not the likelihood conditional on the window) is used.
Smoothness of the incubation density is chosen by AIC (effective degrees of freedom), with
AIC-weighted averaging over a grid of penalties and bases.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from est_core import Model, spline_edf  # noqa: E402

BASES = [("log", 20)]
LAMS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
LAM_G = 10.0


def load(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "cases.csv"))
    with open(os.path.join(data_dir, "study.json")) as fh:
        T = int(json.load(fh)["study_end_day"])
    a = df["exposure_start"].to_numpy().astype(int)
    b = df["exposure_end"].to_numpy().astype(int)
    o = df["onset"].to_numpy().astype(int)
    keep = (o <= T) & (a >= 0) & (b >= a) & (o >= b)
    return a[keep], b[keep], o[keep], T


def estimate(a, b, o, T, bases=BASES, lams=LAMS, verbose=False):
    cands = []
    for fs, nseg in bases:
        try:
            M = Model(a, b, o, T, fscale=fs, fseg=nseg)
            par = None
            for lf in lams:
                res = M.fit(LAM_G, lf, par0=par)
                if not np.all(np.isfinite(res.x)):
                    continue
                par = res.x
                ll = -M.negll(par, 0.0, 0.0, grad=False)
                try:
                    edf = spline_edf(M, par, LAM_G, lf)[0]
                except Exception:
                    edf = np.nan
                q = M.quantiles(M.pmass(par[M.ng:]))
                if np.isfinite(ll) and np.isfinite(edf) and np.all(np.isfinite(q)):
                    cands.append((-2 * ll + 2 * edf, q))
                    if verbose:
                        print(fs, nseg, lf, "ll %.2f edf %.2f" % (ll, edf), np.round(q, 3), file=sys.stderr)
        except Exception as exc:  # pragma: no cover
            if verbose:
                print("basis failed", fs, nseg, exc, file=sys.stderr)
    if not cands:
        raise RuntimeError("no successful fit")
    aic = np.array([c[0] for c in cands])
    qs = np.array([c[1] for c in cands])
    w = np.exp(-(aic - aic.min()) / 2.0)
    w /= w.sum()
    return w @ qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    a, b, o, T = load(args.data_dir)
    q = estimate(a, b, o, T, verbose=args.verbose)
    out = {"median": float(q[0]), "q95": float(q[1])}
    with open(args.output, "w") as fh:
        json.dump(out, fh)
    if args.verbose:
        print(out, file=sys.stderr)


if __name__ == "__main__":
    main()
