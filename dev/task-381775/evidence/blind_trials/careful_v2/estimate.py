"""Estimate site_mean and exceed_frac of the true log-concentration field under preferential sampling.

Usage: python3 estimate.py --data-dir <DIR> --output <FILE>
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from psmodel import Lattice, Model, hmc_posterior, load  # noqa: E402


def initial_theta(X, y):
    tree = cKDTree(X)
    pairs = tree.query_pairs(0.15, output_type="ndarray")
    if len(pairs) > 20:
        g0 = 0.5 * np.mean((y[pairs[:, 0]] - y[pairs[:, 1]]) ** 2)
    else:
        g0 = 0.1 * y.var()
    tau2 = float(np.clip(0.8 * g0, 0.005, 0.8 * y.var()))
    sig2 = max(y.var() - tau2, 0.05)
    return np.array([0.5 * np.log(sig2), np.log(1.0), 0.5 * np.log(tau2), 0.5])


def run(data_dir, h=0.2, margin=2.5, verbose=False, n_warm=100, n_samp=250, seed=12345, budget=480.0):
    t_start = time.time()
    X, y, segs, t = load(data_dir)
    lat = Lattice(h, margin)
    model = Model(X, y, segs, lat)
    th0 = initial_theta(X, y)
    model.deadline = t_start + 0.65 * budget
    th, ll = model.fit(th0, maxiter=300, verbose=verbose)
    if th is None:  # every evaluation failed: use the pilot values
        th, ll = th0, float("nan")
    # restart once from the optimum to make sure Nelder-Mead has not stalled
    if time.time() < t_start + 0.45 * budget:
        th2, ll2 = model.fit(th, maxiter=120, verbose=verbose, step=(0.05, 0.08, 0.05, 0.1))
        if th2 is not None and not ll2 <= ll:
            th, ll = th2, ll2
    model.deadline = None
    lattice = (h, margin)
    # short correlation range: the 0.2 km lattice under-resolves the field (and can drift to the
    # phi bound); refit on a finer lattice with a smaller padding (cost stays manageable)
    if np.exp(th[1]) < 0.75 and time.time() < t_start + 0.4 * budget:
        h2, m2 = 0.125, 1.25
        model2 = Model(X, y, segs, Lattice(h2, m2))
        start = th.copy()
        start[1] = max(start[1], np.log(0.45))
        if abs(start[3]) * np.exp(start[0]) > 2.5:
            start[3] = np.sign(start[3]) * 2.5 / np.exp(start[0])
        model2.deadline = t_start + 0.7 * budget
        th2, ll2 = model2.fit(start, maxiter=200, verbose=verbose, step=(0.08, 0.15, 0.06, 0.15))
        model2.deadline = None
        if th2 is not None and np.isfinite(ll2):
            model, th, ll, lattice = model2, th2, ll2, (h2, m2)
    out = model.summarize(th, t, var=False)
    out["lattice"] = lattice
    out["laplace_site_mean"] = out.pop("site_mean")
    out["fit_seconds"] = time.time() - t_start
    # exact latent posterior (given theta-hat) by Hessian-whitened HMC: corrects the
    # mode-vs-mean bias of the Laplace approximation in sparsely sampled areas
    try:
        hm = hmc_posterior(model, th, t, n_warm=n_warm, n_samp=n_samp, n_leap=10, seed=seed,
                           deadline=t_start + budget)
        if not (np.isfinite(hm["site_mean"]) and np.isfinite(hm["exceed_frac"]) and hm["acc"] > 0.2):
            raise RuntimeError("HMC failed")
        out.update(site_mean=hm["site_mean"], exceed_frac=hm["exceed_frac"], hmc=hm)
    except Exception as e:  # fall back to the Laplace approximation
        if verbose:
            print("HMC failed:", repr(e))
        lp = model.summarize(th, t, var=True)
        out.update(site_mean=lp["site_mean"], exceed_frac=lp["exceed_frac"], hmc=None)
    out["loglik"] = float(ll)
    out["t"] = t
    out["theta"] = [float(v) for v in th]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--details", default=None)
    args = ap.parse_args()
    t0 = time.time()
    try:
        out = run(args.data_dir, verbose=args.verbose)
        res = {"site_mean": float(out["site_mean"]),
               "exceed_frac": float(min(max(out["exceed_frac"], 0.0), 1.0))}
        if not all(np.isfinite(list(res.values()))):
            raise RuntimeError("non-finite estimate")
    except Exception as e:  # fallback so that an output is always written
        print("estimation failed, falling back to naive estimates:", repr(e), file=sys.stderr)
        X, y, segs, t = load(args.data_dir)
        out = {}
        res = {"site_mean": float(np.mean(y)), "exceed_frac": float(np.mean(y > t))}
    with open(args.output, "w") as f:
        json.dump(res, f)
    if args.details:
        out["seconds"] = time.time() - t0
        with open(args.details, "w") as f:
            json.dump(out, f, indent=1)
    if args.verbose:
        print(json.dumps(out, indent=1), "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
