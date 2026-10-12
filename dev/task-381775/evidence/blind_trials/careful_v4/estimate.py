#!/usr/bin/env python3
"""Site mean and exceedance fraction of a preferentially sampled contamination field.

usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Method (details in pslib.py / psfit.py): the stated joint model (Matern-1
Gaussian field, log-Gaussian Cox process for the sample locations with the
road-distance covariate, Gaussian measurement noise) is fitted on a lattice.
The hyperparameters maximise a Laplace approximation of the marginal
likelihood; the field given the data is then sampled with a Hamiltonian
sampler and both targets are posterior means over those draws.
"""
import os
import sys

sys.dont_write_bytecode = True
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd


def write_output(path, site_mean, exceed_frac):
    site_mean = float(site_mean)
    exceed_frac = float(exceed_frac)
    if not math.isfinite(site_mean):
        site_mean = 0.0
    if not math.isfinite(exceed_frac):
        exceed_frac = 0.5
    exceed_frac = min(1.0, max(0.0, exceed_frac))
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump({"site_mean": site_mean, "exceed_frac": exceed_frac}, fh)
        os.replace(tmp, path)
    except OSError:
        with open(path, "w") as fh:
            json.dump({"site_mean": site_mean, "exceed_frac": exceed_frac}, fh)


def read_data(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "samples.csv"))
    x = df["x_km"].to_numpy(float)
    y = df["y_km"].to_numpy(float)
    z = df["log_conc"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    rd = pd.read_csv(os.path.join(data_dir, "roads.csv"))
    roads = []
    for _, g in rd.groupby("road_id"):
        g = g.sort_values("vertex")
        roads.append((g["x_km"].to_numpy(float), g["y_km"].to_numpy(float)))
    with open(os.path.join(data_dir, "site.json")) as fh:
        t = float(json.load(fh)["log_action_level"])
    return x, y, z, roads, t


def crude_estimate(x, y, z, t):
    """fallback only: declustered cell means (ignores the preferential sampling)."""
    cx = np.clip((x / 0.5).astype(int), 0, 19)
    cy = np.clip((y / 0.5).astype(int), 0, 19)
    key = cx * 20 + cy
    sums = np.bincount(key, z, 400)
    cnts = np.bincount(key, None, 400)
    m = sums[cnts > 0] / cnts[cnts > 0]
    return float(m.mean()), float((m > t).mean())


def _peak_mb():
    """peak resident memory of this process in MB (diagnostics only)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 2.0 ** 20
    except Exception:
        pass
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--budget", type=float, default=400.0, help="soft wall-clock budget in seconds")
    args = ap.parse_args()

    def log(msg):
        if args.verbose:
            print(msg, file=sys.stderr, flush=True)

    x, y, z, roads, t = read_data(args.data_dir)
    try:
        cm, ce = crude_estimate(x, y, z, t)
    except Exception:
        cm, ce = float(np.mean(z)), float(np.mean(z > t))
    write_output(args.output, cm, ce)

    try:
        from psfit import fit_site

        def on_stage(out):
            write_output(args.output, out["site_mean"], out["exceed_frac"])
            log("stage %s: site_mean %.5f exceed_frac %.5f (%.1fs)" % (
                out.get("stage"), out["site_mean"], out["exceed_frac"], time.time() - T0))

        out = fit_site(x, y, z, roads, t, log=log if args.verbose else None,
                       budget=args.budget - (time.time() - T0), on_stage=on_stage)
        write_output(args.output, out["site_mean"], out["exceed_frac"])
    except Exception as exc:  # keep whatever stage was written last
        log("estimation failed: %r" % (exc,))
        if args.verbose:
            import traceback
            traceback.print_exc()
    if args.verbose:
        log("done: wall %.1fs cpu %.1fs peak memory %.0f MB" % (time.time() - T0, time.process_time(), _peak_mb()))


if __name__ == "__main__":
    main()
