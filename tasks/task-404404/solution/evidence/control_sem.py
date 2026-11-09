"""Negative science controls: the reference fit (../estimate.py) with one crux treatment removed or changed.

  mixed_poisson          answers as mixed Poisson (every listener pool is 40, so the binomial cap never binds; the true
                         census still sets the busy-period accounting), salience kept: the natural over-dispersion model
                         of the Hawkes literature
  no_salience            the census cap kept, salience fixed at 1 (binomial answers without heterogeneity)
  plain                  neither: Poisson answers with a common rate (a linear Hawkes process)
  warmstart              the correct model started from a near-constant salience law, 200 sweeps
  nolevel                the correct model without an activity level (daily profile only)
  mixed_poisson_nolevel  two mistakes together (no cap and no level): tests whether their biases cancel
  nobusy                 the correct model without the stated busy period (no song is held, every male always free)
Each returns the deliverable; the estimates are computed once, outside the verifier, and graded in the verifier image
by replay (run_controls.py).

usage: python control_sem.py <control> --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import estimate as R  # noqa: E402

CONTROLS = {
    "mixed_poisson": dict(pool=40),
    "no_salience": dict(constant_salience=True),
    "plain": dict(pool=40, constant_salience=True),
    "warmstart": dict(start="narrow", sweeps=200),
    "nolevel": dict(nolevel=True),
    "mixed_poisson_nolevel": dict(pool=40, nolevel=True),
    "nobusy": dict(nobusy=True),
}


def run(name, data_dir):
    cfg = CONTROLS[name]
    if cfg.get("constant_salience"):
        R.NG = 2                                   # two coincident points: the law is a point mass at 1
        R.NUGRID = np.array([1.0, 1.0])
    if cfg.get("nobusy"):
        R.busy_marks = lambda t, sp: (np.full((len(t), 2), -1, np.int64), np.zeros(len(t)))
    if cfg.get("nolevel"):
        R.NLEV = 1
        R.LOGSPAN = 0.0
    src = data_dir
    tmp = None
    if cfg.get("pool"):
        # every species gets a pool of `pool` + 1 listeners, so M_ij = pool for all i, j (the cap never binds); the
        # busy-period accounting of the sweep keeps the true census (only the answer law is changed)
        true_n = pd.read_csv(os.path.join(data_dir, "census.csv")).sort_values("species")["individuals"].to_numpy(np.int64)
        sweep = R.gibbs_sweep
        R.gibbs_sweep = lambda *args: sweep(*args[:-1], true_n)
        tmp = tempfile.mkdtemp(prefix="ctl_")
        for f in ("calls.csv", "record.csv"):
            shutil.copyfile(os.path.join(data_dir, f), os.path.join(tmp, f))
        with open(os.path.join(tmp, "census.csv"), "w", newline="\n") as fh:
            fh.write("species,individuals\n" + "".join(f"{i},{cfg['pool'] + 1}\n" for i in range(R.NSP)))
        src = tmp
        R.PCAP = 0.995
    try:
        est = R.fit(src, sweeps=cfg.get("sweeps", R.SWEEPS), start=cfg.get("start", "dispersed"), budget=1e9)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    A = np.where(est["A"] < 1e-4, 0.0, est["A"])
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in np.clip(est["f"], 0.0, 1.0).round(6)],
            "salience_variance": float(round(max(est["V"], 0.0), 6))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("control", choices=sorted(CONTROLS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(run(a.control, a.data_dir), fh, indent=1)
