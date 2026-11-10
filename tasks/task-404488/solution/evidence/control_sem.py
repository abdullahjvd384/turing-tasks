"""Science controls: the reference fit (../estimate.py) with one crux treatment changed or removed.

Each control is selected by name (CONTROLS below) and returns the task's deliverable:
  scalar   one salience per call (the law restricted to the diagonal x = y; #393474's model): grid EM of the law
           (LAW_MODE "npmle"), moments reported from the law (corr 1, Var x = Var y)
  product  independent conspecific and heterospecific saliences: the grid law projected onto product laws after every
           EM step, moments reported from the law (corr 0)
  nocm     no co-evoked calls: no follower term (empty co-evoked window) and the salience moments from all imputed
           responses (no 2-s cut)
  nofloor  no reply floors (d = 0 for both audiences; the stated floors are 1.2 s and 0.3 s)
Everything else is the reference's (300 sweeps, 540-s guard, seed 0). The stored answers of these controls are
computed once outside the verifier (run_method.py) and graded by replay (controls.py).

usage: python control_sem.py <control> --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  numba functions compile at first call, after the patches below


def _scalar_law(gx, gy):
    w = np.where((gx == gy) & (gx <= 8.0), 1.0, 0.0)
    w[0] += w.sum()
    return w / w.sum()


def _product(pi):
    G = R.SG.size
    P = pi.reshape(G, G)
    return np.outer(P.sum(1), P.sum(0)).ravel()


def _setup(name):
    """Module-level switches; must run before the first fit (numba freezes globals at compilation)."""
    if name in ("scalar", "product"):
        R.LAW_MODE = "npmle"; R.REPORT = "law"
    elif name == "nocm":
        R.WLO = R.WIN + 1.0          # empty co-evoked window: no call can be a follower
        R.MCUT = 0.0
    elif name == "nofloor":
        R.DCON, R.DHET = 1e-6, 0.0   # distinct values keep the audience split of kernel_negll
    else:
        raise KeyError(name)


CONTROLS = {"scalar": dict(law0=_scalar_law), "product": dict(project=_product), "nocm": {}, "nofloor": {}}


def make(name):
    _setup(name)
    kw = CONTROLS[name]
    return lambda data_dir: R.estimate(data_dir, **kw)[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("control", choices=sorted(CONTROLS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(make(a.control)(a.data_dir), fh, indent=1)
