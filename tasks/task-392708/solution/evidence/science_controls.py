"""Science negative controls (estimates computed here once, graded later in the verifier image by replay).

usage: python science_controls.py --data-dir DIR --output FILE.json --variant NAME
variants
  win        stored segments only: the overwritten time is treated as silent history (pairs across a gap kept,
             compensators and the level likelihood over stored time only)              [control_fit.py win]
  winint     win, response fraction from the calls with a full 600-s stored history only  [control_fit.py winint]
  mar        overwritten segments imputed from the model given the past, WITHOUT the storage constraint
             (missing at random), with the reference's MH step                          [control_fit.py mar]
  nolevel    the reference (constrained imputation, MH, clusters) with NO activity level (level fixed at 1,
             daily profile only): the level crux omitted
  nocoev     the reference with no co-evoked clusters (cluster-size law fixed at p_0 = 1): the cluster crux
             omitted
"""
import argparse
import json
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))               # solution/estimate.py
sys.path.insert(0, str(HERE))


def _out(A, f):
    A = np.where(np.asarray(A) < 1e-4, 0.0, np.asarray(A))
    return {"response_matrix": [[float(x) for x in r] for r in np.round(A, 6)],
            "response_fraction": [float(x) for x in np.clip(np.round(f, 6), 0.0, 1.0)]}


def run_proto(data_dir, mode):
    import control_fit as P
    est = P.fit(data_dir, mode, 300, 0)
    return _out(est["A"], est["f"])


def run_nolevel(data_dir):
    import estimate as R

    def ffbs_flat(c, step, isbg, phi, sbin, obs, nsteps, Lq, pri, p, u_jump, u_pick, Lidx):
        Lidx[:] = Lq.shape[0] // 2            # log-grid centre: L = 1
        return 0.0, 1e-6, 1.0
    R.ffbs = ffbs_flat
    return R.estimate(data_dir)


def run_nocoev(data_dir):
    src = (HERE.parent / "estimate.py").read_text(encoding="utf-8")
    for a, b in (("    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]\n", "    pcount = np.r_[1.0, np.zeros(NMAX)]\n"),
                 ("        pcount = hist / hist.sum()\n", "        pcount = np.r_[1.0, np.zeros(NMAX)]\n")):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    mod = types.ModuleType("estimate_nocoev")
    exec(compile(src, "estimate_nocoev", "exec"), mod.__dict__)
    return mod.estimate(data_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--variant", required=True, choices=["win", "winint", "mar", "nolevel", "nocoev"])
    a = ap.parse_args()
    if a.variant in ("win", "winint", "mar"):
        out = run_proto(a.data_dir, a.variant)
    elif a.variant == "nolevel":
        out = run_nolevel(a.data_dir)
    else:
        out = run_nocoev(a.data_dir)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)
