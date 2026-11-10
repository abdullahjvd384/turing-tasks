"""Correct alternative 2 for salience-latency-cascades (task 393445): the reference with its approximations removed.

NOT independent of the reference: same model and code (solution/estimate.py), with
  * a finer salience grid: 0 plus 64 log-spaced points on [0.03, 12] (reference: 36 on [0.05, 10]),
  * the delay parameters refitted EVERY sweep with up to 25 L-BFGS-B iterations (reference: every 2nd sweep after
    sweep 40, 8 iterations),
  * bursts up to 15 calls (reference: 10),
  * another seed (7).
It shows that those approximations do not move the answers; it is a sensitivity check, not a second derivation.
The reference's 540-s guard applies (on a slow host the chain may stop before its 400 sweeps; the estimate then
averages the second half of the completed sweeps).

usage: python3 exact_variant.py --data-dir DIR --output FILE.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

# the reference (estimate.py): next to this file (staged deliverable), in solution/ (shipped copy in
# solution/evidence/) or in tasks/task-393445/solution (development copy in dev/task-393445/alt/)
_here = Path(__file__).resolve()
for _d in (_here.parent, _here.parents[1], _here.parents[3] / "tasks" / "task-393445" / "solution"):
    if (_d / "estimate.py").exists() and _d / "estimate.py" != _here:
        sys.path.insert(0, str(_d))
        break
import estimate as e  # noqa: E402

e.GRID = np.r_[0.0, np.geomspace(0.03, 12.0, 64)]
e.KERNEL_EVERY = 1
e.NB = 15
_orig_minimize = minimize


def _fit_delays_full(t, sp, kid_ptr, kid_idx, logpi, colsum, cs, gs, beta):
    nk = np.diff(kid_ptr)
    par = np.nonzero(nk > 0)[0]
    ptr = np.r_[0, np.cumsum(nk[par])].astype(np.int64)
    srcs = np.repeat(par, nk[par])
    lag = t[kid_idx] - t[srcs] - e.MIN_LAT
    x0 = np.r_[np.log(cs), np.log(gs), min(max(beta, e.B_BOUNDS[0]), e.B_BOUNDS[1])]
    bnds = [(np.log(e.C_BOUNDS[0]), np.log(e.C_BOUNDS[1]))] * 3 + \
           [(np.log(e.G_BOUNDS[0]), np.log(e.G_BOUNDS[1]))] * 3 + [e.B_BOUNDS]
    res = _orig_minimize(e.marginal_nll, x0, args=(sp[par], nk[par].astype(np.int64), ptr, lag, logpi, e.GRID, colsum),
                         method="L-BFGS-B", jac=True, bounds=bnds, options={"maxiter": 25})
    return np.exp(res.x[:3]), np.exp(res.x[3:6]), float(res.x[6])


e.fit_delays = _fit_delays_full


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    fit = e.run(args.data_dir, seed=7)
    A = np.where(fit["A"] < 1e-4, 0.0, fit["A"])
    out = {"response_matrix": [[round(float(v), 6) for v in row] for row in A],
           "salience_variance": round(max(fit["V"], 0.0), 6),
           "latency_exponent": round(min(max(fit["beta"], 0.0), 0.5), 6)}
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
