"""Profile-likelihood scans of the two scored quantities on one hidden file (identifiability evidence, task 393545).

gamma: from the reference fit (solution/estimate.py, fit_best), the model is refitted with gamma held at
       truth + d for d in +-0.10, +-0.15 (every other parameter free, started from the best fit, EM then L-BFGS);
       the drop of the maximised log-likelihood below the overall maximum is recorded.
delta: delta is a functional of the parameters, so its profile is traced with a Lagrangian scan: for a multiplier
       lam, the model maximising loglik(theta) + lam * delta(theta) is also the maximum of the log-likelihood among
       all models with delta = delta(theta_lam). The tilted objective is maximised by L-BFGS over every parameter
       (estimate.Model.polish with lam), started from the maximum-likelihood fit. Each lam gives one exact profile
       point (delta, max loglik); the profile at truth +- TOL_DELTA is read off by interpolation between points.
The overall maximum is the largest log-likelihood reached by any fit of the file (lam = 0 included).

usage: python profile.py <hidden name> <out.jsonl>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.environ.get("TASK_DIR", os.path.join(HERE, "..", "..", "..", "tasks", "task-393545"))
sys.path[:0] = [os.path.join(TASK, "solution"), os.path.join(TASK, "tests")]
import estimate as O                                   # noqa: E402
from generate_data import SPECS, simulate, truth       # noqa: E402

GAMMA_OFFSETS = (-0.15, -0.10, 0.10, 0.15)
LAMBDAS = (-500.0, 500.0)


def run(name, out):
    spec = SPECS[name]; tr = truth(spec)
    R, V, X, _ = simulate(spec)
    recs = []

    def emit(kind, value, m, t0):
        sm = m.summary()
        rec = dict(name=name, kind=kind, value=value, ll=sm["ll"], gamma=sm["gamma"], delta=sm["delta"], truth=tr,
                   nE=sm["nE"], sec=round(time.time() - t0, 1))
        recs.append(rec)
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    t0 = time.time()
    _, start = O.fit_best(R, V, X, return_model=True)
    emit("best", None, start, t0)
    for d in GAMMA_OFFSETS:
        t0 = time.time()
        p0 = O._copy(start.p); p0[2] = tr["gamma"] + d
        m = O.polish_chunks(O.Model(R, V, X, fix_g=tr["gamma"] + d).fit(p0=p0, max_estep=30), 150)
        emit("gamma", d, m, t0)
    for lam in LAMBDAS:
        t0 = time.time()
        m = O.Model(R, V, X)
        m.p, m.ll, m.nE = O._copy(start.p), start.ll, 0
        m.polish(maxiter=150, lam=lam)
        emit("lambda", lam, m, t0)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
