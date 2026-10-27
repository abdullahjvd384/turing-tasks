"""Convergence experiment for the three-state stage on one hidden dataset: several direct three-state starts, each
L-BFGS-B (tight ftol/gtol) then Powell polish; report nll against the nll at the generating parameters, and the
quantile errors of the best fit. usage: python opt_test3.py <dataset>"""
import os, sys, json, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tasks/task-394683/solution")); sys.path.insert(0, os.path.join(ROOT, "tasks/task-394683/tests"))
import estimate as E, generate_data as G
name = sys.argv[1]
d = os.path.join(ROOT, "tasks/task-394683/tests/data", name)
q = json.load(open(d + "/hidden_query.json")); dets = np.array(q["detector_distances"]); Lq = q["query_distance"]
arr = np.loadtxt(d + "/hidden_arrivals.csv", delimiter=",", skiprows=1); t = arr[:, 1:4]
taus = np.column_stack([t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 1]]); segs = np.diff(np.concatenate([[0.0], dets]))
truth = json.load(open(os.path.join(ROOT, "tasks/task-394683/tests/data/ground_truth.json")))[name]
tq = np.array([truth["t10"], truth["t50"], truth["t90"]])
lik = E.Likelihood(segs, taus, 3)
spec = next(s for s in G.SPECS if s[0] == name); v_t, Q_t, D_t = np.array(spec[2]), np.array(spec[3]), spec[4]
if len(v_t) == 3:
    th_t = np.concatenate([np.log(v_t), np.log([Q_t[i, j] for i in range(3) for j in range(3) if i != j]), [np.log(D_t)]])
    nll_t = lik.negloglik(th_t)
else:
    nll_t = float("nan")
vbar = segs.sum() / taus.sum(axis=1).mean(); rate = 1.5 / taus.sum(axis=1).mean()
starts = [(1.8, 1.0, 0.4), (1.5, 0.9, 0.5), (2.0, 0.7, 0.3), (1.3, 1.0, 0.6)]
best = None
for sp in starts:
    x0 = np.concatenate([np.log(vbar * np.array(sp)), np.full(6, np.log(rate)), [np.log(0.02)]])
    t0 = time.time()
    r1 = minimize(lik.negloglik, x0, method="L-BFGS-B", options={"maxiter": 1000, "maxfun": 8000, "ftol": 1e-13, "gtol": 1e-7})
    r2 = minimize(lik.negloglik, r1.x, method="Powell", options={"maxfev": 3000, "xtol": 1e-6, "ftol": 1e-9})
    print(json.dumps({"start": sp, "lbfgs_nll": round(float(r1.fun), 3), "lbfgs_nfev": r1.nfev, "lbfgs_msg": str(r1.message)[:40],
                      "powell_nll": round(float(r2.fun), 3), "powell_nfev": r2.nfev, "seconds": round(time.time() - t0),
                      "nll_truth": round(nll_t, 3)}), flush=True)
    cand = r2 if r2.fun < r1.fun else r1
    if best is None or cand.fun < best.fun:
        best = cand
v, Q, D = E.unpack(best.x, 3); pi0 = np.maximum(E.stationary(Q), 0); pi0 /= pi0.sum()
qq = E.quantiles(np.array([0.1, 0.5, 0.9]), Lq, v, Q, D, pi0)
print(json.dumps({"dataset": name, "best_nll": round(float(best.fun), 3), "nll_truth": round(nll_t, 3), "v": v.round(4).tolist(),
                  "rates": (-np.diag(Q)).round(4).tolist(), "D": round(D, 5), "rel_err": (qq / tq - 1).round(4).tolist()}), flush=True)
