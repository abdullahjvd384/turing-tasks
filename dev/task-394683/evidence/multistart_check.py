"""Multi-start diagnostic of the reference's likelihood on one hidden dataset: how far apart are the far-field
quantiles of near-optimal fits (local optima within a few log-likelihood units of the best one)?

usage: python multistart_check.py <dataset name> <start index> [maxfev]
Runs ONE Nelder-Mead chain (K = 3) from a seeded random start, reports nll at convergence and the quantiles at the
query distance, plus the nll at the generating parameters. One process per start so several can run in parallel."""
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-394683"))
sys.path.insert(0, os.path.join(TASK, "solution"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import estimate as E          # noqa: E402
import generate_data as G     # noqa: E402

name, start = sys.argv[1], int(sys.argv[2])
maxfev = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
d = os.path.join(TASK, "tests", "data", name)
query = json.load(open(os.path.join(d, "hidden_query.json")))
dets = np.array(query["detector_distances"], float)
Lq = float(query["query_distance"])
arr = np.loadtxt(os.path.join(d, "hidden_arrivals.csv"), delimiter=",", skiprows=1)
times = arr[:, 1:4]
taus = np.column_stack([times[:, 0], times[:, 1] - times[:, 0], times[:, 2] - times[:, 1]])
segs = np.diff(np.concatenate([[0.0], dets]))
truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))[name]
tq = np.array([truth["t10"], truth["t50"], truth["t90"]])

lik3 = E.Likelihood(segs, taus, 3)
spec = next(s for s in G.SPECS if s[0] == name)
v_true, Q_true, D_true = np.array(spec[2]), np.array(spec[3]), spec[4]
if len(v_true) == 2:                                     # three-state representation of a two-state truth
    v3 = np.array([v_true[0], v_true[1], v_true[1]])
    r12, r21 = Q_true[0, 1], Q_true[1, 0]
    rates = [r12 / 2, r12 / 2, r21, 1e-3, r21, 1e-3]      # 1->2, 1->3, 2->1, 2->3, 3->1, 3->2
else:
    v3 = v_true
    rates = [Q_true[i, j] for i in range(3) for j in range(3) if i != j]
th_true = np.concatenate([v3, np.log(rates), [np.log(D_true)]])
nll_true = lik3.negloglik(th_true)

rng = np.random.default_rng(1000 + start)
vbar = segs.sum() / taus.sum(axis=1).mean()
if start == 0:
    th0 = E.extend_to_three(E.initial_guess(dets, taus))
else:
    th0 = np.concatenate([vbar * rng.uniform(0.3, 2.2, 3), np.log(rng.uniform(0.05, 1.5, 6)), [np.log(rng.uniform(0.005, 0.06))]])
t0 = time.time()
res = minimize(lik3.negloglik, th0, method="Nelder-Mead",
               options={"maxfev": maxfev, "xatol": 1e-7, "fatol": 1e-8, "adaptive": True})
v, Q, D = E.unpack(res.x, 3)
pi0 = np.maximum(E.stationary(Q), 0); pi0 /= pi0.sum()
q = E.quantiles(np.array([0.1, 0.5, 0.9]), Lq, v, Q, D, pi0)
rec = {"dataset": name, "start": start, "nll": float(res.fun), "nll_truth": float(nll_true), "nfev": res.nfev,
       "seconds": round(time.time() - t0), "v": v.round(4).tolist(), "pi": pi0.round(4).tolist(), "D": round(D, 5),
       "rates": (-np.diag(Q)).round(4).tolist(), "quantiles": q.round(4).tolist(),
       "rel_err": (q / tq - 1).round(4).tolist()}
print(json.dumps(rec), flush=True)
with open(os.path.join(HERE, "multistart.jsonl"), "a") as fh:
    fh.write(json.dumps(rec) + "\n")
