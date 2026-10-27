"""Fully converged three-state fit on one hidden dataset (no time budget): restarted Nelder-Mead from a given start
until no restart improves the likelihood, reporting the quantiles at the query distance and the nll at the generating
parameters. usage: python deep_converge.py <dataset> [v1 v2 v3 r12 r13 r21 r23 r31 r32 D]"""
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-394683"))
sys.path.insert(0, os.path.join(TASK, "solution"))
import estimate as E  # noqa: E402

name = sys.argv[1]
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
if len(sys.argv) > 2:
    vals = [float(x) for x in sys.argv[2:12]]
    th0 = np.concatenate([vals[:3], np.log(vals[3:9]), [np.log(vals[9])]])
else:
    th0 = E.extend_to_three(E.initial_guess(dets, taus))
t0 = time.time()
E.T0 = t0
res = E.converge(lik3.negloglik, th0, deadline=t0 + 6 * 3600, maxfev=2000, max_restarts=25)
v, Q, D = E.unpack(res.x, 3)
pi0 = np.maximum(E.stationary(Q), 0); pi0 /= pi0.sum()
q = E.quantiles(np.array([0.1, 0.5, 0.9]), Lq, v, Q, D, pi0)
rec = {"dataset": name, "nll": float(res.fun), "seconds": round(time.time() - t0), "v": v.round(4).tolist(),
       "pi": pi0.round(4).tolist(), "D": round(D, 5), "rates": (-np.diag(Q)).round(4).tolist(),
       "quantiles": q.round(4).tolist(), "rel_err": (q / tq - 1).round(4).tolist()}
print(json.dumps(rec), flush=True)
with open(os.path.join(HERE, "deep_converge.jsonl"), "a") as fh:
    fh.write(json.dumps(rec) + "\n")
