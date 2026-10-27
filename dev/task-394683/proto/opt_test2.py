"""Compare optimisers for the reference's two-state stage on hidden_3. usage: python opt_test2.py <method>"""
import os, sys, json, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tasks/task-394683/solution"))
import estimate as E
d = os.path.join(ROOT, "tasks/task-394683/tests/data/hidden_3")
q = json.load(open(d + "/hidden_query.json")); dets = np.array(q["detector_distances"]); Lq = q["query_distance"]
arr = np.loadtxt(d + "/hidden_arrivals.csv", delimiter=",", skiprows=1); t = arr[:, 1:4]
taus = np.column_stack([t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 1]]); segs = np.diff(np.concatenate([[0.0], dets]))
truth = json.load(open(os.path.join(ROOT, "tasks/task-394683/tests/data/ground_truth.json")))["hidden_3"]
tq = np.array([truth["t10"], truth["t50"], truth["t90"]])
method = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 2
lik = E.Likelihood(segs, taus, K)
th0 = E.initial_guess(dets, taus) if K == 2 else E.extend_to_three(E.initial_guess(dets, taus))
n = [0]
def f(x):
    n[0] += 1
    return lik.negloglik(x)
t0 = time.time()
if method == "lbfgs":
    r = minimize(f, th0, method="L-BFGS-B", options={"maxiter": 300, "maxfun": 4000})
elif method == "bfgs":
    r = minimize(f, th0, method="BFGS", options={"maxiter": 300, "gtol": 1e-3})
elif method == "powell":
    r = minimize(f, th0, method="Powell", options={"maxfev": 4000, "xtol": 1e-5, "ftol": 1e-7})
elif method == "tnc":
    r = minimize(f, th0, method="TNC", options={"maxfun": 4000})
v, Q, D = E.unpack(r.x, K)
pi0 = np.maximum(E.stationary(Q), 0); pi0 /= pi0.sum()
qq = E.quantiles(np.array([0.1, 0.5, 0.9]), Lq, v, Q, D, pi0)
print(json.dumps({"method": method, "K": K, "nll": float(r.fun), "nfev": n[0], "seconds": round(time.time() - t0),
                  "message": str(r.message), "v": v.round(4).tolist(), "D": round(D, 5), "rates": (-np.diag(Q)).round(4).tolist(),
                  "rel_err": (qq / tq - 1).round(4).tolist()}), flush=True)
