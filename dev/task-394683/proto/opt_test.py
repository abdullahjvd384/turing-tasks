"""Compare optimisers for the reference's two-state fit on development dataset 1 (truth known from SPECS)."""
import os, sys, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tasks/task-394683/solution"))
import estimate as E
d = os.path.join(ROOT, "tasks/task-394683/environment/data/dataset_1")
query = json.load(open(d + "/query.json")); dets = np.array(query["detector_distances"])
arr = np.loadtxt(d + "/arrivals.csv", delimiter=",", skiprows=1); times = arr[:, 1:4]
taus = np.column_stack([times[:, 0], times[:, 1] - times[:, 0], times[:, 2] - times[:, 1]])
segs = np.diff(np.concatenate([[0.0], dets]))
lik2 = E.Likelihood(segs, taus, 2)
th0 = E.initial_guess(dets, taus)
th_true = np.array([1.0, 0.3, np.log(0.2), np.log(0.3), np.log(0.02)])
t0 = time.time(); print("eval time", lik2.negloglik(th0), time.time() - t0, "truth nll", lik2.negloglik(th_true))
t0 = time.time()
r = minimize(lik2.negloglik, th0, method="L-BFGS-B", bounds=E.bounds_for(2),
             options={"maxiter": 120, "maxfun": 2500, "ftol": 1e-12, "gtol": 1e-6, "eps": 1e-5})
print("LBFGS eps1e-5:", r.fun, r.nfev, r.message, time.time() - t0, E.unpack(r.x, 2))
t0 = time.time()
r = minimize(lik2.negloglik, th0, method="L-BFGS-B", bounds=E.bounds_for(2),
             options={"maxiter": 120, "maxfun": 2500, "ftol": 1e-12, "gtol": 1e-6, "eps": 1e-3})
print("LBFGS eps1e-3:", r.fun, r.nfev, r.message, time.time() - t0, E.unpack(r.x, 2))
t0 = time.time()
r = minimize(lik2.negloglik, th0, method="Nelder-Mead", options={"maxfev": 600, "xatol": 1e-5, "fatol": 1e-5, "adaptive": True})
print("NM:", r.fun, r.nfev, time.time() - t0, E.unpack(r.x, 2))
