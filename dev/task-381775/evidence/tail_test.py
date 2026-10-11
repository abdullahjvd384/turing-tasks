"""Exceedance at a higher action level: reference posterior expectation vs plug-in thresholding of the
posterior-mode map, for several c (level = mu + c sigma), same fits."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import minimize
from scipy.special import ndtr
sys.path.insert(0, "../provenance"); sys.path.insert(0, "../../../tasks/task-381775/solution")
import generate_data as G
import estimate as E

CS = (0.85, 1.3, 1.7)
for rep in range(int(sys.argv[2]), int(sys.argv[3])):
    spec = dict(G.SPECS[sys.argv[1]]); spec["seed"] = [spec["seed"], 90000 + rep]
    rng = np.random.default_rng(spec["seed"]); S = G.field(rng, spec["sig2"], spec["phi"])
    sim = G.simulate(spec)
    x, y, v, roads = sim["x"], sim["y"], sim["val"], sim["roads"]
    levels = [round(spec["mu"] + c * np.sqrt(spec["sig2"]), 2) for c in CS]
    truth = [float(((spec["mu"] + S) > t).mean()) for t in levels]
    J = E.JointModel(x, y, v, roads, E.M_FIT)
    th0 = np.array([np.log(v.var() + 1e-3), np.log(E.SITE / 10), np.log(0.3 * v.std() + 1e-3), 0.5])
    r = minimize(lambda th: -J.laplace(th)[0], th0, method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.1), np.log(E.SITE)), (-6, 1), (-5, 5)],
                 options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    F = E.JointModel(x, y, v, roads, E.M_FINAL); _, w = F.laplace(r.x)
    K = F.m * F.m
    cell = w[K] + w[:K]
    plug = [float((cell > t).mean()) for t in levels]
    ref = [F.posterior_means(r.x, w, t)[1] for t in levels]
    print(json.dumps(dict(spec=sys.argv[1], rep=rep, c=CS, truth=truth, ref=ref, plug=plug)), flush=True)
