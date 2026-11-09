"""Refit one calibration realisation from the true parameters and compare objective values with the default start."""
import json, os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution"))
import generate_data as gd, estimate as E
name, r = sys.argv[1], int(sys.argv[2])
spec = gd.SPECS[name]; sim = gd.simulate(spec, np.random.default_rng(spec["seed"] + 100000 * r))
At = np.array(spec["A"]); P = E.Problem(sim["counts"], sim["mask"])
v = lambda k: np.exp(spec[k] ** 2) - 1
xt = E.pack(spec["A"], spec["c"], spec["g"], [np.log(v("day_sd")), np.log(v("traffic_sd")), np.log(spec["traffic_dwell"] - E.TAU_MIN), np.log(v("lev_sd")), np.log(spec["dwell"] - E.TAU_MIN)])
print("nll at truth", P.nll_grad(xt)[0])
x, f, nit, log = E.fit(P, xt, time.time() + 1e9)
A = x[:9].reshape(3, 3)
print("from truth: nll", f, nit, log, "dA", np.round(A - At, 3).tolist(), P.level_summary(x[15:]))
rec = [json.loads(l) for l in open(os.path.join(HERE, "..", "calib", "calib_runs.jsonl")) if json.loads(l)["spec"] == name and json.loads(l)["rep"] == r][0]
print("default start: nll", rec["diag"]["nll"])
