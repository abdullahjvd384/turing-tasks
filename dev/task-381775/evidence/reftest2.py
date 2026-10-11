import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
import numpy as np
import reftest as T
for rep in range(int(sys.argv[1]), int(sys.argv[2])):
    spec = dict(T.G.SPECS["hidden/hidden_1"]); spec["seed"] = [spec["seed"], 70000 + rep]; spec["n_target"] = 1000
    sim = T.G.simulate(spec)
    T.E.M = 40
    t0 = time.time()
    J, th, w = T.fit(sim["x"], sim["y"], sim["val"], sim["roads"])
    t1 = time.time()
    m = T.hmc_mean(J, th, w)
    print(json.dumps({"rep": rep, "m40_hmc": m - sim["truth"], "fit_s": round(t1 - t0), "hmc_s": round(time.time() - t1)}), flush=True)
