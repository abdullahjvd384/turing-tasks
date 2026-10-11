import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time
import numpy as np
sys.path.insert(0, "../provenance"); import generate_data as G, spde_ref as R
r0, r1 = int(sys.argv[1]), int(sys.argv[2])
for rep in range(r0, r1):
    sp = dict(G.SPECS["hidden/hidden_1"]); sp["seed"] = [sp["seed"], 99000 + rep]; sp.update(phi=0.45, n_target=1500)
    s = G.simulate(sp)
    J = R.SPDEModel(s["x"], s["y"], s["val"], s["roads"])
    th = np.array([0.0, np.log(0.45), np.log(0.2), 1.5]); J.mode(th)
    mc, xc = J.corrected_targets(th, s["level"])
    t = time.time()
    m, x, acc = J.posterior_targets(th, s["level"], nsamp=150, burn=30, eps=0.05, nleap=20)
    print(json.dumps(dict(rep=rep, corr=mc - s["truth"], corr_ex=xc - s["exceed"], hmc=m - s["truth"], hmc_ex=x - s["exceed"],
                          acc=round(acc, 2), sec=round(time.time() - t))), flush=True)
