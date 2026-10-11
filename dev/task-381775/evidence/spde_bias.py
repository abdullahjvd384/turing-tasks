import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json
import numpy as np
sys.path.insert(0, "../provenance"); import generate_data as G, spde_ref as R
h = float(sys.argv[1]); r0, r1 = int(sys.argv[2]), int(sys.argv[3])
for rep in range(r0, r1):
    sp = dict(G.SPECS["hidden/hidden_1"]); sp["seed"] = [sp["seed"], 99000 + rep]; sp.update(phi=0.45, n_target=1500)
    s = G.simulate(sp)
    J = R.SPDEModel(s["x"], s["y"], s["val"], s["roads"], h=h)
    th = np.array([0.0, np.log(0.45), np.log(0.2), 1.5]); J.mode(th)
    m, x = J.corrected_targets(th, s["level"])
    print(json.dumps(dict(h=h, rep=rep, err=m - s["truth"], ex=x - s["exceed"])), flush=True)
