import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time
import numpy as np
sys.path.insert(0, "../provenance"); import generate_data as G, spde_ref as R
phi, r0, r1 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for rep in range(r0, r1):
    sp = dict(G.SPECS["hidden/hidden_1"]); sp["seed"] = [sp["seed"], 99000 + rep]; sp.update(phi=phi, n_target=1500)
    s = G.simulate(sp)
    t = time.time()
    o = R.spde_estimate(s["x"], s["y"], s["val"], s["roads"], s["level"])
    print(json.dumps(dict(phi=phi, rep=rep, err=o["site_mean"] - s["truth"], ex=o["exceed_frac"] - s["exceed"],
                          mode_err=o["mode_mean"] - s["truth"], sec=round(time.time() - t),
                          th=[round(z, 3) for z in o["th"]])), flush=True)
