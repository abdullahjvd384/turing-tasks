"""Kill test for the hidden access structure: stated model (reference, no access) vs + smooth access field."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
import numpy as np
sys.path.insert(0, "../provenance")
import generate_data_rejected_variants as G
import estimators as V
import access_model as AM
spec_name, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for rep in range(r0, r1):
    sp = dict(G.SPECS[spec_name]); sp["seed"] = [sp["seed"], 95000 + rep]
    sp.update(n_parcels=30, access_sd=0.6, n_closed=3)
    sim = G.simulate(sp)
    a = (sim["x"], sim["y"], sim["val"], sim["roads"], sim["level"])
    row = dict(spec=spec_name, rep=rep, n=int(sim["x"].size))
    t = time.time(); o = V.reference(*a); row["ref_mean"] = o["site_mean"] - sim["truth"]; row["ref_ex"] = o["exceed_frac"] - sim["exceed"]; row["ref_s"] = round(time.time() - t)
    t = time.time(); o = AM.site_mean_access(*a); row["acc_mean"] = o["site_mean"] - sim["truth"]; row["acc_ex"] = o["exceed_frac"] - sim["exceed"]; row["acc_s"] = round(time.time() - t); row["acc_th"] = [round(z, 2) for z in o["th"]]
    o = V.voronoi(*a); row["vor_mean"] = o["site_mean"] - sim["truth"]
    print(json.dumps(row), flush=True)
