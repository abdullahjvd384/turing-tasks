"""Kill test for the hidden hotspot: stated model vs explicit hotspot model vs Voronoi."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
import numpy as np
sys.path.insert(0, "../provenance")
import generate_data_rejected_variants as G
import estimators as V
import hotspot_model as HM
spec_name, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for rep in range(r0, r1):
    sp = dict(G.SPECS[spec_name]); sp["seed"] = [sp["seed"], 98000 + rep]
    sp.update(hs_amp=2.0, hs_r=0.8, hs_aspect=1.6, hs_power=1.5)
    sim = G.simulate(sp)
    a = (sim["x"], sim["y"], sim["val"], sim["roads"], sim["level"])
    row = dict(spec=spec_name, rep=rep, n=int(sim["x"].size))
    t = time.time(); o = V.joint_plugin(*a); row["stated_mean"] = o["site_mean"] - sim["truth"]; row["stated_ex"] = o["exceed_frac"] - sim["exceed"]; row["stated_s"] = round(time.time() - t)
    t = time.time(); o = HM.hotspot_estimate(*a); row["hs_mean"] = o["site_mean"] - sim["truth"]; row["hs_ex"] = o["exceed_frac"] - sim["exceed"]; row["hs_s"] = round(time.time() - t); row["hs_th"] = [round(z, 2) for z in o["th"]]; row["amp"] = round(o["amp"], 2)
    row["vor_mean"] = V.voronoi(*a)["site_mean"] - sim["truth"]
    print(json.dumps(row), flush=True)
