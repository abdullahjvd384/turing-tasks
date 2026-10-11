"""Reference vs the quick trial program at two sample sizes (hidden_1-like and hidden_5-like specs)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, "../provenance")
import generate_data as G
import estimators as V
spec_name, n_target, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
for rep in range(r0, r1):
    spec = dict(G.SPECS[spec_name]); spec["seed"] = [spec["seed"], 70000 + rep]; spec["n_target"] = n_target
    sim = G.simulate(spec)
    d = tempfile.mkdtemp()
    G.write(d, sim)
    subprocess.run([sys.executable, "blind_trials/quick_v1/estimate.py", "--data-dir", d, "--output", d + "/o.json"],
                   capture_output=True)
    q = json.load(open(d + "/o.json"))["site_mean"]
    r = V.reference(sim["x"], sim["y"], sim["val"], sim["roads"])
    print(json.dumps(dict(spec=spec_name, n=n_target, rep=rep, ref=r - sim["truth"], quick=q - sim["truth"],
                          voronoi=V.voronoi(sim["x"], sim["y"], sim["val"], sim["roads"]) - sim["truth"])), flush=True)
