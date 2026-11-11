"""edge_2 factorial (Auto Review Threshold-rationale FAIL, 2026-11-11): relax ONE edge property at a time, two
realisations each, and fit the reference; plus extra realisations of edge_2 itself.
usage: python edge_factorial.py VARIANT K   -> cal/data/<VARIANT>_k<K>/ and a printed error line
VARIANT: edge_2 (as shipped), rel_unif (release delays uniform instead of piled at 3 s), pat_600 (mean patience
600 s), c_8 (kernel scale 8 s), burst_light (p 0.35 instead of 1, B rescaled to keep rho), q_5 (patient
probability 0.5)."""
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "..", "..", "tasks", "task-404499", "solution", "evidence")
sys.path.insert(0, EV)
sys.path.insert(0, os.path.join(EV, "..", ".."))
import edge_specs as ES  # noqa: E402
G = ES.G
sys.path.insert(0, os.path.join(EV, ".."))
import estimate as E  # noqa: E402

var, k = sys.argv[1], int(sys.argv[2])
s = copy.deepcopy(ES.EDGES["edge_2"])
if var == "rel_unif":
    s["release"] = [G.R("unif")] * 3
elif var == "pat_600":
    s["patience"] = [G.P("gamma", 600, k=2)] * 3
elif var == "c_8":
    s["c"] = [8, 8, 8]
elif var == "burst_light":
    s["burst"] = dict(p=.35, law="geom", mean=3.5, mix=G.mixmat(.6, -.2), delay=G.R("unif"))
    s["B"] = (np.asarray(s["B"]) * 2.1).round(3).tolist(); s["m"] = [.0009] * 3
elif var == "q_5":
    s["q"] = [.5, .5, .5]
elif var != "edge_2":
    sys.exit("unknown variant")
s["seed"] = 7492 + {"edge_2": 0, "rel_unif": 10, "pat_600": 20, "c_8": 30, "burst_light": 40, "q_5": 50}[var]
name = f"{var}_k{k}"
G.SPECS[name] = s
out = os.path.join(HERE, "cal", "data", "fact_" + name)
rec = G.run_one(name, out, k)
est, diag = E.fit(out)
ans = E.answer(est)
A = np.array(ans["branching_matrix"])
res = dict(variant=var, k=k, n=rec["n_trades"], rho_true=round(rec["spectral_radius"], 3),
           r_true=np.round(rec["released_fraction"], 3).tolist(),
           A=round(float(np.abs(A - rec["branching_matrix"]).max()), 4),
           rho=round(float(max(abs(np.linalg.eigvals(A))) - rec["spectral_radius"]), 4),
           f=np.round(np.array(ans["endogenous_fraction"]) - rec["endogenous_fraction"], 4).tolist(),
           r=np.round(np.array(ans["released_fraction"]) - rec["released_fraction"], 4).tolist(),
           q=diag["q"], mean_patience=diag["mean_patience"], seconds=diag["seconds"])
print(json.dumps(res), flush=True)
with open(os.path.join(HERE, "cal", "out", f"fact_{name}.json"), "w") as fh:
    json.dump(res, fh, indent=1)
