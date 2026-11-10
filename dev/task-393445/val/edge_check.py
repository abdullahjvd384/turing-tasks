"""Class-edge attack for the Identifiability paragraph (CLAUDE.md "Identifiability"): the reference on a specification
at the edges of the stated class at once.

edge_1: urgency law {0, v1, e v1} with equal positive weights, mean 1, Var 1 (lower bound) and sd(ln nu | nu > 0) = 0.5
        exactly (the stated lower bound: the c - beta trade-off is least constrained); beta = 1 (upper bound);
        c = 20, 15, 20 (near the upper bound, the slowest kernels); gamma 0.7 / 1.5 / 1.0 (both bounds); column sums
        of A = 0.35 (lower bound: fewest replies per call).
usage: VAL_DATA=<dir> python edge_check.py OFFSET [OFFSET ...]     -> appends to edge_results.jsonl
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393445"
sys.path.insert(0, str(TASK / "tests")); sys.path.insert(0, str(TASK / "solution"))
import numpy as np  # noqa: E402
import generate_data as g  # noqa: E402
import estimate as e  # noqa: E402

E = math.e
v1 = 2.0 * (1.0 + E) / (1.0 + E * E)
w = 1.0 / (v1 * (1.0 + E))
g.SPECS["edge/edge_1"] = dict(
    seed=44591, A=[[.20, .10, .05], [.10, .15, .10], [.05, .10, .20]], c=[20, 15, 20], gam=[0.7, 1.5, 1.0], beta=1.0,
    peak=[0.0096, 0.0096, 0.0096], day=[(6, 18.5, .4, .3), (6.5, 18, .5, .25), (5.5, 19, .3, .3)],
    burst=dict(p=.08, count="poisson", lam=1.0, mix=g.mixing(.6), delay="exp", scale=.8),
    sal=dict(form="atoms", v=[0.0, v1, E * v1], w=[1.0 - 2 * w, w, w]))

if __name__ == "__main__":
    data = Path(os.environ["VAL_DATA"])
    spec = g.SPECS["edge/edge_1"]
    print("law: mean %.6f var %.6f sdlog+ %.6f k4 %.3f max %.3f" % (
        g.law_moment(spec["sal"], 1), g.law_variance(spec["sal"]), g.law_sdlog_positive(spec["sal"]),
        g.law_moment(spec["sal"], 4) / g.law_moment(spec["sal"], 2) ** 2, g.law_max(spec["sal"])), flush=True)
    for off in map(int, sys.argv[1:]):
        folder = data / f"edge_1_k{off}"
        tr = g.one("edge/edge_1", folder, off)
        fit = e.run(str(folder))
        A = np.asarray(fit["A"]); At = np.asarray(tr["response_matrix"])
        rec = {"spec": "edge_1", "offset": off, "n_calls": tr["n_calls"], "seconds": round(fit["seconds"], 1),
               "A_err": round(float(np.abs(A - At).max()), 4),
               "rho_err": round(abs(float(max(abs(np.linalg.eigvals(A)))) - tr["spectral_radius"]), 4),
               "V_rel": round((fit["V"] - tr["salience_variance"]) / tr["salience_variance"], 4),
               "beta": round(fit["beta"], 4), "beta_err": round(fit["beta"] - 1.0, 4),
               "c": [round(x, 2) for x in fit["c"]], "gamma": [round(x, 3) for x in fit["gamma"]]}
        with open(HERE / "edge_results.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
