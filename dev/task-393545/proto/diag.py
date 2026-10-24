"""Diagnostic: tightly converged free fit vs gamma fixed at truth. usage: diag.py <base> <seed> <free|fixed>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
from generate_data import SPECS, simulate, truth
import estimate as O
base, seed, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
p = SPECS[base]; tr = truth(p)
R, X, S = simulate(p, seed)
t0 = time.time()
m = O.Model(R, X, fix_g=tr["gamma"] if mode == "fixed" else None).fit(max_estep=500, stop_gain=0.02)
s = m.summary()
print(json.dumps(dict(base=base, seed=seed, mode=mode, ll=s["ll"], err_g=s["gamma"] - tr["gamma"], err_d=s["delta"] - tr["delta"],
                      e0=s["e0"], e1=s["e1"], true_e=(p["e0"], p["e1"]), nE=s["nE"], sec=round(time.time() - t0))), flush=True)
