"""Precision experiment: oracle on modified hidden configs. usage: prec.py <base> <seed> <variant>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
from generate_data import SPECS, simulate, truth, alpha_form
import estimate as O
base, seed, var = sys.argv[1], int(sys.argv[2]), sys.argv[3]
p = dict(SPECS[base])
VAR = {"cur": {}, "v1": dict(T=37, N=4000, beta=1.3, px=0.4, shift=-0.6), "v2": dict(T=37, N=4000, beta=1.3, px=0.4, shift=-0.6, mis=0.6)}[var]
p.update({k: v for k, v in VAR.items() if k in ("T", "N", "beta", "px")})
if "mis" in VAR:
    p["e0"] *= VAR["mis"]; p["e1"] *= VAR["mis"]
if "shift" in VAR:
    import generate_data as G
    orig = G.alpha_form
    G.alpha_form = lambda k: (lambda x, w: (x + VAR["shift"], w))(*orig(k))
tr = truth(p)
R, X, S = simulate(p, seed)
t0 = time.time()
s = O.Model(R, X).fit().summary()
print(json.dumps(dict(base=base, seed=seed, var=var, emp=float(S.mean()), err_g=s["gamma"] - tr["gamma"], err_d=s["delta"] - tr["delta"], truth=tr, nE=s["nE"], sec=round(time.time() - t0))), flush=True)
