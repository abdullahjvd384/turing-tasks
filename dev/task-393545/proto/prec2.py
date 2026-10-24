"""Precision of the profile-polished oracle on design variants. usage: prec2.py <base> <seed> <variant>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
import numpy as np
import generate_data as G
import estimate as O
base, seed, var = sys.argv[1], int(sys.argv[2]), sys.argv[3]
p = dict(G.SPECS[base])
V1 = dict(T=37, N=4000, beta=1.3, px=0.4, shift=-0.6)
VAR = {"cur": {}, "v1": V1, "A": dict(V1, beta=2.0, px=0.5), "B": dict(V1, nomis=1), "C": dict(V1, beta=2.0, px=0.5, nomis=1),
       "D": dict(V1, N=8000)}[var]
p.update({k: v for k, v in VAR.items() if k in ("T", "N", "beta", "px")})
if "nomis" in VAR:
    p["e0"] = p["e1"] = 0.0
    O.J_STATES = O.J_STATES
if "shift" in VAR:
    orig = G.alpha_form
    G.alpha_form = lambda k: (lambda x, w: (x + VAR["shift"], w))(*orig(k))
tr = G.truth(p)
R, X, S = G.simulate(p, seed)
t0 = time.time()
if "nomis" in VAR:
    _M = O.Model
    O.Model = lambda *a, **k: _M(*a, misclass=False, **k)
s, pts = O.fit_profile(R, X)
g = np.array([q[0] for q in pts[:3]]); l = np.array([q[1] for q in pts[:3]])
c = np.polyfit(g - g[0], l, 2)[0]
se = float(np.sqrt(-1 / (2 * c))) if c < 0 else float("nan")
print(json.dumps(dict(base=base, seed=seed, var=var, emp=float(S.mean()), err_g=s["gamma"] - tr["gamma"], err_d=s["delta"] - tr["delta"],
                      se_g=se, pts=pts, truth=tr, sec=round(time.time() - t0))), flush=True)
