"""fit_profile v2 on a hidden file + drop at the true gamma. usage: runh2.py <name> <J>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
import generate_data as G
import estimate as O
name, J = sys.argv[1], int(sys.argv[2])
p = G.SPECS[name]; tr = G.truth(p)
S, X = G.simulate(p)
t0 = time.time()
s, pts = O.fit_profile(S, X, J=J)
best = max(pts, key=lambda q: q[1])
O.J_STATES = J
m = O.Model(S, X, J=J, fix_g=tr["gamma"])
print(json.dumps(dict(name=name, J=J, err_g=s["gamma"] - tr["gamma"], err_d=s["delta"] - tr["delta"], ll=s["ll"], pts=pts, sec=round(time.time() - t0))), flush=True)
