"""Comparator on a hidden spec (seed 0 = file). usage: runc.py <name> <seed>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution", "evidence")]
import generate_data as G
import comparator as C
name, seed = sys.argv[1], int(sys.argv[2])
p = G.SPECS[name]; tr = G.truth(p)
R, V, X, S = G.simulate(p, None if seed == 0 else seed)
t0 = time.time(); r = C.fit(R, V, X)
print(json.dumps(dict(name=name, seed=seed, method="comparator", gamma=r["gamma"], delta=r["delta"], err_g=r["gamma"] - tr["gamma"], err_d=r["delta"] - tr["delta"], sec=round(time.time() - t0))), flush=True)
