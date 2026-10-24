"""Oracle (fit_profile) on one spec with a given seed (0 = file). usage: runh.py <name> <seed>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
import numpy as np
import generate_data as G
import estimate as O
name, seed = sys.argv[1], int(sys.argv[2])
p = G.SPECS[name]; tr = G.truth(p)
R, V, X, S = G.simulate(p, None if seed == 0 else seed)
t0 = time.time()
s = O.fit_best(R, V, X)
print(json.dumps(dict(name=name, seed=seed, method="oracle", gamma=s["gamma"], delta=s["delta"], err_g=s["gamma"] - tr["gamma"],
                      err_d=s["delta"] - tr["delta"], ll=s["ll"], sec=round(time.time() - t0))), flush=True)
