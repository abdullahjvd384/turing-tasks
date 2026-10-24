"""Extra exact profile point: gamma held at truth + d on one hidden file. usage: extra_pt.py <name> <d>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
import generate_data as G
import estimate as O
name, d = sys.argv[1], float(sys.argv[2])
p = G.SPECS[name]; tr = G.truth(p)
R, V, X, _ = G.simulate(p)
best = [json.loads(l) for l in open(os.path.join(HERE, "b6", "profile_scan.jsonl")) if json.loads(l)["name"] == name and json.loads(l)["kind"] == "best"][0]
t0 = time.time()
_, start = O.fit_best(R, V, X, return_model=True)            # the same deterministic reference fit as the scan's start
p0 = O._copy(start.p); p0[2] = tr["gamma"] + d
m = O.polish_chunks(O.Model(R, V, X, fix_g=tr["gamma"] + d).fit(p0=p0, max_estep=30), 150)
s = m.summary()
rec = dict(name=name, kind="gamma", value=d, ll=s["ll"], gamma=s["gamma"], delta=s["delta"], truth=tr, nE=s["nE"],
           sec=round(time.time() - t0, 1), start_ll=start.ll, scan_best_ll=best["ll"])
print(json.dumps(rec), flush=True)
