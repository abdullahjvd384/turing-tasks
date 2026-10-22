"""usage: python proto2.py <base> <frailty form> <het> [tag]"""
import json, math, os, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, "."); sys.path.insert(0, "../../../tasks/task-393492/solution")
import numpy as np, gen2, estimate as E
FORMS = {"subgroup": ((0.55, 3.05), (0.82, 0.18)), "three": ((0.4, 1.0, 2.1), (0.35, 0.47, 0.18)),
         "none": ((1.0,), (1.0,))}
base, form, het = sys.argv[1], sys.argv[2], sys.argv[3]
tag = sys.argv[4] if len(sys.argv) > 4 else "b"
spec = dict(gen2.G.SPECS[base])
vals, pr = FORMS[form]; vals = np.asarray(vals) / np.dot(vals, pr)
spec["frailty"] = (tuple(vals), pr)
d = f"data/{base}_{form}"
if not os.path.exists(d + "/visits.csv"):
    gen2.write(spec, d)
t0 = time.time()
kw = dict(het=het) if het in ("npmle", "gamma", "atoms2", "homog") else {}
r = E.fit(d, **kw)
tr = gen2.G.truth_of(spec)
row = dict(base=base, form=form, het=het, seconds=round(time.time() - t0), err={k: round(math.log(r[k] / tr[k]), 3) for k in tr})
print(json.dumps(row), flush=True)
open(f"proto_{tag}.jsonl", "a").write(json.dumps(row) + "\n")
