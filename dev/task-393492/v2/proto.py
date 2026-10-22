"""Fit the current reference (proxy for the winning models' method) on a variant cohort.
usage: python proto.py <base hidden set> <variant> <out tag>"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-393492" / "solution"))
import gen2  # noqa: E402
import estimate as E  # noqa: E402

VARIANTS = {
    "frailty": dict(frailty=((0.5, 3.0), (0.8, 0.2))),
    "trigger": dict(trigger=(0.7, 4.0, 8.0)),
    "both": dict(frailty=((0.5, 3.0), (0.8, 0.2)), trigger=(0.7, 4.0, 8.0)),
    "none": {},
}
base, var, tag = sys.argv[1], sys.argv[2], sys.argv[3]
spec = dict(gen2.G.SPECS[base])
spec.update(VARIANTS[var])
d = HERE / "data" / f"{base}_{var}"
nv = gen2.write(spec, d)
t0 = time.time()
r = E.fit(str(d), "full")
tr = gen2.G.truth_of(spec)
err = {k: round(math.log(r[k] / tr[k]), 3) for k in tr}
row = dict(base=base, variant=var, visits=nv, seconds=round(time.time() - t0), err=err)
print(json.dumps(row), flush=True)
with open(HERE / f"proto_{tag}.jsonl", "a") as fh:
    fh.write(json.dumps(row) + "\n")
