"""Trace the per-sweep response fraction and disturbance count of the reference.  usage: trace_f.py DIR SWEEPS"""
import json
import sys
from pathlib import Path

import numpy as np

src = (Path(__file__).resolve().parents[3] / "tasks" / "task-392739" / "solution" / "estimate.py").read_text(encoding="utf-8")
src = src.replace("        if sw >= burn:\n",
                  "        if sw % 25 == 0:\n            print(sw, np.round(np.bincount(c, weights=pchild, minlength=D) / n - TF, 3).tolist(), int(isdist.sum()), np.round(A.sum(), 3), flush=True)\n        if sw >= burn:\n")
mod = {}
exec(compile(src, "est_trace", "exec"), mod)
d = sys.argv[1]
tr = json.load(open(f"{d}/truth.json"))
mod["TF"] = np.array(tr["response_fraction"])
e = mod["fit"](d, sweeps=int(sys.argv[2]), init=sys.argv[3] if len(sys.argv) > 3 else "clusters")
print("final df", np.round(np.array(e["f"]) - mod["TF"], 3).tolist(), "true ndist", tr["n_disturbances"], "sumA true", np.sum(tr["response_matrix"]))
