"""Run shortcuts, the shipped oracle and the comparator on one dataset spec; one JSON line per method.

usage: python sweep.py <spec name> [seed (0 = the file's own seed)] [method,method,...]
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution"), os.path.join(TASK, "solution", "evidence"),
                os.path.join(HERE, "..", "evidence")]
import numba as nb                                      # noqa: E402
from generate_data import SPECS, simulate, truth        # noqa: E402
import estimate as O                                    # noqa: E402
import comparator as C                                  # noqa: E402
sys.modules["oracle_core"] = O
import controls as K                                    # noqa: E402

name = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
methods = sys.argv[3].split(",") if len(sys.argv) > 3 else [
    "pooled_logit", "wooldridge", "no_persistence", "no_misclass", "w_two_state", "w_three_state", "oracle", "comparator"]
spec = SPECS[name]; tr = truth(spec)
R, V, X, S = simulate(spec, None if seed == 0 else seed)
nb.set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "2")))
print(json.dumps(dict(name=name, seed=seed, truth=tr, emp=float(S.mean()))), flush=True)
K._panel = lambda d: (R, V, X)
K._threads = lambda: None
for m in methods:
    t0 = time.time()
    r = C.fit(R, V, X) if m == "comparator" else K.METHODS[m](None)
    out = dict(name=name, seed=seed, method=m, gamma=float(r["gamma"]), delta=float(r["delta"]),
               err_g=float(r["gamma"] - tr["gamma"]), err_d=float(r["delta"] - tr["delta"]), sec=round(time.time() - t0, 1))
    print(json.dumps(out), flush=True)
