"""Reference variants on single development datasets.
Usage: python dev_variants.py TYPES REPS K   (e.g. 13,11 0,1 6000)
"""
import sys
import time

import sp_core as sp
from dev_ref2 import solution

S = solution()
types = [int(v) for v in sys.argv[1].split(",")]
reps = [int(v) for v in sys.argv[2].split(",")]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
VAR = {"ref": {}, "ref_lite": dict(c_max=3, r_max=3, n_nodes=48),
       "steps_bic": dict(c_max=4, r_max=6, w_hi=0.0501)}
for tid in types:
    for rep in reps:
        spec = sp.TYPES2.get(tid) or sp.TYPES[tid]
        y, s, truth, share = sp.generate(spec["G"], spec["p"], 500000 + 1000 * tid + rep, K)
        for name, kw in VAR.items():
            t0 = time.time()
            est, rec = S.estimate(y, s, **kw)
            print("T%d rep %d K=%d %-10s err %+.4f  C=%d R=%d  %.0fs" % (
                tid, rep, K, name, est - truth, rec["C"], rec["R"], time.time() - t0), flush=True)
