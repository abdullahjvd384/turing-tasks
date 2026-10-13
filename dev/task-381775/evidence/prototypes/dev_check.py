"""Timing and sanity run of every method on development seeds (base 990000), one dataset per type.

Usage: python dev_check.py [types, e.g. 1,3] [groups, e.g. i,v] [K] [rep]
"""
import sys
import time

import numpy as np

import sp_core as sp

types = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(sp.TYPES)
groups = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("i", "ii", "iii", "iv", "v")
K = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
rep = int(sys.argv[4]) if len(sys.argv) > 4 else 0

for tid in types:
    y, s, truth, share = sp.gen_type(tid, rep, K=K, base=990000)
    t0 = time.time()
    est, info = sp.run_all(y, s, groups)
    print("T%d rep %d truth %.3f share %.3f total %.1fs" % (tid, rep, truth, share, time.time() - t0),
          flush=True)
    for k, v in est.items():
        print("   %-16s %+.4f  %s" % (k, v - truth, info.get(k + "_secs", "")), flush=True)
    for k, v in info.items():
        if k.endswith("_error") or k in ("sieve_secs", "sieve_cv_pick", "mixG_4_C"):
            print("   ", k, v, flush=True)
    if "ref" in info:
        r = info["ref"]
        print("    ref C=%d R=%d gof p=%.3g forced=%d secs=%.1f path=%s"
              % (r["C"], r["R"], r["gof_p"], r["forced"], r["secs"], r["path"]), flush=True)
