"""Score fit outputs against truth: python score.py TRUTH_JSON FIT_JSON... (fit name: <method>_k<k>_<ds>.json)"""
import json, os, sys
import numpy as np
gt = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    d = json.load(open(f)); parts = os.path.basename(f)[:-5].split("_"); ds = "_".join(parts[-3:]) if "_".join(parts[-3:]) in gt else "_".join(parts[-2:])
    t = gt[ds]; A = np.array(d["A"]); T = np.array(t["cascade_matrix"] if "cascade_matrix" in t else t["A"])
    tf = t.get("caused_fraction", t.get("fraction")); trho = t.get("spectral_radius", t.get("rho"))
    print(os.path.basename(f)[:-5].ljust(24), "maxdA %.3f drho %+.3f maxdf %.3f | A02 %.3f(%.2f) A20 %.3f(%.2f) %ss" % (
        abs(A - T).max(), d["rho"] - trho, abs(np.array(d["f"]) - tf).max(), A[0, 2], T[0, 2], A[2, 0], T[2, 0],
        d.get("seconds", "?")))
