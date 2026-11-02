import json, glob, os, sys
import numpy as np
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    b = os.path.basename(f); n = b.split("_")[0]
    t = json.load(open(glob.glob(os.path.join("data", n + "_s*.json"))[0])); d = json.load(open(f))
    A = np.array(d["A"]); T = np.array(t["A"])
    print(b[:-5].ljust(14), "A02 %.3f(%.2f) A20 %.3f(%.2f) maxdA %.3f drho %+.3f maxdf %.3f p<2s %.2f %ds" % (
        A[0, 2], T[0, 2], A[2, 0], T[2, 0], abs(A - T).max(), d["rho"] - t["rho"],
        abs(np.array(d["frac"]) - t["frac"]).max(), sum(d["p"][:4]), d["seconds"]))
