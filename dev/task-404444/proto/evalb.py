"""Compare estimates with bench truth: python evalb.py out/*.json  (file name <method>__<bench>.json)."""
import json, sys, os
import numpy as np
for fn in sys.argv[1:]:
    e = json.load(open(fn)); b = os.path.basename(fn)[:-5].split("__")[-1].split("_k")[0]
    tr = json.load(open(f"bench/{b}/truth.json"))
    A = np.array(e.get("A", e.get("response_matrix"))); At = np.array(tr["response_matrix"])
    f = np.array(e.get("f", e.get("response_fraction"))); ft = np.array(tr["response_fraction"])
    rho = max(abs(np.linalg.eigvals(A)))
    dA = A - At
    print(f"{os.path.basename(fn):34s} maxdA {abs(dA).max():.3f} diag {np.round(np.diag(dA),3)} drho {rho-tr['spectral_radius']:+.3f} "
          f"df {np.round(f-ft,3)} sec {e.get('seconds','')}")
