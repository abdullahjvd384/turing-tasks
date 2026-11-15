"""usage: python score.py OUT.json ... : errors of fit outputs against the truth.json next to their data."""
import json, sys, glob
import numpy as np
rows = []
for f in sorted(sum([glob.glob(a) for a in sys.argv[1:]], [])):
    r = json.load(open(f)); a = r["answer"]
    tr = json.load(open(r["data"] + "/truth.json"))
    A = np.asarray(a["branching_matrix"]); At = np.asarray(tr["branching_matrix"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    e = dict(A=float(np.abs(A - At).max()), rho=rho - tr["spectral_radius"],
             f=float(np.abs(np.asarray(a["endogenous_fraction"]) - tr["endogenous_fraction"]).max()),
             n=float(np.abs(np.asarray(a["news_fraction"]) - tr["news_fraction"]).max()))
    print(f"{f.split('/')[-1][:40]:40s} {r['secs']:7.1f}s  A {e['A']:.4f}  rho {e['rho']:+.4f}  f {e['f']:.4f}  n {e['n']:.4f}")
