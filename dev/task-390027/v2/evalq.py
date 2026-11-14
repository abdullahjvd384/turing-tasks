import json, sys, glob
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; TOL = dict(B=0.030, R=0.025, f=0.025, s=0.020)
rows = []
for f in sorted(glob.glob(str(H / "out" / "*__*.json"))):
    tag, ds = Path(f).stem.split("__")
    if len(sys.argv) > 1 and not any(a in Path(f).stem for a in sys.argv[1:]): continue
    try: o = json.load(open(f))
    except Exception: continue
    t = json.load(open(H / "data" / ds / "truth.json"))
    e = dict(B=np.abs(np.array(o["response_matrix"]) - t["response_matrix"]).max(), R=abs(o["reflexivity"] - t["reflexivity"]),
             f=np.abs(np.array(o["endogenous_fraction"]) - t["endogenous_fraction"]).max(),
             s=np.abs(np.array(o["shock_fraction"]) - t["shock_fraction"]).max())
    sg = dict(R=o["reflexivity"] - t["reflexivity"], s=np.mean(np.array(o["shock_fraction"]) - t["shock_fraction"]))
    r = {k: e[k] / TOL[k] for k in e}; w = max(r, key=r.get)
    print(f"{tag:22s} {ds:14s} worst {r[w]:5.2f} ({w})  B {r['B']:.2f} R {r['R']:.2f} f {r['f']:.2f} s {r['s']:.2f}  dR {sg['R']:+.3f} ds {sg['s']:+.3f}  {'PASS' if r[w] <= 1 else 'fail'}")
