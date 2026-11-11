"""Validation fits vs truth: worst |error| of B, R, f, s per fit (dir valout or argv[1]; data in val/ or argv[2])."""
import glob, json, os, sys
import numpy as np
od = sys.argv[1] if len(sys.argv) > 1 else "valout"; dd = sys.argv[2] if len(sys.argv) > 2 else "val"
for fn in sorted(glob.glob(f"{od}/*.json")):
    if fn.endswith(".diag.json"):
        continue
    name = os.path.basename(fn)[:-5]; spec = name.split("_")[-1]
    tp = f"{dd}/{spec}/truth.json"
    if not os.path.exists(tp):
        continue
    tr = json.load(open(tp)); e = json.load(open(fn))
    dB = np.asarray(e["response_matrix"]) - np.asarray(tr["response_matrix"]); iB = np.unravel_index(np.abs(dB).argmax(), dB.shape)
    df = np.asarray(e["endogenous_fraction"]) - np.asarray(tr["endogenous_fraction"])
    ds = np.asarray(e["shock_fraction"]) - np.asarray(tr["shock_fraction"])
    sec = json.load(open(fn[:-5] + ".diag.json")).get("seconds", 0) if os.path.exists(fn[:-5] + ".diag.json") else 0
    print(f"{name:22s} B {dB[iB]:+.3f}{tuple(int(x) for x in iB)} R {e['reflexivity'] - tr['reflexivity']:+.3f} "
          f"f {df[np.abs(df).argmax()]:+.3f} s {ds[np.abs(ds).argmax()]:+.3f} {sec:.0f}s")
