"""Bench fits vs truth: worst |error| of B (entry), R, f per fit."""
import glob, json, os
import numpy as np
for fn in sorted(glob.glob("out/*.json")):
    name = os.path.basename(fn)[:-5]
    spec = name.split("_")[-1]
    tp = f"data/{spec}/truth.json"
    if not os.path.exists(tp):
        continue
    tr = json.load(open(tp)); e = json.load(open(fn))
    dB = np.asarray(e["B"]) - np.asarray(tr["B"]); iB = np.unravel_index(np.abs(dB).argmax(), dB.shape)
    df = np.asarray(e["f"]) - np.asarray(tr["f"])
    print(f"{name:14s} B {dB[iB]:+.3f}{tuple(int(x) for x in iB)} R {e['R'] - tr['R']:+.3f} f {df[np.abs(df).argmax()]:+.3f}"
          f"  offdiag-mean {np.mean(dB[~np.eye(3, dtype=bool)]):+.3f} shock {np.round(e.get('shock_primary_share', [0,0,0]), 3)}"
          f" true {np.round(tr['shock_trade_share'], 3)} {e.get('seconds', 0):.0f}s")
