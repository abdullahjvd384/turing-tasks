"""Compare bench fits with the truth: worst |error| of BP, BL, R, f per fit."""
import glob
import json
import os
import sys

import numpy as np

rows = []
for fn in sorted(glob.glob("out/*.json")):
    name = os.path.basename(fn)[:-5]
    if "_" not in name or name == "smoke":
        continue
    spec = name.split("_")[-1]
    tp = f"data/{spec}/truth.json"
    if not os.path.exists(tp):
        continue
    tr = json.load(open(tp)); e = json.load(open(fn))
    dP = np.asarray(e["BP"]) - np.asarray(tr["BP"]); dL = np.asarray(e["BL"]) - np.asarray(tr["BL"])
    dR = e["R"] - tr["R"]; df = np.asarray(e["f"]) - np.asarray(tr["f"])
    iP = np.unravel_index(np.abs(dP).argmax(), dP.shape); iL = np.unravel_index(np.abs(dL).argmax(), dL.shape)
    rows.append((name, dP[iP], iP, dL[iL], iL, dR, df[np.abs(df).argmax()], e.get("fop", 0) - tr["followon_parent_share"],
                 e.get("seconds", 0)))
for r in rows:
    print(f"{r[0]:14s} BP {r[1]:+.3f}{r[2]} BL {r[3]:+.3f}{r[4]} R {r[5]:+.3f} f {r[6]:+.3f} fop {r[7]:+.3f} {r[8]:.0f}s")
