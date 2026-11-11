"""Worst |error| per method and bench file: S entry / O entry / R_imb / f (and eps from diag)."""
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
rows = []
for f in sorted(out.glob("*.json")):
    if f.name.endswith(".diag.json") or f.stem == "test":
        continue
    meth, b = f.stem.rsplit("_", 1)
    data = Path("data") / b
    if not (data / "truth.json").exists():
        continue
    tr = json.loads((data / "truth.json").read_text()); es = json.loads(f.read_text())
    dS = np.abs(np.subtract(es["same_side_response"], tr["same_side_response"])).max()
    dO = np.abs(np.subtract(es["opposite_side_response"], tr["opposite_side_response"])).max()
    dR = es["imbalance_reflexivity"] - tr["imbalance_reflexivity"]
    dRp = es.get("_R", np.nan) - tr["reflexivity"]
    df = np.abs(np.subtract(es["endogenous_fraction"], tr["endogenous_fraction"])).max()
    dg = json.loads((out / f"{f.stem}.diag.json").read_text())
    de = np.subtract(dg["eps"], tr["eps_realised"])
    rows.append((b, meth, dS, dO, dR, dRp, df, de, dg.get("seconds")))
for r in sorted(rows):
    print(f"{r[0]} {r[1]:9s} S {r[2]:.4f} O {r[3]:.4f} Rimb {r[4]:+.4f} R {r[5]:+.4f} f {r[6]:.4f} "
          f"eps {np.round(r[7], 3)} {r[8]}s")
