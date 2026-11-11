"""Worst |error| per method and file: S entry / O entry / R_imb (signed) / f, eps and kap errors.
usage: python evalval.py <out_dir> <data_root> [method-prefix filter]"""
import json
import sys
from pathlib import Path

import numpy as np

out, root = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(out.glob("*.json")):
    if f.name.endswith(".diag.json") or f.stem == "smoke":
        continue
    meth, ds = f.stem.split("_", 1)
    tf = root / ds / "truth.json"
    if not tf.exists():
        continue
    tr = json.loads(tf.read_text()); es = json.loads(f.read_text())
    dS = np.abs(np.subtract(es["same_side_response"], tr["same_side_response"])).max()
    dO = np.abs(np.subtract(es["opposite_side_response"], tr["opposite_side_response"])).max()
    dR = es["imbalance_reflexivity"] - tr["imbalance_reflexivity"]
    df = np.abs(np.subtract(es["endogenous_fraction"], tr["endogenous_fraction"])).max()
    dg = json.loads((out / f"{f.stem}.diag.json").read_text())
    de = np.subtract(dg.get("eps", [np.nan] * 3), tr["misclassified_share"])
    dk = dg.get("kap", np.nan) - tr["error_repeat"]
    rows.append((ds, meth, dS, dO, dR, df, de, dk, dg.get("seconds")))
for r in sorted(rows):
    print(f"{r[0]:12s} {r[1]:8s} S {r[2]:.4f} O {r[3]:.4f} Rimb {r[4]:+.4f} f {r[5]:.4f} "
          f"eps {np.round(r[6], 3)} kap {r[7]:+.3f} {r[8]}s")
