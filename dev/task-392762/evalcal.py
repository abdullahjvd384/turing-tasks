"""Quick worst-error table for laptop fits: python evalcal.py [glob under cal/out, default *]"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

pat = sys.argv[1] if len(sys.argv) > 1 else "*"
rows = []
for f in sorted(glob.glob(f"cal/out/{pat}.json")):
    if f.endswith(".diag.json"):
        continue
    stem = Path(f).name[:-5]
    ds = stem.split("_", 1)[1] if not stem.startswith(("alt_", "smoother_")) else "_".join(stem.split("_")[2:])
    meth = stem[: len(stem) - len(ds) - 1]
    ds = ds.replace(".noinherit", "")
    if stem.endswith(".noinherit"):
        meth = "noinherit"
    tr = json.loads(Path(f"cal/data/{ds}/truth.json").read_text())
    r = json.loads(Path(f).read_text())
    A = np.asarray(r["branching_matrix"])
    e = (np.abs(A - tr["branching_matrix"]).max(),
         float(max(abs(np.linalg.eigvals(A)))) - tr["spectral_radius"],
         np.abs(np.asarray(r["endogenous_fraction"]) - tr["endogenous_fraction"]).max(),
         np.abs(np.asarray(r["anticipatory_fraction"]) - tr["anticipatory_fraction"]).max())
    rows.append((meth, ds, e))
for meth, ds, e in sorted(rows):
    print(f"{meth:13s} {ds:13s} A {e[0]:.4f}  rho {e[1]:+.4f}  f {e[2]:.4f}  a {e[3]:.4f}")
by = {}
for meth, ds, e in rows:
    w = by.setdefault(meth, [0, 0, 0, 0])
    for k in range(4):
        w[k] = max(w[k], abs(e[k]))
print("worst per method:")
for m, w in sorted(by.items()):
    print(f"  {m:13s} A {w[0]:.4f} rho {w[1]:.4f} f {w[2]:.4f} a {w[3]:.4f}")
