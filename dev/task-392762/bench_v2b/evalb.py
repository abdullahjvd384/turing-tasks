"""Worst errors (and ratios to the v1.0 tolerances) of the bench fits: python bench_v2/evalb.py"""
import glob
import json
from pathlib import Path

import numpy as np

TOL = (0.035, 0.030, 0.025, 0.010)
HERE = Path(__file__).resolve().parent
rows = {}
for f in sorted(glob.glob(str(HERE / "out" / "*__*.json"))):
    if f.endswith(".diag.json"):
        continue
    stem = Path(f).name[:-5]
    meth, ds = stem.split("__")
    if ds.endswith(".noinherit"):
        ds = ds[:-10]; meth = "noinherit"
    tr = json.loads((HERE / "data" / ds / "truth.json").read_text())
    r = json.loads(Path(f).read_text())
    A = np.asarray(r["branching_matrix"])
    e = (float(np.abs(A - tr["branching_matrix"]).max()),
         float(max(abs(np.linalg.eigvals(A)))) - tr["spectral_radius"],
         float(np.abs(np.asarray(r["endogenous_fraction"]) - tr["endogenous_fraction"]).max()),
         float(np.abs(np.asarray(r["anticipatory_fraction"]) - tr["anticipatory_fraction"]).max()))
    rows.setdefault(meth, []).append((ds, e))
for meth, lst in rows.items():
    print(f"== {meth}")
    worst = []
    for ds, e in lst:
        ratio = max(abs(x) / t for x, t in zip(e, TOL))
        worst.append(ratio)
        print(f"  {ds:22s} A {e[0]:.4f}  rho {e[1]:+.4f}  f {e[2]:.4f}  a {e[3]:.4f}   worst/TOL {ratio:.2f}")
    print(f"  worst ratio {max(worst):.2f}, files over 1: {sum(w > 1 for w in worst)} of {len(worst)}")
