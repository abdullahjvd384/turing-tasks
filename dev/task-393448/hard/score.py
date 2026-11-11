"""Score every <data>/<name>/out_<method>.json against <data>/<name>/truth.json (worst error / tolerance)."""
import json
import sys
from pathlib import Path

import numpy as np

TOL = dict(A=0.080, rho=0.085, f=0.095, s=0.013)
root = Path(sys.argv[1])
rows = []
for d in sorted(p for p in root.iterdir() if (p / "truth.json").is_file()):
    tr = json.loads((d / "truth.json").read_text())
    A = np.array(tr["response_matrix"])
    for o in sorted(d.glob("out_*.json")):
        r = json.loads(o.read_text())
        B = np.array(r["response_matrix"], float)
        eA = np.abs(B - A).max()
        eR = abs(np.max(np.abs(np.linalg.eigvals(B))) - tr["spectral_radius"])
        eF = np.abs(np.array(r["response_fraction"]) - tr["response_fraction"]).max()
        eS = abs(r["alarm_share"] - tr["alarm_share"])
        worst = max(eA / TOL["A"], eR / TOL["rho"], eF / TOL["f"], eS / TOL["s"])
        sgn = np.sign(np.trace(B) - np.trace(A))
        rows.append((d.name, o.stem[4:], eA, eR, eF, eS, worst, sgn))
        print(f"{d.name:12s} {o.stem[4:]:14s} A {eA:.3f} rho {eR:.3f} f {eF:.3f} s {eS:.4f}  worst/tol {worst:5.2f}"
              f"  {'FAIL' if worst > 1 else 'pass'}  diag {'+' if sgn > 0 else '-'}")
