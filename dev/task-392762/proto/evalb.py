"""Worst absolute errors of fit outputs against bench truth: python evalb.py out/<method>_<bench>.json ..."""
import json
import sys
from pathlib import Path

import numpy as np

KEYS = {"A": "branching_matrix", "f": "endogenous_fraction", "a": "anticipatory_fraction"}


def errs(est, tr, akey="A", fkey="f"):
    A = np.asarray(est[akey]); At = np.asarray(tr["branching_matrix"])
    rho = float(max(abs(np.linalg.eigvals(A))))
    out = {"A": float(np.abs(A - At).max()), "rho": rho - tr["spectral_radius"],
           "f": float(np.abs(np.asarray(est[fkey]) - tr["endogenous_fraction"]).max()),
           "a": float(np.abs(np.asarray(est.get("a", [0, 0, 0])) - tr["anticipatory_fraction"]).max())}
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        p = Path(f)
        est = json.loads(p.read_text())
        if "branching_matrix" in est:
            est = {"A": est["branching_matrix"], "f": est["endogenous_fraction"], "a": est.get("anticipatory_fraction", [0, 0, 0])}
        meth, bench = p.stem.rsplit("_", 1)
        tr = json.loads((Path("data") / bench / "truth.json").read_text())
        e = errs(est, tr)
        line = f"{meth:14s} {bench}: A {e['A']:.3f}  rho {e['rho']:+.3f}  f {e['f']:.3f}  a {e['a']:.3f}"
        if "Anoinh" in est:
            e2 = errs(est, tr, "Anoinh", "fnoinh")
            line += f"   | noinh A {e2['A']:.3f} rho {e2['rho']:+.3f} f {e2['f']:.3f}"
        print(line, f" t={est.get('seconds')}")
