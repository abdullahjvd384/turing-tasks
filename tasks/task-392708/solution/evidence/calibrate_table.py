"""Calibration table of #392708: every fit of the three correct methods (the reference solution/estimate.py, the
correct alternatives ar_level_variant.py and mmpp_comparator.py) on the six shipped hidden files and on one fresh
realisation of every hidden specification (seed + 1000; the reference on all six, the alternatives on hidden_1's),
and the tolerance rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst absolute
error over these fits.

usage: python calibrate_table.py FITS_DIR OUT.txt
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

METHODS = {"ref": "reference", "arlevel": "ar_level_variant", "mmpp": "mmpp_comparator"}


def truth_of(data):
    data = Path(data)
    return json.loads((data / "truth.json").read_text())


def main(fits, out):
    fits = Path(fits)
    rows, worst = [], {"B": (0, ""), "alpha": (0, ""), "f": (0, "")}
    for f in sorted(fits.glob("*.json")):
        m, _, rest = f.stem.partition("_")
        if m not in METHODS or not (rest.startswith("hidden_") or rest.endswith("_k1")):
            continue
        rec = json.loads(f.read_text())
        tr = truth_of(rec["data"])
        e = rec["estimate"]
        eb = float(np.abs(np.asarray(e["reaction_matrix"]) - np.asarray(tr["reaction_matrix"])).max())
        ea = abs(e["impact_exponent"] - tr["impact_exponent"])
        ef = float(np.abs(np.asarray(e["endogenous_fraction"]) - np.asarray(tr["endogenous_fraction"])).max())
        rows.append(f"{METHODS[m]:18s} {rest:10s} B {eb:.4f}  alpha {ea:.4f}  f {ef:.4f}  ({rec['seconds']} s)")
        for k, v in (("B", eb), ("alpha", ea), ("f", ef)):
            if v > worst[k][0]:
                worst[k] = (v, f"{METHODS[m]} {rest}")
    L = ["Calibration fits (worst absolute error per fit: matrix entry, impact exponent, endogenous fraction)", ""]
    L += rows
    L += ["", f"{len(rows)} fits. Rule: smallest multiple of 0.005 >= 1.25 x the worst error"]
    for k, (v, who) in worst.items():
        tol = math.ceil(round(1.25 * v / 0.005, 9)) * 0.005
        L.append(f"  {k:5s}: worst {v:.4f} ({who}); 1.25 x {v:.4f} = {1.25 * v:.4f} -> {tol:.3f}")
    Path(out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
