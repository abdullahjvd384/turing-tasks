"""Worst check / tolerance per shipped hidden file for every stored estimate of #392708 (controls and correct methods):
a value above 1 fails that file. usage: python control_margins.py FITS_DIR OUT.txt TOL_B TOL_ALPHA TOL_F"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(fits, out, tb, ta, tf):
    tb, ta, tf = float(tb), float(ta), float(tf)
    res = defaultdict(dict)
    for f in sorted(Path(fits).glob("*_hidden_[1-6].json")):
        name, _, k = f.stem.rpartition("_hidden_")
        rec = json.loads(f.read_text())
        tr = json.loads((Path(rec["data"]) / "truth.json").read_text())
        e = rec["estimate"]
        rb = np.abs(np.asarray(e["reaction_matrix"]) - np.asarray(tr["reaction_matrix"])).max() / tb
        ra = abs(e["impact_exponent"] - tr["impact_exponent"]) / ta
        rf = np.abs(np.asarray(e["endogenous_fraction"]) - np.asarray(tr["endogenous_fraction"])).max() / tf
        res[name][int(k)] = (rb, ra, rf)
    L = [f"worst check / tolerance per hidden file (B {tb}, alpha {ta}, f {tf}); in brackets the check: B, a(lpha), f",
         ""]
    for name in sorted(res):
        cells, fails = [], 0
        for k in range(1, 7):
            if k not in res[name]:
                cells.append("   -    ")
                continue
            r = res[name][k]
            j = int(np.argmax(r))
            fails += max(r) > 1
            cells.append(f"{max(r):5.2f} ({'Baf'[j]})")
        L.append(f"{name:14s} " + " ".join(cells) + f"   fails {fails} of {len(res[name])}")
    Path(out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:6])
