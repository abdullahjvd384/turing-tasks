"""Worst |error| per fit against its truth: A entry, rho (signed), endogenous fraction, abandoned share."""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def truth_of(name):
    if name.startswith("edge_"):
        return json.load(open(os.path.join(HERE, "edge", name, "truth.json")))
    if "_o" in name:
        k, o = name.split("_o")
        return json.load(open(os.path.join(HERE, "cal", f"{k}_o{o}", "truth.json")))
    return json.load(open(os.path.join(HERE, "hiddenview", name, "truth.json")))


def errors(ans, tr):
    A = np.asarray(ans["branching_matrix"]); At = np.asarray(tr["branching_matrix"])
    rho = max(abs(np.linalg.eigvals(A)))
    return dict(A=float(np.abs(A - At).max()), rho=float(rho - tr["spectral_radius"]),
                f=float(np.abs(np.asarray(ans["endogenous_fraction"]) - tr["endogenous_fraction"]).max()),
                q=float(np.abs(np.asarray(ans["abandoned_share"]) - tr["abandoned_share"]).max()))


if __name__ == "__main__":
    methods = sys.argv[1:] or sorted(os.listdir(os.path.join(HERE, "fits")))
    for m in methods:
        rows = []
        for f in sorted(glob.glob(os.path.join(HERE, "fits", m, "*.json"))):
            name = os.path.basename(f)[:-5]
            if name.startswith("dev_"):
                continue
            e = errors(json.load(open(f)), truth_of(name))
            rows.append((name, e, json.load(open(f)).get("secs", 0)))
        if not rows:
            continue
        print(f"== {m}")
        for name, e, s in rows:
            print(f"  {name:14s} A {e['A']:.3f}  rho {e['rho']:+.3f}  f {e['f']:.3f}  q {e['q']:.3f}  ({s:.0f}s)")
        print(f"  WORST          A {max(r[1]['A'] for r in rows):.3f}  rho {max(abs(r[1]['rho']) for r in rows):.3f}  "
              f"f {max(r[1]['f'] for r in rows):.3f}  q {max(r[1]['q'] for r in rows):.3f}  n={len(rows)}")
