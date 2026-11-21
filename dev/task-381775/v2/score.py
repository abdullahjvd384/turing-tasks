"""Errors of fit outputs against the truth. usage: python score.py TRUTH.json OUT.json [OUT.json ...]
TRUTH: a generator truth file ({name: {A, rho, fraction}}) or ground_truth.json; the key is matched by name."""
import json
import sys

import numpy as np

TOL = dict(A=0.055, R=0.030, F=0.050)


def load_truth(p):
    t = json.load(open(p))
    out = {}
    for k, v in t.items():
        A = v.get("A", v.get("cascade_matrix")); f = v.get("fraction", v.get("caused_fraction"))
        rho = v.get("rho", v.get("spectral_radius"))
        out[k] = (np.asarray(A), rho, np.asarray(f))
    return out


def score(truth, ans):
    A, rho, f = truth
    Ae = np.asarray(ans["cascade_matrix"]); fe = np.asarray(ans["caused_fraction"])
    eA = np.abs(Ae - A).max(); eR = abs(max(abs(np.linalg.eigvals(Ae))) - rho); eF = np.abs(fe - f).max()
    return eA, eR, eF, max(eA / TOL["A"], eR / TOL["R"], eF / TOL["F"])


if __name__ == "__main__":
    tr = load_truth(sys.argv[1])
    for p in sys.argv[2:]:
        key = [k for k in tr if k in p or k.replace("dataset_", "h") in p]
        t = tr[key[0]] if len(tr) > 1 and key else list(tr.values())[0]
        a = json.load(open(p))
        eA, eR, eF, worst = score(t, a)
        print(f"{p}: A {eA:.4f}  rho {eR:.4f}  f {eF:.4f}  worst/tol(v1.0.2) {worst:.2f}")
