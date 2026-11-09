"""Tolerance calibration: worst errors of the correct methods over every calibration fit, and the tolerance rule.

Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst error of the correct methods
(absolute for the matrix entries, the spectral radius and the fractions; relative for the salience variance).

usage: python calibrate_table.py FITS_JSON OUT.txt
  FITS_JSON: list of {"method", "dataset", "answer": <deliverable>, "truth": <truth record>} (collect_fits.py)
"""
import json
import math
import sys

import numpy as np


def errors(ans, tr):
    A = np.asarray(ans["response_matrix"], float); f = np.asarray(ans["response_fraction"], float)
    rho = float(max(abs(np.linalg.eigvals(A))))
    return {"A": float(np.abs(A - np.asarray(tr["response_matrix"])).max()),
            "rho": abs(rho - tr["spectral_radius"]),
            "f": float(np.abs(f - np.asarray(tr["response_fraction"])).max()),
            "V": abs(ans["salience_variance"] - tr["salience_variance"]) / tr["salience_variance"]}


def tolerance(worst):
    return math.ceil(round(1.25 * worst / 0.005, 9)) * 0.005


def main(fits_path, out_path):
    fits = json.load(open(fits_path))
    rows = [(r["method"], r["dataset"], errors(r["answer"], r["truth"])) for r in fits]
    lines = ["method          dataset                         max|dA|   |drho|   max|df|   |dV|/V"]
    for m, d, e in rows:
        lines.append(f"{m:15s} {d:31s} {e['A']:.4f}   {e['rho']:.4f}   {e['f']:.4f}   {e['V']:.4f}")
    lines.append("")
    lines.append(f"{len(rows)} fits. Rule: smallest multiple of 0.005 >= 1.25 x the worst error of the correct methods.")
    for key, name in (("A", "TOL_A"), ("rho", "TOL_RHO"), ("f", "TOL_F"), ("V", "TOL_V")):
        m, d, e = max(rows, key=lambda r: r[2][key])
        w = e[key]
        lines.append(f"{name}: worst {w:.4f} ({m}, {d}); 1.25 x {w:.4f} = {1.25 * w:.4f} -> {tolerance(w):.3f}")
    open(out_path, "w", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines[-5:]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
