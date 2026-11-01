"""Calibration / control table from the fit queue (cal/<method>_k<k>_<dataset>.json) and the generator's truth.
usage: python calibrate_table.py <dev_task_dir> [--tol A RHO F] [--correct ref,comp,arlevel]
Prints per fit the errors (max |dA|, |d rho|, max |df|) and, per method, the worst errors and the files passed.
Tolerance rule: smallest multiple of 0.005 >= 1.25 x the worst error of the correct methods over all their fits.
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

base = Path(sys.argv[1])
args = sys.argv[2:]
tol = None
if "--tol" in args:
    k = args.index("--tol"); tol = [float(x) for x in args[k + 1:k + 4]]
correct = ["ref", "comp", "arlevel"]
if "--correct" in args:
    correct = args[args.index("--correct") + 1].split(",")
truth = {"0": json.loads((base / "gen0" / "truth_k0.json").read_text()),
         "1": json.loads((base / "gen1" / "truth_k1.json").read_text()),
         "edge": json.loads((base / "stage" / "kedge" / "truth_edge.json").read_text()),
         "dev": json.loads((base / "gen0" / "dev_truth.json").read_text())}
if "--show-extra" not in args:
    truth = {k: v for k, v in truth.items() if k in ("0", "1")}

rows = []
for f in sorted((base / "cal").glob("*_k*_*.json")):
    m, rest = f.stem.split("_k", 1)
    k, ds = rest.split("_", 1)
    if k not in truth or ds not in truth[k]:
        continue
    o = json.loads(f.read_text())
    t = truth[k][ds]
    A = np.asarray(o["coupling_matrix"] if "coupling_matrix" in o else o["response_matrix"], float)
    fr = np.asarray(o.get("evoked_fraction"), float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    eA = float(np.abs(A - np.asarray(t["coupling_matrix"])).max())
    er = rho - t["spectral_radius"]
    ef = float(np.abs(fr - np.asarray(t["evoked_fraction"])).max())
    rows.append((m, k, ds, eA, er, ef))

print(f"{'method':9s} k {'dataset':9s} {'max|dA|':>8s} {'d rho':>8s} {'max|df|':>8s}")
for r in sorted(rows):
    flag = ""
    if tol:
        flag = "" if (r[3] <= tol[0] and abs(r[4]) <= tol[1] and r[5] <= tol[2]) else "  FAIL"
    print(f"{r[0]:9s} {r[1]} {r[2]:9s} {r[3]:8.4f} {r[4]:+8.4f} {r[5]:8.4f}{flag}")

print("\nper method (worst over fits; files passed if --tol given)")
for m in sorted({r[0] for r in rows}):
    rr = [r for r in rows if r[0] == m]
    wA = max(r[3] for r in rr); wr = max(abs(r[4]) for r in rr); wf = max(r[5] for r in rr)
    s = f"{m:9s} fits={len(rr):2d} worst A={wA:.4f} rho={wr:.4f} f={wf:.4f}"
    if tol:
        ok = sum(1 for r in rr if r[3] <= tol[0] and abs(r[4]) <= tol[1] and r[5] <= tol[2])
        ratio = max(max(r[3] / tol[0], abs(r[4]) / tol[1], r[5] / tol[2]) for r in rr)
        minratio = min(max(r[3] / tol[0], abs(r[4]) / tol[1], r[5] / tol[2]) for r in rr)
        s += f"  passed {ok}/{len(rr)}  worst/tol={ratio:.2f}  best-file worst/tol={minratio:.2f}"
    print(s)

cr = [r for r in rows if r[0] in correct]
if cr:
    print(f"\ntolerance rule over the correct methods {correct} ({len(cr)} fits):")
    for name, idx, absval in (("A", 3, False), ("rho", 4, True), ("f", 5, False)):
        w = max(abs(r[idx]) for r in cr)
        q = Fraction(str(round(w, 4))) * Fraction(5, 4)
        t_ = math.ceil(q / Fraction(1, 200)) * Fraction(1, 200)
        print(f"  {name:4s} worst {w:.4f} x 1.25 = {float(q):.5f} -> {float(t_):.3f}")
