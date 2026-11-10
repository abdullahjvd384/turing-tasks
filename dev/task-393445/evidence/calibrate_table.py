"""Tolerances of task 393445 by the pre-registered rule, and the margins of the science controls.

Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst error of the correct
methods (absolute for the matrix entries, the spectral radius and the latency exponent; relative for the salience
variance) over 48 fits: the reference on the six shipped hidden files and on three fresh realisations of each hidden
specification (seed + 1000 k, k = 1, 2, 3; dev/task-393445/val/results.jsonl, round 4), and the two correct
alternatives (independent = comparator.py, exact_variant.py) on the shipped files and one fresh realisation each
(fits_main.jsonl / fits_main2.jsonl, fits_alt.jsonl).
usage: python calibrate_table.py   (writes calibration_table.txt and control_margins.txt next to this script)
"""
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAL = HERE.parent / "val" / "results.jsonl"
FITS = [HERE / "fits_main.jsonl", HERE / "fits_main2.jsonl", HERE / "fits_alt.jsonl"]
CORRECT = {"ref", "independent", "exact_variant", "independent_k1", "exact_variant_k1"}
CONTROLS = ("beta0", "nocm", "smoother_w2", "smoother_w8")
KEYS = (("A", "matrix entry (abs)"), ("rho", "spectral radius (abs)"), ("V", "salience variance (rel)"),
        ("beta", "latency exponent (abs)"))


def tol(worst):
    x = Fraction(worst).limit_denominator(10 ** 9) * Fraction(5, 4)
    return math.ceil(x / Fraction(1, 200)) / 200


rows = []          # (method, file, {A, rho, V, beta})
for line in VAL.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r["mode"] == "ref" and r["spec"].startswith("hidden"):
        rows.append(("ref", f"{r['spec']}_k{r['offset']}",
                     {"A": r["A_err"], "rho": r["rho_err"], "V": abs(r["V_rel"]), "beta": abs(r["beta_err"])}))
ctl = []
seen = set()
for line in (l for f in FITS if f.exists() for l in f.read_text(encoding="utf-8").splitlines()):
    r = json.loads(line)
    if (r["tag"], r["data"]) in seen:          # a job finished by both pools (fits_main / fits_main2): keep the first
        continue
    seen.add((r["tag"], r["data"]))
    if "hidden" not in r["data"]:
        continue
    e = {"A": r["maxA"], "rho": abs(r["drho"]), "V": abs(r["relV"]), "beta": abs(r["dbeta"])}
    (rows if r["tag"] in CORRECT else ctl).append((r["tag"], r["data"].split("/")[-1], e))

lines = [__doc__.split("usage")[0].strip(), "", f"correct-method fits: {len(rows)}", ""]
tols = {}
for k, label in KEYS:
    worst = max(rows, key=lambda x: x[2][k])
    tols[k] = tol(worst[2][k])
    lines.append(f"{label:26s} worst {worst[2][k]:.4f} ({worst[0]}, {worst[1]}); 1.25 x {worst[2][k]:.4f} = "
                 f"{1.25 * worst[2][k]:.4f} -> {tols[k]:.3f}")
lines += ["", "TOL_A = %.3f, TOL_RHO = %.3f, TOL_V = %.3f (relative), TOL_B = %.3f" % (tols["A"], tols["rho"], tols["V"], tols["beta"]),
          "", "per-fit errors (method, file, A, rho, relV, beta):"]
for m, f, e in sorted(rows, key=lambda x: (x[0], x[1])):
    lines.append(f"  {m:16s} {f:24s} {e['A']:.4f} {e['rho']:.4f} {e['V']:.4f} {e['beta']:.4f}")
(HERE / "calibration_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:12]))

# control margins: for each control and shipped hidden file, the largest error / tolerance ratio over the checks
m = ["Science controls on the shipped hidden files: largest error / tolerance over the four checks per file",
     "(a control fails the task if any file has a ratio > 1).", ""]
for name in CONTROLS:
    rs = [x for x in ctl if x[0] == name]
    if not rs:
        continue
    parts = []
    worst_file = 0.0
    for _, f, e in sorted(rs, key=lambda x: x[1]):
        ratio = max(e["A"] / tols["A"], e["rho"] / tols["rho"], e["V"] / tols["V"], e["beta"] / tols["beta"])
        worst_file = max(worst_file, ratio)
        parts.append(f"{f}: {ratio:.2f} (A {e['A']:.3f}, rho {e['rho']:.3f}, V {e['V']:.3f}, beta {e['beta']:.3f})")
    m.append(f"{name}: fails on {sum(1 for p in parts if float(p.split(': ')[1].split(' ')[0]) > 1)} of {len(parts)} files, "
             f"largest ratio {worst_file:.2f}")
    m += ["   " + p for p in parts]
(HERE / "control_margins.txt").write_text("\n".join(m) + "\n", encoding="utf-8")
print("\n".join(m))
