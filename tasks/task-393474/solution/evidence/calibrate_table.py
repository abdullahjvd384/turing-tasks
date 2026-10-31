"""Tolerances by the pre-registered rule and the per-file control margins.

Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst error of the correct
methods (absolute for the matrix entries, the spectral radius and the fractions; relative for the salience
variance) over: the reference on the six shipped hidden files and three fresh realisations of each hidden
specification (seed + 1000 k, k = 1, 2, 3), and the two correct alternatives (mmpp_comparator, exact_variant) on
the shipped files and one fresh realisation each.
usage: python calibrate_table.py   (writes calibration_table.txt and control_margins.txt into the task's evidence)
"""
import glob
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTDIR = HERE.parents[2] / "tasks" / "task-393474" / "solution" / "evidence"
rows = []
for f in sorted(glob.glob(str(HERE / "val.jsonl.w*")) + glob.glob(str(HERE / "main*.jsonl.w*"))):
    for line in open(f):
        r = json.loads(line)
        rows.append(r)

CORRECT = {"ref", "ref_k2", "ref_k3", "independent", "independent_k1", "exact_variant", "exact_variant_k1"}
cal = []
seen = set()
for r in rows:
    d = r["data"]
    hidden = "hidden" in d
    if not hidden:
        continue
    key = (r["tag"], d)
    if key in seen:
        continue
    seen.add(key)
    if r["tag"] in CORRECT:
        cal.append(r)


def tol(worst):
    """Smallest multiple of 0.005 >= 1.25 * worst, in exact arithmetic."""
    x = Fraction(worst).limit_denominator(10 ** 9) * Fraction(5, 4)
    k = math.ceil(x / Fraction(1, 200))
    return k / 200


qs = {"A": lambda r: r["maxA"], "rho": lambda r: abs(r["drho"]), "f": lambda r: r["maxf"], "V": lambda r: abs(r["relV"])}
lines = ["Calibration fits (correct methods on hidden specifications); errors absolute except V (relative)", ""]
lines.append(f"{'method':18s} {'dataset':28s} {'maxA':>7s} {'|drho|':>7s} {'maxf':>7s} {'|relV|':>7s} {'V':>7s} {'V_true':>7s}")
for r in sorted(cal, key=lambda r: (r["tag"], r["data"])):
    lines.append(f"{r['tag']:18s} {r['data']:28s} {r['maxA']:7.4f} {abs(r['drho']):7.4f} {r['maxf']:7.4f} "
                 f"{abs(r['relV']):7.4f} {r['V']:7.3f} {r['V_true']:7.3f}")
lines.append("")
lines.append(f"{len(cal)} fits")
TOL = {}
for q, g in qs.items():
    worst = max(cal, key=g)
    TOL[q] = tol(g(worst))
    lines.append(f"worst {q}: {g(worst):.4f} ({worst['tag']}, {worst['data']}); 1.25 x {g(worst):.4f} = "
                 f"{1.25 * g(worst):.4f} -> {TOL[q]:.3f}")
by = defaultdict(list)
for r in cal:
    by[r["tag"].split("_k")[0]].append(r)
for m, rs in sorted(by.items()):
    lines.append(f"  {m:14s} {len(rs):2d} fits, worst maxA {max(x['maxA'] for x in rs):.4f}, |drho| "
                 f"{max(abs(x['drho']) for x in rs):.4f}, maxf {max(x['maxf'] for x in rs):.4f}, |relV| "
                 f"{max(abs(x['relV']) for x in rs):.4f}")
(OUTDIR / "calibration_table.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines[-8:]))
json.dump(TOL, open(HERE / "tolerances.json", "w"))

# control margins: worst check / tolerance per shipped hidden file
mlines = [f"Worst check divided by its tolerance per shipped hidden file (> 1 fails; TOL_A {TOL['A']}, TOL_RHO "
          f"{TOL['rho']}, TOL_F {TOL['f']}, TOL_V {TOL['V']} relative)", ""]
ctl = defaultdict(dict)
for r in rows:
    if "/shipped/hidden_" in r["data"]:
        ctl[r["tag"]][r["data"].rsplit("/", 1)[1]] = r
for tag in sorted(ctl):
    parts = []
    for k in sorted(ctl[tag]):
        r = ctl[tag][k]
        ratios = {"A": r["maxA"] / TOL["A"], "rho": abs(r["drho"]) / TOL["rho"], "f": r["maxf"] / TOL["f"],
                  "V": abs(r["relV"]) / TOL["V"]}
        q = max(ratios, key=ratios.get)
        parts.append(f"{k.replace('hidden_', 'h')} {ratios[q]:.2f}({q})")
    mlines.append(f"{tag:16s} " + "  ".join(parts))
(OUTDIR / "control_margins.txt").write_text("\n".join(mlines) + "\n")
print("\n".join(mlines))
