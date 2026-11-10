"""Tolerances by the pre-registered rule and the per-file control margins (task 404488).

Rule: each tolerance is the smallest multiple of 0.005 that is at least 1.25 x the worst error of the correct methods
(absolute for the matrix entries, the spectral radius, the fractions and the correlation; relative for the two
salience variances, the larger of the two) over the calibration fits: the reference on fresh realisations of every
specification (seed + 1000 k, data k<K>_dev_<n> / k<K>_hidden_<n>) and on the six shipped hidden files, and the two
correct alternatives (independent, exact_variant) on the shipped hidden files and one fresh realisation of each hidden
specification. Records of other datasets (variants, class-edge laws, shared-level measurements) are not calibration
fits and are ignored.
Input: JSON lines from dev/task-404488/proto/run_proto.py (field mode, data = basename) or from
solution/evidence/run_method.py (field tag, data = "shipped/hidden_k" or "val/k5_hidden_k"); fields maxA, rho (signed
spectral-radius error), maxf, relV [2], corr, corr_t.
usage: python calibrate_table.py <results.jsonl or .w*> [...]
Writes calibration_table.txt and control_margins.txt into tasks/task-404488/solution/evidence/ and tolerances.json here.
"""
import json
import math
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTDIR = HERE.parents[2] / "tasks" / "task-404488" / "solution" / "evidence"
CAL_DATA = re.compile(r"^(k\d+_(dev|hidden)_[1-6]|shipped/hidden_[1-6])$")
CORRECT = {"ref": "reference", "indep": "independent", "independent": "independent",
           "exact_variant": "exact_variant", "exact_variant_k5": "exact_variant"}

rows = []
for f in sys.argv[1:]:
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            r["tag"] = r.get("tag", r.get("mode"))
            d = r["data"].replace("\\", "/")
            r["label"] = d if d.startswith("shipped/") else d.rsplit("/", 1)[-1]
            rows.append(r)

seen, cal = set(), []
for r in rows:
    key = (CORRECT.get(r["tag"]), r["label"])
    if key[0] is None or not CAL_DATA.match(r["label"]) or key in seen:
        continue
    seen.add(key)
    cal.append(dict(r, method=key[0]))


def tol(worst):
    """Smallest multiple of 0.005 >= 1.25 * worst, in exact arithmetic."""
    x = Fraction(worst).limit_denominator(10 ** 9) * Fraction(5, 4)
    return math.ceil(x / Fraction(1, 200)) / 200


qs = {"A": lambda r: r["maxA"], "rho": lambda r: abs(r["rho"]), "f": lambda r: r["maxf"],
      "V": lambda r: max(abs(v) for v in r["relV"]), "C": lambda r: abs(r["corr"] - r["corr_t"])}
lines = ["Calibration fits (correct methods); errors absolute except V (relative, larger of the two variances)", ""]
lines.append(f"{'method':14s} {'dataset':18s} {'maxA':>7s} {'|drho|':>7s} {'maxf':>7s} {'|relVx|':>8s} {'|relVy|':>8s} "
             f"{'|dcorr|':>8s} {'corr':>7s} {'true':>7s}")
for r in sorted(cal, key=lambda r: (r["method"], r["label"])):
    lines.append(f"{r['method']:14s} {r['label']:18s} {r['maxA']:7.4f} {abs(r['rho']):7.4f} {r['maxf']:7.4f} "
                 f"{abs(r['relV'][0]):8.4f} {abs(r['relV'][1]):8.4f} {abs(r['corr'] - r['corr_t']):8.4f} "
                 f"{r['corr']:7.3f} {r['corr_t']:7.3f}")
lines += ["", f"{len(cal)} fits"]
TOL = {}
for q, g in qs.items():
    worst = max(cal, key=g)
    TOL[q] = tol(g(worst))
    lines.append(f"worst {q}: {g(worst):.4f} ({worst['method']}, {worst['label']}); 1.25 x {g(worst):.4f} = "
                 f"{1.25 * g(worst):.4f} -> {TOL[q]:.3f}")
by = defaultdict(list)
for r in cal:
    by[r["method"]].append(r)
for m, rs in sorted(by.items()):
    lines.append(f"  {m:14s} {len(rs):2d} fits, worst " + ", ".join(f"{q} {max(g(x) for x in rs):.4f}" for q, g in qs.items()))
OUTDIR.mkdir(parents=True, exist_ok=True)
(OUTDIR / "calibration_table.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines[-(len(qs) + len(by) + 1):]))
json.dump(TOL, open(HERE / "tolerances.json", "w"))

# control margins: worst check / tolerance per shipped hidden file, for every method fitted on the shipped files
mlines = [f"Worst check divided by its tolerance per shipped hidden file (> 1 fails; TOL_A {TOL['A']}, TOL_RHO "
          f"{TOL['rho']}, TOL_F {TOL['f']}, TOL_V {TOL['V']} relative, TOL_C {TOL['C']})", ""]
ctl = defaultdict(dict)
for r in rows:
    if r["label"].startswith("shipped/hidden_"):
        ctl[r["tag"]][r["label"].rsplit("/", 1)[-1]] = r
for tag in sorted(ctl):
    parts = []
    for k in sorted(ctl[tag]):
        r = ctl[tag][k]
        ratios = {q: g(r) / TOL[q] for q, g in qs.items()}
        q = max(ratios, key=ratios.get)
        parts.append(f"{k.replace('hidden_', 'h')} {ratios[q]:.2f}({q})")
    mlines.append(f"{tag:16s} " + "  ".join(parts))
(OUTDIR / "control_margins.txt").write_text("\n".join(mlines) + "\n")
print("\n".join(mlines))
