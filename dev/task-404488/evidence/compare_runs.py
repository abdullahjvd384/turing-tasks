"""Compare the repeated verifier runs on the identical oracle artifact and the live correct alternatives; write the record.

usage: python compare_runs.py <logs/final dir> <task dir>
Prints per run: reward, CTRF records and outcomes, sha256 of diagnostics.json, and whether they are identical; the errors per
hidden set of the reference and of each correct alternative; each alternative's distance from the reference; the
distance between the verifier's reference answers and the stored fit of the same code outside the image. Exit 1 on any difference.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT, TASK = Path(sys.argv[1]), Path(sys.argv[2])
N = 40            # 4 module-level checks + 6 datasets x 6 checks
COLS = "max |A error| / |rho error| / max |f error| / relative |Var x error| / relative |Var y error| / |corr error|"
ok = True
runs, outcomes, shas = {}, {}, {}
for r in range(1, 6):
    d = OUT / f"det_{r}"
    reward = (d / "reward.txt").read_text().strip()
    ctrf = json.loads((d / "ctrf.json").read_text())["results"]
    names = [t["name"] for t in ctrf["tests"]]
    outcomes[r] = tuple((t["name"], t["status"]) for t in ctrf["tests"])
    raw = (d / "diagnostics.json").read_bytes()
    shas[r] = hashlib.sha256(raw).hexdigest()
    runs[r] = json.loads(raw)
    print(f"run {r}: reward {reward}; CTRF tests {ctrf['summary']['tests']} passed {ctrf['summary']['passed']} failed "
          f"{ctrf['summary']['failed']}; unique names {len(set(names))}; any retries field > 0: "
          f"{any(t.get('retries') for t in ctrf['tests'])}; sha256(diagnostics.json) {shas[r][:16]}")
    ok &= reward == "1" and ctrf["summary"]["tests"] == N and len(set(names)) == N and ctrf["summary"]["failed"] == 0
same = len(set(outcomes.values())) == 1 and len(set(shas.values())) == 1
print("identical rewards, CTRF outcomes and diagnostics.json in all five runs:", same)
ok &= same


def err_row(e):
    return np.array([e["response_matrix_max"], e["spectral_radius"], e["response_fraction_max"],
                     e["salience_variance_rel"][0], e["salience_variance_rel"][1], e["salience_correlation"]])


def table(label, rec):
    print(f"\n{label}: {COLS} per hidden set")
    w = np.zeros(6)
    for k in sorted(rec):
        e = rec[k].get("abs_error")
        if e:
            row = err_row(e); w = np.maximum(w, row)
            print(f"  {k}: " + " / ".join(f"{x:.4f}" for x in row))
        else:
            print(f"  {k}: {rec[k]['contract']}")
    print("  worst: " + " / ".join(f"{x:.4f}" for x in w))


def parts(o):
    return (np.array([[float(x) for x in r] for r in o["response_matrix"]]), np.array([float(x) for x in o["response_fraction"]]),
            np.array([float(x) for x in o["salience_variance"]]), float(o["salience_correlation"]))


def rho(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def dist(a, b, truth_v):
    return np.array([np.abs(a[0] - b[0]).max(), abs(rho(a[0]) - rho(b[0])), np.abs(a[1] - b[1]).max(),
                     abs(a[2][0] - b[2][0]) / truth_v[0], abs(a[2][1] - b[2][1]) / truth_v[1], abs(a[3] - b[3])])


ref = runs[1]
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
table("reference, live (run 1; every run is identical)", ref)
for name in ("independent", "exact_variant"):
    p = OUT / "alts" / name / "diagnostics.json"
    if not p.exists():
        print(f"\n{name}: no diagnostics.json"); ok = False; continue
    alt = json.loads(p.read_text())
    table(f"{name}, live", alt)
    print("  distance from the reference (variances relative to the true values): " + COLS.replace(" error", " difference"))
    W = np.zeros(6)
    for k in sorted(alt):
        row = dist(parts(alt[k]["output"]), parts(ref[k]["output"]), truth[k]["salience_variance"])
        W = np.maximum(W, row)
        print(f"    {k}: " + " / ".join(f"{x:.4f}" for x in row))
    print("    largest: " + " / ".join(f"{x:.4f}" for x in W))

sha = {k: hashlib.sha256((TASK / "tests/data" / k / "hidden_calls.csv").read_bytes()).hexdigest() for k in sorted(ref)}
local = json.loads((Path(__file__).parent / "oracle_answers.json").read_text())
print("\nreference, verifier image vs the stored fit of the same code and seed outside the image (the calibration's fits):")
W = np.zeros(6)
for k in sorted(ref):
    row = dist(parts(ref[k]["output"]), parts(local[sha[k]]), truth[k]["salience_variance"])
    W = np.maximum(W, row)
    print(f"    {k}: " + " / ".join(f"{x:.4f}" for x in row))
print("    largest: " + " / ".join(f"{x:.4f}" for x in W))
sys.exit(0 if ok else 1)
