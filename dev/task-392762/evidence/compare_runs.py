"""Compare the repeated verifier runs on the identical oracle artifact and the live correct alternatives; write the record.

usage: python compare_runs.py <logs/final dir> <task dir>
Prints per run: reward, CTRF records and outcomes, sha256 of diagnostics.json, whether they are identical; the errors per hidden
set of the reference and of each correct alternative; each alternative's distance from the reference. Exit 1 on any difference.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT, TASK = Path(sys.argv[1]), Path(sys.argv[2])
N = 22
KEYS = ("cascade_size_max", "load_reduction_max")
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


def table(label, rec):
    print(f"\n{label}: max |cascade size error| / max |load reduction error| per hidden set")
    w = np.zeros(2)
    for k in sorted(rec):
        e = rec[k].get("abs_error")
        if e:
            row = np.array([e[q] for q in KEYS]); w = np.maximum(w, row)
            print(f"  {k}: " + " / ".join(f"{x:.4f}" for x in row))
        else:
            print(f"  {k}: {rec[k]['contract']}")
    print("  worst: " + " / ".join(f"{x:.4f}" for x in w))


def vec(o, key):
    return np.array([float(x) for x in o[key]])


ref = runs[1]
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
table("reference, live (run 1; every run is identical)", ref)
print("\nreference against the truth, hidden set: station: estimate / truth (cascade size), estimate / truth (load reduction)")
for k in sorted(ref):
    for j in range(3):
        o = ref[k]["output"]
        print(f"  {k} {j}: {float(o['cascade_size'][j]):.3f} / {truth[k]['cascade_size'][j]:.3f}   {float(o['load_reduction'][j]):.3f} / {truth[k]['load_reduction'][j]:.3f}")
for name in ("mmpp", "hmm_coarse"):
    alt = json.loads((OUT / "alts" / name / "diagnostics.json").read_text())
    table(f"{name}, live", alt)
    print("  distance from the reference: max |cascade size difference| / max |load reduction difference|")
    W = np.zeros(2)
    for k in sorted(alt):
        row = np.array([np.abs(vec(alt[k]["output"], q) - vec(ref[k]["output"], q)).max() for q in ("cascade_size", "load_reduction")])
        W = np.maximum(W, row)
        print(f"    {k}: " + " / ".join(f"{x:.4f}" for x in row))
    print("    largest: " + " / ".join(f"{x:.4f}" for x in W))
sys.exit(0 if ok else 1)
