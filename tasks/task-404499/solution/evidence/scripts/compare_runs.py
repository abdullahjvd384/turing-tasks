"""Compare the repeated verifier runs on the identical oracle artifact and write the shipped record.

usage: python compare_runs.py <logs/v11 dir> <dir with diagnostics of correct alternatives: name/diagnostics.json> <task dir>
Prints: per run reward, CTRF records and outcomes, sha256 of diagnostics.json; whether they are identical; the reference's
errors per hidden set; the same for each correct alternative and its distance from the reference. Exit 1 on any difference.
"""
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
ALT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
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
    ok &= reward == "1" and ctrf["summary"]["tests"] == 28 and len(set(names)) == 28 and ctrf["summary"]["failed"] == 0
print("identical rewards, CTRF outcomes and diagnostics.json in all five runs:",
      len(set(outcomes.values())) == 1 and len(set(shas.values())) == 1)
ok &= len(set(outcomes.values())) == 1 and len(set(shas.values())) == 1


def worst(rec):
    return [max(rec[k]["abs_error"][q] for k in rec) for q in ("branching_matrix_max", "spectral_radius", "endogenous_fraction_max")]


def table(label, rec):
    print(f"\n{label}: max |A error| / |rho error| / max |f error| per hidden set")
    for k in sorted(rec):
        e = rec[k].get("abs_error")
        print(f"  {k}: " + (f"{e['branching_matrix_max']:.4f} / {e['spectral_radius']:.4f} / {e['endogenous_fraction_max']:.4f}" if e else rec[k]["contract"]))
    print("  worst: " + " / ".join(f"{x:.4f}" for x in worst(rec)))


ref = runs[1]
table("reference (run 1)", ref)
print("\nlargest difference of each run's output and errors from run 1 (every output number, every hidden set):")
import numpy as np


def flat(rec):
    return {f"{k}/{part}/{q}/{i}": float(x) for k in rec for part in ("output", "abs_error") if part in rec[k]
            for q, v in rec[k][part].items() for i, x in enumerate(np.ravel(np.array(v, dtype=float)))}



f1 = flat(ref)
for r in range(2, 6):
    fr = flat(runs[r]); diff = {key: abs(fr[key] - f1[key]) for key in f1}
    worst_key = max(diff, key=diff.get)
    sets = sorted({key.split("/")[0] for key, d in diff.items() if d > 0})
    print(f"  run {r}: largest {diff[worst_key]:.2e} ({worst_key}); hidden sets that differ: {sets or 'none'}")
for name in ("twoexp", "wide_block"):
    p = ALT / name / "diagnostics.json" if ALT else None
    if not p or not p.exists():
        print(f"\n{name}: no diagnostics found")
        continue
    alt = json.loads(p.read_text())
    table(name, alt)
    print(f"  distance from the reference: max |A difference| / |rho difference| / max |f difference| per hidden set")
    import numpy as np
    W = np.zeros(3)
    for k in sorted(alt):
        Aa, Ar = (np.array([[float(x) for x in r] for r in v[k]["output"]["branching_matrix"]]) for v in (alt, ref))
        fa, fr = (np.array([float(x) for x in v[k]["output"]["endogenous_fraction"]]) for v in (alt, ref))
        rho = lambda M: float(np.max(np.abs(np.linalg.eigvals(M))))
        row = np.array([np.abs(Aa - Ar).max(), abs(rho(Aa) - rho(Ar)), np.abs(fa - fr).max()])
        W = np.maximum(W, row)
        print(f"    {k}: {row[0]:.4f} / {row[1]:.4f} / {row[2]:.4f}")
    print("    largest: " + " / ".join(f"{x:.4f}" for x in W))

# The same reference code run outside the image (other OS and build, same seed; the record the controls replay).
TASK = Path(sys.argv[3]) if len(sys.argv) > 3 else None
if TASK:
    import numpy as np
    truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
    local = json.loads((TASK / "solution/evidence/oracle_answers.json").read_text())
    rho = lambda M: float(np.max(np.abs(np.linalg.eigvals(M))))
    W = np.zeros(3)
    print("\nreference, verifier image vs the same code and seed outside the image: max |A difference| / |rho difference| / max |f difference|")
    for k in sorted(ref):
        o, l = ref[k]["output"], local[str(truth[k]["n_recorded"])]
        Aa, Ab = np.array([[float(x) for x in r] for r in o["branching_matrix"]]), np.array(l["branching_matrix"])
        row = np.array([np.abs(Aa - Ab).max(), abs(rho(Aa) - rho(Ab)), np.abs(np.array([float(x) for x in o["endogenous_fraction"]]) - np.array(l["endogenous_fraction"])).max()])
        W = np.maximum(W, row)
        print(f"    {k}: {row[0]:.4f} / {row[1]:.4f} / {row[2]:.4f}")
    print("    largest: " + " / ".join(f"{x:.4f}" for x in W))
sys.exit(0 if ok else 1)
