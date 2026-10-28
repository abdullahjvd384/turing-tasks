"""Calibration table (task 392739): every recorded fit of the two correct methods on fresh realisations of each hidden
specification (k = 0 is the shipped seed, k >= 1 uses seed + 1000 k), and the tolerance rule. Writes
solution/evidence/calibration_table.txt and copies the raw records next to it."""
import json
import math
import shutil
from pathlib import Path

EV = Path(__file__).resolve().parent
OUT = EV.parents[2] / "tasks" / "task-392739" / "solution" / "evidence"
rows = []
for m in ("reference", "comparator"):
    rows += [json.loads(l) for l in open(EV / f"calib_{m}.jsonl")]
lines = ["Calibration on fresh realisations of every hidden specification (error = estimate - true R)", ""]
worst = {}
for m in ("reference", "comparator"):
    rs = [r for r in rows if r["method"] == m]
    lines.append(f"{m}: {len(rs)} fits")
    for spec in sorted({r["spec"] for r in rs}):
        e = sorted((r["k"], r["error"]) for r in rs if r["spec"] == spec)
        lines.append(f"  {spec}: " + "  ".join(f"k{k} {x:+.4f}" for k, x in e))
    w = max(rs, key=lambda r: abs(r["error"]))
    worst[m] = abs(w["error"])
    lines.append(f"  largest |error| {worst[m]:.4f} ({w['spec']}, k{w['k']}); "
                 f"longest run {max(r['seconds'] for r in rs):.0f} s (4 processes sharing 4 threads)")
    lines.append("")
big = round(max(worst.values()), 4)
tol = math.ceil(1.25 * big / 0.005 - 1e-9) * 0.005
lines.append(f"Rule: TOL_R = 1.25 x {big:.4f} = {1.25 * big:.4f}, rounded up to a multiple of 0.005 -> {tol:.3f}")
(OUT / "calibration_table.txt").write_text("\n".join(lines) + "\n", newline="\n")
for m in ("reference", "comparator"):
    shutil.copy(EV / f"calib_{m}.jsonl", OUT / f"calib_{m}.jsonl")
print("\n".join(lines))
