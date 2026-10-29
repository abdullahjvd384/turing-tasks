"""Print a summary of every v2 run so far (calibration, method runs) against the truth."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
gt = json.load(open(ROOT / "tasks/task-392739/tests/data/ground_truth.json"))
sha = {d: hashlib.sha256((ROOT / f"tasks/task-392739/tests/data/{d}/hidden_cases.csv").read_bytes()).hexdigest() for d in gt}
E = ROOT / "dev/task-392739/evidence"
print("calibration (reference):")
for l in open(E / "calib_reference.jsonl"):
    r = json.loads(l)
    print(f"  {r['spec']} k{r['k']} {r['error']:+.3f} {r['seconds']:.0f}s")
print("method runs on the shipped hidden files (current data only):")
rows = {}
if (E / "fits.jsonl").exists():
    for l in open(E / "fits.jsonl"):
        r = json.loads(l)
        d = r["dataset"]
        if d in gt and r["sha256"] == sha[d]:
            rows.setdefault(r["method"], {})[d] = r["answer"]["reproduction_number"] - gt[d]["reproduction_number"]
for m, v in rows.items():
    print(f"  {m:24s} " + " ".join(f"{d[-1]}:{v[d]:+.3f}" if d in v else f"{d[-1]}:  ...  " for d in sorted(gt)))
