"""Table of fits.jsonl records (reference + science variants) against the truth (hidden: ground_truth.json; dev:
spectral radius of generate_data.matrix(SPECS[name]), computed here and not written anywhere)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tasks/task-392739/tests"))
import generate_data as G
truth = {k: v["reproduction_number"] for k, v in json.loads((ROOT / "tasks/task-392739/tests/data/ground_truth.json").read_text()).items()}
for n in G.DEV:
    truth[n] = float(max(abs(np.linalg.eigvals(G.matrix(G.SPECS[n])))))
rows = [json.loads(l) for l in open(ROOT / "dev/task-392739/evidence/fits.jsonl") if l.strip()]
methods = ("reference", "tracing_ignored", "constant_importation")
print(f"{'dataset':10s} {'truth':>6s} " + " ".join(f"{m:>28s}" for m in methods))
for d in list(G.DEV) + list(G.HIDDEN):
    cells = []
    for m in methods:
        r = [x for x in rows if x["method"] == m and x["dataset"] == d]
        if r:
            v = r[-1]["answer"]["reproduction_number"]
            cells.append(f"{v:.4f} ({v - truth[d]:+.4f}) {r[-1]['seconds']:6.0f}s")
        else:
            cells.append("-")
    print(f"{d:10s} {truth[d]:6.3f} " + " ".join(f"{c:>28s}" for c in cells))
