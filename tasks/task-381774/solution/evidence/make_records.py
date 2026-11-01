"""Turn the fit outputs of run_queue.sh (<method>_k<k>_<dataset>.json, one per fit, next to the realisation's
folder <cal>/k<k>/<dataset>/calls.csv) into records for collect_answers.py: label, SHA-256 of
the calls.csv the fit read, rc, and the estimate in the output contract (entries below 1e-4 set to 0 and
fractions clipped to [0, 1], as solution/estimate.py does).
usage: python make_records.py CAL_DIR OUT.jsonl
"""
import hashlib
import json
import re
import sys
from pathlib import Path

cal = Path(sys.argv[1])
n = 0
with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as fh:
    for p in sorted((cal / "out").glob("*.json")):
        m = re.match(r"(.+)_k(\d)_((?:hidden|dev)_dataset_\d)\.json$", p.name)
        if not m:
            continue
        r = json.load(open(p))
        if "A" not in r:
            continue
        calls = cal / f"k{m.group(2)}" / m.group(3) / "calls.csv"
        A = [[0.0 if x < 1e-4 else round(float(x), 6) for x in row] for row in r["A"]]
        f = [min(max(round(float(x), 6), 0.0), 1.0) for x in r["f"]]
        rec = dict(label=m.group(1), data=str(calls.parent), sha256=hashlib.sha256(calls.read_bytes()).hexdigest(),
                   rc=0, secs=r.get("seconds"), est=dict(response_matrix=A, response_fraction=f))
        fh.write(json.dumps(rec) + "\n"); n += 1
print("records", n)
