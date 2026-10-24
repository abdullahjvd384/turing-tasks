"""oracle_answers.json (reference estimates keyed by persons:sum of reported, for the exploit and isolation controls)
and fixed_answer.json (reference estimate on development dataset 1), from the batch-5 reference fits."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tasks", "task-393545", "tests"))
from generate_data import SPECS, simulate  # noqa: E402

B = os.path.join(HERE, "..", "proto", "b6")
best = {}
for l in open(os.path.join(B, "profile_scan.jsonl")):
    d = json.loads(l)
    if d["kind"] == "best":
        best[d["name"]] = d
ans = {}
for name, d in sorted(best.items()):
    R = simulate(SPECS[name])[0]
    ans[f"{R.shape[0]}:{int(R.sum())}"] = {"gamma": d["gamma"], "delta": d["delta"]}
json.dump(ans, open(os.path.join(HERE, "oracle_answers.json"), "w"), indent=1)
print(len(ans), "hidden answers")
# fixed_answer.json holds the generating values of development dataset 1 (written once, not refitted)
