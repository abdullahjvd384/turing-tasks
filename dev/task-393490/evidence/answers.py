"""oracle_answers.json (keyed by the dataset's query) and fixed_answer.json from the reference fits (ref_*.jsonl)."""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-393490" / "tests"))
import generate_data as G  # noqa: E402

ans = {}
for p in glob.glob(str(HERE / "ref_*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        if r.get("r") != 0:
            continue
        s = G.SPECS[r["name"]]
        ans[f"{float(s['target']):.3f}_{float(s['a']):.3f}_{float(s['b']):.3f}"] = {"tau_ab_ms": r["tau_ab_ms"], "tau_ba_ms": r["tau_ba_ms"]}
        if r["name"] == "dataset_1":
            (HERE / "fixed_answer.json").write_text(json.dumps({"tau_ab_ms": r["tau_ab_ms"], "tau_ba_ms": r["tau_ba_ms"]}))
(HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1))
print(len(ans), "answers")
