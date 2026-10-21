"""Build oracle_answers.json (reference estimates keyed by the number of logged errors of each hidden file,
used only by the exploit / isolation controls) from saved reference runs on the six hidden files.

usage: python collect_oracle_answers.py <dir with out_hidden_<k>_impute.json>
Each input is {"n_logged": ..., "result": <estimate.py output>} written by a reference run on that file.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
truth = json.loads((HERE.parents[2] / "tasks" / "task-393474" / "tests" / "data" / "ground_truth.json").read_text())
ans = {}
for ds, rec in sorted(truth.items()):
    r = json.loads((Path(sys.argv[1]) / f"out_{ds}_impute.json").read_text())
    assert r["n_logged"] == rec["n_logged"], (ds, r["n_logged"], rec["n_logged"])   # stale run on old data
    ans[str(rec["n_logged"])] = r["result"]
(HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1))
print("oracle_answers.json:", len(ans), "files")
